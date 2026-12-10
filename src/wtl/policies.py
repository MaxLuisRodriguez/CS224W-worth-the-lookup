"""Lookup policies. Each one proposes the next k lookups for a call list; the frontier runner applies them.

A policy is a rule for spending a lookup budget: given what has been fetched so far, which lookups come next?
The policies differ in what they look at: nothing (random), one prospect at a time (case_local,
uncertainty_first), the whole list at once (coverage), or the true labels (oracle_greedy, a reference only).

Every policy has the same signature:   policy(cl, k, model, rng) -> [(action, prospect), ...]
  action   = ("pull", prospect, table) or ("enrich", table, n_id)
  prospect = whose budget the lookup is charged to (None when it serves the whole list)
"""
import numpy as np
import torch
import torch.nn.functional as F

def all_actions(cl) -> list:
    """Every legal lookup right now: each pending pull, and each listed entity once.

    Args:
        cl: the CallList whose state we read

    Returns:
        list of (action, prospect); pulls are charged to their prospect, enrichments to None
    """
    # Every (prospect, table) pair not pulled yet.
    actions = [(("pull", i, t), i) for i, t in cl.legal_pulls()]

    # Every listed entity. An entity several prospects point to appears once per prospect in the candidates,
    # so unique() keeps one copy of each.
    for table, (n_id, prospect, mentions) in cl.enrich_candidates().items():
        actions += [(("enrich", table, nid), None) for nid in n_id.unique().tolist()]
    return actions

def next_for(cl, i: int, cands: dict):
    """Prospect i's own next lookup: its next table to pull, else the entity its pulled rows mention most.

    Args:
        cl:    the CallList
        i:     the prospect's position on the list
        cands: cl.enrich_candidates(), computed once by the caller

    Returns:
        one action, or None if prospect i has nothing left to look up
    """
    # Pulls first. legal_pulls() lists each prospect's tables in alphabetical order, so this takes the
    # alphabetically first table prospect i hasn't pulled yet.
    for j, t in cl.legal_pulls():
        if j==i:
            return ("pull", i, t)

    # All pulled: pick the entity that prospect i's rows mention most, across all tables.
    best, best_mentions = None, 0

    for table, (n_id, prospect, mentions) in cands.items():
        # mine marks the candidate entries that belong to prospect i.
        mine = prospect == i
        if mine.any():
            # Multiplying by the bool mask zeroes the other prospects' counts, so argmax lands on one of
            # prospect i's entities (the first one on a tie).
            top = int(torch.argmax(mentions * mine))
            # A later table wins only with strictly more mentions.
            if int(mentions[top]) > best_mentions:
                best, best_mentions = ("enrich", table, int(n_id[top])), int(mentions[top])

    return best


def by_prospect(cl, order, k: int) -> list:
    """Walk prospects in `order`; each takes its own next lookup, until k lookups are proposed.

    Args:
        cl:    the CallList
        order: prospect positions, most deserving first
        k:     how many lookups to propose

    Returns:
        up to k (action, prospect) pairs, at most one per prospect
    """

    # Compute the candidates once: the state doesn't change while we are only proposing.
    cands = cl.enrich_candidates()
    out = []

    # Each prospect in turn proposes its next lookup; prospects with nothing left are skipped.
    for i in order:
        action = next_for(cl,int(i), cands)
        if action is not None:
            out.append((action, int(i)))
        if len(out) == k:
            break

    return out


# =====================================================================================================
# The heuristics
# =====================================================================================================
def random_policy(cl, k, model, rng) -> list:
    """The floor: k legal lookups uniformly at random."""
    # Choose k distinct positions in the list of legal lookups (fewer if fewer exist).
    actions = all_actions(cl)
    pick = rng.choice(len(actions), size=min(k, len(actions)), replace=False)
    return [actions[j] for j in pick]

def case_local(cl, k, model, rng) -> list:
    """Research each prospect on its own: the least-researched prospects each take their next lookup."""

    # argsort of the per-prospect spend puts the least-researched prospects first. kind="stable" keeps
    # prospects with equal spend in list order, so ties are broken the same way every time.
    return by_prospect(cl, np.argsort(cl.spent, kind="stable"), k)

def uncertainty_first(cl, k, model, rng) -> list:
    """Active feature acquisition: research the prospects whose score is closest to 0.5 first.

    Active feature acquisition means buying extra inputs for the cases the model is least sure about.
    """

    # p * (1 - p) peaks at p = 0.5 (most uncertain) and falls to 0 at p = 0 or 1. Sorting its negative puts the
    # most uncertain prospects first; kind="stable" keeps ties in list order.
    p = cl.scores(model).cpu().numpy()
    return by_prospect(cl, np.argsort(-(p * (1-p)), kind="stable"), k)

def _cutoff_order(cl, model) -> np.ndarray:
    """Prospects nearest the top-K call cutoff first (K = 10% of the list), least-researched first among ties.

    The distance is |rank - (K - 0.5)| in list positions, the same quantity the value model sees as "cutoff_dist"
    (wtl.value.state_features), computed from the scorer's current scores.
    """
    p = cl.scores(model).cpu().numpy()
    n = len(p)
    K = int(np.ceil(0.1 * n))
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(-p, kind="stable")] = np.arange(n)          # 0 = highest score
    dist = np.abs(rank - (K - 0.5))
    # np.lexsort sorts by the LAST key first: distance to the cutoff, then research spent so far.
    return np.lexsort((np.asarray(cl.spent), dist))


def _pull_rows(cl) -> dict:
    """{(prospect, table): rows the pull would return} for every legal pull (counts visible to rules)."""
    left = (cl.total - cl.got).tolist()
    col = {t: j for j, t in enumerate(cl.tables)}
    return {(i, t): left[i][col[t]] for i, t in cl.legal_pulls()}


def most_rows_first(cl, k, model, rng) -> list:
    """The pulls that return the most rows first (then the most-mentioned listed entities)."""
    rows = _pull_rows(cl)
    out = [(("pull", i, t), i) for (i, t) in sorted(rows, key=lambda a: (-rows[a], cl.spent[a[0]], a))[:k]]
    if len(out) < k:
        out += [p for p in coverage(cl, k, model, rng) if p[0][0] == "enrich"][: k - len(out)]
    return out


def _busiest_order(cl) -> np.ndarray:
    """Least-researched people first (like case_local); among equals, people with the most rows of their own first."""
    total = np.zeros(cl.n)
    for own in cl.owner.values():
        total += torch.bincount(own.cpu(), minlength=cl.n).numpy()
    return np.lexsort((-total, np.asarray(cl.spent)))


def busiest_first(cl, k, model, rng) -> list:
    """Case-local, but people with the most rows go first (one lookup each per round)."""
    return by_prospect(cl, _busiest_order(cl), k)


def finish_first(cl, k, model, rng) -> list:
    """Paged pulls: keep reading tables that are partly read, then act like case_local."""
    col = {t: j for j, t in enumerate(cl.tables)}
    started = [(i, t) for i, t in cl.legal_pulls() if cl.got[i, col[t]] > 0]
    out = [(("pull", i, t), i) for i, t in sorted(started, key=lambda a: (cl.spent[a[0]], a))[:k]]
    taken = {a for a, _ in out}
    for a, who in case_local(cl, k, model, rng):
        if len(out) < k and a not in taken:
            out.append((a, who))
    return out


def cutoff_first(cl, k, model, rng) -> list:
    """Triage: the prospects closest to the call cutoff each take their next lookup (re-ranked every round).

    A hand-written version of what the learned value was observed to do (research prospects near the top-K
    boundary, where a changed score can change who gets called).
    """
    return by_prospect(cl, _cutoff_order(cl, model), k)


def coverage(cl, k, model, rng) -> list:
    """Batch-aware: take the lookups that inform the most prospects.

    An entity informs every prospect whose pulled rows point to it; a pull informs one prospect. Ties go to
    pulls (they list new entities), and among pulls to the least-researched prospect.
    """
    # Score every legal lookup as a tuple (reach, kind, spent, action, prospect):
    #   reach = prospects informed; kind = 0 for a pull, 1 for an enrich; spent = the prospect's spend so far.
    scored = [(1, 0, cl.spent[i], ("pull", i, t), i) for i, t in cl.legal_pulls()]
    for table, (n_id, prospect, mentions) in cl.enrich_candidates().items():
        # Each candidate entry is one (entity, prospect) pair, so counting an entity's entries counts
        # the prospects it informs.
        ent, reach = n_id.unique(return_counts=True)                  # prospects per entity
        scored += [(int(r), 1, 0, ("enrich", table, int(e)), None) for e, r in zip(ent, reach)]
    # Sort by most prospects informed, then pulls before enrichments, then least-researched prospect.
    # Python's sort is stable, so any remaining ties keep the order above.
    scored.sort(key=lambda s: (-s[0], s[1], s[2]))
    return [(s[3], s[4]) for s in scored[:k]]

#
# The label-informed reference (uses the labels; never deployable; not a guaranteed upper bound)
#
def list_loss(p: torch.Tensor, y: torch.Tensor) -> float:
    """Total binary cross-entropy over the list. A lookup's "batch value" is how much it lowers this total.

    Args:
        p: shape [N], predicted probabilities
        y: shape [N], 0/1 labels as floats

    Returns:
        the summed loss as a Python float (lower = the probabilities sit closer to the true labels)
    """
    # Clamp keeps probabilities away from exactly 0 or 1, where the log in the loss would be infinite.
    return F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y, reduction="sum").item()

def oracle_greedy(cl, k, model, rng, n_candidates=64) -> list:
    """Among a random sample of legal lookups, take the k with the largest true drop in list loss.

    It peeks at the labels, so it is a reference point, not a policy a real agent could run. Each lookup is
    scored on its own (one step ahead), so it is not guaranteed to be the best possible choice of k lookups.
    """
    # Step 1: sample up to n_candidates legal lookups (scoring all of them would be slow).
    actions = all_actions(cl)
    # n_candidates=None: score every legal lookup (the "_all" variants); otherwise a random sample.
    size = len(actions) if n_candidates is None else min(n_candidates, len(actions))
    sample = rng.choice(len(actions), size=size, replace=False)
    # Step 2: the batch value of each sampled lookup = loss now minus loss if that one lookup were added.
    # scores(model, extra=...) is a what-if: it does not change the call list's state.
    base = list_loss(cl.scores(model), cl.y)
    # scores_many scores all sampled what-ifs together (same numbers as one scores() call each, faster).
    after = cl.scores_many(model, [actions[j][0] for j in sample])
    gains = [base - list_loss(p, cl.y) for p in after]
    # Step 3: take the k largest gains (argsort is ascending, so reverse it).
    best = np.argsort(gains)[::-1][:k]
    return [actions[sample[j]] for j in best]


def _eig_greedy(cl, k, model, rng, cutoff: bool, n_candidates=64, calib=None) -> list:
    """Like oracle_greedy, but rank sampled lookups by expected information gain instead of the label-based drop.

    The gain of a lookup is sum_i KL(Bern(p_after_i) || Bern(p_i)): the cross-entropy drop the scorer itself
    expects, averaging over each prospect's unknown label (wtl.value.targets, kind "eig"). It uses NO labels,
    but it still needs each lookup's result to compute p_after, so a real agent could not run it either. It is
    the reference a label-free learned value can at best approach: oracle_greedy minus eig_greedy is the part
    of the oracle's lead that comes from peeking at labels.
    """
    from wtl.value import bernoulli_kl                      # imported here: wtl.value imports this module
    actions = all_actions(cl)
    size = len(actions) if n_candidates is None else min(n_candidates, len(actions))
    sample = rng.choice(len(actions), size=size, replace=False)
    p = cl.scores(model).cpu().numpy()
    after = cl.scores_many(model, [actions[j][0] for j in sample]).cpu().numpy()
    if calib is not None:
        # Calibrated beliefs (wtl.calibration.Platt): the gain is measured on probabilities that can be taken at
        # face value. The ranking used for the cutoff below is unchanged, since the map is increasing.
        p, after = calib(p), calib(after)
    kl = bernoulli_kl(after, p[None, :])
    if cutoff:
        K = int(np.ceil(0.1 * cl.n))
        rank = np.empty(cl.n, dtype=int)
        rank[np.argsort(-p, kind="stable")] = np.arange(cl.n)
        kl = kl * np.exp(-np.abs(rank - (K - 0.5)) / K)[None, :]
    best = np.argsort(kl.sum(1))[::-1][:k]
    return [actions[sample[j]] for j in best]


def calibrated_eig_policies(calib) -> dict:
    """The label-free what-if references with the scorer's probabilities calibrated by `calib` (Platt map)."""
    return {"eig_greedy_cal": lambda cl, k, model, rng: _eig_greedy(cl, k, model, rng, cutoff=False, calib=calib),
            "eig_greedy_all_cal": lambda cl, k, model, rng: _eig_greedy(cl, k, model, rng, cutoff=False,
                                                                         n_candidates=None, calib=calib)}


def eig_greedy(cl, k, model, rng) -> list:
    """Label-free what-if reference: the sampled lookups with the largest expected information gain."""
    return _eig_greedy(cl, k, model, rng, cutoff=False)


def eig_cutoff_greedy(cl, k, model, rng) -> list:
    """The same, with each prospect's gain weighted toward the top-K call cutoff (decision value)."""
    return _eig_greedy(cl, k, model, rng, cutoff=True)


# =====================================================================================================
# Stronger heuristics
# =====================================================================================================
# The milestone found two things these policies build on:
#   1. Coverage "starves" the list: it spends on events shared by the few prospects it pulled first, while
#      most prospects have nothing fetched. A ranking needs some evidence on EVERY prospect.
#   2. Case-local wins partly because it visits a prospect's tables alphabetically, and on rel-event the
#      first table (event_attendees) happens to be the valuable one.
# So: "then-share" policies give every prospect one lookup first and only then chase shared entities, and
# the case-local variants change the table order to test point 2.

def _pull_for(cl, i: int, rank=None):
    """Prospect i's best pull that hasn't been made yet, or None.

    Args:
        cl:   the CallList
        i:    the prospect's position on the list
        rank: optional {table: priority}; lower comes first. Tables not listed go last, alphabetically.
              Without a rank, tables come in alphabetical order (the milestone's behavior).

    Returns:
        ("pull", i, table) or None if prospect i has nothing left to pull.
    """
    tables = [t for j, t in cl.legal_pulls() if j == i]
    if not tables:
        return None
    if rank is not None:
        tables.sort(key=lambda t: (rank.get(t, len(rank)), t))
    return ("pull", i, tables[0])


def _random_rank(cl, i: int) -> dict:
    """A fixed, arbitrary table order for prospect i (same every round), as a control for alphabetical order."""
    tables = sorted({t for _, t in cl.pull_options})
    perm = np.random.default_rng(10_000 + i).permutation(len(tables))
    return {tables[j]: r for r, j in enumerate(perm)}


def _by_prospect_ranked(cl, order, k: int, rank_of) -> list:
    """Like by_prospect, but each prospect pulls its tables in the order rank_of(i) gives.

    Args:
        cl:      the CallList
        order:   prospect positions, most deserving first
        k:       how many lookups to propose
        rank_of: function i -> {table: priority} (or None for alphabetical)

    Returns:
        Up to k (action, prospect) pairs.
    """
    cands = cl.enrich_candidates()
    out = []
    for i in order:
        i = int(i)
        action = _pull_for(cl, i, rank_of(i))
        if action is None:
            action = next_for(cl, i, cands)          # no pulls left: its most-mentioned listed entity
        if action is not None:
            out.append((action, i))
        if len(out) == k:
            break
    return out


def case_local_random(cl, k, model, rng) -> list:
    """Case-local with an arbitrary (but fixed) table order per prospect instead of the alphabet."""
    return _by_prospect_ranked(cl, np.argsort(cl.spent, kind="stable"), k, lambda i: _random_rank(cl, i))


def _then_share(cl, k, model, rng, first_order, rank=None) -> list:
    """Phase 1: every prospect with nothing fetched gets its best pull. Phase 2: coverage's choices.

    Args:
        cl, k, model, rng: as in every policy
        first_order: the order in which unresearched prospects get their first pull
        rank: optional {table: priority} for that first pull

    Returns:
        Up to k (action, prospect) pairs.
    """
    picks = []
    # Phase 1: breadth. Prospects that have not been charged a lookup yet take their best pull.
    for i in first_order:
        i = int(i)
        if cl.spent[i] > 0:
            continue
        action = _pull_for(cl, i, rank)
        if action is not None:
            picks.append((action, i))
        if len(picks) == k:
            return picks
    # Phase 2: share. Fill the rest of the round with coverage's picks (most prospects informed first),
    # skipping any action already chosen in phase 1.
    chosen = {a for a, _ in picks}
    for action, who in coverage(cl, k, model, rng):
        if action not in chosen:
            picks.append((action, who))
            chosen.add(action)
        if len(picks) == k:
            break
    return picks


def breadth_then_share(cl, k, model, rng) -> list:
    """Give every prospect one lookup (in list order), then spend on the most-shared entities."""
    return _then_share(cl, k, model, rng, range(cl.n))


def uncertainty_then_share(cl, k, model, rng) -> list:
    """Like breadth_then_share, but unresearched prospects closest to a 0.5 score get their first lookup first."""
    p = cl.scores(model).cpu().numpy()
    return _then_share(cl, k, model, rng, np.argsort(-(p * (1 - p)), kind="stable"))


def ordered_policies(rank: dict) -> dict:
    """Policies that use a given table order, e.g. the order measured by scripts/retrieval/table_value.py.

    Args:
        rank: {table: priority}; lower is pulled first

    Returns:
        {"case_local_ordered": ..., "breadth_then_share_ordered": ..., "cutoff_first_ordered": ...}
    """
    def case_local_ordered(cl, k, model, rng):
        """Case-local with tables pulled in the given order."""
        return _by_prospect_ranked(cl, np.argsort(cl.spent, kind="stable"), k, lambda i: rank)

    def breadth_then_share_ordered(cl, k, model, rng):
        """Breadth-then-share whose first pull per prospect is its best table in the given order."""
        return _then_share(cl, k, model, rng, range(cl.n), rank)

    def cutoff_first_ordered(cl, k, model, rng):
        """Cutoff-first with tables pulled in the given order."""
        return _by_prospect_ranked(cl, _cutoff_order(cl, model), k, lambda i: rank)

    def busiest_first_ordered(cl, k, model, rng):
        """Busiest-first with tables pulled in the given order."""
        return _by_prospect_ranked(cl, _busiest_order(cl), k, lambda i: rank)

    return {"case_local_ordered": case_local_ordered, "breadth_then_share_ordered": breadth_then_share_ordered,
            "cutoff_first_ordered": cutoff_first_ordered, "busiest_first_ordered": busiest_first_ordered}


# =====================================================================================================
# Robustness: heterogeneous lookup prices (CallList cost_model "pages")
# =====================================================================================================
# Under the "pages" cost model a pull costs one unit per page of rows it returns. These are the cost-aware
# versions of the two strongest simple ideas; under unit costs they reduce exactly to coverage and case_local.

def coverage_per_cost(cl, k, model, rng) -> list:
    """Coverage per unit price: lookups informing the most prospects per cost unit first."""
    scored = [(1.0 / cl.price(("pull", i, t)), 0, cl.spent[i], ("pull", i, t), i) for i, t in cl.legal_pulls()]
    for table, (n_id, prospect, mentions) in cl.enrich_candidates().items():
        ent, reach = n_id.unique(return_counts=True)                  # an enrichment costs 1
        scored += [(float(r), 1, 0, ("enrich", table, int(e)), None) for e, r in zip(ent, reach)]
    scored.sort(key=lambda s: (-s[0], s[1], s[2]))
    return [(s[3], s[4]) for s in scored[:k]]


def case_local_cheapest(cl, k, model, rng) -> list:
    """Case-local where each prospect pulls its cheapest remaining table first (ties alphabetical)."""
    prices = {}
    for i, t in cl.legal_pulls():
        prices.setdefault(i, {})[t] = cl.price(("pull", i, t))
    return _by_prospect_ranked(cl, np.argsort(cl.spent, kind="stable"), k, lambda i: prices.get(i, {}))


# =====================================================================================================
# Non-myopic probe: two-step what-if (a reference, not deployable)
# =====================================================================================================
def _clone_state(cl):
    """A copy of a CallList's lookup state (cache, pulls, spend) over the same batch, for two-step what-ifs."""
    import copy
    c = copy.copy(cl)                                    # shares the batch and the list's structure (read only)
    c.revealed = {t: set(v) for t, v in cl.revealed.items()}
    c.pulled = set(cl.pulled)
    c.spent = cl.spent.copy()
    c.fetched = dict(cl.fetched)
    return c


def eig_lookahead(cl, k, model, rng, n_candidates=64, follow=8) -> list:
    """Like eig_greedy, but a pull is also credited with the best lookup it makes possible (two steps ahead).

    A pull reveals a prospect's own rows and lists the entities they point to; its full worth can show only
    after one of those entities is fetched. Greedy information gain never sees that. Here each sampled pull is
    worth max(g1, (g1 + g2) / 2): its own gain g1, or the average gain per lookup of the two-step plan "this
    pull, then the best of up to `follow` entities it lists" (g2, measured after the pull). Enrichments keep
    their one-step gain. Candidates are sampled exactly as in eig_greedy. Uses each
    lookup's result, like eig_greedy, so it is a reference: does looking two steps ahead help at all?
    """
    from wtl.value import bernoulli_kl                      # imported here: wtl.value imports this module
    actions = all_actions(cl)
    size = len(actions) if n_candidates is None else min(n_candidates, len(actions))
    sample = rng.choice(len(actions), size=size, replace=False)
    acts = [actions[j][0] for j in sample]
    p = cl.scores(model).cpu().numpy()
    after = cl.scores_many(model, acts).cpu().numpy()
    gain = bernoulli_kl(after, p[None, :]).sum(1)
    value = gain.copy()
    before = {(t, int(e)) for t, (n_id, _, _) in cl.enrich_candidates().items() for e in n_id.unique().tolist()}
    for r, a in enumerate(acts):
        if a[0] != "pull":
            continue
        c = _clone_state(cl)
        c.apply(a)
        # Entities this pull newly lists, most-mentioned first (at most `follow`).
        new = []
        for t, (n_id, prospect, mentions) in c.enrich_candidates().items():
            for e, m in zip(n_id.tolist(), mentions.tolist()):
                if (t, e) not in before:
                    new.append((m, t, e))
        if not new:
            continue
        new.sort(key=lambda x: -x[0])
        seen, fups = set(), []
        for _, t, e in new:
            if (t, e) not in seen:
                seen.add((t, e))
                fups.append(("enrich", t, e))
            if len(fups) == follow:
                break
        p2 = c.scores_many(model, fups).cpu().numpy()
        g2 = bernoulli_kl(p2, after[r][None, :]).sum(1).max()
        value[r] = max(gain[r], 0.5 * (gain[r] + g2))
    best = np.argsort(value)[::-1][:k]
    return [actions[sample[j]] for j in best]


# The names the frontier runner and the tests use to look up each policy.
POLICIES = {
    "random": random_policy,
    "case_local": case_local,
    "uncertainty": uncertainty_first,
    "coverage": coverage,
    "oracle_greedy": oracle_greedy,
    # heuristics added after the first experiments
    "case_local_random": case_local_random,
    "breadth_then_share": breadth_then_share,
    "uncertainty_then_share": uncertainty_then_share,
    "cutoff_first": cutoff_first,                      # hand-written triage near the call cutoff
    "most_rows_first": most_rows_first,                # rules that also know how many rows a pull returns
    "busiest_first": busiest_first,
    "finish_first": finish_first,                      # paged pulls
    # label-free what-if references (need each lookup's result, so not deployable; see _eig_greedy)
    "eig_greedy": eig_greedy,
    "eig_cutoff_greedy": eig_cutoff_greedy,
    # The same references scoring EVERY legal lookup each round instead of 64 sampled ones. The sampled
    # versions turned out to be weak references: a learned policy that scores every lookup can beat them.
    "oracle_greedy_all": lambda cl, k, model, rng: oracle_greedy(cl, k, model, rng, n_candidates=None),
    "eig_greedy_all": lambda cl, k, model, rng: _eig_greedy(cl, k, model, rng, cutoff=False, n_candidates=None),
    # robustness: cost-aware heuristics (heterogeneous prices) and the two-step what-if probe
    "coverage_per_cost": coverage_per_cost,
    "case_local_cheapest": case_local_cheapest,
    "eig_lookahead": eig_lookahead,
}

