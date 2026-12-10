"""Learned lookup value.

The milestone's oracle picked lookups by their TRUE batch value: how much the whole list's cross-entropy
drops if that lookup is made. It needs the labels, so it can't be deployed. This module learns to PREDICT
that value from things the agent can see without labels, and turns the prediction into a policy.

The pieces, in the order they are used:
  1. state_features(cl, model): a label-free description of the list right now. One row of numbers per
     prospect (its current score, how uncertain it is, how close it sits to the top-K call cutoff, how much
     it has been researched) plus the scorer's own 128-number vector for it, and one row per legal lookup
     (pull or enrich, which table, how many prospects it touches) with "touch" edges from each lookup to
     the prospects it would inform.
  2. ValueNet: a small network that maps that description to one predicted value per lookup. Four kinds:
       "mlp"         each lookup sees only the prospects it touches, averaged (no message passing);
       "sage"/"gat"  message passing on the lookup-prospect graph (GraphSAGE or graph attention), so a
                     lookup also hears about other lookups that touch the same prospects (local view);
       "transformer" the prospects first attend to EVERY other prospect on the list (global view), then
                     each lookup reads the prospects it touches. A lookup's real value depends on the whole
                     list's ranking (the top-K cutoff), which only the global view can see.
  3. targets(...): turns the recorded per-prospect loss drops into a training target: "batch" (sum over the
     list, the oracle's value), "single" (credit only the most-helped prospect, i.e. per-prospect value)
     or "cutoff" (weight prospects near the top-K cutoff more, i.e. decision value).
  4. learned_policy(...): the deployable policy: score every legal lookup, take the best k.
Data generation and training live in scripts/value/gen_value_data.py and scripts/value/train_value.py.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv

from wtl.policies import all_actions

# Names of the hand-built numbers, in order (also used for LightGBM feature names).
PROSPECT_FEATS = ["score", "uncertainty", "rank_frac", "cutoff_dist", "score_gap", "log_spent", "has_evidence",
                  "pulls_left"]
ACTION_AGG = ["mean_score", "mean_unc", "max_unc", "max_cutoff_close", "min_score_gap", "frac_no_evidence"]


# =====================================================================================================
# 1. What the agent can see (no labels)
# =====================================================================================================
@torch.no_grad()
def state_features(cl, model, tables: list):
    """Describe the call list's current state and every legal lookup, without using labels.

    Args:
        cl:     the CallList (wtl.lookup), with whatever has been fetched so far
        model:  the frozen scorer (RDLModel)
        tables: the dataset's table names, in a fixed order (for one-hot encoding a lookup's table)

    Returns:
        dict with
          "P":      [N, len(PROSPECT_FEATS)] prospect numbers
          "H":      [N, 128] the scorer's vector for each prospect
          "A":      [num_actions, F_a] lookup numbers
          "edges":  [2, E] long tensor; column (a, i) means lookup a would inform prospect i
          "actions": list of (action, prospect) pairs, in the same order as the rows of A
          "p":      [N] current scores; "rank": [N] current rank (0 = highest score)
    """
    n = cl.n
    K = math.ceil(0.1 * n)
    # The scorer's current view: one vector per prospect, then its score.
    h = model.score_many(cl.batch, cl.entity, [cl.masks()], embed=True, states=cl._states(model, [None]))[0]   # = model.embed(), faster
    p = torch.sigmoid(model.head(h).view(-1))
    pn = p.cpu().numpy()
    # Rank 0 = highest score. The top-K are the calls a rep makes first.
    order = np.argsort(-pn, kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    # The score halfway between the K-th and (K+1)-th prospects: crossing it changes who gets called.
    s_sorted = pn[order]
    cut = 0.5 * (s_sorted[K - 1] + s_sorted[min(K, n - 1)])
    pulls_left = np.zeros(n)
    for i, _ in cl.legal_pulls():
        pulls_left[i] += 1
    spent = np.asarray(cl.spent, dtype=float)
    P = np.stack([
        pn,                                        # current score
        pn * (1 - pn),                             # uncertainty (largest at 0.5)
        rank / n,                                  # 0 = top of the list
        np.abs(rank - (K - 0.5)) / n,              # distance from the call cutoff, in list positions
        np.abs(pn - cut),                          # distance from the call cutoff, in score
        np.log1p(spent),                           # how much this prospect has been researched
        (spent > 0).astype(float),                 # has anything been fetched for it yet?
        pulls_left,                                # how many of its own tables are still unpulled
    ], axis=1)

    # Every legal lookup, and which prospects each would inform.
    actions = all_actions(cl)
    cands = cl.enrich_candidates()
    touch = {}                                     # (table, n_id) -> (prospects, mentions)
    for table, (n_id, prospect, mentions) in cands.items():
        # Group the (entity, prospect) pairs by entity: sort by entity id, then cut at each new id.
        nid, pr, me = n_id.cpu().numpy(), prospect.cpu().numpy(), mentions.cpu().numpy()
        order_e = np.argsort(nid, kind="stable")
        nid, pr, me = nid[order_e], pr[order_e], me[order_e]
        uniq, start = np.unique(nid, return_index=True)
        ends = np.append(start[1:], len(nid))
        for e, s0, s1 in zip(uniq.tolist(), start, ends):
            touch[(table, e)] = (pr[s0:s1], me[s0:s1])
    t_index = {t: j for j, t in enumerate(tables)}
    rows, src, dst = [], [], []
    close = np.exp(-np.abs(rank - (K - 0.5)) / K)  # 1 at the cutoff, falling off on both sides
    for a, (action, _) in enumerate(actions):
        if action[0] == "pull":
            _, i, t = action
            who, ment = np.array([i]), np.array([1])
            # How many rows this pull could still return, if counts are known; otherwise only what has been read so far.
            j = cl.tables.index(t)
            n_rows = int(cl.total[i, j] - cl.got[i, j]) if cl.pulls == "existing" else 1 + int(cl.got[i, j])
        else:
            _, t, e = action
            who, ment = touch.get((t, e), (np.array([], dtype=np.int64), np.array([])))
            n_rows = 1
        onehot = np.zeros(len(tables))
        onehot[t_index.get(t, 0)] = 1
        if len(who):
            agg = [pn[who].mean(), P[who, 1].mean(), P[who, 1].max(), close[who].max(),
                   P[who, 4].min(), 1 - P[who, 6].mean()]
        else:
            agg = [0.0] * len(ACTION_AGG)
        rows.append(np.concatenate([[float(action[0] == "pull"), len(who), math.log1p(len(who)), float(ment.sum()),
                                     math.log1p(n_rows), spent.sum() / n, (spent > 0).mean()], onehot, agg]))
        src += [a] * len(who)
        dst += list(map(int, who))
    A = np.stack(rows) if rows else np.zeros((0, 7 + len(tables) + len(ACTION_AGG)))
    return {"P": torch.tensor(P, dtype=torch.float32), "H": h.float().cpu(),
            "A": torch.tensor(A, dtype=torch.float32),
            "edges": torch.tensor([src, dst], dtype=torch.long).reshape(2, -1),
            "actions": actions, "p": pn, "rank": rank}


def action_feature_names(tables: list) -> list:
    """Column names of state_features()["A"], for LightGBM and for reading feature importances."""
    return (["is_pull", "reach", "log_reach", "mentions", "log_rows", "spent_per_prospect", "frac_with_evidence"]
            + [f"table={t}" for t in tables] + ACTION_AGG)


# =====================================================================================================
# 2. Training targets from recorded loss drops
# =====================================================================================================
def bernoulli_kl(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """KL(Bernoulli(q) || Bernoulli(p)), elementwise, with both clamped away from 0 and 1."""
    q = np.clip(q, 1e-6, 1 - 1e-6)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))


def targets(drops: np.ndarray, rank: np.ndarray, kind: str, p: np.ndarray = None,
            p_after: np.ndarray = None, cost: np.ndarray = None, calib=None) -> np.ndarray:
    """Turn the recorded effect of each candidate lookup into one value per lookup.

    Two families:
      Realized (use the labels): how much each prospect's cross-entropy actually dropped.
        "batch"  sum over the list (the oracle's value)
        "single" the largest single prospect's drop (per-prospect credit)
        "cutoff" sum weighted toward the top-K boundary (decision value)
      Expected (no labels at all): the expected information gain. If the scorer is calibrated, the
      expected cross-entropy drop of prospect i, averaging over its unknown label with the scorer's own
      after-lookup belief, is exactly KL(Bern(p_after_i) || Bern(p_i)). It has the same expectation as the
      realized drop but none of the label noise, and it can be computed without labels.
        "eig"        sum of the KL over the list
        "eig_cutoff" the same, weighted toward the top-K boundary
      Calibrated (wtl.calibration): "eigcal" = the eig target on probabilities mapped by a Platt calibrator
      fitted on validation days, sum_i KL(Bern(g(p_after_i)) || Bern(g(p_i))). Needs `calib`.
      Per unit price (heterogeneous-cost robustness check, CallList cost_model "pages"):
        "eig_pages", "batch_pages"  the eig or batch value divided by the lookup's price (cost)

    Args:
        drops:   [num_candidates, N]; drops[a, i] = prospect i's cross-entropy before minus after lookup a
        rank:    [N] each prospect's rank before the lookup (0 = top)
        kind:    one of the five names above
        p:       [N] scores before (needed for the eig kinds)
        p_after: [num_candidates, N] scores after each lookup (needed for the eig kinds)
        cost:    [num_candidates] each lookup's price (needed for the *_pages kinds)

    Returns:
        [num_candidates] values
    """
    if kind.endswith("_pages"):
        return (targets(drops, rank, kind[:-len("_pages")], p, p_after, calib=calib) / cost).astype(np.float32)
    if kind == "eigcal":
        if calib is None:
            raise ValueError("the eigcal target needs a calibrator")
        return bernoulli_kl(calib(p_after), calib(p)[None, :]).sum(1).astype(np.float32)
    n = drops.shape[1]
    K = math.ceil(0.1 * n)
    w = np.exp(-np.abs(rank - (K - 0.5)) / K)          # 1 at the call cutoff, falling off on both sides
    if kind == "batch":
        v = drops.sum(1)
    elif kind == "single":
        v = drops.max(1)
    elif kind == "cutoff":
        v = (drops * w[None, :]).sum(1)
    elif kind in ("eig", "eig_cutoff"):
        kl = bernoulli_kl(p_after, p[None, :])
        v = kl.sum(1) if kind == "eig" else (kl * w[None, :]).sum(1)
    else:
        raise ValueError(kind)
    return v.astype(np.float32)          # float32, to match the networks' outputs


def action_prices(A, cost_model: str = "pages") -> np.ndarray:
    """Each lookup's price under a cost model, read from its features (rows of state_features()["A"]).

    Column 0 is is_pull and column 4 is log(1 + rows the pull returns); see action_feature_names. Matches
    CallList.price: a pull costs one unit per page of rows, an enrichment costs 1.
    """
    from wtl.lookup import PAGE_SIZE
    A = np.asarray(A, dtype=np.float64)
    if cost_model == "unit":
        return np.ones(len(A))
    rows = np.rint(np.expm1(A[:, 4]))
    return np.where(A[:, 0] > 0.5, np.maximum(1, np.ceil(rows / PAGE_SIZE)), 1.0)


def state_targets(s: dict, kind: str, calib=None) -> np.ndarray:
    """targets() for one saved state from gen_value_data.py (calib: a Platt map, for the eigcal target)."""
    p_after = s["p_after"].float().numpy() if "p_after" in s else None
    cost = action_prices(s["A"][s["cand"]].numpy()) if kind.endswith("_pages") else None
    return targets(s["drops"].numpy(), s["rank"].numpy(), kind, p=s["P"][:, 0].numpy(), p_after=p_after, cost=cost,
                   calib=calib)


# =====================================================================================================
# 3. The value networks
# =====================================================================================================
class ValueNet(torch.nn.Module):
    """Predicts one value per legal lookup from state_features().

    Args:
        n_p:   number of prospect features (len(PROSPECT_FEATS))
        n_a:   number of lookup features (len(action_feature_names(tables)))
        kind:  "mlp", "sage", "gat" or "transformer" (see the module docstring)
        dim:   hidden size
        use_h: also feed the scorer's 128-number prospect vectors
    """

    def __init__(self, n_p: int, n_a: int, kind: str = "transformer", dim: int = 64, use_h: bool = True):
        super().__init__()
        self.kind, self.use_h = kind, use_h
        n_in = n_p + (128 if use_h else 0)
        self.p_in = torch.nn.Sequential(torch.nn.Linear(n_in, dim), torch.nn.ReLU(), torch.nn.Linear(dim, dim))
        self.a_in = torch.nn.Sequential(torch.nn.Linear(n_a, dim), torch.nn.ReLU(), torch.nn.Linear(dim, dim))
        if kind == "transformer":
            # Global view: every prospect attends to every other prospect on the list.
            layer = torch.nn.TransformerEncoderLayer(dim, nhead=4, dim_feedforward=2 * dim, batch_first=True,
                                                     dropout=0.0)
            self.list_enc = torch.nn.TransformerEncoder(layer, num_layers=2)
        elif kind in ("sage", "gat"):
            # Local view: lookups and prospects exchange messages along "would inform" edges, three hops:
            # prospects -> lookups -> prospects -> lookups.
            def conv():
                if kind == "sage":
                    return SAGEConv((dim, dim), dim)
                return GATConv((dim, dim), dim // 4, heads=4, add_self_loops=False)
            self.c1, self.c2, self.c3 = conv(), conv(), conv()
        self.out = torch.nn.Sequential(torch.nn.Linear(2 * dim, dim), torch.nn.ReLU(), torch.nn.Linear(dim, 1))

    def forward(self, P, H, A, edges) -> torch.Tensor:
        """Returns [num_actions] predicted values."""
        xp = self.p_in(torch.cat([P, H], 1) if self.use_h else P)
        xa = self.a_in(A)
        a_idx, p_idx = edges[0], edges[1]
        if self.kind == "transformer":
            xp = self.list_enc(xp.unsqueeze(0)).squeeze(0)
        if self.kind in ("mlp", "transformer"):
            # Each lookup reads the (possibly list-aware) vectors of the prospects it would inform, averaged.
            pooled = torch.zeros_like(xa).index_add_(0, a_idx, xp[p_idx])
            count = torch.zeros(len(xa), device=xa.device).index_add_(0, a_idx, torch.ones_like(a_idx, dtype=xa.dtype))
            pooled = pooled / count.clamp(min=1).unsqueeze(1)
        else:
            p2a = torch.stack([p_idx, a_idx])          # prospect -> lookup edges
            a2p = torch.stack([a_idx, p_idx])          # lookup -> prospect edges
            xa1 = F.relu(self.c1((xp, xa), p2a, size=(len(xp), len(xa))))
            xp1 = F.relu(self.c2((xa1, xp), a2p, size=(len(xa), len(xp))))
            pooled = F.relu(self.c3((xp1, xa1), p2a, size=(len(xp), len(xa))))
        return self.out(torch.cat([xa, pooled], 1)).view(-1)


def state_loss(pred: torch.Tensor, y: torch.Tensor, temp: float = 1.0, standardize: bool = False) -> torch.Tensor:
    """Loss for one state's candidates: regression plus a listwise ranking term.

    The policy only needs the ORDER of lookups (it takes the best), so a ranking term (softmax over this
    state's candidates, as in ListNet) matters most; the regression term keeps values on a sensible scale.

    standardize=False (v1, v2): targets are divided by their mean size in this state, but the network's output
    is not, so it must predict each state's absolute scale. That is unstable when the scale varies by orders of
    magnitude between states (the eig_cutoff target does).
    standardize=True (v3): the target is z-scored within the state and the network predicts the z-scores, so
    its output has the same scale in every state; only the order within a state carries information.
    """
    if standardize:
        z = (y - y.mean()) / y.std().clamp(min=1e-8) if len(y) > 1 else torch.zeros_like(y)
        return F.mse_loss(pred, z) + (-(F.softmax(z / temp, 0) * F.log_softmax(pred / temp, 0)).sum())
    scale = y.abs().mean().clamp(min=1e-6)
    mse = F.mse_loss(pred / scale, y / scale)
    rank = -(F.softmax(y / (scale * temp), 0) * F.log_softmax(pred / (scale * temp), 0)).sum()
    return mse + rank


# =====================================================================================================
# 4. The learned policy
# =====================================================================================================
def learned_policy(predict, tables: list):
    """Wrap a value predictor as a policy with the standard signature policy(cl, k, model, rng).

    Args:
        predict: function(state_features dict) -> numpy [num_actions] predicted values
        tables:  the dataset's table names (same order as in training)

    Returns:
        A policy that scores every legal lookup and proposes the k with the highest predicted value.
    """
    def policy(cl, k, model, rng):
        s = state_features(cl, model, tables)
        if len(s["actions"]) == 0:
            return []
        v = predict(s)
        best = np.argsort(-v, kind="stable")[:k]
        return [s["actions"][j] for j in best]
    return policy


def per_instance_policy(predict, tables: list):
    """Per-instance active feature acquisition, adapted to call lists (a baseline from the AFA literature).

    Per-instance AFA methods (EDDI, DIME, ACO, ...) decide WHAT to acquire for one instance at a time, each
    instance with its own budget; they do not decide WHICH instances to research. Here every prospect gets an
    equal share of the budget, in the order case-local uses (least researched first), and spends it on the
    lookup the value model rates highest among those that would inform that prospect (its own pulls and the
    entities its fetched rows list). With an EIG value this is EDDI-style acquisition (information gain per
    instance); with the label-supervised "batch" value it is DIME-style (a learned estimate of the loss
    reduction). Compared with learned_policy on the same value model, only the allocation across prospects
    differs, which isolates the value of list-level allocation.

    Args:
        predict: function(state_features dict) -> numpy [num_actions] predicted values
        tables:  the dataset's table names (same order as in training)

    Returns:
        A policy with the standard signature; each pick is charged to the prospect it was chosen for.
    """
    def policy(cl, k, model, rng):
        s = state_features(cl, model, tables)
        if len(s["actions"]) == 0:
            return []
        v = predict(s)
        a_idx, p_idx = s["edges"][0].numpy(), s["edges"][1].numpy()
        # For each prospect, its candidate lookups best first: sort edges by prospect, then by value (descending).
        order = np.lexsort((-v[a_idx], p_idx))
        a_sorted, p_sorted = a_idx[order], p_idx[order]
        starts = np.searchsorted(p_sorted, np.arange(cl.n))
        ends = np.searchsorted(p_sorted, np.arange(cl.n), side="right")
        out, used = [], set()
        for i in np.argsort(cl.spent, kind="stable"):
            for j in range(starts[i], ends[i]):
                a = int(a_sorted[j])
                if a not in used:
                    used.add(a)
                    out.append((s["actions"][a][0], int(i)))
                    break
            if len(out) == k:
                break
        return out
    return policy


def ablate_state(s: dict, mode: str) -> dict:
    """Remove graph-derived information from a state's features (an ablation of the lookup-prospect graph).

    mode "none":  unchanged.
    mode "reach": drop how many prospects a lookup informs (columns 1-3 of A: count, log count, mentions).
    mode "blind": also drop everything aggregated over the informed prospects (the ACTION_AGG columns) and the
                  lookup->prospect edges, so a lookup is described only by its type, table, size and the global
                  state. The value model then cannot tell which prospects a lookup would inform.
    mode "nocutoff": not a graph ablation; drop where each prospect sits relative to the top-K call cutoff (its
                  rank, its distance to the cutoff in positions and in score, and the two lookup aggregates built
                  from them), keeping score, uncertainty, research so far and the scorer's vector.
    mode "nosize": drop what the agent could only know by paying: how many rows a pull would return ("log_rows") and
                  how many of a prospect's tables still hold rows ("pulls_left"). With CallList(pulls=
                  "all") the legal set does not reveal empty tables either, so nothing about unfetched rows is left.
    Applied identically when training (train_value.py --ablate) and when choosing lookups (load_value_policy).

    Returns:
        A shallow copy of s with new "A" (and "edges" for "blind"; "P" for "nocutoff" and "nosize").
    """
    if mode in (None, "", "none"):
        return s
    out = dict(s)
    if mode == "nosize":
        P, A = s["P"].clone(), s["A"].clone()
        P[:, PROSPECT_FEATS.index("pulls_left")] = 0
        A[:, 4] = 0                                # action_feature_names()[4] == "log_rows"
        out["P"], out["A"] = P, A
        return out
    if mode == "nocutoff":
        P = s["P"].clone()
        P[:, [PROSPECT_FEATS.index(c) for c in ("rank_frac", "cutoff_dist", "score_gap")]] = 0
        A = s["A"].clone()
        base = A.size(1) - len(ACTION_AGG)
        A[:, [base + ACTION_AGG.index(c) for c in ("max_cutoff_close", "min_score_gap")]] = 0
        out["P"], out["A"] = P, A
        return out
    A = s["A"].clone()
    A[:, 1:4] = 0
    if mode == "blind":
        A[:, A.size(1) - len(ACTION_AGG):] = 0
        out["edges"] = torch.zeros(2, 0, dtype=torch.long)
    elif mode != "reach":
        raise ValueError(f"unknown ablation {mode!r}")
    out["A"] = A
    return out


def net_predictor(net: ValueNet, device):
    """predict() for a trained ValueNet."""
    def predict(s):
        net.eval()
        with torch.no_grad():
            return net(s["P"].to(device), s["H"].to(device), s["A"].to(device), s["edges"].to(device)).cpu().numpy()
    return predict


def lgbm_predictor(booster):
    """predict() for a trained LightGBM model (lookup features only; no message passing)."""
    def predict(s):
        return booster.predict(s["A"].numpy())
    return predict


def load_value_policy(out_dir, spec: str, tables: list, device, per_instance: bool = False):
    """Load a model saved by train_value.py and wrap it as a policy.

    Args:
        out_dir: outputs/<dataset>/<task>, where train_value.py saved it
        spec:    "kind:target" or "kind:target:tag", e.g. "gat:cutoff" -> value_gat_cutoff.pt
        tables:  the dataset's table names, sorted (the order used in training)
        device:  where the network runs
        per_instance: wrap it as per_instance_policy (equal budget per prospect) instead of learned_policy

    Returns:
        (name, policy): the policy's name, learned_<kind>_<target>[_<tag>] (inst_... for per_instance), and
        the policy function.
    """
    from pathlib import Path
    import json as _json
    kind, target, *tag = spec.split(":")
    suffix = f"_{tag[0]}" if tag else ""
    stem = Path(out_dir) / f"value_{kind}_{target}{suffix}"
    # A model trained with --ablate must see the same ablated features when it chooses lookups.
    meta = Path(f"{stem}.json")
    mode = _json.loads(meta.read_text())["args"].get("ablate", "none") if meta.exists() else "none"
    if kind == "lgbm":
        import lightgbm as lgb
        predict = lgbm_predictor(lgb.Booster(model_file=f"{stem}.txt"))
    elif kind == "knn":
        import pickle
        predict = lgbm_predictor(pickle.loads(Path(f"{stem}.pkl").read_bytes()))   # same .predict(A) interface
    else:
        net = ValueNet(len(PROSPECT_FEATS), len(action_feature_names(tables)), kind=kind).to(device)
        net.load_state_dict(torch.load(f"{stem}.pt", map_location=device))
        predict = net_predictor(net, device)
    if mode not in (None, "", "none"):
        predict = (lambda f, m: lambda s: f(ablate_state(s, m)))(predict, mode)
    if per_instance:
        return f"inst_{kind}_{target}{suffix}", per_instance_policy(predict, tables)
    return f"learned_{kind}_{target}{suffix}", learned_policy(predict, tables)
