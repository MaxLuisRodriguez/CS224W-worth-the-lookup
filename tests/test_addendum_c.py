"""The cutoff-first triage heuristic and the value model's "nocutoff" feature ablation.

cutoff_first must research the prospects nearest the top-K call cutoff first and, like every policy, spend
exactly its budget with legal lookups (its plain version is also covered by test_policies.py, which runs every
entry of POLICIES). The "nocutoff" ablation must remove exactly the cutoff-position features and nothing else.
"""
import numpy as np
import torch

from wtl.lookup import CallList
from wtl.policies import _cutoff_order, ordered_policies
from wtl.value import ACTION_AGG, PROSPECT_FEATS, ablate_state


def test_cutoff_order_starts_at_the_boundary(small_list):
    """The first two prospects are the ones ranked K-th and (K+1)-th (K = 10% of the list, rounded up)."""
    batch, entity, model = small_list
    cl = CallList(batch, entity)
    p = cl.scores(model).cpu().numpy()
    K = int(np.ceil(0.1 * cl.n))
    by_score = np.argsort(-p, kind="stable")
    order = _cutoff_order(cl, model)
    assert set(order[:2].tolist()) == {int(by_score[K - 1]), int(by_score[K])}
    assert sorted(order.tolist()) == list(range(cl.n))           # every prospect exactly once


def test_cutoff_first_ordered_spends_its_budget(small_list):
    """The table-ordered variant also spends exactly one lookup per prospect, legally."""
    batch, entity, model = small_list
    cl = CallList(batch, entity)
    tables = sorted({t for _, t in cl.pull_options})
    policy = ordered_policies({t: r for r, t in enumerate(reversed(tables))})["cutoff_first_ordered"]
    rng = np.random.default_rng(0)
    while cl.cost < cl.n:
        picks = policy(cl, min(4, cl.n - cl.cost), model, rng)
        assert picks
        for action, prospect in picks:
            cl.apply(action, prospect)
    assert cl.cost == cl.n


def test_nocutoff_ablation_zeroes_only_cutoff_features():
    """Rank, cutoff distances and the two cutoff aggregates go to 0; every other number is unchanged."""
    n_tables = 3
    P = torch.rand(5, len(PROSPECT_FEATS)) + 1
    A = torch.rand(4, 7 + n_tables + len(ACTION_AGG)) + 1
    s = {"P": P, "A": A, "edges": torch.tensor([[0, 1], [2, 3]]), "H": torch.rand(5, 8)}
    out = ablate_state(s, "nocutoff")

    gone_p = [PROSPECT_FEATS.index(c) for c in ("rank_frac", "cutoff_dist", "score_gap")]
    kept_p = [j for j in range(len(PROSPECT_FEATS)) if j not in gone_p]
    assert torch.all(out["P"][:, gone_p] == 0)
    assert torch.equal(out["P"][:, kept_p], P[:, kept_p])

    base = A.size(1) - len(ACTION_AGG)
    gone_a = [base + ACTION_AGG.index(c) for c in ("max_cutoff_close", "min_score_gap")]
    kept_a = [j for j in range(A.size(1)) if j not in gone_a]
    assert torch.all(out["A"][:, gone_a] == 0)
    assert torch.equal(out["A"][:, kept_a], A[:, kept_a])

    assert torch.equal(out["edges"], s["edges"]) and out["H"] is s["H"]
    assert torch.all(s["P"] > 0) and torch.all(s["A"] > 0)       # the original state is not modified
