"""Rules that know row counts, and a setting where nothing about unfetched rows is known.

The leak test is the important one: with pulls="all" and the "nosize" ablation, the value model's inputs must not
change when unfetched rows are scrambled, dropped or added.
"""
import copy

import numpy as np
import torch

from wtl.lookup import CallList, fetch_all
from wtl.policies import POLICIES, _pull_rows
from wtl.value import PROSPECT_FEATS, ablate_state, action_feature_names, state_features


def _state(batch, entity, model, warm, pulls):
    cl = CallList(batch, entity, pulls=pulls)
    for a, p in warm:
        cl.apply(a, p)
    return cl, state_features(cl, model, sorted(batch.node_types))


def test_most_rows_first_takes_the_biggest_pulls(small_list):
    """Its first pick returns at least as many rows as any other legal pull."""
    batch, entity, model = small_list
    cl = CallList(batch, entity)
    rows = _pull_rows(cl)
    (_, i, t), who = POLICIES["most_rows_first"](cl, 4, model, np.random.default_rng(0))[0]
    assert who == i and rows[(i, t)] == max(rows.values())


def test_hidden_mode_charges_empty_pulls(small_list):
    """pulls="all": every (prospect, pullable table) pair is legal, and an empty pull costs 1 and reveals nothing."""
    batch, entity, _ = small_list
    cl, seen = CallList(batch, entity, pulls="all"), CallList(batch, entity)
    tables = {s for s, _, d in batch.edge_types if d == entity and s != entity}
    assert len(cl.legal_pulls()) == cl.n * len(tables)
    assert set(seen.legal_pulls()) <= set(cl.legal_pulls())
    empty = [a for a in cl.legal_pulls() if a not in cl.nonempty]
    if empty:
        before = {t: set(v) for t, v in cl.revealed.items()}
        assert cl.apply(("pull", *empty[0]), empty[0][0]) == 1
        assert cl.revealed == before and cl.cost == 1
        assert cl.apply(("pull", *empty[0]), empty[0][0]) == 0            # a repeat is still free
    full = CallList(batch, entity, pulls="all")
    fetch_all(full)                                                        # full information is the same rows
    ref = CallList(batch, entity)
    fetch_all(ref)
    assert full.revealed == ref.revealed and full.cost >= ref.cost


def test_hidden_inputs_do_not_depend_on_unfetched_rows(small_list):
    """Scramble the contents of unfetched rows AND delete half of their links: no value-model input may change."""
    batch, entity, model = small_list
    first = CallList(batch, entity)
    warm = [(("pull", i, t), i) for i, t in first.legal_pulls()[:6]]
    cl, s0 = _state(batch, entity, model, warm, "all")
    masks = cl.masks()
    b2, g = copy.deepcopy(batch), torch.Generator().manual_seed(0)
    for nt in b2.node_types:
        hid = (~masks[nt]).nonzero().view(-1)
        if len(hid) > 1:
            idx = torch.arange(b2[nt].num_nodes)
            idx[hid] = hid[torch.randperm(len(hid), generator=g)]
            b2[nt].tf = b2[nt].tf[idx]
    for et in b2.edge_types:
        s, _, d = et
        if d == entity and s != entity:
            ei = b2[et].edge_index
            b2[et].edge_index = ei[:, masks[s][ei[0]] | (torch.rand(ei.size(1), generator=g) < 0.5)]
    _, s1 = _state(b2, entity, model, warm, "all")
    a0, a1 = ablate_state(s0, "nosize"), ablate_state(s1, "nosize")
    assert s0["actions"] == s1["actions"]
    for key in ("P", "A", "H"):
        assert torch.equal(a0[key], a1[key]), key
    assert torch.equal(s0["edges"], s1["edges"])
    # With the lookup-state inputs, hidden-count inputs are clean even without the ablation; with visible counts the size does show.
    for key in ("P", "A", "H"):
        assert torch.equal(s0[key], s1[key]), key
    names = action_feature_names(sorted(batch.node_types))
    v0, v1 = (_state(b, entity, model, warm, "existing")[1] for b in (batch, b2))
    sizes = lambda s: {str(a): float(s["A"][k, names.index("log_rows")]) for k, (a, _) in enumerate(s["actions"])}
    assert any(sizes(v0)[a] != sizes(v1)[a] for a in set(sizes(v0)) & set(sizes(v1)))


def test_nosize_removes_only_size_inputs():
    """log_rows and pulls_left go to 0, everything else is unchanged."""
    P, A = torch.rand(5, len(PROSPECT_FEATS)) + 1, torch.rand(4, 7 + 2 + 6) + 1
    out = ablate_state({"P": P, "A": A, "edges": None, "H": None}, "nosize")
    j = PROSPECT_FEATS.index("pulls_left")
    assert torch.all(out["P"][:, j] == 0) and torch.all(out["A"][:, 4] == 0)
    assert torch.equal(out["P"][:, [k for k in range(P.size(1)) if k != j]], P[:, [k for k in range(P.size(1)) if k != j]])
    assert torch.equal(out["A"][:, [k for k in range(A.size(1)) if k != 4]], A[:, [k for k in range(A.size(1)) if k != 4]])
