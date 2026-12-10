"""A scorer that knows what has not been looked up, and pulls that return one page at a time."""
import copy

import numpy as np
import pytest
import torch

from wtl.lookup import STATE_DIM, CallList, fetch_all, pull_tables
from wtl.model import RDLModel
from wtl.policies import POLICIES
from wtl.reveal import pulls_reveal
from wtl.value import state_features


@pytest.fixture(scope="module")
def aware(small_list):
    """An untrained aware scorer per mode, on the same data as small_list's model."""
    from wtl.runs import graph_for
    _, data, col_stats = graph_for("rel-f1", "driver-top3")
    batch, entity, _ = small_list
    torch.manual_seed(0)
    n = len(pull_tables(data.edge_types, entity))
    return {m: RDLModel(data, col_stats, aware=m, n_pull_tables=n).eval() for m in ("hidden", "visible")}


@pytest.mark.parametrize("pulls", ["existing", "all"])
@pytest.mark.parametrize("page", [0, 2])
def test_paged_lists_end_at_full_information(small_list, pulls, page):
    batch, entity, _ = small_list
    cl, ref = CallList(batch, entity, pulls=pulls, page=page), CallList(batch, entity)
    fetch_all(cl), fetch_all(ref)
    assert cl.revealed == ref.revealed and not cl.legal_pulls()
    assert torch.equal(cl.got, cl.total)
    assert cl.cost >= ref.cost


def test_one_page_reveals_at_most_page_rows_newest_first(small_list):
    batch, entity, _ = small_list
    cl = CallList(batch, entity, page=2)
    i, t = max(cl.legal_pulls(), key=lambda a: int(cl.total[a[0], cl.tables.index(a[1])]))
    order = None
    seen = []
    while (i, t) not in cl.pulled:
        before = set(cl.revealed[t])
        cl.apply(("pull", i, t), i)
        new = set(cl.revealed[t]) - before
        assert len(new) <= 2
        seen.append(new)
        order = cl._order[(i, t)]
    assert [x for s in seen for x in s] and set(order) >= set().union(*seen)
    if "time" in batch[t]:
        rows = cl.hop1[t][cl.owner[t] == i]
        tm = dict(zip(batch[t].n_id[rows].tolist(), batch[t].time[rows].tolist()))
        assert [tm[x] for x in order] == sorted((tm[x] for x in order), reverse=True)


@pytest.mark.parametrize("mode", ["hidden", "visible"])
@pytest.mark.parametrize("page", [0, 2])
def test_score_many_matches_forward_and_what_ifs_match_doing_it(small_list, aware, mode, page):
    batch, entity, _ = small_list
    model = aware[mode]
    cl = CallList(batch, entity, pulls="all" if mode == "hidden" else "existing", page=page)
    for i, t in cl.legal_pulls()[:5]:
        cl.apply(("pull", i, t), i)
    st = cl.pull_state(mode == "visible")
    with torch.no_grad():
        direct = torch.sigmoid(model(batch, entity, revealed=cl.masks(), hide="drop", state=st))
    assert torch.allclose(direct, cl.scores(model), atol=1e-5)
    acts = [a for a in cl.legal_pulls()][:6]
    many = cl.scores_many(model, [("pull", i, t) for i, t in acts])
    for (i, t), p in zip(acts, many):
        c2 = copy.deepcopy(cl)
        c2.apply(("pull", i, t), i)
        assert torch.allclose(p, c2.scores(model), atol=1e-5)


@pytest.mark.parametrize("page", [0, 2])
def test_hidden_mode_leaks_nothing(small_list, aware, page):
    """Scramble unfetched contents and delete half the unfetched links: value inputs and scores must not change."""
    batch, entity, _ = small_list
    model = aware["hidden"]
    first = CallList(batch, entity, pulls="all", page=0)
    warm = [(("pull", i, t), i) for i, t in first.legal_pulls()[:8]]
    cl = CallList(batch, entity, pulls="all", page=0)
    for a, p in warm:
        cl.apply(a, p)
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
    out = []
    for b in (batch, b2):
        c = CallList(b, entity, pulls="all", page=0)
        for a, p in warm:
            c.apply(a, p)
        c.page = page                                   # what is known so far does not depend on how the rest is read
        out.append((state_features(c, model, sorted(batch.node_types)), c.pull_state(False), c.scores(model)))
    for key in ("P", "A", "H"):
        assert torch.equal(out[0][0][key], out[1][0][key]), key
    assert torch.equal(out[0][1], out[1][1]) and torch.equal(out[0][2], out[1][2])


@pytest.mark.parametrize("visible", [False, True])
def test_training_reveal_matches_the_lookup_environment(small_list, visible):
    """pulls_reveal with everything pulled gives exactly the state and the rows of a fully researched call list."""
    batch, entity, _ = small_list
    cl = CallList(batch, entity, pulls="existing" if visible else "all")
    fetch_all(cl)
    rev, st = pulls_reveal(batch, entity, cl.tables, visible, p=1.0, q=1.0, partial=False)
    assert torch.allclose(st, cl.pull_state(visible))
    m = cl.masks()
    n = cl.n
    for t in cl.hop1:
        assert torch.equal(rev[t][cl.hop1[t]], m[t][cl.hop1[t]])
    rev0, st0 = pulls_reveal(batch, entity, cl.tables, visible, p=0.0, q=1.0)
    assert torch.allclose(st0, CallList(batch, entity, pulls=cl.pulls).pull_state(visible))
    assert all(int(rev0[t][cl.hop1[t]].sum()) == 0 for t in cl.hop1 if t != entity)
    assert st.shape == (n, len(cl.tables) * STATE_DIM)


@pytest.mark.parametrize("name", ["random", "case_local", "uncertainty", "coverage", "breadth_then_share", "most_rows_first", "busiest_first", "finish_first"])
def test_policies_spend_their_budget_on_paged_lists(small_list, name):
    batch, entity, model = small_list
    cl, rng = CallList(batch, entity, page=2), np.random.default_rng(0)
    while cl.cost < cl.n:
        picks = POLICIES[name](cl, min(4, cl.n - cl.cost), model, rng)
        assert picks
        for a, p in picks:
            cl.apply(a, p)
    assert cl.cost == cl.n
