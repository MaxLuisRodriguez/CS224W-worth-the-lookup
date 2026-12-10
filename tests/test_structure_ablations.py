"""The graph-structure ablations must remove exactly the structure they claim to, and nothing by default.

restructure_edges shuffles which row each edge comes from; that must keep every row's number of edges (both
degree sequences) and the edge count. The model with default settings must be unchanged, and the batched
what-if scorer must agree with the plain forward pass under every ablation, because frontiers use it.
"""
import pytest
import torch

from wtl.data import build_graph, column_stypes, load
from wtl.lookup import CallList, sample_call_list
from wtl.model import RDLModel, restructure_edges
from wtl.policies import all_actions


@pytest.fixture(scope="module")
def graph():
    """The rel-f1 graph and one 16-prospect validation call list."""
    dataset, task, db = load("rel-f1", "driver-top3")
    data, col_stats = build_graph(db, "rel-f1", task, column_stypes(db, "rel-f1"))
    batch, _, _ = sample_call_list(data, task, "val", size=16, seed=0)
    return data, col_stats, batch, task.entity_table


def test_rewire_keeps_degrees_and_counts(graph):
    _, _, batch, entity = graph
    before = batch.edge_index_dict
    after = restructure_edges(before, entity, rewire="nontarget", seed=1)
    changed = 0
    for et, ei in before.items():
        new = after[et]
        assert new.shape == ei.shape
        # torch.bincount counts how often each row index appears: the degree of every source and destination.
        assert torch.equal(torch.bincount(new[0]), torch.bincount(ei[0]))
        assert torch.equal(torch.bincount(new[1]), torch.bincount(ei[1]))
        if entity in (et[0], et[2]):
            assert torch.equal(new, ei)                     # edges into or out of the targets stay put
        elif ei.size(1) > 1 and not torch.equal(new, ei):
            changed += 1
    assert changed > 0                                      # something was actually rewired
    # Same seed, same rewiring.
    again = restructure_edges(before, entity, rewire="nontarget", seed=1)
    assert all(torch.equal(again[et], after[et]) for et in after)


def test_ignore_tables_removes_their_edges(graph):
    _, _, batch, entity = graph
    table = next(t for t in batch.node_types if t != entity)
    out = restructure_edges(batch.edge_index_dict, entity, ignore_tables=(table,))
    assert all(table not in (s, d) for (s, _, d) in out)
    assert len(out) < len(batch.edge_index_dict)


def test_defaults_change_nothing(graph):
    data, col_stats, batch, entity = graph
    torch.manual_seed(0)
    a = RDLModel(data, col_stats).eval()
    torch.manual_seed(0)
    b = RDLModel(data, col_stats, rewire="none", ignore_tables=()).eval()
    with torch.no_grad():
        assert torch.equal(a(batch, entity), b(batch, entity))


@pytest.mark.parametrize("kwargs", [dict(rewire="nontarget"), dict(rewire="all"), dict(num_layers=1),
                                    dict(aggr="mean")])
def test_ablated_score_many_matches_forward(graph, kwargs):
    """Frontiers score through score_many; it must see the same ablated graph as forward()."""
    data, col_stats, batch, entity = graph
    torch.manual_seed(0)
    model = RDLModel(data, col_stats, target_time=False, **kwargs).eval()
    cl = CallList(batch, entity)
    for _ in range(6):
        cl.apply(*all_actions(cl)[0])
    with torch.no_grad():
        many = cl.scores(model)
        plain = torch.sigmoid(model(batch, entity, revealed=cl.masks(), hide="drop"))
    assert torch.allclose(many, plain, atol=1e-5)


def test_one_layer_ignores_two_hop_rows(graph):
    """With one round of message passing, rows that are not direct neighbors of a target cannot matter."""
    data, col_stats, batch, entity = graph
    torch.manual_seed(0)
    model = RDLModel(data, col_stats, num_layers=1, target_time=False).eval()
    n_t = batch[entity].seed_time.size(0)
    # Rows that share an edge with a target (positions < n_t of the entity table), in either direction.
    near = {nt: torch.zeros(batch[nt].num_nodes, dtype=torch.bool) for nt in batch.node_types}
    near[entity][:n_t] = True
    for (s, _, d), ei in batch.edge_index_dict.items():
        if d == entity:
            near[s][ei[0][ei[1] < n_t]] = True
        if s == entity:
            near[d][ei[1][ei[0] < n_t]] = True
    full = {nt: torch.ones(batch[nt].num_nodes, dtype=torch.bool) for nt in batch.node_types}
    with torch.no_grad():
        a = model(batch, entity, revealed=full, hide="drop")
        b = model(batch, entity, revealed=near, hide="drop")
    assert torch.allclose(a, b, atol=1e-5)
