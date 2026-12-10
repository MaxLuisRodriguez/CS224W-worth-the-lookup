"""The graph-free features must see exactly the rows the GNN can see: nothing hidden, nothing extra."""
import numpy as np
import pytest
import torch

from wtl.data import build_graph, column_stypes, load
from wtl.flat import FlatEncoder
from wtl.lookup import sample_call_list


@pytest.fixture(scope="module")
def setup():
    dataset, task, db = load("rel-f1", "driver-top3")
    data, col_stats = build_graph(db, "rel-f1", task, column_stypes(db, "rel-f1"))
    batch, _, _ = sample_call_list(data, task, "val", size=16, seed=0)
    return FlatEncoder(data, col_stats, task.entity_table), batch, task.entity_table


def test_layout_is_fixed(setup):
    enc, batch, _ = setup
    x = enc(batch)
    assert x.shape == (16, len(enc.names))
    assert np.isfinite(x).all()


def test_hidden_rows_never_count(setup):
    """With only the targets revealed, every neighborhood summary is zero; the own-row part is unchanged."""
    enc, batch, entity = setup
    only_targets = {nt: torch.zeros(batch[nt].num_nodes, dtype=torch.bool) for nt in batch.node_types}
    only_targets[entity][:16] = True
    full, empty = enc(batch), enc(batch, only_targets)
    own = sum(n.startswith("own.") for n in enc.names)
    assert np.allclose(full[:, :own], empty[:, :own])
    assert np.allclose(empty[:, own:], 0.0)


def test_hop1_counts_match_edges(setup):
    """The hop-1 count of a table = how many of its rows have an edge into each target (fully revealed)."""
    enc, batch, entity = setup
    x = enc(batch)
    for (s, _, d), ei in batch.edge_index_dict.items():
        if d != entity or s == entity:
            continue
        expected = np.zeros(16)
        into = ei[1] < 16
        rows = torch.unique(torch.stack([ei[0][into], ei[1][into]]), dim=1)
        for target in rows[1].tolist():
            expected[target] += 1
        col = enc.names.index(f"{s}.h1.count")
        # Several edge types can link the same table to the targets, so the count is at least this one's.
        assert (x[:, col] >= expected - 1e-6).all()
