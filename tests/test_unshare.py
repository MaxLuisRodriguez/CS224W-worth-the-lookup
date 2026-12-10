"""The no-sharing control must remove sharing between prospects and change nothing else."""
import pytest
import torch

from wtl.lookup import CallList, fetch_all, unshare


def test_unshare_changes_ids_not_scores(small_list):
    batch, entity, model = small_list
    nb = unshare(batch, entity)
    # The original batch is untouched.
    assert not torch.equal(nb[entity].n_id, batch[entity].n_id) or batch[entity].num_nodes == 0
    # No database id is shared by rows of two different prospects any more.
    for nt in nb.node_types:
        ids, owners = nb[nt].n_id, nb[nt].batch
        for i in torch.unique(ids)[:200].tolist():
            assert torch.unique(owners[ids == i]).numel() == 1
    # Scores never read n_id: zero lookups and full information score the same.
    a, b = CallList(batch, entity), CallList(nb, entity)
    assert torch.allclose(a.scores(model), b.scores(model))
    fa, fb = CallList(batch, entity), CallList(nb, entity)
    fetch_all(fa), fetch_all(fb)
    assert torch.allclose(fa.scores(model), fb.scores(model), atol=1e-5)
    # Without sharing, full retrieval can only cost as much or more.
    assert fb.cost >= fa.cost


def test_unshare_keeps_entity_order(small_list):
    """Renumbered ids sort by the original id first, so id-based tie-breaking is the same as on the shared list."""
    batch, entity, model = small_list
    nb = unshare(batch, entity)
    for nt in nb.node_types:
        old, new, owner = batch[nt].n_id, nb[nt].n_id, nb[nt].batch
        if old.numel() < 2:
            continue
        order = torch.argsort(new)
        o = old[order]
        assert torch.all(o[1:] >= o[:-1])                        # original ids non-decreasing in new-id order
        same = o[1:] == o[:-1]
        assert torch.all(owner[order][1:][same] >= owner[order][:-1][same])
