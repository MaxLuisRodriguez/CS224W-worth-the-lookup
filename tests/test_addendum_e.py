"""The "within" rewiring changes only which entity hangs under which row, never whose entity it is."""
import torch

from wtl.model import restructure_edges


def test_within_rewiring_keeps_every_targets_rows_and_entities(small_list):
    batch, entity, _ = small_list
    old = batch.edge_index_dict
    new = restructure_edges(old, entity, "within", seed=3, batch_dict=batch.batch_dict)
    moved = 0
    for et, ei in old.items():
        s, _, d = et
        if entity in (s, d):
            assert torch.equal(new[et], ei)                                # the targets' own edges are untouched
            continue
        assert torch.equal(new[et][1], ei[1])                              # destinations (and their degrees) unchanged
        assert torch.equal(new[et][0].sort().values, ei[0].sort().values)  # source degrees unchanged
        own_d, own_s = batch[d].batch[ei[1]], batch[s].batch
        assert torch.equal(own_s[new[et][0]], own_d)                       # every source still belongs to its target
        for i in own_d.unique():                                           # same multiset of sources per target
            m = own_d == i
            assert torch.equal(new[et][0][m].sort().values, ei[0][m].sort().values)
        moved += int((new[et][0] != ei[0]).sum())
    assert moved > 0                                                       # and something did change
