"""Alternative message-passing layers for the scorer: graph attention (GAT) and a graph transformer layer.

The default scorer (wtl.model.RDLModel with scorer="sage") uses RelBench's HeteroGraphSAGE, which adds up
every neighbor's message with the same weight. This file provides two drop-in replacements that LEARN how
much each neighbor matters, so we can test whether our findings depend on that choice:

  "gat":         GATConv per relation (Velickovic et al., 2018). Each neighbor gets an attention weight
                 computed from its own vector and the receiving row's vector.
  "transformer": TransformerConv per relation (Shi et al., 2021, "UniMP"): the same idea with
                 transformer-style query/key/value attention over a row's neighbors.

Both attend only over a row's sampled neighbors (local attention), exactly like GraphSAGE's neighborhoods,
so the comparison changes how neighbors are weighted and nothing else.

Why it matters for this project: on rel-event, a user can have 128 friendship rows that carry no features.
A sum gives them 128 equal votes; attention can learn to turn them down. Whether that changes which tables
are worth a lookup is an experiment, not something this file decides.
"""
from typing import Dict, List, Tuple

import torch
from torch_geometric.nn import GATConv, HeteroConv, LayerNorm, TransformerConv


class HeteroAttentionGNN(torch.nn.Module):
    """Heterogeneous message passing with one attention layer per relation, then LayerNorm and ReLU.

    It mirrors RelBench's HeteroGraphSAGE (same number of layers, same normalization, messages summed across
    relations), so that only the way neighbors are weighted changes. One difference is needed: GAT and
    TransformerConv on two different tables have no built-in "keep my own vector" term (SAGEConv has one),
    so every table gets its own linear "self" layer. Without it, a row whose neighbors were all hidden
    (drop mode) would lose its own information.

    Args:
        node_types: the graph's tables, e.g. ["users", "events", ...]
        edge_types: the graph's relations, (source table, relation name, destination table) triples
        channels:   size of every row's vector (128)
        num_layers: rounds of message passing (2 = information from two hops away)
        kind:       "gat" or "transformer"
        heads:      number of attention heads; each head looks at the neighbors in its own way, and their
                    outputs are concatenated back to `channels` numbers
    """

    def __init__(self, node_types: List[str], edge_types: List[Tuple[str, str, str]], channels: int,
                 num_layers: int = 2, kind: str = "gat", heads: int = 4):
        super().__init__()
        assert kind in ("gat", "transformer"), kind
        assert channels % heads == 0, "channels must split evenly across heads"
        self.convs = torch.nn.ModuleList()
        self.selfs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        for _ in range(num_layers):
            # One attention layer per relation. (channels, channels) means "source and destination rows may
            # come from different tables", which is always the case here. Each head outputs channels/heads
            # numbers and concat=True glues the heads back together into `channels` numbers.
            if kind == "gat":
                # add_self_loops=False: self-loops only make sense when source and destination are the same
                # table; our own-vector term is handled by self.selfs below instead.
                convs = {et: GATConv((channels, channels), channels // heads, heads=heads, concat=True,
                                     add_self_loops=False) for et in edge_types}
            else:
                # root_weight=False for the same reason: the self term lives in self.selfs.
                convs = {et: TransformerConv((channels, channels), channels // heads, heads=heads, concat=True,
                                             root_weight=False) for et in edge_types}
            # HeteroConv runs each relation's layer and adds up the results per destination table.
            self.convs.append(HeteroConv(convs, aggr="sum"))
            # The "keep my own vector" term, one linear layer per table.
            self.selfs.append(torch.nn.ModuleDict({nt: torch.nn.Linear(channels, channels) for nt in node_types}))
            # LayerNorm per row (mode="node"), as in RelBench's HeteroGraphSAGE.
            self.norms.append(torch.nn.ModuleDict({nt: LayerNorm(channels, mode="node") for nt in node_types}))

    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict) -> Dict[str, torch.Tensor]:
        """Runs `num_layers` rounds of attention-based message passing.

        Args:
            x_dict:          {table: [rows, channels]} vectors of the sampled rows
            edge_index_dict: {relation: [2, num_edges]} the (possibly filtered) sampled edges

        Returns:
            {table: [rows, channels]}: updated vectors, same shapes as the input
        """
        for conv, selfs, norms in zip(self.convs, self.selfs, self.norms):
            # Messages from neighbors, summed over relations. A table that received no edges at all this
            # round is missing from `messages`; it then keeps only its self term.
            messages = conv(x_dict, edge_index_dict)
            new = {}
            for nt, x in x_dict.items():
                h = selfs[nt](x)
                if nt in messages:
                    h = h + messages[nt]
                new[nt] = norms[nt](h).relu()
            x_dict = new
        return x_dict
