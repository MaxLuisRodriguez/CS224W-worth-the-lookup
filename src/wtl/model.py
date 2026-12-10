"""Relational deep learning model: per-table encoders -> time encoding -> hetero GraphSAGE -> linear head.

Training and evaluation scripts build one RDLModel and call it on the mini-batches from
wtl.data.make_loader; it returns one score (a logit) per target, e.g. per prospect on a call list.
In short: every sampled row first becomes a vector of 128 numbers, then two rounds of message passing
let each row mix in its neighbors' vectors, and finally the target's own vector is turned into a score.

The model can also see only part of the graph, which is what makes lookups matter:
  hide="drop": unrevealed rows are cut out of message passing (their edges are removed)
  hide="mask": unrevealed rows stay in the graph as stubs, represented by a learned per-table [MASK] vector
"""

import torch
from relbench.modeling.nn import HeteroEncoder, HeteroGraphSAGE, HeteroTemporalEncoder
from torch_geometric.nn import MLP

from wtl.lookup import STATE_DIM
from wtl.scorers import HeteroAttentionGNN


# =====================================================================================================
# Structure ablations: is it the graph's wiring that helps, or just the rows it contains?
# =====================================================================================================
def restructure_edges(edge_index_dict: dict, entity_table: str, rewire: str = "none", ignore_tables=(),
                      seed: int = 0, batch_dict: dict = None) -> dict:
    """Return a copy of the edges with some graph structure destroyed on purpose (for ablations).

    rewire="nontarget": for every edge type that does not touch the target table, the source column is
    randomly permuted. Every row keeps its contents and its number of edges (both degree sequences are
    unchanged), but a 2-hop row (e.g. an event) now hangs under a random 1-hop row (e.g. some other user's
    attendance record). So the targets still see their own rows, but no longer the right entities behind them.
    rewire="within": like "nontarget", but sources are permuted only among edges of the SAME target's neighborhood.
    Every target keeps exactly the same rows and the same entities; only which entity hangs under which row changes.
    This isolates the pairing. "nontarget" also hands targets other targets' entities.
    rewire="all": every edge type is permuted, including the ones into the targets.
    ignore_tables: edge types with either end in one of these tables are removed entirely.

    Args:
        edge_index_dict: {(src, rel, dst): [2, num_edges] LongTensor}
        entity_table:    the targets' table (its edges are kept intact under "nontarget")
        rewire:          "none", "within", "nontarget" or "all"
        ignore_tables:   table names whose edges are dropped
        seed:            seeds the permutation, so the same batch is always rewired the same way
        batch_dict:      {table: target index of each sampled row}; needed by "within" only

    Returns:
        A new {(src, rel, dst): [2, num_edges]} dict (the input is not modified).
    """
    if rewire not in ("none", "within", "nontarget", "all"):
        raise ValueError(f"unknown rewire mode {rewire!r}")
    # A private generator: the shuffle never disturbs the global random state used by training.
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for (src, rel, dst), ei in sorted(edge_index_dict.items()):   # sorted: same order, same permutations
        if src in ignore_tables or dst in ignore_tables:
            continue
        touches_target = entity_table in (src, dst)
        if rewire == "all" or (rewire == "nontarget" and not touches_target):
            # torch.randperm(n): a random order of 0..n-1. Reordering only row 0 (the sources) re-pairs
            # sources with destinations while keeping how often each source and each destination appears.
            perm = torch.randperm(ei.size(1), generator=gen).to(ei.device)
            ei = torch.stack([ei[0, perm], ei[1]])
        elif rewire == "within" and not touches_target and ei.size(1):
            # Sort edges by target once in their own order and once in random order: matching positions are then two
            # random edges of the same target, so swapping their sources never moves an entity between targets.
            owner = batch_dict[dst][ei[1]].cpu()
            rand = torch.randperm(ei.size(1), generator=gen)
            plain = torch.sort(owner, stable=True).indices
            mixed = rand[torch.sort(owner[rand], stable=True).indices]
            perm = torch.empty_like(plain)
            perm[plain] = mixed
            ei = torch.stack([ei[0, perm.to(ei.device)], ei[1]])
        out[(src, rel, dst)] = ei
    return out


# =====================================================================================================
# RDLModel: scores each target row from its sampled relational neighborhood
# =====================================================================================================
class RDLModel(torch.nn.Module):
    """Scores target rows from their sampled relational neighborhood (RelBench's baseline design).

    Args:
        data:       the full HeteroData graph (used here only to read node types, edge types, columns)
        col_stats:  per-column statistics from build_graph, for normalizing inputs
        channels:   size of every row's vector (128)
        num_layers: rounds of message passing = hops of information reaching the target (2)
        aggr:       how a node combines its neighbors' messages within one edge type ("sum")
        scorer:     which message-passing layers to use: "sage" (default, RelBench's HeteroGraphSAGE),
                    "gat" or "transformer" (attention over neighbors; see wtl.scorers)
        target_time: if False, the targets' own rows get no "how recent" vector. Use it when a target row's
                    timestamp can postdate the prediction (rel-event's users.joinedAt does for some users),
                    so the model can't learn from that leak. Neighbors' recency is unaffected.
        rewire:     graph-structure ablation (default "none"). "nontarget": in every batch, shuffle which row
                    each edge comes from, for every edge type that does not touch the target table, so rows
                    keep their contents and their number of edges but no longer hang under the right parent.
                    "all": shuffle every edge type. See restructure_edges().
        ignore_tables: graph-structure ablation (default none): tables whose edges are all removed, so their
                    rows can never reach the targets.
    """

    def __init__(self, data, col_stats, channels: int = 128, num_layers: int = 2, aggr: str = "sum",
                 scorer: str = "sage", target_time: bool = True, rewire: str = "none", ignore_tables=(),
                 aware: str = "none", n_pull_tables: int = 0):
        """Build the four parts: row encoder, recency encoder, message passing, scoring head (args above)."""
        super().__init__()
        self.aware = aware
        self.target_time = target_time
        self.rewire = rewire
        self.ignore_tables = tuple(ignore_tables or ())
        # Part 1, row encoder. Turns each row's raw column values into one vector.
        # HeteroEncoder: takes, per table, its column names (grouped by type) and their statistics;
        # builds one torch_frame ResNet per table; at run time maps each table's rows -> [rows, channels].
        # Inside, each column type has its own small encoder: categories -> learned embeddings,
        # numbers -> a linear layer, text (already GloVe vectors) -> a linear layer, timestamps -> date features.
        # data[nt].tf.col_names_dict -> {stype: [column names]} for table nt.
        self.encoder = HeteroEncoder(
            channels=channels,
            node_to_col_names_dict={nt: data[nt].tf.col_names_dict for nt in data.node_types},
            node_to_col_stats=col_stats,
        )
        # Part 2, recency. Tells the model how old each row is relative to the prediction time.
        # HeteroTemporalEncoder: for tables that have a time column, maps (prediction time - row time)
        # -> a `channels`-d vector, so the model knows how recent each row is. (It converts the gap to
        # days, applies a sine/cosine position encoding, then a linear layer per table.)
        # "time" in data[nt] -> True if table nt has a time attribute.
        self.temporal_encoder = HeteroTemporalEncoder(
            node_types=[nt for nt in data.node_types if "time" in data[nt]], channels=channels,
        )
        # Part 3, message passing. Each row updates its vector from its neighbors' vectors.
        # HeteroGraphSAGE: num_layers rounds of message passing; in each round, one SAGEConv per edge type
        # (its own weights), results summed per destination node, then LayerNorm + ReLU.
        # SAGEConv also keeps a separate weight for the row's own vector, so a row with no neighbors
        # still has its own information after each round.
        if scorer == "sage":
            self.gnn = HeteroGraphSAGE(
                node_types=data.node_types, edge_types=data.edge_types,
                channels=channels, aggr=aggr, num_layers=num_layers,
            )
        else:
            # Same shape of model, but neighbors are weighted by learned attention instead of summed equally.
            self.gnn = HeteroAttentionGNN(
                node_types=data.node_types, edge_types=data.edge_types,
                channels=channels, num_layers=num_layers, kind=scorer,
            )

        # One learned [mask] vector per table, for rows that exist but haven't been fetched (mask mode)
        # It starts at all zeros and is trained like any other weight. ParameterDict is a dict that
        # registers its values as model weights, so the optimizer and saved checkpoints include them.
        self.mask_emb = torch.nn.ParameterDict(
            {nt: torch.nn.Parameter(torch.zeros(channels)) for nt in data.node_types}
        )

        # Part 4, the head: turns the target's final vector into a score.
        # MLP(in, out_channels=1, num_layers=1): a single linear layer, 128 numbers -> 1 logit per target.
        # (With one layer, PyG's MLP has no hidden layer, so norm="batch_norm" is never applied.)
        self.head = MLP(channels, out_channels=1, norm="batch_norm", num_layers=1)
        # A scorer that knows what has NOT been looked up. In drop mode an unfetched row looks exactly like a
        # row that does not exist; `state` (wtl.lookup.state_rows) tells them apart. It enters the target's vector
        # before message passing and again just before the head. aware="none" adds no weights (every earlier model).
        if aware != "none":
            d = n_pull_tables * STATE_DIM
            self.state_in = torch.nn.Sequential(torch.nn.Linear(d, channels), torch.nn.ReLU(), torch.nn.Linear(channels, channels))
            self.state_out = torch.nn.Sequential(torch.nn.Linear(channels + d, channels), torch.nn.ReLU(), torch.nn.Linear(channels, channels))

    def _fuse(self, h, state):
        """The targets' final vectors with the lookup state mixed in (unchanged for aware="none")."""
        return h if self.aware == "none" else h + self.state_out(torch.cat([h, state], -1))

    def _edges(self, batch, entity_table: str) -> dict:
        """The batch's edges after the structure ablations (rewire, ignore_tables); unchanged by default.

        The shuffle is seeded from the batch itself (its target ids), so scoring the same call list twice, or
        under different revealed masks, always sees the same rewired graph.
        """
        if self.rewire == "none" and not self.ignore_tables:
            return batch.edge_index_dict
        seed = int(batch[entity_table].n_id.sum().item()) % (2 ** 31)
        return restructure_edges(batch.edge_index_dict, entity_table, self.rewire, self.ignore_tables, seed,
                                 batch.batch_dict if self.rewire == "within" else None)

    def embed(self, batch, entity_table: str, revealed: dict = None, hide: str = "drop") -> torch.Tensor:
        """The targets' final 128-number vectors, just before the head turns them into scores.

        The learned lookup-value models read these vectors as a summary of what the scorer
        currently knows about each prospect. Same arguments as forward().

        Returns:
            Tensor [num_targets, channels].
        """
        captured = {}
        hook = self.head.register_forward_hook(lambda module, inputs, output: captured.update(x=inputs[0]))
        try:
            self.forward(batch, entity_table, revealed=revealed, hide=hide)
        finally:
            hook.remove()
        return captured["x"]

    def _encode(self, batch, entity_table: str, keep: dict = None) -> dict:
        """Step 1 of forward(): {table: [rows, channels]}, each row's vector plus its recency vector.

        Args:
            batch, entity_table: as in forward()
            keep: optional {table: row indices}; encode only those rows (score_many uses it to skip rows no
                  mask reveals). The targets must be kept, in order, as the first rows of the entity table.
        """
        # batch[entity_table].seed_time: prediction time of each target, shape [num_targets]
        seed_time = batch[entity_table].seed_time
        tf_dict, time_dict, batch_dict = batch.tf_dict, batch.time_dict, batch.batch_dict
        if keep is not None:
            tf_dict = {nt: tf[keep[nt]] for nt, tf in tf_dict.items()}
            time_dict = {nt: t[keep[nt]] for nt, t in time_dict.items()}
            batch_dict = {nt: b[keep[nt]] for nt, b in batch_dict.items()}
        # tf_dict: {table: TensorFrame of the sampled rows}; encoder -> {table: [rows, 128]}
        x_dict = self.encoder(tf_dict)
        # time_dict:  {table: each sampled row's timestamp}
        # batch_dict: {table: which target each sampled row was sampled for}
        #   (needed because each target has its own prediction time)
        rel_time = self.temporal_encoder(seed_time, time_dict, batch_dict)
        if not self.target_time and entity_table in rel_time:
            # Hide the targets' own row ages (the first len(seed_time) rows of the entity table are the
            # targets). clone() first, so we don't edit a tensor autograd still needs.
            t = rel_time[entity_table].clone()
            t[: seed_time.size(0)] = 0
            rel_time[entity_table] = t
        for node_type, t in rel_time.items():
            x_dict[node_type] = x_dict[node_type] + t            # Eq. (1): row vector + recency vector
        return x_dict

    @torch.no_grad()
    def score_many(self, batch, entity_table: str, revealed_list: list, chunk: int = 8,
                   embed: bool = False, states: list = None) -> torch.Tensor:
        """Logits for the same batch under many different `revealed` masks (drop mode), much faster than a loop.

        Used for every drop-mode scoring of a call list: one mask (CallList.scores) or many what-if lookups at
        once (oracle_greedy, gen_value_data.py). Three savings, none of which changes any score:
          1. In drop mode a row that is not revealed has no edges, so it cannot change any target's score.
             Rows that no mask reveals are left out entirely, before encoding.
          2. The row and recency vectors do not depend on what is revealed, so they are computed once.
          3. Up to `chunk` masks run in ONE message-passing call: the graph is copied `chunk` times side by
             side (copy g's rows are shifted by g * rows), and each copy keeps only its own mask's edges.
             The copies share no edges, and every layer (convolutions, per-node LayerNorm, ReLU, the head)
             works node by node, so each copy gets exactly the scores a separate forward() would give.

        Args:
            batch, entity_table: as in forward()
            revealed_list: a list of `revealed` dicts ({table: bool per sampled row}); the targets must be
                           revealed (CallList always reveals them)
            chunk: how many masks per message-passing call (more = faster, but more memory)
            embed: return the targets' final vectors (the head's input) instead of logits
            states: for aware scorers, one lookup state [num_targets, d] per mask (CallList.pull_state)

        Returns:
            Tensor [len(revealed_list), num_targets] of logits ([..., channels] if embed).
        """
        n_t = batch[entity_table].seed_time.size(0)
        # Saving 1: rows that some mask reveals, as indices in the batch (nonzero() keeps the original order,
        # so the always-revealed targets stay first).
        union = {nt: torch.stack([r[nt] for r in revealed_list]).any(0) for nt in batch.node_types}
        keep = {nt: u.nonzero().view(-1) for nt, u in union.items()}
        size = {nt: k.numel() for nt, k in keep.items()}
        # pos[nt][batch row] = the row's position among the kept rows (-1 if left out)
        pos = {}
        for nt, k in keep.items():
            pos[nt] = torch.full((union[nt].numel(),), -1, dtype=torch.long, device=k.device)
            pos[nt][k] = torch.arange(k.numel(), device=k.device)
        # Saving 2: encode the kept rows once.
        x_all = self._encode(batch, entity_table, keep)
        # The kept rows' edges, renumbered, and every mask restricted to the kept rows.
        edges = {}
        for (src, rel, dst), ei in self._edges(batch, entity_table).items():
            ok = union[src][ei[0]] & union[dst][ei[1]]
            edges[(src, rel, dst)] = torch.stack([pos[src][ei[0, ok]], pos[dst][ei[1, ok]]])
        masks = [{nt: r[nt][keep[nt]] for nt in keep} for r in revealed_list]

        out = []
        for start in range(0, len(masks), chunk):
            group = masks[start: start + chunk]
            G = len(group)
            stacked = {nt: torch.stack([m[nt] for m in group]) for nt in keep}      # [G, kept rows]
            # Saving 3: G copies of every kept row vector, stacked: copy g of row r sits at g * size + r.
            x = {nt: v.repeat(G, 1) for nt, v in x_all.items()}
            ei_dict = {}
            for (src, rel, dst), ei in edges.items():
                # on[g, e]: is edge e kept in copy g (both ends revealed under mask g)?
                on = stacked[src][:, ei[0]] & stacked[dst][:, ei[1]]
                g, e = on.nonzero(as_tuple=True)
                # Shift each kept edge's ends into copy g's block of rows.
                ei_dict[(src, rel, dst)] = ei[:, e] + torch.stack([g * size[src], g * size[dst]])
            if self.aware != "none":
                st = torch.stack(states[start: start + chunk])                    # [G, targets, d]
                v = x[entity_table].view(G, size[entity_table], -1).clone()
                v[:, :n_t] = v[:, :n_t] + self.state_in(st)
                x[entity_table] = v.view(G * size[entity_table], -1)
            h = self.gnn(x, ei_dict)[entity_table].view(G, size[entity_table], -1)[:, :n_t]
            if self.aware != "none":
                h = self._fuse(h, st)
            out.append(h if embed else self.head(h.reshape(G * n_t, -1)).view(G, n_t))
        return torch.cat(out)

    def forward(self, batch, entity_table: str, revealed: dict = None, hide: str = "drop", state=None) -> torch.Tensor:
        """Returns one logit per target in the batch (sigmoid of it = probability).

        Args:
            batch:        one HeteroData mini-batch from wtl.data.make_loader.
            entity_table: name of the table the targets come from (e.g. "users").
            revealed:     {table: bool tensor, one entry per sampled row, True = fetched}. None = see every row.
            hide:         what happens to unfetched rows: "drop" (removed) or "mask" ([MASK] stubs).
            state:        for aware scorers, the lookup state [num_targets, d] (wtl.reveal.pulls_reveal).

        Returns:
            Tensor of shape [num_targets]: one logit per target, in the loader's order.
        """
        # Step 1: one vector per sampled row, plus a "how recent" vector for dated rows.
        seed_time = batch[entity_table].seed_time
        x_dict = self._encode(batch, entity_table)
        if self.aware != "none":
            n_t = seed_time.size(0)
            v = x_dict[entity_table]
            x_dict[entity_table] = torch.cat([v[:n_t] + self.state_in(state), v[n_t:]])

        # batch.edge_index_dict: {edge type: [2, num_edges] index pairs} for the sampled subgraph
        # Row 0 of each pair list is the source row, row 1 the destination row (positions in the batch).
        # _edges applies the structure ablations (rewire, ignore_tables); with the defaults it changes nothing.
        edge_index_dict = self._edges(batch, entity_table)

        # Step 2: hide what has not been fetched yet (skipped when revealed is None).
        if revealed is not None and hide == "mask":
            # Mask mode: keep every row and edge, but replace each unfetched row's vector with its
            # table's learned [MASK] vector. The model then knows "a row is here" but nothing about
            # its contents or its date (the recency vector was added above, so it is replaced too).
            # Because the edges stay, a fetched row two hops away can still reach the target through
            # a masked row in the middle.
            for node_type, seen in revealed.items():
                # expand_as: repeats the [channels] mask vector to [rows, channels] without copying
                # memory. torch.where would broadcast it anyway; this just makes the shapes explicit.
                stub = self.mask_emb[node_type].expand_as(x_dict[node_type])

                # torch.where(cond, a, b): row by row, take a where cond is True, else b.
                # seen.unsqueeze(-1) turns [rows] into [rows, 1] so one True/False covers a whole row.
                x_dict[node_type] = torch.where(seen.unsqueeze(-1), x_dict[node_type], stub)

        elif revealed is not None and hide == "drop":
            # Drop mode: rows keep their vectors, but every edge touching an unfetched row is removed,
            # so information only flows along paths where every row has been fetched.
            # revealed[src][ei[0]] looks up "is the source row fetched?" for every edge at once
            # (one True/False per edge); same for the destination; & keeps edges where both are True.
            # ei[:, keep] then selects those edge columns.
            edge_index_dict = {
                # keep edge only if both ends are revealed
                (src, rel, dst) : ei[:, revealed[src][ei[0]] & revealed[dst][ei[1]]]
                for (src, rel, dst), ei in edge_index_dict.items()
            }


        # Step 3: message passing over the (possibly filtered) edges, then score the targets.
        # edge_index_dict here is the batch's edges, minus any removed by drop mode above.
        x_dict = self.gnn(x_dict, edge_index_dict)          # Eq. (2), twice: 2 hops reach the target
        # The first len(seed_time) rows of the entity table are the targets themselves (the loader puts
        # them first). head -> [num_targets, 1]; .view(-1) flattens to [num_targets].
        return self.head(self._fuse(x_dict[entity_table][: seed_time.size(0)], state)).view(-1)
