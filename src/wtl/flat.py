"""Graph-free features: the rows a GNN would see, flattened into per-table summaries (a structure ablation).

Why this exists:
    To show what the graph itself contributes, a model without message passing must see exactly the same
    retrieved information as the GNN. FlatEncoder takes the same sampled batch and the same `revealed` masks the
    GNN uses (drop mode), finds which rows can actually reach each target through revealed rows, and summarizes
    them per (table, hop): how many rows, the mean of every number, counts per category, a small fixed projection
    of text embeddings, and the mean age of the rows. A tabular model (LightGBM) on these features keeps the
    counts and contents of a prospect's neighborhood, but not its wiring (which entity hangs under which row).

Used by scripts/scorer/train_flat.py (training and paired evaluation against a GNN run) and, through FlatScorer, by
run_frontier.py --extra_scorers (the same lookups, scored without a graph).
"""
import math

import numpy as np
import torch
from torch_frame import stype
from torch_frame.data.stats import StatType

MAX_CATS = 16          # categorical columns: one count per category for the 16 most frequent categories
EMB_DIM = 8            # text embeddings: fixed random projection to this many numbers per column
HOPS = (1, 2)          # neighborhood depth summarized (the GNN has 2 layers)


class FlatEncoder:
    """Turns a sampled batch (plus optional revealed masks) into one fixed-length feature row per target.

    Args:
        data:         the full HeteroData graph (only its tables and columns are read)
        col_stats:    column statistics from build_graph (category lists)
        entity_table: the targets' table
        seed:         seeds the text-embedding projections (fixed, so features mean the same in every batch)
    """

    def __init__(self, data, col_stats, entity_table: str, seed: int = 0):
        self.entity = entity_table
        self.tables = sorted(data.node_types)
        gen = torch.Generator().manual_seed(seed)
        self.n_num, self.cat_sizes, self.emb_proj, self.row_names = {}, {}, {}, {}
        for nt in self.tables:
            cols = data[nt].tf.col_names_dict
            num = cols.get(stype.numerical, [])
            cat = cols.get(stype.categorical, [])
            emb = cols.get(stype.embedding, [])
            self.n_num[nt] = len(num)
            self.cat_sizes[nt] = [min(len(col_stats[nt][c][StatType.COUNT][0]), MAX_CATS) for c in cat]
            # One fixed Gaussian projection per text column (dimension read from the column's stats).
            self.emb_proj[nt] = [torch.randn(col_stats[nt][c][StatType.EMB_DIM], EMB_DIM, generator=gen)
                                 / math.sqrt(col_stats[nt][c][StatType.EMB_DIM]) for c in emb]
            names = [f"{c}" for c in num]
            for c, k in zip(cat, self.cat_sizes[nt]):
                names += [f"{c}={i}" for i in range(k)]
            for c in emb:
                names += [f"{c}~{i}" for i in range(EMB_DIM)]
            self.row_names[nt] = names
        # Final layout: own row, then for each (table, hop): count, mean age, mean row features.
        self.names = [f"own.{n}" for n in self.row_names[self.entity]]
        for nt in self.tables:
            for h in HOPS:
                self.names += [f"{nt}.h{h}.count", f"{nt}.h{h}.age_days"]
                self.names += [f"{nt}.h{h}.{n}" for n in self.row_names[nt]]

    def row_features(self, batch, nt: str) -> torch.Tensor:
        """One vector per sampled row of table nt: numbers (NaN -> 0), category one-hots, projected text."""
        tf = batch[nt].tf
        rows = batch[nt].num_nodes
        parts = []
        if self.n_num[nt]:
            parts.append(torch.nan_to_num(tf.feat_dict[stype.numerical].float(), nan=0.0))
        if self.cat_sizes[nt]:
            codes = tf.feat_dict[stype.categorical]
            for j, k in enumerate(self.cat_sizes[nt]):
                # Codes are 0 for the most frequent category upward; -1 (missing) and rare codes get no one.
                c = codes[:, j]
                onehot = torch.zeros(rows, k)
                ok = (c >= 0) & (c < k)
                onehot[ok.nonzero().view(-1), c[ok]] = 1.0
                parts.append(onehot)
        if self.emb_proj[nt]:
            emb = tf.feat_dict[stype.embedding]                    # MultiEmbeddingTensor: columns side by side
            values, offset = emb.values.float(), emb.offset
            for j, proj in enumerate(self.emb_proj[nt]):
                parts.append(torch.nan_to_num(values[:, offset[j]:offset[j + 1]]) @ proj)
        return torch.cat(parts, dim=1) if parts else torch.zeros(rows, 0)

    @torch.no_grad()
    def __call__(self, batch, revealed: dict = None) -> np.ndarray:
        """Features [num_targets, len(self.names)] for the batch's targets, seeing only `revealed` rows.

        A row counts for a target only if it is connected to that target through revealed rows within two
        hops (exactly the rows that can reach the target in a 2-layer GNN in drop mode).
        """
        # PyG's .cpu() moves a batch IN PLACE, which would pull the caller's GPU batch onto the CPU under the GNN
        # scoring the same list. Work on a CPU copy instead.
        if batch[self.entity].seed_time.is_cuda:
            batch = batch.clone().cpu()
        n_t = batch[self.entity].seed_time.size(0)
        seed_time = batch[self.entity].seed_time.double()
        # hop[nt][row]: 0 for the targets, 1 or 2 for rows reached at that depth, -1 for unreachable rows.
        hop = {nt: torch.full((batch[nt].num_nodes,), -1, dtype=torch.long) for nt in batch.node_types}
        hop[self.entity][:n_t] = 0
        edges = batch.edge_index_dict
        if revealed is not None:
            revealed = {nt: m.cpu() for nt, m in revealed.items()}
            edges = {(s, r, d): ei[:, revealed[s][ei[0]] & revealed[d][ei[1]]] for (s, r, d), ei in edges.items()}
        for h in HOPS:
            for (s, _, d), ei in edges.items():
                src = ei[0][hop[d][ei[1]] == h - 1]            # rows sending an edge into the previous layer
                src = src[hop[s][src] == -1]                   # keep the first (shortest) hop
                hop[s][src] = h

        out = [self.row_features(batch, self.entity)[:n_t]]
        for nt in self.tables:
            if nt not in batch.node_types:
                for _ in HOPS:
                    out.append(torch.zeros(n_t, 2 + len(self.row_names[nt])))
                continue
            feats = self.row_features(batch, nt)
            owner = batch[nt].batch                             # which target's sampled tree each row is in
            for h in HOPS:
                rows = (hop[nt] == h).nonzero().view(-1)
                own = owner[rows]
                count = torch.zeros(n_t).index_add_(0, own, torch.ones(rows.numel()))
                denom = count.clamp(min=1).unsqueeze(1)
                mean = torch.zeros(n_t, feats.size(1)).index_add_(0, own, feats[rows]) / denom
                if "time" in batch[nt]:
                    age = (seed_time[own] - batch[nt].time[rows].double()) / 86400.0
                    age = torch.zeros(n_t, dtype=torch.double).index_add_(0, own, age) / count.clamp(min=1)
                else:
                    age = torch.zeros(n_t, dtype=torch.double)
                out.append(torch.cat([count.unsqueeze(1), age.float().unsqueeze(1), mean], dim=1))
        x = torch.cat(out, dim=1)
        assert x.size(1) == len(self.names), (x.size(1), len(self.names))
        return x.numpy()


class FlatScorer:
    """A trained graph-free model, callable like the GNN's scoring: probabilities for a call list's prospects.

    Args:
        encoder: the FlatEncoder the model was trained with
        booster: a trained lightgbm.Booster
    """

    def __init__(self, encoder: FlatEncoder, booster):
        self.encoder, self.booster = encoder, booster

    def scores(self, batch, revealed: dict = None) -> np.ndarray:
        return self.booster.predict(self.encoder(batch, revealed))
