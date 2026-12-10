"""Which rows of a sampled mini-batch the model is allowed to see.

The output of this file is a "revealed" mask that RDLModel.forward takes: per table, one True/False per
sampled row. train_rdl.py uses random_reveal to train the model on partial views ("random-trained"),
and the check scripts use it to test that hiding rows behaves as intended.

Rows are revealed by their ORIGINAL row id (n_id), so every copy of a shared row is revealed together:
fetching a row once makes it visible to every target that touches it.
(Why copies exist: the time-aware loader samples a separate neighborhood for each target, so a row
linked to two targets shows up twice in the batch, once in each target's neighborhood.)
"""
import torch


#
## Random revelation: each distinct row is fetched with probability p
#
def random_reveal(batch, entity_table: str, p: float) -> dict:
    """Reveal each distinct row with probability p; the call-list targets are always revealed.

    This imitates an agent that has fetched a random share p of the database: p=0 shows only the
    targets themselves, p=1 shows everything.

    Args:
        batch: one HeteroData mini-batch from wtl.data.make_loader.
        entity_table: name of the table the targets come from (e.g. "users").
        p: probability that any one distinct row is revealed, between 0 and 1.

    Returns:
    {table name: bool tensor with one entry per sampled row (True = revealed)}
    """
    revealed = {}
    for node_type in batch.node_types:
        # n_id: for every sampled row in this table, its original row id in the full graph, shape [rows].
        n_id = batch[node_type].n_id
        # unique(): each original row once, so a row with several copies gets just one coin flip.
        distinct = n_id.unique()
        # torch.rand(k) gives k uniform numbers in [0, 1); "< p" turns each into True with chance p.
        coin = torch.rand(distinct.numel(), device=n_id.device) < p # one coin flip per distinct row
        chosen = distinct[coin]

        # torch.isin(a, b): for each entry of a, True if it appears anywhere in b.
        # So every copy of a chosen row is marked True together.
        revealed[node_type] = torch.isin(n_id, chosen)

    # The loader puts the targets first in the entity table, so its first num_targets rows are the
    # call list itself. Those are always visible: the agent knows who is on its list.
    num_targets = batch[entity_table].seed_time.size(0)

    # Note: only these target slots are forced on. If a target also appears deeper in another
    # target's neighborhood, that extra copy follows its coin flip like any other row.
    revealed[entity_table][:num_targets] = True
    return revealed

#
## Pull-like revelation: what an agent has after some lookups
#
def pulls_reveal(batch, entity_table: str, tables: list, visible: bool, p=None, q=None, partial: bool = True,
                 page: int = 10, generator=None):
    """Reveal rows the way lookups do, and say what has and has not been looked up.

    random_reveal hides single rows anywhere in the graph, and the scorer cannot tell a hidden row from one that does not
    exist. Here every target has made some of its own pulls (each table with probability p), half of the targets read
    only the newest pages of each, and entities listed by the revealed rows are enriched with probability q.

    Args:
        batch, entity_table: a mini-batch from make_loader and the targets' table
        tables:  wtl.lookup.pull_tables(...), the order of the state's columns
        visible: include how many rows exist in the state (counts known before paying)
        p, q:    share of tables pulled / of listed entities enriched; None = drawn from U(0, 1), p per target, q per batch
        partial: allow partly read tables (page mode); False = a pull reads the whole table

    Returns:
        revealed: {table: bool per sampled row}; state: [num_targets, len(tables) * STATE_DIM]
    """
    from wtl.lookup import find_hops, state_rows
    n = batch[entity_table].seed_time.size(0)
    dev = batch[entity_table].n_id.device
    rand = lambda *shape: torch.rand(*shape, device=dev, generator=generator)
    share = rand(n) if p is None else torch.full((n,), float(p), device=dev)
    q = float(rand(1)) if q is None else q
    hop1, links = find_hops(batch, entity_table, n)
    ids = {nt: [] for nt in batch.node_types}                              # revealed database ids per table
    got = torch.zeros(n, len(tables), dtype=torch.long, device=dev)
    total, done = got.clone(), torch.zeros_like(got, dtype=torch.bool)
    pages_only = rand(n) < 0.5 if partial else torch.zeros(n, dtype=torch.bool, device=dev)
    seen1 = {}
    for j, t in enumerate(tables):
        rows = hop1.get(t)
        pulled = rand(n) < share
        if rows is None or rows.numel() == 0:
            done[:, j] = pulled
            continue
        owner = batch[t].batch[rows]
        # Rank each row within its target, newest first.
        age = -batch[t].time[rows].double() if "time" in batch[t] else torch.arange(rows.numel(), device=dev).double()
        order = torch.argsort(age, stable=True)
        order = order[torch.argsort(owner[order], stable=True)]
        cnt = torch.bincount(owner, minlength=n)
        start = torch.cumsum(cnt, 0) - cnt
        rank = torch.empty_like(order)
        rank[order] = torch.arange(order.numel(), device=dev) - start[owner[order]]
        n_pages = (cnt + page - 1) // page
        take = torch.where(pages_only, ((rand(n) * n_pages).long() + 1) * page, cnt).minimum(cnt)
        take = torch.where(pulled, take, torch.zeros_like(take))
        on = rank < take[owner]
        seen1[t] = rows[on]
        ids[t].append(batch[t].n_id[rows[on]])
        total[:, j], got[:, j] = cnt, take
        done[:, j] = pulled & (take >= cnt)
    # Entities that a revealed hop-1 row points to, enriched with probability q per database id.
    for s, s_rows, t, t_rows in links:
        if t not in seen1 or seen1[t].numel() == 0:
            continue
        listed = batch[s].n_id[s_rows[torch.isin(t_rows, seen1[t])]].unique()
        ids[s].append(listed[rand(listed.numel()) < q])
    revealed = {}
    for nt in batch.node_types:
        known = torch.cat(ids[nt]) if ids[nt] else torch.empty(0, dtype=torch.long, device=dev)
        revealed[nt] = torch.isin(batch[nt].n_id, known)
    revealed[entity_table][:n] = True
    return revealed, state_rows(got, done, total, visible).flatten(1)
