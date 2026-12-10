"""Retrieval-budget frontiers.

What this answers:
    A research agent has a call list of N prospects and can only afford so many lookups. For each lookup
    policy (a rule for choosing the next lookups), how good is the list's ranking after it has spent a given
    budget? Ranking quality plotted against budget is that policy's "frontier".

For each call list: sample it once, then run every policy on that same subgraph with the same trained model,
recording ranking quality each time the spend reaches a budget (lookups per prospect).

Key ideas:
    - A budget b means b lookups per prospect on average, so b * N paid lookups for the whole list.
      A row fetched once is visible to every prospect that touches it, and fetching it again is free
      (a cache hit), so one lookup can help many prospects.
    - Paired design: every policy starts from nothing on the SAME sampled subgraph, with the same model and
      the same random seed, so differences between policies do not come from different samples.
    - Policies re-plan in rounds of N/4 lookups, so later picks can react to what earlier picks revealed.
    - Two reference points per list: "zero" (no lookups: only the prospects' own rows) and "full" (every
      possible lookup made). "full_cost" is how many lookups full information takes.
    - Budgets at or above a list's full cost are skipped for that list (there is nothing left to buy).
    - oracle_greedy peeks at the labels and scores up to 64 candidate lookups, one forward pass each, every
      round. That is slow, so it is capped at --oracle_max_budget.
    - Run every policy in ONE invocation. The neighbor sampler is not reproducible across runs, so policies
      are only compared fairly when they share the same sampled subgraphs, which happens within one run.

How to run (from the repo root), after train_rdl.py has saved weights:
    python scripts/retrieval/run_frontier.py --dataset rel-event --task user-ignore --lists 100 --name lists100

Reads outputs/<dataset>/<task>/<run>.pt (the frozen trained weights).
Writes outputs/<dataset>/<task>/frontier_<name>.json, updated after every list.
    It holds "args" and one record per list: seed, one_day, full_cost, shared, the "zero" and "full"
    metrics, and for each policy one entry per budget (budget, cost actually spent, auroc, ap, p_at_k, and
    paid lookups per table in "fetched").

How to read the printed lines (one per list):
    the full cost (and per prospect); "shared" = the share of listed entities that two or more prospects
    point to; AUROC with zero lookups and with full information; each policy's AUROC at the highest budget
    it reached on this list; and the seconds the list took. fig_frontier.py and sharing_splits.py turn the
    JSON into the figure and tables.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from wtl.runs import load_run
from wtl.lookup import CallList, fetch_all, sample_call_list, unshare
from wtl.model import RDLModel
from wtl.policies import POLICIES, ordered_policies
from wtl.value import load_value_policy

def run_policy(cl, policy, budgets, model, rng, round_size: int, extra: dict = None, save_scores: bool = False,
               rollout: list = None) -> list:
    """Spend up to each budget in turn (re-planning every round_size lookups); one record per budget.

    The spend is cumulative: lookups bought for budget 0.5 are still there at budget 1. So the records trace
    one policy's progress as it keeps spending, like an agent that could be stopped at any point.

    Args:
        cl: a fresh CallList (nothing fetched yet). It is changed in place as lookups are made.
        policy: a function policy(cl, k, model, rng) that proposes up to k (action, prospect) lookups.
        budgets: lookups per prospect at which to stop and score, in increasing order.
        model: the frozen trained model, used to score the list (and by policies that look at scores).
        rng: numpy random generator, for policies that make random choices.
        round_size: the most lookups taken before the policy is asked to plan again.
        extra: optional {name: function(cl) -> metrics dict}: other scorers evaluated on the SAME fetched rows
               at every budget (stored under "extra"; main() turns them into "<policy>@<name>" entries).
        save_scores: also store every prospect's score and lookups charged at each budget.
        rollout: if a list is given, append the list's state after every planning round to it.

    Returns:
        A list with one dict per budget: the budget, the cost actually spent, the list's metrics (auroc, ap,
        p_at_k), the number of paid lookups per table, and "plan_s" / "rounds": the seconds spent inside the
        policy (choosing lookups, not making them or scoring the list) and the planning rounds, both cumulative.
    """

    records = []
    plan_s, rounds = 0.0, 0
    for b in budgets:
        # Total paid lookups allowed at this budget: b per prospect times N prospects.
        target = round(b * cl.n)
        # Keep asking the policy for lookups until the spend reaches the target.
        while cl.cost < target:
            # Ask for one round, but never more than what is left of the budget.
            t0 = time.perf_counter()
            picks = policy(cl, min(round_size, target - cl.cost), model, rng)
            plan_s += time.perf_counter() - t0
            rounds += 1
            # The policy has nothing left to propose: stop early.
            if not picks:
                break

            # Make each lookup. It costs its price (1 under the default unit cost model), or 0 if everything it
            # reveals is already cached, and is charged to the named prospect (None = it serves the whole list).
            # Under heterogeneous prices (--cost_model pages) a lookup that no longer fits the budget is skipped;
            # under unit costs every pick fits, so this never skips anything.
            tried = 0
            for action, prospect in picks:
                if cl.price(action) > target - cl.cost:
                    continue
                cl.apply(action, prospect)
                tried += 1
            if tried == 0:
                break
            # Optional rollout log (for the step-by-step figure): what is fetched and how the list scores now.
            if rollout is not None:
                rollout.append({"cost": cl.cost, "scores": [round(float(s), 4) for s in cl.scores(model)],
                                "spent": cl.spent.tolist(),
                                "revealed": {t: sorted(int(i) for i in ids) for t, ids in cl.revealed.items()}})

        # Score the list as it stands. "cost" can be below the target if the policy ran out of lookups.
        # dict(...) copies the per-table counts, so later spending does not change this record.
        records.append({"budget": b, "cost": cl.cost, **cl.metrics(model), "fetched": dict(cl.fetched),
                        "plan_s": round(plan_s, 4), "rounds": rounds})
        if extra:
            records[-1]["extra"] = {name: fn(cl) for name, fn in extra.items()}
        if save_scores:
            # Per-prospect detail for subset and explainability analyses: each prospect's score and how many
            # lookups were charged to it so far.
            records[-1]["scores"] = [round(float(s), 4) for s in cl.scores(model)]
            records[-1]["spent"] = cl.spent.tolist()

    return records

def main():
    """Load the frozen model, then build every policy's frontier on each call list, saving after every list."""
    # Command-line options.
    parser = argparse.ArgumentParser()
    # Which RelBench database and task.
    parser.add_argument("--dataset", default="rel-f1")
    parser.add_argument("--task", default="driver-top3")
    # Which saved training run to load: the name of a .pt file written by train_rdl.py, without ".pt".
    parser.add_argument("--run", default="rdl_full_drop_ep20_seed0")
    # How many call lists to sample (seeds 0, 1, 2, ...), and how many prospects per list (N).
    parser.add_argument("--lists", type=int, default=30)
    # The first list's seed. Use it to split one frontier across processes (each takes a range of seeds), then
    # join the parts with scripts/retrieval/merge_frontiers.py. Policies stay paired: each list is run by every policy.
    parser.add_argument("--first_list", type=int, default=0)
    parser.add_argument("--size", type=int, default=128)
    # Which policies to run (default: every policy in wtl.policies.POLICIES).
    parser.add_argument("--policies", nargs="+", default=None)
    # A table order for the "_ordered" policies, most valuable first (e.g. from table_value.py).
    parser.add_argument("--table_order", nargs="*", default=[])
    # Trained lookup-value models to run as policies, each "kind:target[:tag]".
    parser.add_argument("--value_models", nargs="*", default=[])
    # Lookups per planning round (the milestone used N/4; smaller = re-plan more often).
    parser.add_argument("--round_size", type=int, default=0)
    # Budgets in lookups per prospect; the list is scored when the spend reaches each one.
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.25, 0.5, 1, 2, 4])
    # The highest budget oracle_greedy is run to (it needs many forward passes per round).
    # (Batched what-if scoring made it cheap enough to run to 4 by default; the milestone used 1.)
    parser.add_argument("--oracle_max_budget", type=float, default=4.0)
    # Name for the output file: frontier_<name>.json.
    parser.add_argument("--name", default="random_lists")
    # Which task split the call lists come from. "test" is for the paper's final, one-time results only.
    parser.add_argument("--split", default="val", choices=["val", "test"])
    # Sharing control: "no" gives every prospect its own copy of every entity (wtl.lookup.unshare), "both" runs
    # every policy on the normal list and on its unshared copy (names get "@noshare"), on the same sampled list.
    parser.add_argument("--share", default="yes", choices=["yes", "no", "both"])
    # Other scorers evaluated on the same fetched rows at every budget, stored as "<policy>@<name>":
    #   flat:<stem>  a graph-free LightGBM from train_flat.py (outputs/.../<stem>.txt)
    #   gnn:<run>    another trained GNN run (e.g. the random-trained one); must share the graph's columns
    parser.add_argument("--extra_scorers", nargs="*", default=[])
    # Per-prospect scores and lookups at each budget for these policies (subset / explainability analyses), plus
    # each prospect's label and its own rows per table, stored once per list.
    parser.add_argument("--save_scores_for", nargs="*", default=[])
    # For the list with this seed, log every planning round of these policies (the step-by-step figure).
    parser.add_argument("--rollout_list", type=int, default=-1)
    parser.add_argument("--rollout_policies", nargs="*", default=[])
    # Per-instance acquisition baselines (wtl.value.per_instance_policy): value models "kind:target[:tag]" run with
    # an equal budget per prospect; their names are inst_<kind>_<target>[_<tag>].
    parser.add_argument("--instance_models", nargs="*", default=[])
    # What a lookup costs (wtl.lookup.CallList.price): "unit" (every main result) or "pages" (a pull costs one
    # unit per page of rows). Budgets and full_cost are in the same units.
    parser.add_argument("--cost_model", default="unit", choices=["unit", "pages"])
    # Which pulls are legal (wtl.lookup.CallList): "all" hides which tables are empty; an empty pull costs 1.
    parser.add_argument("--pulls", default="existing", choices=["existing", "all"])
    # Rows per pull (0 = all of them; wtl.lookup.CallList).
    parser.add_argument("--page", type=int, default=0)
    # A Platt calibrator (scripts/scorer/fit_calibration.py; file name in outputs/<d>/<t>/): adds the calibrated what-if
    # references eig_greedy_cal and eig_greedy_all_cal.
    parser.add_argument("--calibrator", default="")
    args = parser.parse_args()

    # Step 1: load the data, build the graph, and load the frozen trained model.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # With a table order, add the two ordered policies; with no --policies given, run every policy.
    if args.table_order:
        POLICIES.update(ordered_policies({t: r for r, t in enumerate(args.table_order)}))

    # load_run (wtl/runs.py) rebuilds the graph and the model exactly as the run was trained (same scorer,
    # same dropped columns), loads the trained weights, and switches to evaluation mode. The weights are
    # never updated here.
    task, data, model = load_run(args.dataset, args.task, args.run, device)
    # The table whose rows are the prospects (users on rel-event).
    entity = task.entity_table
    out_dir = Path("outputs") / args.dataset / args.task

    # Learned lookup-value policies, each "kind:target" or "kind:target:tag" (train_value.py).
    for spec in args.value_models:
        name, policy = load_value_policy(out_dir, spec, sorted(data.node_types), device)
        POLICIES[name] = policy
    if args.calibrator:
        from wtl.calibration import Platt
        from wtl.policies import calibrated_eig_policies
        POLICIES.update(calibrated_eig_policies(Platt.load(out_dir / args.calibrator)))
    for spec in args.instance_models:
        name, policy = load_value_policy(out_dir, spec, sorted(data.node_types), device, per_instance=True)
        POLICIES[name] = policy
    if args.policies is None:
        args.policies = list(POLICIES)

    # Extra scorers: each becomes a function(cl) -> metrics of the call list's fetched rows under that scorer.
    extra = {}
    for spec in args.extra_scorers:
        kind, ref = spec.split(":", 1)
        if kind == "flat":
            import lightgbm as lgb
            from wtl.flat import FlatEncoder
            from wtl.metrics import list_metrics
            from wtl.runs import graph_for, run_settings
            # The graph-free model was trained on the same graph (same dropped columns); graph_for reuses it.
            _, _, col_stats = graph_for(args.dataset, args.task, run_settings(args.dataset, args.task, args.run)
                                        .get("drop_cols") or [])
            enc, booster = FlatEncoder(data, col_stats, entity), lgb.Booster(model_file=str(out_dir / f"{ref}.txt"))
            extra[f"flat_{ref}"] = (lambda e, bst: lambda cl: list_metrics(
                cl.y.cpu().numpy(), bst.predict(e(cl.batch, cl.masks()))))(enc, booster)
        elif kind == "gnn":
            _, _, other = load_run(args.dataset, args.task, ref, device)
            extra[ref] = (lambda m: lambda cl: cl.metrics(m))(other)
        else:
            raise ValueError(f"unknown extra scorer {spec!r}")

    # Everything goes into one dict, which is written to disk after each list.
    results = {"args": vars(args), "lists": []}
    out = out_dir / f"frontier_{args.name}.json"
    # Step 2: one call list per seed.
    for seed in range(args.first_list, args.first_list + args.lists):
        start = time.time()
        # Draw N prospects scored on the same day (when the data allows it) and sample all their 2-hop
        # neighborhoods into ONE batch. Every policy below reuses this exact batch.
        # (rows = the task rows drawn, unused here; one_day = whether all prospects share one day.)
        batch, rows, one_day = sample_call_list(data, task, args.split, args.size, seed)
        batch = batch.to(device)

        # Full information: make every possible lookup on one CallList. fetch_all also returns "shared",
        # the share of listed entities that two or more prospects point to (how much lookups can be shared).
        full = CallList(batch, entity, args.cost_model, args.pulls, args.page)
        shared = fetch_all(full)

        # The per-list record. A fresh CallList has fetched nothing beyond the prospects' own rows, so its
        # metrics are the zero-lookup reference; "full" is the full-information reference.
        record = {
            "seed": seed,
            "one_day": one_day,
            "full_cost": full.cost,
            "shared": shared,
            "zero": CallList(batch, entity, args.cost_model, args.pulls, args.page).metrics(model), "full": full.metrics(model),
            "policies": {}
        }

        # Per-prospect facts for subset analyses: labels, and how many of its own (hop-1) rows each table has.
        if args.save_scores_for or (seed == args.rollout_list):
            base = CallList(batch, entity)
            record["prospects"] = {
                "y": base.y.cpu().int().tolist(),
                "own_rows": {t: torch.bincount(own.cpu(), minlength=base.n).tolist() for t, own in base.owner.items()},
                "zero_scores": [round(float(s), 4) for s in base.scores(model)],
                "full_scores": [round(float(s), 4) for s in full.scores(model)],
            }
            if seed == args.rollout_list:
                # The sampled graph of this list, so the figure can draw it: edges between (table, n_id) rows.
                record["graph"] = {f"{s}|{r}|{d}": [batch[s].n_id[ei[0]].tolist(), batch[d].n_id[ei[1]].tolist()]
                                   for (s, r, d), ei in batch.edge_index_dict.items() if ei.size(1)}
                record["graph_targets"] = batch[entity].n_id[:base.n].tolist()

        # The extra scorers' zero and full references (same rows as the GNN's zero and full).
        if extra:
            zero_cl = CallList(batch, entity)
            record["zero_extra"] = {k: fn(zero_cl) for k, fn in extra.items()}
            record["full_extra"] = {k: fn(full) for k, fn in extra.items()}

        # Sharing modes: the normal list, and/or its unshared copy (same sampled rows, no shared entities).
        modes = [("", batch, full.cost)] if args.share in ("yes", "both") else []
        if args.share in ("no", "both"):
            nb = unshare(batch, entity)
            full_ns = CallList(nb, entity, args.cost_model)
            fetch_all(full_ns)
            record["full_cost_noshare"] = full_ns.cost
            modes.append(("@noshare", nb, full_ns.cost))

        # Step 3: run each policy on its own fresh CallList over the SAME batch (a paired comparison).
        for suffix, b_mode, full_cost in modes:
          for name in args.policies:
            # The what-if references (names with "greedy") stop at --oracle_max_budget; the others have no cap.
            cap = args.oracle_max_budget if "greedy" in name else float("inf")
            # Keep only budgets below this list's full cost (at or above it, every policy would simply
            # reach full information) and within the cap.
            budgets = [b for b in args.budgets if b * args.size < full_cost and b <= cap]

            # Start from nothing, and give every policy the same seeded random generator.
            cl = CallList(b_mode, entity, args.cost_model, args.pulls, args.page)
            rng = np.random.default_rng(seed)

            # Re-plan every N/4 lookups (at least 1).
            log = [] if (seed == args.rollout_list and name in args.rollout_policies) else None
            recs = run_policy(cl, POLICIES[name], budgets, model, rng,
                              args.round_size or max(1, args.size // 4), extra,
                              save_scores=name in args.save_scores_for, rollout=log)
            if log is not None:
                record.setdefault("rollout", {})[name + suffix] = log
            # Extra scorers become their own entries, so compare_policies.py pairs them like any policy.
            for k in extra:
                record["policies"][f"{name}{suffix}@{k}"] = [
                    {"budget": r["budget"], "cost": r["cost"], **r["extra"][k]} for r in recs]
            record["policies"][name + suffix] = [{k: v for k, v in r.items() if k != "extra"} for r in recs]

        # Save after every list, so a crash or a stopped cloud machine loses at most the current list.
        results["lists"].append(record)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1))
        # One progress line. Each policy's AUROC at its highest budget for this list; a policy is left out if
        # it recorded nothing or its AUROC is undefined (a list with only one class has no AUROC).
        f3 = lambda v: "n/a" if v is None else f"{v:.3f}"          # AUROC is undefined on a one-class list
        line = "  ".join(f"{n} {r[-1]['auroc']:.3f}" for n, r in record["policies"].items() if r and r[-1]["auroc"])
        print(f"list {seed}: full cost {full.cost} ({full.cost / args.size:.1f}/prospect), shared {shared:.0%}, "
              f"zero {f3(record['zero']['auroc'])}, full {f3(record['full']['auroc'])} | at top budget: {line} "
              f"| {time.time() - start:.0f} s", flush=True)
    print("saved", out)


# Run main() only when this file is executed as a script, not when it is imported.
if __name__ == "__main__":
    main()