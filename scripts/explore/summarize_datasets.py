"""One row per dataset, the cross-dataset results table.

Question it answers: across databases, how much do lookups matter (the zero-to-full gap), how much do
prospects share, and which policies recover the gap at a fixed budget?

For each "dataset/task:frontier_name" given, it reads outputs/<dataset>/<task>/frontier_<name>.json and prints:
    lists     call lists in the file
    shared    mean share of listed entities that two or more prospects point to
    cost/N    mean lookups per prospect for full information
    zero/full mean AUROC with no lookups / with every lookup
    then, for each budget in --budgets, each policy's recovered share of the gap:
              (mean policy - mean zero) / (mean full - mean zero), over the lists where it ran at that budget

How to run (from the repo root):
    python scripts/explore/summarize_datasets.py rel-event/user-ignore:fix_lists100 rel-trial/study-outcome:learned60 \
        --budgets 0.25 1 --policies case_local breadth_then_share coverage oracle_greedy

Writes nothing; prints a markdown table (or JSON with --json).
"""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("frontiers", nargs="+")                       # dataset/task:name
parser.add_argument("--metric", default="auroc", choices=["auroc", "ap", "p_at_k"])
parser.add_argument("--budgets", type=float, nargs="+", default=[0.25, 1.0])
parser.add_argument("--policies", nargs="+", default=["random", "case_local", "coverage", "breadth_then_share", "oracle_greedy"])
parser.add_argument("--json", action="store_true")
args = parser.parse_args()

rows = []
for spec in args.frontiers:
    where, name = spec.split(":")
    d = json.loads((Path("outputs") / where / f"frontier_{name}.json").read_text())
    lists, size = d["lists"], d["args"]["size"]
    ok = [l for l in lists if l["zero"][args.metric] is not None and l["full"][args.metric] is not None]
    zero = np.mean([l["zero"][args.metric] for l in ok])
    full = np.mean([l["full"][args.metric] for l in ok])
    row = {"dataset": where, "lists": len(ok), "shared": float(np.mean([l["shared"] for l in ok])),
           "cost_per_prospect": float(np.mean([l["full_cost"] for l in ok])) / size,
           "zero": float(zero), "full": float(full), "recovered": {}}
    for b in args.budgets:
        for p in args.policies:
            vals, z, f = [], [], []
            for l in ok:
                r = [r for r in l["policies"].get(p, []) if r["budget"] == b and r[args.metric] is not None]
                if r:
                    vals.append(r[0][args.metric]); z.append(l["zero"][args.metric]); f.append(l["full"][args.metric])
            if len(vals) >= 5:
                row["recovered"][f"{p}@{b:g}"] = float((np.mean(vals) - np.mean(z)) / (np.mean(f) - np.mean(z)))
    rows.append(row)

if args.json:
    print(json.dumps(rows, indent=1))
else:
    cols = [f"{p}@{b:g}" for b in args.budgets for p in args.policies]
    print("| dataset | lists | shared | cost/N | zero | full | " + " | ".join(cols) + " |")
    print("|" + "---|" * (6 + len(cols)))
    for r in rows:
        cells = [f"{r['recovered'][c]:.2f}" if c in r["recovered"] else "-" for c in cols]
        print(f"| {r['dataset']} | {r['lists']} | {r['shared']:.0%} | {r['cost_per_prospect']:.1f} | "
              f"{r['zero']:.3f} | {r['full']:.3f} | " + " | ".join(cells) + " |")
