"""Paired policy comparisons from a frontier file, budget by budget.

Question it answers: at each budget, which lookup policies rank the call list best, and is each one's lead
over a reference policy larger than the noise across call lists?

Every policy in a frontier file ran on the SAME sampled call lists (run_frontier.py), so policies are compared
list by list ("paired"): for each list, policy minus reference, then the mean of those differences with a
95% bootstrap interval over lists. An interval that excludes 0 means the difference is unlikely to be luck
in which lists were drawn. (It does not cover other sources of noise, such as the training seed.)

Columns, per budget:
    mean      the policy's average metric over the lists
    recovered the share of the zero-to-full gap the policy closes: (policy - zero) / (full - zero), from
              the averages (1 = as good as full information, 0 = no better than no lookups)
    vs <ref>  mean paired difference to the reference policy and its 95% interval; * marks intervals
              that exclude 0
    wins      share of lists where the policy beats the reference (ties count half)

How to run (from the repo root):
    python scripts/retrieval/compare_policies.py --dataset rel-event --task user-ignore --name learned50 --ref breadth_then_share
    python scripts/retrieval/compare_policies.py ... --ref case_local breadth_then_share --metric p_at_k

Reads outputs/<dataset>/<task>/frontier_<name>.json. Prints markdown tables; with --json, also writes the
numbers to outputs/<dataset>/<task>/compare_<name>_<metric>.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from wtl.metrics import bootstrap_ci

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="rel-event")
parser.add_argument("--task", default="user-ignore")
parser.add_argument("--name", default="lists100")
parser.add_argument("--metric", default="auroc", choices=["auroc", "ap", "p_at_k"])
parser.add_argument("--ref", nargs="+", default=["case_local"])        # reference policies
parser.add_argument("--policies", nargs="*", default=None)             # default: every policy in the file
parser.add_argument("--json", action="store_true")
args = parser.parse_args()

path = Path("outputs") / args.dataset / args.task / f"frontier_{args.name}.json"
lists = json.loads(path.read_text())["lists"]
policies = args.policies or list(lists[0]["policies"])
budgets = sorted({r["budget"] for rec in lists for recs in rec["policies"].values() for r in recs})


def at(rec, policy, b):
    """The policy's metric on one list at budget b, or None if it has no record there (or it is undefined)."""
    for r in rec["policies"].get(policy, []):
        if r["budget"] == b:
            return r[args.metric]
    return None


out = {"file": str(path), "metric": args.metric, "budgets": {}}
print(f"# {args.dataset}/{args.task}, frontier_{args.name}, {args.metric}, {len(lists)} lists\n")
for b in budgets:
    # Only lists where every compared policy and every reference has a value at this budget, so all rows of
    # the table average over the same lists.
    names = [p for p in policies if any(at(rec, p, b) is not None for rec in lists)]
    keep = [rec for rec in lists if all(at(rec, p, b) is not None for p in names + args.ref)
            and rec["zero"][args.metric] is not None and rec["full"][args.metric] is not None]
    if len(keep) < 5:
        continue
    zero = np.mean([rec["zero"][args.metric] for rec in keep])
    full = np.mean([rec["full"][args.metric] for rec in keep])
    rows = []
    for p in names:
        v = np.array([at(rec, p, b) for rec in keep])
        row = {"policy": p, "mean": float(v.mean()), "recovered": float((v.mean() - zero) / (full - zero))}
        for ref in args.ref:
            d = v - np.array([at(rec, ref, b) for rec in keep])
            lo, hi = bootstrap_ci(d)
            row[ref] = {"diff": float(d.mean()), "lo": lo, "hi": hi,
                        "wins": float(((d > 0) + 0.5 * (d == 0)).mean())}
        rows.append(row)
    rows.sort(key=lambda r: -r["mean"])
    out["budgets"][str(b)] = {"lists": len(keep), "zero": float(zero), "full": float(full), "rows": rows}

    print(f"## budget {b} lookups per prospect ({len(keep)} lists; zero {zero:.3f}, full {full:.3f})\n")
    head = "| policy | mean | recovered | " + " | ".join(f"vs {r} [95% CI] | wins" for r in args.ref) + " |"
    print(head)
    print("|" + "---|" * (3 + 2 * len(args.ref)))
    for r in rows:
        cells = []
        for ref in args.ref:
            c = r[ref]
            star = "*" if (c["lo"] > 0 or c["hi"] < 0) else ""
            cells.append(f"{c['diff']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]{star} | {c['wins']:.2f}")
        print(f"| {r['policy']} | {r['mean']:.4f} | {r['recovered']:.2f} | " + " | ".join(cells) + " |")
    print()

if args.json:
    dest = path.parent / f"compare_{args.name}_{args.metric}.json"
    dest.write_text(json.dumps(out, indent=1))
    print("saved", dest)
