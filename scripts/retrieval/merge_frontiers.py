"""Join frontier files written in parts (run_frontier.py --first_list) into one file.

Each part ran every policy on its own range of call lists, so joining keeps the paired design.

How to run (from the repo root):
    python scripts/retrieval/merge_frontiers.py --dataset rel-event --task user-ignore --out learned50 learned50_s0 learned50_s1

Writes outputs/<dataset>/<task>/frontier_<out>.json, with the lists sorted by seed (a seed found in two parts
is kept once, from the first part that has it).
"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="rel-event")
parser.add_argument("--task", default="user-ignore")
parser.add_argument("--out", required=True)
parser.add_argument("parts", nargs="+")
args = parser.parse_args()

d = Path("outputs") / args.dataset / args.task
merged, seen = None, {}
for name in args.parts:
    part = json.loads((d / f"frontier_{name}.json").read_text())
    merged = merged or {"args": dict(part["args"], name=args.out, parts=args.parts)}
    for rec in part["lists"]:
        seen.setdefault(rec["seed"], rec)
merged["lists"] = [seen[k] for k in sorted(seen)]
merged["args"]["lists"] = len(merged["lists"])
(d / f"frontier_{args.out}.json").write_text(json.dumps(merged, indent=1))
print(f"saved {d / f'frontier_{args.out}.json'}: {len(merged['lists'])} lists from {len(args.parts)} parts")
