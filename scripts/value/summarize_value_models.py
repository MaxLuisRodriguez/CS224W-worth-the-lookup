"""One table of every trained lookup-value model's validation results (from train_value.py).

Rows are model kinds, columns are targets; each cell shows Spearman vs the model's own target, Spearman vs
the realized batch value, and regret on its own target (share of the best candidate's value lost by taking
the model's favorite; 0 is perfect).

How to run (from the repo root):
    python scripts/value/summarize_value_models.py --dataset rel-event --task user-ignore --tag v2
"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="rel-event")
parser.add_argument("--task", default="user-ignore")
parser.add_argument("--tag", default="v2")
args = parser.parse_args()

d = Path("outputs") / args.dataset / args.task
res = {}
for f in sorted(d.glob("value_*.json")):
    r = json.loads(f.read_text())
    if "val" in r and r["args"].get("tag", "") == args.tag:
        res[(r["kind"], r["target"])] = r["val"]
kinds = [k for k in ["mlp", "sage", "gat", "transformer", "lgbm", "knn"] if any(k == a for a, _ in res)]
tgts = [t for t in ["batch", "single", "cutoff", "eig", "eig_cutoff"] if any(t == b for _, b in res)]
print(f"# {args.dataset}/{args.task} value models ({args.tag}): spearman vs own target / vs realized batch, regret\n")
print("| kind | " + " | ".join(tgts) + " |")
print("|" + "---|" * (len(tgts) + 1))
for k in kinds:
    cells = []
    for t in tgts:
        v = res.get((k, t))
        cells.append(f"{v['spearman_target']:.2f} / {v['spearman_batch']:.2f}, {v['regret']:.2f}" if v else "-")
    print(f"| {k} | " + " | ".join(cells) + " |")
