"""What can be ranked with NO lookups if row counts are known for free?

If an agent can see how many rows each pull would return, the fair zero-lookup floor is a model that uses those
counts, not the zero-lookup scorer alone. This fits three such models on TRAINING-day call lists and scores them on
the same list seeds as the frontiers:
    counts      logistic regression on log(1 + rows) per pullable table (no scorer)
    counts_gnn  the same plus the scorer's zero-lookup logit
    lgbm        LightGBM on the same inputs as counts_gnn

How to run:
    python scripts/retrieval/count_baseline.py --dataset rel-hm --task user-churn --split val --first_list 1200 --lists 50 --name d_val

Writes outputs/<dataset>/<task>/counts_<name>.json: per list seed, AUROC / AP / P@K of each model and of the
zero-lookup scorer. Labels of evaluation lists are used only to score.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from wtl.lookup import CallList, sample_call_list
from wtl.metrics import list_metrics
from wtl.runs import load_run

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--task", required=True)
parser.add_argument("--run", default="rdl_full_drop_ep20_seed0")
parser.add_argument("--split", default="val", choices=["val", "test"])
parser.add_argument("--first_list", type=int, default=0)
parser.add_argument("--lists", type=int, default=50)
parser.add_argument("--size", type=int, default=128)
parser.add_argument("--train_lists", type=int, default=100)       # training-day lists to fit on (seeds 300000+)
parser.add_argument("--name", required=True)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
task, data, model = load_run(args.dataset, args.task, args.run, device)
entity = task.entity_table
# Every table with a foreign key into the prospects' table, in a fixed order (the same for all lists).
tables = sorted({s for s, _, d in data.edge_types if d == entity and s != entity})


def features(split: str, seed: int):
    """One list's inputs: log(1 + rows) per table, the zero-lookup logit, and the labels."""
    batch, _, _ = sample_call_list(data, task, split, args.size, seed)
    cl = CallList(batch.to(device), entity)
    counts = np.zeros((cl.n, len(tables)))
    for t, own in cl.owner.items():
        if t in tables:
            counts[:, tables.index(t)] = torch.bincount(own.cpu(), minlength=cl.n).numpy()
    p = np.clip(cl.scores(model).cpu().numpy(), 1e-6, 1 - 1e-6)
    return np.log1p(counts), np.log(p / (1 - p)), cl.y.cpu().numpy().astype(int)


train = [features("train", 300_000 + k) for k in range(args.train_lists)]
C = np.concatenate([c for c, _, _ in train])
G = np.concatenate([np.column_stack([c, z]) for c, z, _ in train])
y = np.concatenate([t for _, _, t in train])
counts = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(C, y)
counts_gnn = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(G, y)
lgbm = lgb.train({"objective": "binary", "verbosity": -1, "learning_rate": 0.05, "num_leaves": 15,
                  "min_data_in_leaf": 50, "seed": 0, "num_threads": 3}, lgb.Dataset(G, y), num_boost_round=200)

out = {"args": vars(args), "tables": tables, "train_rows": int(len(y)), "train_positive_rate": float(y.mean()),
       "coef_counts": counts[-1].coef_[0].tolist(), "lists": []}
for seed in range(args.first_list, args.first_list + args.lists):
    c, z, yy = features(args.split, seed)
    g = np.column_stack([c, z])
    out["lists"].append({"seed": seed, "zero": list_metrics(yy, 1 / (1 + np.exp(-z))),
                         "counts": list_metrics(yy, counts.predict_proba(c)[:, 1]),
                         "counts_gnn": list_metrics(yy, counts_gnn.predict_proba(g)[:, 1]),
                         "lgbm": list_metrics(yy, lgbm.predict(g))})
path = Path("outputs") / args.dataset / args.task / f"counts_{args.name}.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, indent=1))
for m in ("zero", "counts", "counts_gnn", "lgbm"):
    v = [L[m]["auroc"] for L in out["lists"] if L[m]["auroc"] is not None]
    print(f"{m:10s} mean AUROC {np.mean(v):.3f} over {len(v)} lists", flush=True)
print("saved", path)
