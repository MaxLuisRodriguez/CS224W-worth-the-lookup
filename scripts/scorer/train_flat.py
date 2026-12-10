"""Train a graph-free scorer (LightGBM on flattened neighborhoods) and compare it with a GNN on the same rows.

What this answers:
    Is the GNN's advantage due to the graph's wiring, or would any model given the same retrieved rows do as
    well? wtl.flat.FlatEncoder summarizes the rows that can reach each target (per table and hop: counts, mean
    values, category counts, mean age) without saying which row is attached to which. LightGBM learns from
    those summaries. Both models are then scored on the SAME sampled batches with the SAME revealed rows, at
    several reveal levels p, so their difference is paired.

Training mirrors the GNN's random-reveal regime: every training batch is featurized fully revealed and under
--draws random reveal levels p ~ U(0, 1), so the flat model sees partial neighborhoods too.

How to run (from the repo root):
    python scripts/scorer/train_flat.py --dataset rel-event --task user-ignore --drop_cols users.joinedAt \
        --compare_run rdl_full_drop_ep20_seed0_fix --seed 0 --tag fix

Writes outputs/<dataset>/<task>/flat_lgbm_<tag>_seed<seed>.json (settings, per-level metrics for both models,
the paired call-list AUROC difference with a 95% bootstrap interval, top features) and .txt (the model).
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.seed import seed_everything

from wtl.data import make_loader
from wtl.flat import FlatEncoder
from wtl.metrics import bootstrap_ci, call_list_metrics
from wtl.model import RDLModel
from wtl.reveal import random_reveal
from wtl.runs import graph_for, model_kwargs, run_settings


def featurize(loader, encoder, entity, draws: int, rng, max_batches: int = 0):
    """Features and labels for every target, fully revealed plus `draws` random reveal levels per batch."""
    xs, ys, groups = [], [], []
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        y = batch[entity].y.numpy()
        for d in range(draws + 1):
            p = 1.0 if d == 0 else float(rng.uniform())
            revealed = None if p >= 1.0 else random_reveal(batch, entity, p)
            xs.append(encoder(batch, revealed))
            ys.append(y)
            groups.append(np.full(len(y), i))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(groups)


def per_list_auroc(y, s, lists):
    """AUROC on each list (None when a list has only one class)."""
    out = []
    for idx in lists:
        yy = y[idx]
        out.append(roc_auc_score(yy, s[idx]) if 0 < yy.sum() < len(yy) else None)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="rel-f1")
    parser.add_argument("--task", default="driver-top3")
    parser.add_argument("--drop_cols", nargs="*", default=[])
    # The GNN run to compare with, scored on the same batches (must use the same --drop_cols).
    parser.add_argument("--compare_run", default="")
    parser.add_argument("--draws", type=int, default=4, help="random reveal levels per training batch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval_p", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.25, 0.0])
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--max_rounds", type=int, default=3000)
    # Cap on training batches for datasets with millions of training targets (0 = all). With a cap the batches
    # are drawn in random order (seeded), like the GNN's --max_steps training.
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    start = time.time()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = Path("outputs") / args.dataset / args.task
    task, data, col_stats = graph_for(args.dataset, args.task, args.drop_cols)
    entity = task.entity_table
    encoder = FlatEncoder(data, col_stats, entity)
    print(f"{len(encoder.names)} flat features", flush=True)

    # Training features. The last 10% of training batches (the latest prediction dates) are held out for
    # early stopping, so validation is never used to fit or tune the model.
    train_loader, _ = make_loader(data, task, "train", batch_size=args.batch_size, shuffle=bool(args.max_batches))
    X, y, g = featurize(train_loader, encoder, entity, args.draws, rng, args.max_batches)
    cut = np.quantile(g, 0.9)
    fit, hold = g < cut, g >= cut
    print(f"training rows {fit.sum()}, early-stopping rows {hold.sum()} | {(time.time() - start) / 60:.1f} min",
          flush=True)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=args.seed, verbose=-1)
    booster = lgb.train(params, lgb.Dataset(X[fit], y[fit], feature_name=[f"f{i}" for i in range(X.shape[1])]),
                        num_boost_round=args.max_rounds,
                        valid_sets=[lgb.Dataset(X[hold], y[hold])],
                        callbacks=[lgb.early_stopping(50, verbose=False)])

    # The GNN to compare with, built on the same graph (so the graph is loaded once).
    gnn = None
    if args.compare_run:
        cfg = run_settings(args.dataset, args.task, args.compare_run)
        assert sorted(cfg.get("drop_cols") or []) == sorted(args.drop_cols), "use the GNN run's --drop_cols"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gnn = RDLModel(data, col_stats, **model_kwargs(cfg)).to(device)
        gnn.load_state_dict(torch.load(out_dir / f"{args.compare_run}.pt", map_location=device))
        gnn.eval()
        hide = cfg.get("hide", "drop")

    val_loader, val_table = make_loader(data, task, "val", batch_size=args.batch_size)
    y_val = val_table.df[task.target_col].astype(int).to_numpy()
    n = len(y_val)
    size = min(128, n)
    list_rng = np.random.default_rng(0)                 # the same 200 random lists for both models
    lists = [list_rng.choice(n, size, replace=False) for _ in range(200)]

    results = {"args": vars(args), "num_features": len(encoder.names), "best_iteration": booster.best_iteration,
               "val": {}}
    for p in args.eval_p:
        torch.manual_seed(1234)
        flat_s, gnn_s = [], []
        with torch.no_grad():
            for batch in val_loader:
                revealed = None if p >= 1.0 else random_reveal(batch, entity, p)
                flat_s.append(booster.predict(encoder(batch, revealed), num_iteration=booster.best_iteration))
                if gnn is not None:
                    b = batch.to(next(gnn.parameters()).device)
                    rv = None if revealed is None else {k: v.to(b[entity].seed_time.device) for k, v in revealed.items()}
                    gnn_s.append(torch.sigmoid(gnn(b, entity, revealed=rv, hide=hide)).cpu().numpy())
        flat_s = np.concatenate(flat_s)
        entry = {"flat": {"roc_auc": task.evaluate(flat_s, val_table)["roc_auc"],
                          **call_list_metrics(y_val, flat_s, list_size=size)}}
        line = f"p={p:.2f} flat AUROC {entry['flat']['roc_auc']:.4f}"
        if gnn is not None:
            gnn_s = np.concatenate(gnn_s)
            entry["gnn"] = {"roc_auc": task.evaluate(gnn_s, val_table)["roc_auc"],
                            **call_list_metrics(y_val, gnn_s, list_size=size)}
            a, b = per_list_auroc(y_val, gnn_s, lists), per_list_auroc(y_val, flat_s, lists)
            d = [u - v for u, v in zip(a, b) if u is not None and v is not None]
            lo, hi = bootstrap_ci(d)
            entry["gnn_minus_flat_list_auroc"] = {"mean": float(np.mean(d)), "ci": [lo, hi], "lists": len(d)}
            line += f" | GNN {entry['gnn']['roc_auc']:.4f} | GNN-flat per list {np.mean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]"
        results["val"][str(p)] = entry
        print(line, flush=True)

    gain = booster.feature_importance("gain")
    top = np.argsort(gain)[::-1][:30]
    results["top_features"] = [[encoder.names[i], float(gain[i])] for i in top]
    results["minutes"] = (time.time() - start) / 60
    stem = f"flat_lgbm{'_' + args.tag if args.tag else ''}_seed{args.seed}"
    (out_dir / f"{stem}.json").write_text(json.dumps(results, indent=2))
    booster.save_model(str(out_dir / f"{stem}.txt"))
    print("saved", out_dir / f"{stem}.json", flush=True)


if __name__ == "__main__":
    main()
