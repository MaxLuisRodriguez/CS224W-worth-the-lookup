"""Step 2: train lookup-value models on the data from gen_value_data.py.

For every combination of model kind (mlp, sage, gat, transformer, lgbm) and target (batch, single, cutoff),
train a model that predicts a lookup's value from label-free features, and check it on held-out call lists:
  spearman: how well its ORDER of candidate lookups matches the true order (1 = perfect)
  regret:   how much true batch value is lost by taking its favorite candidate instead of the best one
            (0 = always picks the best; reported as a share of the best candidate's value)
The models are saved so scripts/retrieval/run_frontier.py can run them as policies (--value_models).

How to run:
    python scripts/value/train_value.py --dataset rel-event --task user-ignore --data train
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from wtl.calibration import Platt
from wtl.value import (ACTION_AGG, PROSPECT_FEATS, ValueNet, ablate_state, action_feature_names, state_loss)
from wtl.value import state_targets as _state_targets

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="rel-f1")
parser.add_argument("--task", default="driver-top3")
parser.add_argument("--data", nargs="+", default=["train"])          # value_data_<name>.pt files to combine
parser.add_argument("--kinds", nargs="+", default=["mlp", "sage", "gat", "transformer", "lgbm", "knn"])
parser.add_argument("--targets", nargs="+", default=["batch", "single", "cutoff", "eig", "eig_cutoff"])
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--tag", default="")
# How targets are put on a common scale across states: "scaled" (v1, v2: divide by the mean size) or
# "standardized" (v3: z-score within each state; see wtl.value.state_loss).
parser.add_argument("--loss", default="scaled", choices=["scaled", "standardized"])
# Graph ablation of the value model's inputs (wtl.value.ablate_state): "reach" drops how many prospects a lookup
# informs; "blind" drops everything derived from the lookup->prospect links; "nocutoff" drops where each prospect
# sits relative to the call cutoff. Saved in the model's JSON, so the policy applies the same
# ablation when it runs.
parser.add_argument("--ablate", default="none", choices=["none", "reach", "blind", "nocutoff", "nosize"])
# A Platt calibrator (scripts/scorer/fit_calibration.py) for the "eigcal" target; file name relative to outputs/<d>/<t>/.
parser.add_argument("--calibrator", default="")
args = parser.parse_args()

torch.manual_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out_dir = Path("outputs") / args.dataset / args.task
CALIB = Platt.load(out_dir / args.calibrator) if args.calibrator else None


def state_targets(s, kind):
    """Targets for one state; the calibrated kinds use the calibrator given on the command line."""
    return _state_targets(s, kind, calib=CALIB)


states, tables = [], None
for name in args.data:
    d = torch.load(out_dir / f"value_data_{name}.pt", weights_only=False)
    states += [ablate_state(s, args.ablate) for s in d["states"]]
    tables = d["tables"]
# Hold out every fifth call list (by list id), so validation situations come from unseen lists.
val = [s for s in states if s["list"] % 5 == 0]
train = [s for s in states if s["list"] % 5 != 0]
print(f"{len(train)} training states, {len(val)} validation states, {sum(len(s['cand']) for s in states)} scored lookups")
n_p, n_a = len(PROSPECT_FEATS), len(action_feature_names(tables))


def evaluate(pred_fn, kind_target):
    """Average Spearman (vs the training target and vs the realized batch value) and regret on validation states.

    Regret = share of the best candidate's value lost by taking the model's favorite instead, measured on the
    model's own target (regret) and on the realized batch value (regret_batch, label-noisy).
    """
    sp_t, sp_b, reg_t, reg_b = [], [], [], []
    for s in val:
        y_b = state_targets(s, "batch")
        y_t = state_targets(s, kind_target)
        pr = pred_fn(s)
        if len(pr) < 3 or np.allclose(y_b, y_b[0]) or np.allclose(y_t, y_t[0]):
            continue
        sp_t.append(spearmanr(pr, y_t).statistic)
        sp_b.append(spearmanr(pr, y_b).statistic)
        top = int(np.argmax(pr))
        reg_t.append((y_t.max() - y_t[top]) / max(abs(y_t.max()), 1e-9))
        reg_b.append((y_b.max() - y_b[top]) / max(abs(y_b.max()), 1e-9))
    return (float(np.nanmean(sp_t)), float(np.nanmean(sp_b)), float(np.nanmean(reg_t)), float(np.nanmean(reg_b)))


def norm_target(v: np.ndarray) -> np.ndarray:
    """Put one state's target values on a common scale for the tree and kNN models (see --loss)."""
    if args.loss == "standardized":
        return (v - v.mean()) / max(v.std(), 1e-8)
    return v / max(np.abs(v).mean(), 1e-9)


results = {}
for target in args.targets:
    for kind in args.kinds:
        stem = f"value_{kind}_{target}" + (f"_{args.tag}" if args.tag else "")
        if kind == "knn":
            # ACO-style nonparametric baseline (Valancius et al., 2024, adapted to lookups): a candidate's
            # value is the average true value of the most similar candidates seen in training situations.
            import pickle
            from sklearn.neighbors import KNeighborsRegressor
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            X = np.concatenate([s["A"][s["cand"]].numpy() for s in train])
            y = np.concatenate([norm_target(state_targets(s, target)) for s in train])
            model = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=25, weights="distance"))
            model.fit(X, y)
            (out_dir / f"{stem}.pkl").write_bytes(pickle.dumps(model))
            pred_fn = lambda s, model=model: model.predict(s["A"][s["cand"]].numpy())
        elif kind == "lgbm":
            import lightgbm as lgb
            # Rows = scored candidates; target scaled per state so every state counts about equally.
            X = np.concatenate([s["A"][s["cand"]].numpy() for s in train])
            y = np.concatenate([norm_target(state_targets(s, target)) for s in train])
            model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, verbose=-1)
            model.fit(X, y)
            model.booster_.save_model(str(out_dir / f"{stem}.txt"))
            pred_fn = lambda s: model.predict(s["A"][s["cand"]].numpy())
        else:
            net = ValueNet(n_p, n_a, kind=kind).to(device)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            for epoch in range(args.epochs):
                net.train()
                order = np.random.default_rng(args.seed + epoch).permutation(len(train))
                total = 0.0
                for j in order:
                    s = train[j]
                    pred = net(s["P"].to(device), s["H"].float().to(device), s["A"].to(device), s["edges"].to(device))
                    y = torch.tensor(state_targets(s, target), device=device)
                    loss = state_loss(pred[s["cand"].to(device)], y, standardize=args.loss == "standardized")
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total += loss.item()
                if epoch % 10 == 9:
                    print(f"  {kind}/{target} epoch {epoch + 1}: loss {total / len(train):.4f}", flush=True)
            torch.save(net.state_dict(), out_dir / f"{stem}.pt")
            net.eval()

            def pred_fn(s, net=net):
                with torch.no_grad():
                    v = net(s["P"].to(device), s["H"].float().to(device), s["A"].to(device), s["edges"].to(device))
                return v[s["cand"].to(device)].cpu().numpy()
        sp_t, sp_b, reg, reg_b = evaluate(pred_fn, target)
        results[stem] = {"kind": kind, "target": target, "spearman_target": sp_t, "spearman_batch": sp_b,
                         "regret": reg, "regret_batch": reg_b}
        (out_dir / f"{stem}.json").write_text(json.dumps({"args": vars(args), "kind": kind, "target": target,
                                                          "tables": tables, "val": results[stem]}, indent=1))
        print(f"{stem}: spearman vs target {sp_t:.3f}, vs batch value {sp_b:.3f}, regret {reg:.3f} "
              f"(on batch value {reg_b:.3f})", flush=True)
# Calibrated runs keep their own summary, so they never overwrite the uncalibrated run's record of the same tag.
summary = f"value_summary{('_' + args.tag) if args.tag else ''}{'_cal' if args.calibrator else ''}.json"
(out_dir / summary).write_text(json.dumps(results, indent=1))
