"""Is there a learnable signal in the lookup-value data? Checks before blaming the models.

For each saved state (gen_value_data.py), it compares the true batch value of the scored candidate lookups
with simple label-free rules and with chance:
    spearman(feature)  within-state rank agreement between one lookup feature and the true value, averaged
    regret(rule)       share of the best candidate's value lost by picking the rule's favorite candidate
    best possible      0 regret; "random pick" is the chance level
It also reports how spread out the values are (share of candidates with a clearly positive value, and how
much of the total the top candidate holds), split by spend level, since a target that is mostly noise
cannot be learned.

How to run (from the repo root):
    python scripts/value/diagnose_value_data.py --dataset rel-trial --task study-outcome --data train train_b0 train_b1
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from wtl.value import action_feature_names, state_targets

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="rel-event")
parser.add_argument("--task", default="user-ignore")
parser.add_argument("--data", nargs="+", default=["train"])
parser.add_argument("--target", default="batch")
args = parser.parse_args()

out_dir = Path("outputs") / args.dataset / args.task
states, tables = [], None
for name in args.data:
    d = torch.load(out_dir / f"value_data_{name}.pt", weights_only=False)
    states += d["states"]
    tables = d["tables"]
names = action_feature_names(tables)
print(f"{len(states)} states from {len({s['list'] for s in states})} lists")

sp = {n: [] for n in names}
regret = {n: [] for n in names}
regret["random pick"], pos_share, top_share = [], [], []
by_stop = {}
for s in states:
    y = state_targets(s, args.target)
    A = s["A"][s["cand"]].numpy()
    if len(y) < 3 or np.allclose(y, y[0]):
        continue
    best = y.max()
    scale = max(abs(best), 1e-9)
    regret["random pick"].append((best - y.mean()) / scale)
    for j, n in enumerate(names):
        if np.allclose(A[:, j], A[0, j]):
            continue
        sp[n].append(spearmanr(A[:, j], y).statistic)
        regret[n].append((best - y[int(np.argmax(A[:, j]))]) / scale)
    thr = 0.01 * np.abs(y).max()
    pos_share.append((y > thr).mean())
    top_share.append(best / max(y[y > 0].sum(), 1e-9))
    by_stop.setdefault(s["stop"], []).append((y.mean(), y.std(), best))

print("\nwithin-state signal of single lookup features (higher feature = predicted more valuable):")
print(f"{'feature':28s} {'spearman':>9s} {'regret':>7s} {'states':>7s}")
for n in names:
    if sp[n]:
        print(f"{n:28s} {np.nanmean(sp[n]):+9.3f} {np.mean(regret[n]):7.3f} {len(sp[n]):7d}")
print(f"{'random pick':28s} {'':9s} {np.mean(regret['random pick']):7.3f}")
print(f"\nshare of candidates with clearly positive value: {np.mean(pos_share):.2f}; "
      f"best candidate's share of all positive value: {np.mean(top_share):.2f}")
print("\nby spend level (lookups per prospect): mean value, spread across candidates, best value")
for stop in sorted(by_stop):
    v = np.array(by_stop[stop])
    print(f"  {stop:5.3f}: mean {v[:, 0].mean():+.4f}  std {v[:, 1].mean():.4f}  best {v[:, 2].mean():+.4f}  ({len(v)} states)")
