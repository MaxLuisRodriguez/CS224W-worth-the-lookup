"""Fit a Platt calibrator for a trained scorer on validation call lists, and report calibration before and after.

Data: frontier_valscores.json (validation lists 950-969), which holds, for every prospect, its label and the scorer's
probability at three information levels: zero lookups, after random lookups at b = 0.25, and full information.
The calibrator is fitted on all three pooled, because the lookup policies compare probabilities across states.
Nothing from test days is used to fit it.

Writes outputs/<dataset>/<task>/calib_<run>.json: the Platt parameters (a, c), the number of fitting pairs, and the
ECE before and after on the validation states. With --report_test, also prints the test-day ECE before and after
(full information and zero lookups) from the test frontier's saved scores: a diagnostic only.

How to run:
    python scripts/scorer/fit_calibration.py --dataset rel-trial --task study-outcome --run rdl_full_drop_ep20_seed0
"""
import argparse
import json
from pathlib import Path

import numpy as np

from wtl.calibration import Platt, ece


def lists_of(d, t, name):
    base = Path("outputs") / d / t
    one = base / f"frontier_{name}.json"
    files = [one] if one.exists() and one.stat().st_size else sorted(
        p for p in base.glob(f"frontier_{name}_s*.json")
        if p.stem[len(f"frontier_{name}_s"):].isdigit() and p.stat().st_size)
    out, seen = [], set()
    for p in files:
        for L in json.loads(p.read_text())["lists"]:
            if L["seed"] not in seen:
                seen.add(L["seed"]); out.append(L)
    return out


def states(lists):
    """(label, probability, state name) triples: zero lookups, random lookups at b = 0.25, full information."""
    y, p, st = [], [], []
    for L in lists:
        P = L.get("prospects")
        if not P:
            continue
        rows = [("zero", P["zero_scores"]), ("full", P["full_scores"])]
        rec = next((r for r in L["policies"].get("random", []) if "scores" in r), None)
        if rec:
            rows.append(("random_b0.25", rec["scores"]))
        for name, s in rows:
            y += P["y"]; p += s; st += [name] * len(s)
    return np.array(y, dtype=float), np.array(p, dtype=float), np.array(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--val_frontier", default="valscores")
    ap.add_argument("--report_test", default="", help="test frontier name, e.g. test_rel-trial (diagnostic only)")
    args = ap.parse_args()
    y, p, st = states(lists_of(args.dataset, args.task, args.val_frontier))
    g = Platt.fit(p, y)
    report = {"n": int(len(y)), "validation": {}}
    for name in ["all"] + sorted(set(st)):
        m = np.ones(len(y), bool) if name == "all" else st == name
        report["validation"][name] = {"ece_before": ece(y[m], p[m]), "ece_after": ece(y[m], g(p[m])),
                                      "mean_p_before": float(p[m].mean()), "mean_p_after": float(g(p[m]).mean()),
                                      "positive_rate": float(y[m].mean())}
    out = Path("outputs") / args.dataset / args.task / f"calib_{args.run}.json"
    out.write_text(json.dumps({**g.to_dict(), "run": args.run, "fitted_on": f"frontier_{args.val_frontier}",
                               **report}, indent=1))
    v = report["validation"]["all"]
    print(f"{args.dataset}: a={g.a:.3f} c={g.c:+.3f} n={len(y)} | validation ECE {v['ece_before']:.3f} -> "
          f"{v['ece_after']:.3f} (mean p {v['mean_p_before']:.3f} -> {v['mean_p_after']:.3f}, "
          f"positives {v['positive_rate']:.3f})")
    if args.report_test:
        ty, tp, tst = states(lists_of(args.dataset, args.task, args.report_test))
        for name in ("full", "zero"):
            m = tst == name
            print(f"  test {name:4s}: ECE {ece(ty[m], tp[m]):.3f} -> {ece(ty[m], g(tp[m])):.3f} "
                  f"(mean p {tp[m].mean():.3f} -> {g(tp[m]).mean():.3f}, positives {ty[m].mean():.3f})")


if __name__ == "__main__":
    main()
