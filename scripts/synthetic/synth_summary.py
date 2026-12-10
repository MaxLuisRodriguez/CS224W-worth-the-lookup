"""Summarize the synthetic grid (scripts/synthetic/synth_grid.py): when does graph structure help the scorer and the policy?

Reads, per cell, outputs/<cell>/user-label/flat_lgbm_seed0.json (GNN vs graph-free scorer, paired on 200 random
validation lists) and frontier_grid.json (policies on the same validation call lists, with and without shared
entities, and the graph-free scorer on the same fetched rows). Every difference is paired over lists, with a 95%
percentile-bootstrap interval (2,000 resamples, seed 0); * marks intervals that exclude 0.

How to run (from the repo root, PYTHONPATH=src):
    python scripts/synthetic/synth_summary.py
Writes outputs/synth/summary.json, outputs/synth/SUMMARY.md and outputs/synth/synth_grid.{png,pdf}.
"""
import json
from pathlib import Path

import numpy as np

from wtl.metrics import bootstrap_ci

SHARING = ("none", "mid", "high")
WIRING = ("0", "1")
TASK = "user-label"
HEUR = ["random", "case_local", "uncertainty", "coverage", "breadth_then_share"]
LEARNED = ["learned_sage_eig_v3", "learned_mlp_eig_v3", "learned_sage_eig_v3blind"]
FLAT = "flat_flat_lgbm_seed0"
BUDGETS = [0.25, 0.5, 1.0, 2.0, 4.0]
OUT = Path("outputs") / "synth"


def at(rec, policy, b, metric="auroc"):
    for r in rec["policies"].get(policy, []):
        if r["budget"] == b:
            return r[metric]
    return None


def diff(a, b):
    """Mean of a - b over lists, its 95% bootstrap interval and the number of lists."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    lo, hi = bootstrap_ci(d)
    return {"mean": float(d.mean()), "lo": lo, "hi": hi, "n": int(len(d))}


def fmt(c):
    if c is None:
        return "n/a"
    star = "*" if (c["lo"] > 0 or c["hi"] < 0) else ""
    return f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]{star}"


def cell_summary(cell):
    d = Path("outputs") / cell / TASK
    out = {"cell": cell}
    flat = d / "flat_lgbm_seed0.json"
    if flat.exists():
        f = json.loads(flat.read_text())
        out["scorer"] = {p: {"gnn_minus_flat": v["gnn_minus_flat_list_auroc"],
                             "gnn_auroc": v["gnn"]["roc_auc"], "flat_auroc": v["flat"]["roc_auc"]}
                         for p, v in f["val"].items()}
    # Seed robustness (synth_grid.py --extra_seeds): the scorer comparison for every seed, and every seed of both
    # value kinds on one more set of call lists.
    seeds = sorted(int(f.stem.split("seed")[-1]) for f in d.glob("flat_lgbm_seed*.json"))
    if len(seeds) > 1:
        per = {}
        for sd in seeds:
            v = json.loads((d / f"flat_lgbm_seed{sd}.json").read_text())["val"]
            per[sd] = {p: v[p]["gnn_minus_flat_list_auroc"] for p in v}
        out["scorer_seeds"] = per
    fs = d / "frontier_seeds.json"
    if fs.exists():
        sl = [r for r in json.loads(fs.read_text())["lists"] if r["zero"]["auroc"] is not None]
        tags = sorted({p.split("_eig_")[1] for r in sl for p in r["policies"] if p.startswith("learned_sage_eig_")})
        out["value_seeds"] = {"lists": len(sl), "tags": tags, "budgets": {}}
        for bud in BUDGETS:
            pols = HEUR + [f"learned_{k}_eig_{t}" for k in ("sage", "mlp") for t in tags]
            keep = [r for r in sl if all(at(r, p, bud) is not None for p in pols)]
            if len(keep) < 5:
                continue
            v = {p: np.array([at(r, p, bud) for r in keep]) for p in pols}
            best = max(HEUR, key=lambda p: v[p].mean())
            out["value_seeds"]["budgets"][str(bud)] = {
                "best_heuristic": best,
                "sage_vs_mlp": {t: diff(v[f"learned_sage_eig_{t}"], v[f"learned_mlp_eig_{t}"]) for t in tags},
                "sage_vs_best": {t: diff(v[f"learned_sage_eig_{t}"], v[best]) for t in tags},
                "mlp_vs_best": {t: diff(v[f"learned_mlp_eig_{t}"], v[best]) for t in tags}}
    fr = d / "frontier_grid.json"
    if not fr.exists():
        return out
    lists = json.loads(fr.read_text())["lists"]
    lists = [r for r in lists if r["zero"]["auroc"] is not None and r["full"]["auroc"] is not None]
    out["lists"] = len(lists)
    out["shared"] = float(np.mean([r["shared"] for r in lists]))
    out["full_cost_per_prospect"] = float(np.mean([r["full_cost"] for r in lists]) / 128)
    out["full_cost_noshare_per_prospect"] = float(np.mean([r.get("full_cost_noshare", np.nan) for r in lists]) / 128)
    out["zero"] = float(np.mean([r["zero"]["auroc"] for r in lists]))
    out["full"] = float(np.mean([r["full"]["auroc"] for r in lists]))
    # GNN vs graph-free scorer on the call lists themselves, with everything fetched.
    out["scorer_lists_full"] = diff([r["full"]["auroc"] for r in lists],
                                    [r["full_extra"][FLAT]["auroc"] for r in lists])
    out["scorer_lists_zero"] = diff([r["zero"]["auroc"] for r in lists],
                                    [r["zero_extra"][FLAT]["auroc"] for r in lists])
    out["budgets"] = {}
    for b in BUDGETS:
        names = HEUR + LEARNED
        both = names + [n + "@noshare" for n in names]
        keep = [r for r in lists if all(at(r, p, b) is not None for p in both)]
        if len(keep) < 5:
            continue
        v = {p: np.array([at(r, p, b) for r in keep]) for p in both}
        best = max(HEUR, key=lambda p: v[p].mean())
        best_ns = max(HEUR, key=lambda p: v[p + "@noshare"].mean())
        e = {"lists": len(keep), "means": {p: float(x.mean()) for p, x in v.items()},
             "best_heuristic": best, "best_heuristic_noshare": best_ns,
             "sage_vs_best": diff(v["learned_sage_eig_v3"], v[best]),
             "mlp_vs_best": diff(v["learned_mlp_eig_v3"], v[best]),
             "sage_vs_mlp": diff(v["learned_sage_eig_v3"], v["learned_mlp_eig_v3"]),
             "sage_vs_blind": diff(v["learned_sage_eig_v3"], v["learned_sage_eig_v3blind"]),
             "sage_vs_best_noshare": diff(v["learned_sage_eig_v3@noshare"], v[best_ns + "@noshare"]),
             "share_minus_noshare": {p: diff(v[p], v[p + "@noshare"]) for p in names}}
        # The graph-free scorer on the rows the learned policy fetched (paired with the GNN on the same rows).
        fl = [at(r, "learned_sage_eig_v3@" + FLAT, b) for r in keep]
        if all(x is not None for x in fl):
            e["gnn_vs_flat_same_rows_sage"] = diff(v["learned_sage_eig_v3"], fl)
        out["budgets"][str(b)] = e
    return out


def figure(rows):
    """Four panels, each by sharing level, one line per wiring setting. Sharing only pays once enrichments are
    bought (beyond about one pull per prospect), so the sharing panels use the largest budget, b=4; every budget
    is in SUMMARY.md."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    x = np.arange(len(SHARING))
    b = lambda c, key: c.get("budgets", {}).get(key, {})
    panels = [
        ("(a) Scorer: GNN - graph-free, full info", lambda c: c.get("scorer", {}).get("1.0", {}).get("gnn_minus_flat")),
        ("(b) Coverage: with - without sharing, b=4",
         lambda c: b(c, "4.0").get("share_minus_noshare", {}).get("coverage")),
        ("(c) Learned value: with - without sharing, b=4",
         lambda c: b(c, "4.0").get("share_minus_noshare", {}).get("learned_sage_eig_v3")),
        ("(d) Value model: SAGE - MLP (message passing), b=1", lambda c: b(c, "1.0").get("sage_vs_mlp")),
    ]
    for ax, (title, get) in zip(axes, panels):
        for k, w in enumerate(WIRING):
            ys, lo, hi = [], [], []
            for s in SHARING:
                c = get(rows.get(f"synth-s{s}-w{w}", {}))
                if c is None:
                    ys.append(np.nan), lo.append(0), hi.append(0)
                    continue
                m = c["mean"]
                lo_, hi_ = c["ci"] if "ci" in c else (c["lo"], c["hi"])
                ys.append(m), lo.append(m - lo_), hi.append(hi_ - m)
            ax.errorbar(x + (k - 0.5) * 0.15, ys, yerr=[lo, hi], fmt="o-" if w == "1" else "s--", capsize=3,
                        label="label uses wiring" if w == "1" else "label uses means only")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks(x, ["none", "mid", "high"])
        ax.set_xlabel("entity sharing within a list")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("AUROC difference [95% CI]")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"synth_grid.{ext}", dpi=150)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for s in SHARING:
        for w in WIRING:
            cell = f"synth-s{s}-w{w}"
            if (Path("outputs") / cell / TASK).exists():
                rows[cell] = cell_summary(cell)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    L = ["# Synthetic grid: when does graph structure matter?", "",
         "Validation call lists of 128 prospects; AUROC per list; paired differences with 95% bootstrap intervals",
         "(2,000 resamples over lists); * = interval excludes 0. Scorer rows: 200 random validation lists",
         "(train_flat.py). Policy rows: the frontier's call lists (all from the single validation day, so lists",
         "share prospects and intervals are somewhat narrow). One seed (0) per model.", "",
         "## Cells", "",
         "| cell | shared entities | full cost / prospect (no-share) | lists | zero | full |", "|---|---|---|---|---|---|"]
    for cell, c in rows.items():
        if "shared" in c:
            L.append(f"| {cell} | {c['shared']:.0%} | {c['full_cost_per_prospect']:.1f} "
                     f"({c['full_cost_noshare_per_prospect']:.1f}) | {c['lists']} | {c['zero']:.3f} | {c['full']:.3f} |")
    L += ["", "## Scorer: GNN minus graph-free LightGBM on the same rows", "",
          "| cell | GNN AUROC (p=1) | flat AUROC (p=1) | GNN - flat, p=1 | p=0.5 | p=0.25 | p=0 |",
          "|---|---|---|---|---|---|---|"]
    for cell, c in rows.items():
        sc = c.get("scorer")
        if not sc:
            continue
        g = lambda p: sc.get(p, {}).get("gnn_minus_flat")
        cells = [fmt({"mean": g(p)["mean"], "lo": g(p)["ci"][0], "hi": g(p)["ci"][1]}) if g(p) else "n/a"
                 for p in ("1.0", "0.5", "0.25", "0.0")]
        L.append(f"| {cell} | {sc['1.0']['gnn_auroc']:.3f} | {sc['1.0']['flat_auroc']:.3f} | " + " | ".join(cells) + " |")
    L += ["", "On the frontier's call lists (same sampled subgraphs):", "",
          "| cell | GNN - flat, full info | GNN - flat, zero lookups | GNN - flat on the learned policy's rows, b=0.25 |",
          "|---|---|---|---|"]
    for cell, c in rows.items():
        if "scorer_lists_full" in c:
            sr = c["budgets"].get("0.25", {}).get("gnn_vs_flat_same_rows_sage")
            L.append(f"| {cell} | {fmt(c['scorer_lists_full'])} | {fmt(c['scorer_lists_zero'])} | {fmt(sr)} |")
    for title, key in (("Learned value (SAGE, eig) minus the best heuristic (hindsight)", "sage_vs_best"),
                       ("Learned value without message passing (MLP) minus the best heuristic", "mlp_vs_best"),
                       ("Message passing in the value model: SAGE minus MLP", "sage_vs_mlp"),
                       ("Graph-blind value: SAGE minus SAGE with --ablate blind", "sage_vs_blind"),
                       ("Same comparison as the first table, on the no-sharing copies of the lists", "sage_vs_best_noshare")):
        L += ["", f"## {title}", "", "| cell | " + " | ".join(f"b={b:g}" for b in BUDGETS) + " |",
              "|---|" + "---|" * len(BUDGETS)]
        for cell, c in rows.items():
            if "budgets" in c:
                L.append(f"| {cell} | " + " | ".join(fmt(c["budgets"].get(str(b), {}).get(key)) for b in BUDGETS) + " |")
    L += ["", "## Sharing control: each policy with shared entities minus the same policy on the no-sharing copy", ""]
    for p in ("coverage", "breadth_then_share", "case_local", "learned_sage_eig_v3", "learned_mlp_eig_v3"):
        L += [f"### {p}", "", "| cell | " + " | ".join(f"b={b:g}" for b in BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS)]
        for cell, c in rows.items():
            if "budgets" in c:
                L.append(f"| {cell} | " + " | ".join(
                    fmt(c["budgets"].get(str(b), {}).get("share_minus_noshare", {}).get(p)) for b in BUDGETS) + " |")
        L.append("")
    if any("scorer_seeds" in c for c in rows.values()):
        L += ["## Seeds: scorer (GNN minus graph-free, per-list AUROC on 200 validation lists)", "",
              "Each seed retrains both models; mean +- sd over seeds of the per-seed means, then each seed's value.", "",
              "| cell | seeds | p=1 | p=0.25 | p=1 per seed |", "|---|---|---|---|---|"]
        for cell, c in rows.items():
            ss = c.get("scorer_seeds")
            if not ss:
                continue
            m1 = [ss[k]["1.0"]["mean"] for k in sorted(ss)]
            m25 = [ss[k]["0.25"]["mean"] for k in sorted(ss)]
            L.append(f"| {cell} | {len(ss)} | {np.mean(m1):+.3f} +- {np.std(m1, ddof=1):.3f} | "
                     f"{np.mean(m25):+.3f} +- {np.std(m25, ddof=1):.3f} | " + ", ".join(f"{x:+.3f}" for x in m1) + " |")
        L.append("")
    if any("value_seeds" in c for c in rows.values()):
        for title, key in (("SAGE minus MLP value (message passing), per value-model seed", "sage_vs_mlp"),
                           ("SAGE value minus the best heuristic, per value-model seed", "sage_vs_best"),
                           ("MLP value minus the best heuristic, per value-model seed", "mlp_vs_best")):
            L += [f"## Seeds: {title}", "",
                  "Separate frontier run (frontier_seeds) on the same list seeds; its sampled subgraphs came out identical to "
                  "frontier_grid (the v3 rows reproduce it exactly), so all seeds are paired on the same lists. Value "
                  "models of each seed were trained on the same value data.", "",
                  "| cell | seed | " + " | ".join(f"b={b:g}" for b in BUDGETS) + " |", "|---|---|" + "---|" * len(BUDGETS)]
            for cell, c in rows.items():
                vs = c.get("value_seeds")
                if not vs:
                    continue
                for t in vs["tags"]:
                    L.append(f"| {cell} | {t} | " + " | ".join(
                        fmt(vs["budgets"].get(str(b), {}).get(key, {}).get(t)) for b in BUDGETS) + " |")
            L.append("")
    L += ["## Best heuristic per budget (with sharing)", "", "| cell | " + " | ".join(f"b={b:g}" for b in BUDGETS) + " |",
          "|---|" + "---|" * len(BUDGETS)]
    for cell, c in rows.items():
        if "budgets" in c:
            L.append(f"| {cell} | " + " | ".join(c["budgets"].get(str(b), {}).get("best_heuristic", "n/a")
                                                for b in BUDGETS) + " |")
    reading = OUT / "reading.md"            # hand-written interpretation, placed after the title when present
    if reading.exists():
        L = L[:1] + [""] + reading.read_text(encoding="ascii").strip().splitlines() + [""] + L[1:]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="ascii", errors="replace")
    figure(rows)
    print("\n".join(L))


if __name__ == "__main__":
    main()
