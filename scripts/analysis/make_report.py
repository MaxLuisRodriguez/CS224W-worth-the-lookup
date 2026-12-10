"""Build every results table and figure for the paper and blog from the result files in outputs/.

Reads only JSON written by the experiment scripts (train_rdl, eval_run, train_flat, baseline_lightgbm,
table_value, run_frontier, train_value). Missing files are skipped and listed at the end, so the report can be
rebuilt at any time as results arrive. Every number in the paper's tables comes from here.

Writes:
    report/tables/*.md and *.tex   one table per analysis (markdown for notes, LaTeX for the paper)
    report/figures/*.pdf and *.png the figures
    report/RESULTS.md              every table, with the figure list and the files each number came from
    report/numbers.json            headline numbers keyed by name (for text macros)

How to run (from the repo root, after syncing outputs/ from S3):
    python scripts/analysis/make_report.py
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
from sklearn.metrics import roc_auc_score                               # noqa: E402

from wtl.metrics import bootstrap_ci                                    # noqa: E402

OUT = Path("report")
FIG, TAB = OUT / "figures", OUT / "tables"
DATASETS = [("rel-event", "user-ignore"), ("rel-stack", "user-engagement"), ("rel-trial", "study-outcome"),
            ("rel-avito", "user-clicks"), ("rel-hm", "user-churn"), ("rel-amazon", "user-churn")]
SHORT = {"rel-event": "event", "rel-stack": "stack", "rel-trial": "trial", "rel-avito": "avito",
         "rel-hm": "hm", "rel-amazon": "amazon"}
TAG = {"rel-event": "_fix"}                     # rel-event results use the leak-fixed runs
BUDGETS = [0.25, 0.5, 1.0, 2.0, 4.0]
HEUR = ["random", "case_local", "uncertainty", "coverage", "breadth_then_share", "case_local_ordered",
        "breadth_then_share_ordered"]
KINDS = ["sage", "gat", "transformer", "mlp", "lgbm", "knn"]
GRAPH_KINDS, FLAT_KINDS = ["sage", "gat", "transformer"], ["mlp", "lgbm", "knn"]
NICE = {"random": "random", "case_local": "case-local", "uncertainty": "uncertainty-first",
        "coverage": "coverage", "breadth_then_share": "breadth-then-share",
        "case_local_ordered": "case-local (ordered)", "breadth_then_share_ordered": "breadth-then-share (ordered)",
        "oracle_greedy": "oracle (64, labels)", "oracle_greedy_all": "oracle (all, labels)",
        "eig_greedy_all": "EIG what-if (all)", "learned_sage_eig_v3": "learned value: SAGE",
        "learned_gat_eig_v3": "learned value: GAT", "learned_transformer_eig_v3": "learned value: Transformer",
        "learned_mlp_eig_v3": "learned value: MLP", "learned_lgbm_eig_v3": "learned value: LightGBM",
        "learned_knn_eig_v3": "learned value: kNN"}
COLORS = {"case_local": "#eb6834", "coverage": "#2a78d6", "breadth_then_share": "#7b52c7",
          "uncertainty": "#1baf7a", "random": "#898781", "learned_sage_eig_v3": "#c2185b",
          "learned_mlp_eig_v3": "#f4a259", "oracle_greedy_all": "#eda100", "eig_greedy_all": "#5f9ea0",
          "gnn": "#2a78d6", "flat": "#eb6834"}
MISSING = []
NUMBERS = {}


# ----------------------------------------------------------------------------------------------------------
# Loading helpers
# ----------------------------------------------------------------------------------------------------------
def odir(d, t):
    return Path("outputs") / d / t


def load(path):
    path = Path(path)
    if not path.exists():
        MISSING.append(str(path))
        return None
    return json.loads(path.read_text())


def frontier(d, t, name, shards=10):
    """A frontier's lists, from frontier_<name>.json or, if absent, its shards frontier_<name>_s<k>.json."""
    one = odir(d, t) / f"frontier_{name}.json"
    if one.exists() and one.stat().st_size > 0:
        return json.loads(one.read_text())["lists"]
    lists, seen = [], set()
    for p in sorted(odir(d, t).glob(f"frontier_{name}_s*.json")):
        if not p.stem[len(f"frontier_{name}_s"):].isdigit() or p.stat().st_size == 0:
            continue
        for L in json.loads(p.read_text())["lists"]:
            if L["seed"] not in seen:                      # a list seed counts once
                seen.add(L["seed"]); lists.append(L)
    if not lists:
        MISSING.append(str(one))
    return lists


def at(L, pol, b, m="auroc"):
    return next((r.get(m) for r in L["policies"].get(pol, []) if abs(r["budget"] - b) < 1e-9), None)


def mean_of(lists, pol, b, m="auroc"):
    v = [x for x in (at(L, pol, b, m) for L in lists) if x is not None]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def paired(lists, a, b_pol, budget, m="auroc"):
    """Mean paired difference a - b over lists, its 95% bootstrap interval, n lists and a's win rate."""
    d = []
    for L in lists:
        x, y = at(L, a, budget, m), at(L, b_pol, budget, m)
        if x is not None and y is not None:
            d.append(x - y)
    if len(d) < 2:
        return None
    lo, hi = bootstrap_ci(d)
    wins = float(np.mean([1.0 if v > 0 else 0.5 if v == 0 else 0.0 for v in d]))
    return {"mean": float(np.mean(d)), "lo": lo, "hi": hi, "n": len(d), "wins": wins}


def best_heuristic(lists, budget, m="auroc", pool=HEUR):
    """The heuristic with the highest mean at this budget (chosen on these lists: favors the heuristics)."""
    best, val = None, -1
    for h in pool:
        mu, n = mean_of(lists, h, budget, m)
        if mu is not None and mu > val:
            best, val = h, mu
    return best


def fmt_d(r, digits=3):
    if r is None:
        return "n/a"
    star = "*" if (r["lo"] > 0 or r["hi"] < 0) else ""
    return f"{r['mean']:+.{digits}f}{star} [{r['lo']:+.{digits}f}, {r['hi']:+.{digits}f}]"


def ms(vals, digits=3):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    return f"{np.mean(vals):.{digits}f} ± {np.std(vals, ddof=1):.{digits}f}"


def write_table(name, header, rows, caption=""):
    """Write a markdown and a LaTeX version of one table; return the markdown."""
    md = [f"| {' | '.join(header)} |", "|" + "---|" * len(header)]
    md += [f"| {' | '.join(str(c) for c in r)} |" for r in rows]
    md = "\n".join(md)
    (TAB / f"{name}.md").write_text(encoding="utf-8", data=(caption + "\n\n" if caption else "") + md + "\n")
    esc = lambda s: (str(s).replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$")
                     .replace("*", r"$^*$").replace("→", r"$\to$").replace("−", "$-$")
                     .replace("Δ", r"$\Delta$").replace("—", "---").replace("–", "--").replace("≤", r"$\le$")
                     .replace("≥", r"$\ge$").replace("×", r"$\times$"))
    tex = [r"\begin{tabular}{" + "l" * 1 + "r" * (len(header) - 1) + "}", r"\toprule",
           " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text(encoding="utf-8", data="\n".join(tex) + "\n")
    return md


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)


# ----------------------------------------------------------------------------------------------------------
# 1. Scorers: architectures, regimes, graph-free model, LightGBM on the own row
# ----------------------------------------------------------------------------------------------------------
def scorer_section():
    rows, fig_rows = [], []
    for d, t in DATASETS:
        tag = TAG.get(d, "")
        for reg in ("full", "random"):
            for sc in ("", "_gat", "_transformer"):
                runs = [load(odir(d, t) / f"rdl_{reg}_drop_ep20_seed{s}{sc}{tag}.json") for s in (0, 1, 2)]
                runs = [r for r in runs if r]
                if not runs:
                    continue
                p1 = [r["val"]["1.0"]["roc_auc"] for r in runs]
                p0 = [r["val"]["0.0"]["roc_auc"] for r in runs if "0.0" in r["val"]]
                pk = [r["val"]["1.0"].get("list_p@13") for r in runs]
                name = {"": "GraphSAGE", "_gat": "GAT", "_transformer": "Graph Transformer"}[sc]
                rows.append([SHORT[d], name, reg, len(runs), ms(p1), ms(p0), ms(pk)])
                if reg == "full":
                    fig_rows.append((SHORT[d], name, np.mean(p1), np.std(p1, ddof=1) if len(p1) > 1 else 0))
        # Graph-free model and LightGBM on the own row.
        fl = [load(odir(d, t) / f"flat_lgbm{'_fix' if d == 'rel-event' else '_g'}_seed{s}.json") for s in (0, 1, 2)]
        fl = [f for f in fl if f]
        if fl:
            v = [f["val"]["1.0"]["flat"]["roc_auc"] for f in fl]
            v0 = [f["val"]["0.0"]["flat"]["roc_auc"] for f in fl]
            pk = [f["val"]["1.0"]["flat"]["p@13"] for f in fl]
            rows.append([SHORT[d], "Flat LightGBM (no graph)", "random reveal", len(fl), ms(v), ms(v0), ms(pk)])
            fig_rows.append((SHORT[d], "Flat (no graph)", np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0))
        lg = load(odir(d, t) / f"lightgbm_ownrow{'_fix' if d == 'rel-event' else ''}.json")
        if lg:
            rows.append([SHORT[d], "LightGBM, own row only", "—", 1, f"{lg['val']['roc_auc']:.3f}", "—",
                         f"{lg['val'].get('p@13', float('nan')):.3f}"])
            fig_rows.append((SHORT[d], "LightGBM own row", lg["val"]["roc_auc"], 0))
    md = write_table("scorers", ["dataset", "scorer", "training", "seeds", "AUROC (all rows)", "AUROC (own row only)",
                                 "P@13 (all rows)"], rows,
                     "Validation AUROC on all validation targets (mean ± s.d. over seeds).")
    # Figure: full-information AUROC by scorer per dataset.
    if fig_rows:
        ds = list(dict.fromkeys(r[0] for r in fig_rows))
        names = list(dict.fromkeys(r[1] for r in fig_rows))
        fig, ax = plt.subplots(figsize=(7.5, 3.0))
        w = 0.8 / len(names)
        pal = ["#2a78d6", "#7b52c7", "#c2185b", "#eb6834", "#898781"]
        for j, n in enumerate(names):
            xs, ys, es = [], [], []
            for i, dd in enumerate(ds):
                r = next((r for r in fig_rows if r[0] == dd and r[1] == n), None)
                if r:
                    xs.append(i + j * w - 0.4 + w / 2), ys.append(r[2]), es.append(r[3])
            ax.bar(xs, ys, w, yerr=es, label=n, color=pal[j % len(pal)], capsize=2)
        ax.set_xticks(range(len(ds)), ds)
        ax.set_ylabel("validation AUROC, all rows", fontsize=8)
        ax.set_ylim(0.45, None)
        style(ax)
        ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        savefig(fig, "scorers")
    return md


def flat_section():
    rows = []
    for d, t in DATASETS:
        fl = [(s, load(odir(d, t) / f"flat_lgbm{'_fix' if d == 'rel-event' else '_g'}_seed{s}.json")) for s in (0, 1, 2)]
        fl = [(s, f) for s, f in fl if f and "gnn" in f["val"]["1.0"]]
        for p in ("1.0", "0.5", "0.0"):
            if not fl:
                continue
            diffs = [f["val"][p]["gnn_minus_flat_list_auroc"] for _, f in fl]
            g = [f["val"][p]["gnn"]["roc_auc"] for _, f in fl]
            x = [f["val"][p]["flat"]["roc_auc"] for _, f in fl]
            d0 = diffs[0]
            rows.append([SHORT[d], p, len(fl), ms(g), ms(x), ms([v["mean"] for v in diffs]),
                         f"{d0['mean']:+.3f} [{d0['ci'][0]:+.3f}, {d0['ci'][1]:+.3f}]"])
            NUMBERS[f"flat_{SHORT[d]}_p{p}_gnn_minus_flat"] = float(np.mean([v["mean"] for v in diffs]))
    return write_table("flat_vs_gnn", ["dataset", "reveal p", "seeds", "GNN AUROC", "flat AUROC",
                                       "GNN − flat (per list, mean over seeds)", "seed 0, 95% CI"], rows,
                       "Same sampled batches and revealed rows for both models (paired).")


# ----------------------------------------------------------------------------------------------------------
# 2. Graph-structure ablations of the scorer (trained and test-time)
# ----------------------------------------------------------------------------------------------------------
ABL = [("", "standard (2 layers, sum)"), ("_L1", "1 layer (no 2-hop entities)"), ("_mean", "mean aggregation"),
       ("_max", "max aggregation"), ("_rwnontarget", "rewired non-target edges"), ("_rwall", "rewired all edges"),
       ("_no-event_attendees", "without attendance"), ("_no-user_friends", "without friendships"),
       ("_no-events", "without events"), ("_no-event_interest", "without interest")]


def ablation_section():
    rows = []
    for d, t in DATASETS:
        tag = TAG.get(d, "")
        base = {s: load(odir(d, t) / f"rdl_full_drop_ep20_seed{s}{tag}.json") for s in (0, 1, 2)}
        for suf, name in ABL:
            runs = {s: load(odir(d, t) / f"rdl_full_drop_ep20_seed{s}{suf}{tag}.json") for s in (0, 1, 2)} if suf else base
            runs = {s: r for s, r in runs.items() if r}
            if not runs or (suf and not any(runs.values())):
                continue
            p1 = [r["val"]["1.0"]["roc_auc"] for r in runs.values()]
            p0 = [r["val"]["0.0"]["roc_auc"] for r in runs.values()]
            delta = [runs[s]["val"]["1.0"]["roc_auc"] - base[s]["val"]["1.0"]["roc_auc"] for s in runs if base.get(s)]
            lp = [r["val"]["1.0"]["list_p@13"] for r in runs.values()]
            rows.append([SHORT[d], name, len(runs), ms(p1), ms(delta) if suf else "—", ms(p0), ms(lp)])
    md = write_table("ablations_trained", ["dataset", "variant (retrained)", "seeds", "AUROC (all rows)",
                                           "Δ vs standard (paired by seed)", "AUROC (own row only)", "P@13"],
                     rows, "Scorers retrained with graph structure removed (validation).")
    # Test-time: same trained model, structure changed only at evaluation (eval_run.py, same batches).
    rows2 = []
    for d, t in DATASETS:
        tag = TAG.get(d, "")
        res = [load(odir(d, t) / f"rdl_{reg}_drop_ep20_seed{s}{tag}_eval_structure.json")
               for reg in ("full", "random") for s in (0, 1, 2)]
        res = [r for r in res if r]
        if not res:
            continue
        variants = [v for v in res[0]["val"] if v != "base"]
        for v in ["base"] + variants:
            a = [r["val"][v]["1.0"]["roc_auc"] for r in res if v in r["val"]]
            dl = [r["val"][v]["1.0"]["roc_auc"] - r["val"]["base"]["1.0"]["roc_auc"] for r in res if v in r["val"]]
            rows2.append([SHORT[d], v, len(a), ms(a), ms(dl) if v != "base" else "—"])
    md2 = write_table("ablations_testtime", ["dataset", "change at test time", "models", "AUROC (all rows)",
                                             "Δ vs unchanged (same batches)"], rows2,
                      "Trained scorers evaluated with graph structure changed at test time only.")
    # Figure: rel-event trained ablations, Δ vs standard (mean ± s.d.).
    ev = [r for r in rows if r[0] == "event" and r[4] not in ("—", "n/a")]
    if ev:
        fig, ax = plt.subplots(figsize=(6.5, 3.0))
        vals = [float(r[4].split(" ")[0]) for r in ev]
        errs = [float(r[4].split("± ")[1]) if "±" in r[4] else 0 for r in ev]
        ax.barh(range(len(ev)), vals, xerr=errs, color=["#c2185b" if v < 0 else "#2a78d6" for v in vals], capsize=2)
        ax.set_yticks(range(len(ev)), [r[1] for r in ev], fontsize=8)
        ax.axvline(0, color="#52514e", lw=0.8)
        ax.set_xlabel("change in validation AUROC vs the standard GNN (rel-event, 3 seeds)", fontsize=8)
        style(ax)
        ax.invert_yaxis()
        savefig(fig, "ablations_event")
    return md + "\n\n" + md2


# ----------------------------------------------------------------------------------------------------------
# 3. Frontiers: test day, value-model kinds, sharing control, extra scorers, subsets, robustness
# ----------------------------------------------------------------------------------------------------------
def datasets_section():
    """One row per dataset: list structure and the zero-to-full gap (test day if run, else validation)."""
    rows = []
    for d, t in DATASETS:
        lists, split = frontier(d, t, f"test_{d}"), "test"
        if not lists:
            name = {"rel-event": "fix_lists100", "rel-trial": "v3_learned60"}.get(d, "v3_learned50")
            lists, split = frontier(d, t, name), "val"
        if not lists:
            continue
        zero = [L["zero"]["auroc"] for L in lists if L["zero"]["auroc"] is not None]
        full = [L["full"]["auroc"] for L in lists if L["full"]["auroc"] is not None]
        pos = [np.mean(L["prospects"]["y"]) for L in lists if "prospects" in L]
        rows.append([SHORT[d], t, split, len(lists), f"{100 * np.mean([L['shared'] for L in lists]):.0f}%",
                     f"{np.mean([L['full_cost'] for L in lists]) / 128:.1f}", f"{np.mean(zero):.3f}",
                     f"{np.mean(full):.3f}", f"{np.mean(pos):.2f}" if pos else "—"])
    return write_table("datasets", ["dataset", "task", "lists from", "lists", "entities shared", "full cost / prospect",
                                    "AUROC, zero lookups", "AUROC, full", "positive rate"], rows,
                       "Call lists of N = 128: how much they share and how much lookups can matter.")


def test_section():
    """The pre-registered test-day evaluation."""
    rows, summary = [], {}
    for d, t in DATASETS:
        lists = frontier(d, t, f"test_{d}")
        if not lists:
            continue
        for b in BUDGETS:
            bh = best_heuristic(lists, b)
            if bh is None:
                continue
            zero = np.mean([L["zero"]["auroc"] for L in lists if L["zero"]["auroc"] is not None])
            full = np.mean([L["full"]["auroc"] for L in lists if L["full"]["auroc"] is not None])
            bhm, _ = mean_of(lists, bh, b)
            row = [SHORT[d], b, f"{zero:.3f}", f"{full:.3f}", f"{NICE.get(bh, bh)} {bhm:.3f}"]
            for k in ("sage", "transformer", "mlp", "lgbm"):
                pol = f"learned_{k}_eig_v3"
                mu, n = mean_of(lists, pol, b)
                row.append(f"{mu:.3f} / {fmt_d(paired(lists, pol, bh, b))}" if mu is not None else "n/a")
            for ref in ("eig_greedy_all", "oracle_greedy_all"):
                mu, n = mean_of(lists, ref, b)
                row.append(f"{mu:.3f}" if mu is not None else "—")
            rows.append(row)
            r = paired(lists, "learned_sage_eig_v3", bh, b)
            if r:
                summary[(SHORT[d], b)] = r
                NUMBERS[f"test_{SHORT[d]}_b{b}_sage_minus_besth"] = r["mean"]
    md = write_table("test_main", ["dataset", "b", "zero", "full", "best heuristic", "learned SAGE (vs best h.)",
                                   "learned Transformer", "learned MLP (no graph)", "learned LightGBM (no graph)",
                                   "EIG what-if (all)", "oracle (all, labels)"], rows,
                     "Test day, 100 lists per dataset, AUROC per list. Learned entries: mean / paired difference "
                     "vs the best heuristic at that budget [95% CI]; * = CI excludes 0.")
    # Figure: learned (SAGE) minus best heuristic, per dataset, at 0.25 / 0.5 / 1.
    if summary:
        ds = list(dict.fromkeys(k[0] for k in summary))
        fig, ax = plt.subplots(figsize=(7, 2.8))
        w = 0.26
        for j, b in enumerate((0.25, 0.5, 1.0)):
            xs = [i + (j - 1) * w for i in range(len(ds))]
            r = [summary.get((dd, b)) for dd in ds]
            ys = [x["mean"] if x else 0 for x in r]
            err = np.array([[x["mean"] - x["lo"], x["hi"] - x["mean"]] if x else [0, 0] for x in r]).T
            ax.bar(xs, ys, w, yerr=err, capsize=2, label=f"{b:g} lookups/prospect",
                   color=["#c2185b", "#e07aa6", "#f4c2d7"][j])
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xticks(range(len(ds)), ds)
        ax.set_ylabel("AUROC gain over best heuristic", fontsize=8)
        style(ax)
        ax.legend(fontsize=7, frameon=False, ncol=3)
        savefig(fig, "test_gain_by_dataset")
    # Secondary metrics.
    rows2 = []
    for d, t in DATASETS:
        lists = frontier(d, t, f"test_{d}")
        if not lists:
            continue
        for m in ("ap", "p_at_k"):
            for b in (0.25, 1.0):
                bh = best_heuristic(lists, b, m)
                if bh:
                    rows2.append([SHORT[d], m, b, NICE.get(bh, bh), fmt_d(paired(lists, "learned_sage_eig_v3", bh, b, m))])
    md2 = write_table("test_secondary", ["dataset", "metric", "b", "best heuristic (this metric)",
                                         "learned SAGE − best heuristic"], rows2)
    return md + "\n\n" + md2


def frontier_figure(d, t, name, fname, policies, title):
    lists = frontier(d, t, name)
    if not lists:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, m, lab in zip(axes, ("auroc", "p_at_k"), ("AUROC per list", "Precision@13 per list")):
        for pol in policies:
            xs, ys, lo, hi = [], [], [], []
            for b in BUDGETS:
                v = [x for x in (at(L, pol, b, m) for L in lists) if x is not None]
                if len(v) >= 2:
                    c = bootstrap_ci(v)
                    xs.append(b), ys.append(np.mean(v)), lo.append(c[0]), hi.append(c[1])
            if xs:
                col = COLORS.get(pol, None)
                ax.fill_between(xs, lo, hi, alpha=0.15, color=col, lw=0)
                ax.plot(xs, ys, marker="o", ms=4, lw=1.8, color=col, label=NICE.get(pol, pol))
        z = np.mean([L["zero"][m] for L in lists if L["zero"][m] is not None])
        f = np.mean([L["full"][m] for L in lists if L["full"][m] is not None])
        ax.axhline(z, ls=":", color="#52514e", lw=1)
        ax.axhline(f, ls="--", color="#52514e", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS, [f"{b:g}" for b in BUDGETS])
        ax.minorticks_off()
        ax.set_xlabel("lookups per prospect", fontsize=8)
        ax.set_ylabel(lab, fontsize=8)
        style(ax)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.suptitle(title, fontsize=9)
    savefig(fig, fname)


def kinds_section():
    """Graph vs non-graph learned values, 3 seeds each, fresh rel-event lists 300-399."""
    redo = {L["seed"]: L for L in frontier("rel-event", "user-ignore", "kinds300r")}
    first = [L for L in frontier("rel-event", "user-ignore", "kinds300") if L["seed"] not in redo]
    lists = first + list(redo.values())
    if not lists:
        return "kinds300: not available"
    rows = []
    for b in BUDGETS:
        bh = best_heuristic(lists, b)
        for k in KINDS:
            res = [paired(lists, f"learned_{k}_eig_v3{'' if s == 0 else f's{s}'}", bh, b) for s in (0, 1, 2)]
            res = [r for r in res if r]
            if res:
                rows.append([b, NICE.get(bh, bh), k, "graph" if k in GRAPH_KINDS else "no graph", len(res),
                             ms([r["mean"] for r in res]), f"{sum((r['lo'] > 0) for r in res)}/{len(res)}"])
        # Pooled graph-minus-nongraph difference (each graph kind/seed vs the MLP of the same seed).
        for s in (0, 1, 2):
            suf = "" if s == 0 else f"s{s}"
            r = paired(lists, f"learned_sage_eig_v3{suf}", f"learned_mlp_eig_v3{suf}", b)
            if r:
                NUMBERS[f"kinds_b{b}_sage_minus_mlp_seed{s}"] = r["mean"]
    return write_table("value_kinds", ["b", "best heuristic", "value model", "message passing", "seeds",
                                       "gain vs best heuristic (mean ± s.d. over seeds)", "seeds with CI > 0"], rows,
                       "Learned lookup values with and without message passing over the lookup-prospect graph "
                       "(eig target, rel-event validation lists 300-399).")


def value_ablation_section():
    """Learned values with the lookup-prospect graph information removed (reach, blind), rel-event lists 300-349."""
    lists = frontier("rel-event", "user-ignore", "vablate300", shards=5)
    if not lists:
        return "vablate300: not available"
    rows = []
    for b in BUDGETS:
        bh = best_heuristic(lists, b, pool=["case_local", "breadth_then_share", "case_local_ordered",
                                            "breadth_then_share_ordered"])
        for k in ("sage", "mlp", "lgbm"):
            full = f"learned_{k}_eig_v3"
            cells = [fmt_d(paired(lists, full, bh, b))]
            for ab in ("v3reach", "v3blind"):
                cells.append(fmt_d(paired(lists, f"learned_{k}_eig_{ab}", full, b)))
            rows.append([b, k, NICE.get(bh, bh)] + cells)
    return write_table("value_ablation", ["b", "value model", "best heuristic", "full features − best heuristic",
                                          "without reach − full", "graph-blind − full"], rows,
                       "Removing what the value model knows about which prospects a lookup informs "
                       "(rel-event validation lists 300-349).")


def sharing_section():
    """The no-sharing control: every prospect gets its own copy of every entity."""
    # noshare400b: the order-preserving no-sharing copy (wtl.lookup.unshare after 1cf35e5); noshare400 used an id
    # packing that also reordered coverage's ties. Both give the same numbers to within 0.003.
    lists = frontier("rel-event", "user-ignore", "noshare400b")
    if not lists:
        return "noshare400: not available"
    rows = []
    pols = ["case_local", "coverage", "breadth_then_share", "learned_sage_eig_v3", "learned_mlp_eig_v3"]
    for b in BUDGETS:
        for p in pols:
            a, _ = mean_of(lists, p, b)
            n, _ = mean_of(lists, p + "@noshare", b)
            if a is None or n is None:
                continue
            rows.append([b, NICE.get(p, p), f"{a:.3f}", f"{n:.3f}", fmt_d(paired(lists, p, p + "@noshare", b))])
    cost = [L.get("full_cost_noshare", 0) / max(L["full_cost"], 1) for L in lists]
    NUMBERS["noshare_full_cost_ratio"] = float(np.mean(cost))
    return write_table("sharing_control", ["b", "policy", "AUROC (shared cache)", "AUROC (no sharing)",
                                           "shared − unshared"], rows,
                       f"rel-event validation lists 400-499. Without sharing, full retrieval costs "
                       f"{np.mean(cost):.1f}x more lookups.")


def extra_scorers_section():
    """Every scorer evaluated on the same retrieved rows (struct400): graph ablations under chosen lookups."""
    lists = frontier("rel-event", "user-ignore", "struct400")
    if not lists:
        return "struct400: not available"
    extras = sorted({k.split("@", 1)[1] for L in lists for k in L["policies"] if "@" in k and "noshare" not in k})
    rows = []
    for pol in ("case_local", "breadth_then_share", "learned_sage_eig_v3"):
        for b in (0.25, 1.0, 4.0):
            base, _ = mean_of(lists, pol, b)
            if base is None:
                continue
            for e in extras:
                r = paired(lists, f"{pol}@{e}", pol, b)
                if r:
                    rows.append([NICE.get(pol, pol), b, e, f"{base:.3f}", fmt_d(r)])
    return write_table("scorers_under_lookups", ["policy", "b", "scorer on the same rows", "standard GNN AUROC",
                                                 "scorer − standard GNN"], rows,
                       "rel-event validation lists 400-499: each scorer scores exactly the rows the policy fetched.")


def subsets_section():
    """Cold-start vs active prospects, and who each policy researches (explainability)."""
    lists = frontier("rel-event", "user-ignore", "subsets500", shards=5)
    if not lists:
        return "subsets500: not available"
    key = "event_attendees"
    rows, expl = [], []
    pols = ["case_local", "coverage", "breadth_then_share", "learned_sage_eig_v3", "learned_mlp_eig_v3"]
    for b in BUDGETS:
        for p in pols:
            ys, ss, grp = [], [], []
            for L in lists:
                rec = next((r for r in L["policies"].get(p, []) if abs(r["budget"] - b) < 1e-9 and "scores" in r), None)
                if not rec:
                    continue
                own = L["prospects"]["own_rows"].get(key, [0] * len(rec["scores"]))
                ys += L["prospects"]["y"]
                ss += rec["scores"]
                grp += ["active" if o > 0 else "cold-start" for o in own]
            if not ys:
                continue
            ys, ss, grp = np.array(ys), np.array(ss), np.array(grp)
            cells = []
            for g in ("cold-start", "active"):
                m = grp == g
                cells.append(f"{roc_auc_score(ys[m], ss[m]):.3f} (n={m.sum()})" if 0 < ys[m].sum() < m.sum() else "n/a")
            rows.append([b, NICE.get(p, p)] + cells)
    # Explainability: at budget 0.25, which prospects get researched? Compare zero-lookup uncertainty and
    # distance to the top-13 cutoff for researched vs not researched prospects.
    for p in pols:
        u_r, u_n, c_r, c_n = [], [], [], []
        for L in lists:
            rec = next((r for r in L["policies"].get(p, []) if abs(r["budget"] - 0.25) < 1e-9 and "spent" in r), None)
            if not rec:
                continue
            z = np.array(L["prospects"]["zero_scores"])
            rank = np.argsort(np.argsort(-z))
            dist = np.abs(rank - 12.5)
            unc = z * (1 - z)
            sp = np.array(rec["spent"]) > 0
            u_r += list(unc[sp]); u_n += list(unc[~sp]); c_r += list(dist[sp]); c_n += list(dist[~sp])
        if u_r:
            expl.append([NICE.get(p, p), f"{np.mean(u_r):.3f} vs {np.mean(u_n):.3f}",
                         f"{np.mean(c_r):.1f} vs {np.mean(c_n):.1f}", f"{np.mean([1] * len(u_r)) * len(u_r) / (len(u_r) + len(u_n)):.2f}"])
    md = write_table("subsets", ["b", "policy", "AUROC cold-start (no attendance rows)", "AUROC active"], rows,
                     "rel-event validation lists 500-599, pooled over lists.")
    md2 = write_table("who_gets_researched", ["policy", "uncertainty p(1-p): researched vs not",
                                              "rank distance to top-13 cutoff: researched vs not",
                                              "share of prospects researched"], expl,
                      "At 0.25 lookups per prospect (zero-lookup scores).")
    return md + "\n\n" + md2


def fetch_section():
    """What each policy spends its lookups on (tables), rel-event test day (or validation fallback)."""
    lists = frontier("rel-event", "user-ignore", "test_rel-event") or frontier("rel-event", "user-ignore", "subsets500", 5)
    if not lists:
        return "fetch composition: not available"
    pols = ["case_local", "coverage", "breadth_then_share", "learned_sage_eig_v3"]
    tables = sorted({k for L in lists for p in pols for r in L["policies"].get(p, []) for k in r.get("fetched", {})})
    fig, axes = plt.subplots(1, len(pols), figsize=(10, 2.8), sharey=True)
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#7b52c7", "#898781", "#c2185b"]
    rows = []
    for ax, p in zip(axes, pols):
        bottoms = np.zeros(len(BUDGETS))
        for j, tb in enumerate(tables):
            vals = []
            for b in BUDGETS:
                rec = [next((r for r in L["policies"].get(p, []) if abs(r["budget"] - b) < 1e-9), None) for L in lists]
                rec = [r for r in rec if r]
                vals.append(np.mean([r["fetched"].get(tb, 0) for r in rec]) if rec else 0)
            ax.bar(range(len(BUDGETS)), vals, bottom=bottoms, color=pal[j % len(pal)], label=tb)
            bottoms += np.array(vals)
            rows.append([NICE.get(p, p), tb] + [f"{v:.0f}" for v in vals])
        ax.set_title(NICE.get(p, p), fontsize=8)
        ax.set_xticks(range(len(BUDGETS)), [f"{b:g}" for b in BUDGETS], fontsize=7)
        style(ax)
    axes[0].set_ylabel("paid lookups per list", fontsize=8)
    axes[-1].legend(fontsize=6.5, frameon=False)
    savefig(fig, "fetch_composition")
    return write_table("fetch_composition", ["policy", "table"] + [f"b={b:g}" for b in BUDGETS], rows)


def cross_dataset_sharing():
    """Does the learned value's gain grow with how much a list shares? Per list, all datasets (test day)."""
    xs, ys, ds = [], [], []
    for d, t in DATASETS:
        lists = frontier(d, t, f"test_{d}")
        if not lists:
            continue
        bh = best_heuristic(lists, 0.25)
        for L in lists:
            a, h = at(L, "learned_sage_eig_v3", 0.25), at(L, bh, 0.25)
            if a is not None and h is not None:
                xs.append(L["shared"]), ys.append(a - h), ds.append(SHORT[d])
    if not xs:
        return "cross-dataset sharing: not available"
    fig, ax = plt.subplots(figsize=(5, 3))
    for dd in dict.fromkeys(ds):
        m = [i for i, v in enumerate(ds) if v == dd]
        ax.scatter([xs[i] for i in m], [ys[i] for i in m], s=10, alpha=0.6, label=dd)
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("share of a list's entities shared by 2+ prospects", fontsize=8)
    ax.set_ylabel("learned − best heuristic, AUROC (b=0.25)", fontsize=8)
    style(ax)
    ax.legend(fontsize=6.5, frameon=False)
    savefig(fig, "sharing_vs_gain")
    r = float(np.corrcoef(xs, ys)[0, 1])
    NUMBERS["corr_sharing_gain"] = r
    return f"Per-list correlation between sharing and the learned value's gain at b = 0.25: r = {r:.2f} (n = {len(xs)} lists)."


def rollout_figures():
    """Frames for the blog's GIF: who each policy has researched so far, people sorted by how many rows they have
    (rel-hm validation list 1200, counts visible, rounds of 32; descriptive)."""
    f = odir("rel-hm", "user-churn") / "frontier_ov.json"
    if not f.exists():
        return "rollout: not available"
    L = next((x for x in json.loads(f.read_text())["lists"] if "rollout" in x), None)
    if L is None:
        return "rollout: not available"
    y = np.array(L["prospects"]["y"])
    rows = np.sum([np.array(v) for v in L["prospects"]["own_rows"].values()], axis=0)
    order = np.argsort(-rows, kind="stable")
    pols = [("case_local", "case-local (heuristic)"), ("most_rows_first", "most rows first (heuristic)"), ("learned_sage_eig_v3", "learned value")]
    frames = []
    for k in range(-1, min(len(L["rollout"][p_]) for p_, _ in pols)):
        fig, axes = plt.subplots(3, 1, figsize=(8, 4.6), sharex=True)
        for ax, (p_, lab) in zip(axes, pols):
            st = L["rollout"][p_][k] if k >= 0 else None
            done = np.array(st["spent"])[order] > 0 if st else np.zeros(len(y), bool)
            ax.bar(range(len(y)), np.maximum(rows[order], 0.4), color=np.where(done, "#c2185b", "#d5d9e0"), width=0.85)
            ax.set_title(f"{lab}, {st['cost'] if st else 0} lookups", fontsize=9, loc="left")
            ax.set_ylabel("rows", fontsize=8)
            ax.set_xticks([])
            style(ax)
        axes[-1].set_xlabel("128 people, sorted by how many purchase rows they have (pink = researched)", fontsize=8)
        fig.tight_layout()
        name = f"rollout_{k + 1:02d}"
        savefig(fig, name)
        frames.append(FIG / f"{name}.png")
    try:
        from PIL import Image
        ims = [Image.open(x).convert("P", palette=Image.ADAPTIVE) for x in frames]
        ims[0].save(FIG / "rollout.gif", save_all=True, append_images=ims[1:], duration=1600, loop=0)
    except Exception as e:          # Pillow missing: frames are still there
        return f"rollout frames written; GIF failed: {e}"
    return f"rollout: {len(frames)} frames and figures/rollout.gif"


def table_value_section():
    rows = []
    for d, t in DATASETS:
        tv = load(odir(d, t) / f"table_value{'_fix' if d == 'rel-event' else ''}.json")
        if not tv:
            continue
        for tb in sorted({r["table"] for r in tv["rows"]}):
            r = [x for x in tv["rows"] if x["table"] == tb and x["zero"] is not None]
            g = [x["pull_auroc"] - x["zero"] for x in r]
            ga = [x["all_auroc"] - x["zero"] for x in r]
            lo, hi = bootstrap_ci(g)
            rows.append([SHORT[d], tb, f"{np.mean([x['pull_cost'] for x in r]):.0f}",
                         f"{np.mean(g):+.3f} [{lo:+.3f}, {hi:+.3f}]", f"{np.mean(ga):+.3f}"])
    return write_table("table_values", ["dataset", "table pulled for every prospect", "lookups", "AUROC gain (pull)",
                                        "gain (pull + enrich)"], rows)


def robustness_section():
    rows = []
    for name, lab in (("size32", "N = 32"), ("size512", "N = 512")):
        lists = frontier("rel-event", "user-ignore", name, shards=1)
        if not lists:
            continue
        for b in BUDGETS:
            bh = best_heuristic(lists, b)
            if bh:
                rows.append([lab, b, NICE.get(bh, bh), fmt_d(paired(lists, "learned_sage_eig_v3", bh, b)),
                             fmt_d(paired(lists, "learned_mlp_eig_v3", bh, b))])
    return write_table("list_size", ["list size", "b", "best heuristic", "learned SAGE − best h.",
                                     "learned MLP − best h."], rows)


# ----------------------------------------------------------------------------------------------------------
# Multiple comparisons, when the method applies, baselines and seeds on the test
# lists, scorer seeds, heterogeneous prices, the two-step probe and planning time.
# ----------------------------------------------------------------------------------------------------------
VAL_FRONTIER = {"rel-event": "seeds40", "rel-trial": "v3_learned60"}      # validation runs with the EIG reference


def diffs(lists, a, b_pol, budget, m="auroc"):
    """Per-list paired differences a - b at one budget (lists where both are defined)."""
    out = []
    for L in lists:
        x, y = at(L, a, budget, m), at(L, b_pol, budget, m)
        if x is not None and y is not None:
            out.append(x - y)
    return out


def holm_section():
    """Holm-Bonferroni over the pre-declared primary family (6 datasets x 5 budgets, AUROC) and the secondary one."""
    from scipy.stats import wilcoxon
    from wtl.metrics import bootstrap_p, holm
    out = []
    for fam, metrics, budgets in (("primary (AUROC, every budget)", ["auroc"], BUDGETS),
                                  ("secondary (AP and P@13 at b = 0.25 and 1)", ["ap", "p_at_k"], [0.25, 1.0])):
        tests = []
        for d, t in DATASETS:
            lists = frontier(d, t, f"test_{d}")
            if not lists:
                continue
            for m in metrics:
                for b in budgets:
                    bh = best_heuristic(lists, b, m)
                    v = diffs(lists, "learned_sage_eig_v3", bh, b, m) if bh else []
                    if len(v) < 2:
                        continue
                    nz = [x for x in v if x != 0]
                    pw = float(wilcoxon(nz).pvalue) if len(nz) >= 10 else float("nan")
                    tests.append({"d": SHORT[d], "m": m, "b": b, "bh": bh, "r": paired(lists, "learned_sage_eig_v3", bh, b, m),
                                  "p": bootstrap_p(v), "pw": pw})
        if not tests:
            continue
        adj = holm([x["p"] for x in tests])
        rows = []
        for x, a in zip(tests, adj):
            x["holm"] = a
            rows.append([x["d"], {"auroc": "AUROC", "ap": "AP", "p_at_k": "P@13"}[x["m"]], x["b"], NICE.get(x["bh"], x["bh"]),
                         fmt_d(x["r"]), f"{x['p']:.4f}", f"{a:.4f}", "yes" if a <= 0.05 else "no",
                         "n/a" if math.isnan(x["pw"]) else f"{x['pw']:.4f}"])
        n_sig = sum(a <= 0.05 for a in adj)
        pos = sum(a <= 0.05 and x["r"]["mean"] > 0 for x, a in zip(tests, adj))
        key = "primary" if fam.startswith("primary") else "secondary"
        NUMBERS[f"holm_{key}_n"] = len(tests)
        NUMBERS[f"holm_{key}_sig"] = n_sig
        NUMBERS[f"holm_{key}_sig_positive"] = pos
        name = "holm_primary" if key == "primary" else "holm_secondary"
        out.append(write_table(name, ["dataset", "metric", "b", "best heuristic", "learned SAGE - best h. [95% CI]",
                                      "bootstrap p", "Holm p", "significant after Holm", "Wilcoxon p"], rows,
                               f"Test day, {fam}: {len(tests)} tests, {n_sig} significant after Holm-Bonferroni "
                               f"({pos} in favor of the learned value). Two-sided paired-bootstrap p-values, 10,000 "
                               f"resamples; Wilcoxon signed-rank as a check."))
    return "\n\n".join(out) if out else "holm: no test-day results"


def _scores(lists, key):
    """Pooled (labels, scores) over lists that saved per-prospect detail."""
    y, s = [], []
    for L in lists:
        if "prospects" in L:
            y += L["prospects"]["y"]
            s += L["prospects"][key]
    return np.asarray(y, dtype=float), np.asarray(s, dtype=float)


def ece(y, p, bins=10):
    """Expected calibration error with equal-width bins."""
    if len(y) == 0:
        return None
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).mean() for k in range(bins) if (idx == k).any()))


def psi(ref, new, bins=10):
    """Population stability index of `new` scores against `ref` (deciles of ref). Label-free drift measure."""
    if len(ref) == 0 or len(new) == 0:
        return None
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
    a = np.histogram(np.clip(ref, edges[0], edges[-1]), edges)[0] / len(ref)
    b = np.histogram(np.clip(new, edges[0], edges[-1]), edges)[0] / len(new)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def applicability_section():
    """When does the learned value help? Observable conditions on validation vs outcomes on the test day."""
    rows = []
    for d, t in DATASETS:
        test = frontier(d, t, f"test_{d}")
        val = frontier(d, t, VAL_FRONTIER.get(d, "v3_learned50"))
        vs = frontier(d, t, "valscores", shards=1)
        if not test or not val:
            continue
        def gap(lists):
            z = np.mean([L["zero"]["auroc"] for L in lists if L["zero"]["auroc"] is not None])
            f = np.mean([L["full"]["auroc"] for L in lists if L["full"]["auroc"] is not None])
            return z, f
        vz, vf = gap(val)
        tz, tf = gap(test)
        def gain(lists):
            bh = best_heuristic(lists, 0.25)
            return paired(lists, "learned_sage_eig_v3", bh, 0.25) if bh else None
        def eig_minus_zero(lists):
            ref = "eig_greedy_all" if any("eig_greedy_all" in L["policies"] for L in lists) else "eig_greedy"
            v = [at(L, ref, 0.25) - L["zero"]["auroc"] for L in lists
                 if at(L, ref, 0.25) is not None and L["zero"]["auroc"] is not None]
            return (float(np.mean(v)), ref) if v else (None, ref)
        vg, tg = gain(val), gain(test)
        ve, vref = eig_minus_zero(val)
        te, tref = eig_minus_zero(test)
        yt, pt = _scores(test, "full_scores")
        yv, pv = _scores(vs, "full_scores")
        pos = float(yt.mean()) if len(yt) else None
        rows.append([SHORT[d], f"{pos:.2f}" if pos is not None else "n/a",
                     f"{100 * np.mean([L['shared'] for L in test]):.0f}%",
                     f"{vf - vz:+.3f}", fmt_d(vg) if vg else "n/a", f"{ve:+.3f}" if ve is not None else "n/a",
                     f"{tf - tz:+.3f}", fmt_d(tg) if tg else "n/a", f"{te:+.3f}" if te is not None else "n/a",
                     f"{vf:.3f} -> {tf:.3f}",
                     (f"{ece(yv, pv):.3f}" if len(yv) else "n/a") + " -> " + (f"{ece(yt, pt):.3f}" if len(yt) else "n/a"),
                     f"{psi(pv, pt):.3f}" if len(pv) and len(pt) else "n/a"])
        NUMBERS[f"apply_{SHORT[d]}_val_gap"] = vf - vz
        NUMBERS[f"apply_{SHORT[d]}_test_gap"] = tf - tz
        NUMBERS[f"apply_{SHORT[d]}_full_drop"] = vf - tf
        if len(yv) and len(yt):
            NUMBERS[f"apply_{SHORT[d]}_ece_val"] = ece(yv, pv)
            NUMBERS[f"apply_{SHORT[d]}_ece_test"] = ece(yt, pt)
            NUMBERS[f"apply_{SHORT[d]}_psi"] = psi(pv, pt)
    return write_table("applicability", ["dataset", "positive rate", "shared", "val gap (full - zero)",
                                         "val: learned - best h. (b=0.25)", "val: EIG what-if - zero",
                                         "test gap", "test: learned - best h.", "test: EIG what-if - zero",
                                         "full-info AUROC val -> test", "ECE val -> test", "score PSI val vs test"], rows,
                       "When the learned value helps. Gaps and gains are AUROC at b = 0.25. The EIG what-if reference "
                       "selects lookups by their true expected information gain (no labels); if it does not beat zero "
                       "lookups, a learned estimate of that gain cannot either. ECE (10 bins) and PSI use full-information "
                       "scores of validation lists 950-969 and the test lists; PSI needs no labels.")


T2_SEEDS = [("sage", ""), ("sage", "s1"), ("sage", "s2"), ("mlp", ""), ("mlp", "s1"), ("mlp", "s2")]
T2_BASE = [("learned_sage_eig_v3", "ours: list-level, label-free (SAGE)"),
           ("learned_sage_batch_v3", "DIME-style: list-level, label-supervised (SAGE)"),
           ("learned_mlp_batch_v3", "DIME-style (MLP)"),
           ("learned_knn_batch_v3", "ACO-style: k-NN, label-supervised"),
           ("inst_sage_eig_v3", "EDDI-style: per-instance, label-free"),
           ("inst_sage_batch_v3", "DIME-style: per-instance, label-supervised")]


def test2_section():
    """Test-day replication: value-model seeds and AFA baselines."""
    seed_rows, base_rows, ap_rows, time_rows = [], [], [], []
    for d, t in DATASETS:
        lists = frontier(d, t, f"test2_{d}")
        if not lists:
            continue
        for b in (0.25, 0.5, 1.0):
            bh = best_heuristic(lists, b)
            if bh is None:
                continue
            res = {}
            for k, s in T2_SEEDS:
                res[(k, s)] = paired(lists, f"learned_{k}_eig_v3{s}", bh, b)
            sage = [res[("sage", s)] for s in ("", "s1", "s2") if res[("sage", s)]]
            mlp = [res[("mlp", s)] for s in ("", "s1", "s2") if res[("mlp", s)]]
            seed_rows.append([SHORT[d], b, NICE.get(bh, bh), len(lists)]
                             + [fmt_d(res[("sage", s)]) for s in ("", "s1", "s2")]
                             + [ms([r["mean"] for r in mlp]), f"{sum(r['lo'] > 0 for r in sage)}/{len(sage)}",
                                f"{sum(r['lo'] > 0 for r in mlp)}/{len(mlp)}"])
            if sage:
                NUMBERS[f"test2_{SHORT[d]}_b{b}_sage_seeds_mean"] = float(np.mean([r["mean"] for r in sage]))
            row = [SHORT[d], b, NICE.get(bh, bh)]
            for pol, _ in T2_BASE:
                row.append(fmt_d(paired(lists, pol, bh, b)))
            alloc = paired(lists, "learned_sage_eig_v3", "inst_sage_eig_v3", b)
            sup = paired(lists, "learned_sage_eig_v3", "learned_sage_batch_v3", b)
            row += [fmt_d(alloc), fmt_d(sup)]
            base_rows.append(row)
            if alloc:
                NUMBERS[f"test2_{SHORT[d]}_b{b}_list_minus_inst"] = alloc["mean"]
            if sup:
                NUMBERS[f"test2_{SHORT[d]}_b{b}_eig_minus_batch"] = sup["mean"]
        bh = best_heuristic(lists, 0.25, "ap")
        if bh:
            ap_rows.append([SHORT[d], NICE.get(bh, bh)] + [fmt_d(paired(lists, pol, bh, 0.25, "ap")) for pol, _ in T2_BASE])
        # Planning time: seconds per planning round, averaged over lists, at the end of budget 1 (or the last budget).
        trow = [SHORT[d]]
        for pol in ("case_local", "coverage", "breadth_then_share", "learned_sage_eig_v3", "learned_mlp_eig_v3",
                    "learned_knn_batch_v3", "inst_sage_eig_v3"):
            per = []
            for L in lists:
                recs = [r for r in L["policies"].get(pol, []) if r["budget"] <= 1.0 + 1e-9 and r.get("rounds")]
                if recs:
                    per.append(recs[-1]["plan_s"] / recs[-1]["rounds"])
            trow.append(f"{1000 * np.mean(per):.0f}" if per else "n/a")
        time_rows.append(trow)
    if not seed_rows:
        return "test2: not available"
    out = [write_table("test2_seeds", ["dataset", "b", "best heuristic (this run)", "lists", "SAGE seed 0", "SAGE seed 1",
                                       "SAGE seed 2", "MLP seeds 0-2 (mean ± s.d.)", "SAGE seeds with CI > 0",
                                       "MLP seeds with CI > 0"], seed_rows,
                       "Test-day replication (new subgraph samples of the same 100 test lists): learned value minus "
                       "the best heuristic in the same run, AUROC [95% CI], for three value-model seeds.")]
    out.append(write_table("test2_baselines", ["dataset", "b", "best heuristic"] + [lab for _, lab in T2_BASE]
                           + ["ours - per-instance (allocation)", "ours - DIME-style (label-free vs supervised)"],
                           base_rows,
                           "Baselines from active feature acquisition adapted to call lists, on the test lists: each "
                           "minus the best heuristic, AUROC [95% CI]. The last two columns compare our policy directly "
                           "with its per-instance version (same value model, equal budget per prospect) and with the "
                           "label-supervised value (same architecture and allocation)."))
    out.append(write_table("test2_baselines_ap", ["dataset", "best heuristic (AP)"] + [lab for _, lab in T2_BASE], ap_rows,
                           "The same baselines at b = 0.25, average precision."))
    out.append(write_table("plan_time_test", ["dataset", "case-local", "coverage", "breadth-then-share", "learned SAGE",
                                              "learned MLP", "ACO-style k-NN", "per-instance SAGE"], time_rows,
                           "Milliseconds per planning round (choosing up to N/4 lookups), test lists, CPU boxes "
                           "(3 threads per job; rel-event and rel-amazon on 32-vCPU CPU boxes as well)."))
    return "\n\n".join(out)


def scorer_seed_section():
    """The whole pipeline with scorer seeds 0, 1, 2; seed 0 is the original test day."""
    rows = []
    for d, t in DATASETS:
        per_b = defaultdict(list)
        for s in (0, 1, 2):
            lists = frontier(d, t, f"test_{d}") if s == 0 else frontier(d, t, f"test_sc{s}_{d}", shards=5)
            pol = "learned_sage_eig_v3" if s == 0 else f"learned_sage_eig_v3sc{s}"
            if not lists:
                continue
            for b in (0.25, 0.5, 1.0):
                bh = best_heuristic(lists, b)
                r = paired(lists, pol, bh, b) if bh else None
                if r:
                    per_b[b].append((s, r))
        for b, res in per_b.items():
            cells = {s: fmt_d(r) for s, r in res}
            rows.append([SHORT[d], b] + [cells.get(s, "n/a") for s in (0, 1, 2)]
                        + [ms([r["mean"] for _, r in res]), f"{sum(r['lo'] > 0 for _, r in res)}/{len(res)}"])
            NUMBERS[f"scseeds_{SHORT[d]}_b{b}_mean"] = float(np.mean([r["mean"] for _, r in res]))
    if not rows:
        return "scorer seeds: not available"
    return write_table("scorer_seeds", ["dataset", "b", "scorer seed 0 (main)", "scorer seed 1", "scorer seed 2",
                                        "mean ± s.d.", "seeds with CI > 0"], rows,
                       "The full pipeline repeated per scorer seed (scorer, value data, value model, test run): "
                       "learned SAGE value minus the best heuristic, test AUROC [95% CI].")


PAGES_HEUR = HEUR + ["coverage_per_cost", "case_local_cheapest"]


def pages_section():
    """Heterogeneous prices: a pull costs one unit per page of 10 rows (validation lists 820-869)."""
    rows = []
    for d, t in DATASETS:
        lists = frontier(d, t, "pages", shards=5)
        if not lists:
            continue
        for b in BUDGETS:
            bh = best_heuristic(lists, b, pool=PAGES_HEUR)
            if bh is None:
                continue
            bhm, _ = mean_of(lists, bh, b)
            rows.append([SHORT[d], b, f"{NICE.get(bh, bh)} {bhm:.3f}",
                         fmt_d(paired(lists, "learned_sage_eig_v3", bh, b)),
                         fmt_d(paired(lists, "learned_sage_eig_pages_v3p", bh, b)),
                         fmt_d(paired(lists, "learned_mlp_eig_pages_v3p", bh, b)),
                         fmt_d(paired(lists, "learned_sage_eig_pages_v3p", "learned_sage_eig_v3", b))])
            r = paired(lists, "learned_sage_eig_pages_v3p", bh, b)
            if r:
                NUMBERS[f"pages_{SHORT[d]}_b{b}_sage_pages_minus_besth"] = r["mean"]
    if not rows:
        return "pages: not available"
    return write_table("pages", ["dataset", "b (cost units)", "best heuristic (incl. cost-aware)",
                                 "learned SAGE (unit-cost training)", "learned SAGE (value per price)",
                                 "learned MLP (value per price)", "per-price - unit-cost training"], rows,
                       "Heterogeneous prices (a pull costs one unit per page of 10 rows; enrichments cost 1), "
                       "validation lists 820-869: difference to the best heuristic, AUROC [95% CI].")


def lookahead_section():
    """Two-step what-if probe vs greedy information gain (validation lists 900-919)."""
    rows = []
    for d, t in DATASETS:
        lists = frontier(d, t, "look", shards=2)
        if not lists:
            continue
        for b in (0.25, 0.5, 1.0):
            mu = {p: mean_of(lists, p, b)[0] for p in ("case_local", "eig_greedy", "eig_lookahead", "oracle_greedy",
                                                        "learned_sage_eig_v3")}
            f3 = lambda v: "n/a" if v is None else f"{v:.3f}"
            r = paired(lists, "eig_lookahead", "eig_greedy", b)
            rows.append([SHORT[d], b, len(lists)] + [f3(mu[p]) for p in ("case_local", "learned_sage_eig_v3", "eig_greedy",
                                                                        "eig_lookahead", "oracle_greedy")] + [fmt_d(r)])
            if r:
                NUMBERS[f"look_{SHORT[d]}_b{b}_two_minus_one"] = r["mean"]
    if not rows:
        return "lookahead: not available"
    return write_table("lookahead", ["dataset", "b", "lists", "case-local", "learned SAGE", "EIG what-if (1 step)",
                                     "EIG what-if (2 steps)", "oracle (labels)", "2 steps - 1 step"], rows,
                       "Does looking two steps ahead help? Label-free what-if references on validation lists 900-919, "
                       "64 sampled candidates per round, AUROC.")


def timing_section():
    """Planning time per round on one GPU box, every policy and the what-if references (validation lists 800-804)."""
    pols = (HEUR[:5] + [f"learned_{k}_eig_v3" for k in KINDS] + ["inst_sage_eig_v3", "eig_greedy", "oracle_greedy",
                                                                 "eig_greedy_all", "oracle_greedy_all"])
    rows = []
    for d, t in DATASETS:
        lists = frontier(d, t, "timing", shards=1)
        if not lists:
            continue
        row = [SHORT[d]]
        for pol in pols:
            per = []
            for L in lists:
                recs = [r for r in L["policies"].get(pol, []) if r.get("rounds")]
                if recs:
                    per.append(recs[-1]["plan_s"] / recs[-1]["rounds"])
            row.append(f"{1000 * np.mean(per):.0f}" if per else "—")
            if per:
                NUMBERS[f"time_{SHORT[d]}_{pol}_ms"] = 1000 * float(np.mean(per))
        rows.append(row)
    if not rows:
        return "timing: not available"
    lab = {"inst_sage_eig_v3": "per-instance SAGE", "eig_greedy": "EIG what-if (64)", "oracle_greedy": "oracle (64)",
           "eig_greedy_all": "EIG what-if (all)", "oracle_greedy_all": "oracle (all)"}
    lab.update({f"learned_{k}_eig_v3": f"learned {k}" for k in KINDS})
    return write_table("plan_time", ["dataset"] + [lab.get(p, NICE.get(p, p)) for p in pols], rows,
                       "Milliseconds per planning round (up to N/4 = 32 lookups chosen), budgets up to 1, validation "
                       "lists 800-804, one process alone on an NVIDIA L4 (g6.2xlarge for event, stack and avito; "
                       "g6.4xlarge for trial and hm; 3 CPU threads). rel-amazon's graph does not fit in these boxes' "
                       "memory; see the CPU timings on the test lists.")



def synth_section():
    """Synthetic sharing x wiring grid (wtl.synth; outputs/synth/summary.json from scripts/synthetic/synth_summary.py)."""
    path = Path("outputs") / "synth" / "summary.json"
    if not path.exists():
        MISSING.append(str(path))
        return "synthetic grid: not available"
    S = json.loads(path.read_text())
    rows = []
    lab = {"none": "none", "mid": "mid", "high": "high"}
    for cell, c in S.items():
        share, wire = cell.split("-")[1][1:], cell.split("-")[2]
        g = [v["1.0"]["mean"] for v in c["scorer_seeds"].values() if "1.0" in v]
        g25 = [v["0.25"]["mean"] for v in c["scorer_seeds"].values() if "0.25" in v]
        b1, b4 = c["budgets"].get("1.0", {}), c["budgets"].get("4.0", {})
        sm = [r["mean"] for r in c["value_seeds"]["budgets"]["1.0"]["sage_vs_mlp"].values()]
        f = lambda r: fmt_d(r) if r else "n/a"
        rows.append([lab.get(share, share), "pairing" if wire == "w1" else "means only", f"{100 * c['shared']:.0f}%",
                     ms(g), ms(g25), f(b1.get("sage_vs_best")), ms(sm), f(b1.get("sage_vs_blind")),
                     f(b4.get("share_minus_noshare", {}).get("learned_sage_eig_v3"))])
        NUMBERS[f"synth_{share}_{wire}_gnn_minus_flat"] = float(np.mean(g)) if g else None
    return write_table("synth", ["sharing", "label depends on", "entities shared", "GNN - graph-free, full info",
                                 "GNN - graph-free, 25% revealed", "learned - best h. (b=1)",
                                 "SAGE - MLP value (b=1, 3 seeds)", "SAGE - graph-blind value (b=1)",
                                 "learned: shared - unshared (b=4)"], rows,
                       "Synthetic grid (50 validation lists per cell; scorer columns mean ± s.d. over 3 scorer seeds, "
                       "value columns value-model seed 0 unless stated): AUROC differences [95% CI].")


def fmt_s(r, digits=3):
    """Mean difference with a star when its 95% interval excludes 0 (compact tables; full intervals elsewhere)."""
    if r is None:
        return "n/a"
    star = "*" if (r["lo"] > 0 or r["hi"] < 0) else ""
    return f"{r['mean']:+.{digits}f}{star}"


def compact_tables():
    """Main-text versions of the wide follow-up tables: means with stars, few columns (full tables in the appendix)."""
    out = []
    # 1. AFA baselines at b = 1/4 and 1/2 on the test lists.
    rows = []
    pols = ["learned_sage_eig_v3", "learned_sage_batch_v3", "learned_knn_batch_v3", "inst_sage_eig_v3",
            "inst_sage_batch_v3"]
    for d, t in DATASETS:
        lists = frontier(d, t, f"test2_{d}")
        if not lists:
            continue
        for b in (0.25, 0.5):
            bh = best_heuristic(lists, b)
            rows.append([SHORT[d], b] + [fmt_s(paired(lists, p, bh, b)) for p in pols])
    if rows:
        out.append(write_table("test2_baselines_compact", ["dataset", "b", "ours", "DIME-style", "ACO-style",
                                                           "per-inst. (EDDI-style)", "per-inst. (DIME-style)"], rows,
                               "Each policy minus the best heuristic, test lists, AUROC; * = 95% CI excludes 0."))
    # 2. Scorer seeds at b = 1/4 and 1/2.
    rows = []
    for d, t in DATASETS:
        for b in (0.25, 0.5):
            cells = []
            for s in (0, 1, 2):
                lists = frontier(d, t, f"test_{d}") if s == 0 else frontier(d, t, f"test_sc{s}_{d}", shards=5)
                pol = "learned_sage_eig_v3" if s == 0 else f"learned_sage_eig_v3sc{s}"
                bh = best_heuristic(lists, b) if lists else None
                cells.append(fmt_s(paired(lists, pol, bh, b)) if bh else "n/a")
            rows.append([SHORT[d], b] + cells)
    out.append(write_table("scorer_seeds_compact", ["dataset", "b", "scorer seed 0", "seed 1", "seed 2"], rows,
                           "Learned value minus the best heuristic, test AUROC, whole pipeline per scorer seed."))
    # 3. Applicability.
    rows = []
    for d, t in DATASETS:
        test = frontier(d, t, f"test_{d}")
        val = frontier(d, t, VAL_FRONTIER.get(d, "v3_learned50"))
        vs = frontier(d, t, "valscores", shards=1)
        if not test or not val:
            continue
        g = lambda L: paired(L, "learned_sage_eig_v3", best_heuristic(L, 0.25), 0.25)
        yt, pt = _scores(test, "full_scores")
        yv, pv = _scores(vs, "full_scores")
        ref = "eig_greedy_all" if any("eig_greedy_all" in L["policies"] for L in test) else None
        te = [at(L, ref, 0.25) - L["zero"]["auroc"] for L in test
              if ref and at(L, ref, 0.25) is not None and L["zero"]["auroc"] is not None]
        rows.append([SHORT[d], fmt_s(g(val)), f"{ece(yv, pv):.3f}" if len(yv) else "n/a",
                     f"{ece(yt, pt):.3f}" if len(yt) else "n/a", f"{np.mean(te):+.3f}" if te else "n/a",
                     fmt_s(g(test))])
    out.append(write_table("applicability_compact", ["dataset", "val: learned - best h.", "val ECE", "test ECE",
                                                     "test: EIG what-if - zero", "test: learned - best h."], rows,
                           "AUROC at b = 1/4; * = 95% CI excludes 0."))
    # 4. Synthetic grid.
    path = Path("outputs") / "synth" / "summary.json"
    if path.exists():
        S = json.loads(path.read_text())
        rows = []
        for cell, c in S.items():
            share, wire = cell.split("-")[1][1:], cell.split("-")[2]
            g = [v["1.0"]["mean"] for v in c["scorer_seeds"].values() if "1.0" in v]
            b1, b4 = c["budgets"].get("1.0", {}), c["budgets"].get("4.0", {})
            sm = [r["mean"] for r in c["value_seeds"]["budgets"]["1.0"]["sage_vs_mlp"].values()]
            rows.append([share, "pairing" if wire == "w1" else "means", f"{100 * c['shared']:.0f}%",
                         f"{np.mean(g):+.3f}", fmt_s(b1.get("sage_vs_best")), f"{np.mean(sm):+.3f}",
                         fmt_s(b1.get("sage_vs_blind")), fmt_s(b4.get("share_minus_noshare", {}).get("learned_sage_eig_v3"))])
        out.append(write_table("synth_compact", ["sharing", "label", "shared", "GNN - graph-free", "learned - best h.",
                                                 "SAGE - MLP value", "SAGE - blind value", "shared - unshared (b=4)"],
                               rows, "Synthetic grid, AUROC; GNN and SAGE - MLP columns are means over 3 seeds."))
    return "\n\n".join(out)


def calibration_section():
    """Does recalibrating the scorer (Platt, fitted on validation) fix the failures? (post hoc)"""
    from wtl.calibration import Platt, ece as ece_fn
    runs = {"rel-event": "rdl_full_drop_ep20_seed0_fix"}
    out = []
    # 1. Calibration before and after, validation (in sample) and test (out of sample, full information).
    rows = []
    for d, t in DATASETS:
        path = odir(d, t) / f"calib_{runs.get(d, 'rdl_full_drop_ep20_seed0')}.json"
        if not path.exists():
            continue
        c = json.loads(path.read_text())
        g = Platt(c["a"], c["c"])
        test = frontier(d, t, f"test_{d}")
        y, p = _scores(test, "full_scores")
        yz, pz = _scores(test, "zero_scores")
        v = c["validation"]["all"]
        rows.append([SHORT[d], f"{c['a']:.2f}", f"{c['c']:+.2f}", f"{v['ece_before']:.3f} -> {v['ece_after']:.3f}",
                     f"{ece_fn(y, p):.3f} -> {ece_fn(y, g(p)):.3f}", f"{ece_fn(yz, pz):.3f} -> {ece_fn(yz, g(pz)):.3f}"])
        NUMBERS[f"calib_{SHORT[d]}_test_ece_after"] = ece_fn(y, g(p))
    if rows:
        out.append(write_table("calibration_maps", ["dataset", "slope a", "offset c", "validation ECE (pooled states)",
                                                    "test ECE, full information", "test ECE, zero lookups"], rows,
                               "Platt maps g(p) = sigmoid(a logit(p) + c) fitted on validation lists 950-969 (zero lookups, "
                               "random lookups at b = 0.25, full information); ECE before -> after. a < 1 = overconfident."))
    # 2. Test lists (test3) and fresh validation lists (val1000): uncalibrated vs calibrated.
    for name, label, budgets in (("test3", "test lists 0-99", (0.25, 0.5, 1.0)),
                                 ("val1000", "fresh validation lists 1000-1049", (0.25, 0.5, 1.0))):
        rows = []
        for d, t in DATASETS:
            lists = frontier(d, t, f"test3_{d}" if name == "test3" else name)
            if not lists:
                continue
            for b in budgets:
                bh = best_heuristic(lists, b)
                if bh is None:
                    continue
                def vs_zero(pol):
                    v = [at(L, pol, b) - L["zero"]["auroc"] for L in lists
                         if at(L, pol, b) is not None and L["zero"]["auroc"] is not None]
                    return f"{np.mean(v):+.3f}" if v else "n/a"
                r_u = paired(lists, "learned_sage_eig_v3", bh, b)
                r_c = paired(lists, "learned_sage_eigcal_v3", bh, b)
                r_d = paired(lists, "learned_sage_eigcal_v3", "learned_sage_eig_v3", b)
                rows.append([SHORT[d], b, len(lists), NICE.get(bh, bh), fmt_d(r_u), fmt_d(r_c), fmt_d(r_d),
                             fmt_d(paired(lists, "learned_mlp_eigcal_v3", bh, b)),
                             f"{vs_zero('eig_greedy_all')} -> {vs_zero('eig_greedy_all_cal')}"])
                if r_d and name == "test3":
                    NUMBERS[f"calib_{SHORT[d]}_b{b}_cal_minus_uncal"] = r_d["mean"]
        if rows:
            out.append(write_table(f"calibration_{name}", ["dataset", "b", "lists", "best heuristic",
                                                           "learned SAGE (uncalibrated) - best h.",
                                                           "learned SAGE (calibrated target) - best h.",
                                                           "calibrated - uncalibrated", "learned MLP (calibrated) - best h.",
                                                           "exact EIG - zero lookups: uncal -> cal"], rows,
                                   f"Post hoc, {label}: value models retrained on the calibrated "
                                   f"EIG target, AUROC [95% CI]."))
    return "\n\n".join(out) if out else "calibration: not available"


CUTOFF = ["cutoff_first", "cutoff_first_ordered"]
NICE.update({"cutoff_first": "cutoff-first", "cutoff_first_ordered": "cutoff-first (ordered)"})


def addendum_c_section():
    """The cutoff-first triage baseline (validation lists 1100-1149 and, post hoc, test
    lists 0-99), the value model without cutoff features (nocutoff), and the scorer trained on partial views."""
    out = []
    runs = [("test4", "test lists 0-99 (post hoc)", lambda d: f"test4_{d}",
             "learned_sage_eig_v3"),
            ("val1100", "fresh validation lists 1100-1149", lambda d: "val1100", "learned_sage_eig_v3"),
            ("val1100rand", "validation lists 1100-1149 with the scorer trained on partial views",
             lambda d: "val1100rand", "learned_sage_eig_v3rand")]
    gap_rows = []
    for key, label, name, ours in runs:
        rows = []
        for d, t in DATASETS:
            lists = frontier(d, t, name(d))
            if not lists:
                continue
            if key in ("val1100", "val1100rand"):
                z = [L["zero"]["auroc"] for L in lists if L["zero"]["auroc"] is not None]
                f = [L["full"]["auroc"] for L in lists if L["full"]["auroc"] is not None]
                gap_rows.append([SHORT[d], "partial views (random reveal)" if key == "val1100rand" else "full graphs",
                                 len(lists), f"{np.mean(z):.3f}", f"{np.mean(f):.3f}", f"{np.mean(f) - np.mean(z):+.3f}"])
            nocut = any("learned_sage_eig_v3nocut" in L["policies"] for L in lists)
            for b in (0.25, 0.5, 1.0):
                bh = best_heuristic(lists, b)                          # the original seven heuristics
                bc = best_heuristic(lists, b, pool=CUTOFF)             # the better cutoff-first variant
                ba = best_heuristic(lists, b, pool=HEUR + CUTOFF)
                if bh is None or bc is None:
                    continue
                r_c = paired(lists, ours, bc, b)
                row = [SHORT[d], b, len(lists), NICE.get(bh, bh), fmt_d(paired(lists, ours, bh, b)), NICE.get(bc, bc),
                       fmt_d(paired(lists, bc, bh, b)), fmt_d(r_c), fmt_d(paired(lists, ours, ba, b))]
                if key == "val1100":
                    row += [fmt_d(paired(lists, "learned_sage_eig_v3nocut", ours, b)) if nocut else "—",
                            fmt_d(paired(lists, "learned_sage_eig_v3nocut", bh, b)) if nocut else "—"]
                rows.append(row)
                if r_c:
                    NUMBERS[f"addc_{key}_{SHORT[d]}_b{b}_ours_minus_cutoff"] = r_c["mean"]
        if rows:
            header = ["dataset", "b", "lists", "best heuristic (original 7)", "learned - best h.", "best cutoff-first",
                      "cutoff-first - best h.", "learned - cutoff-first", "learned - best incl. cutoff-first"]
            if key == "val1100":
                header += ["no-cutoff value - learned", "no-cutoff value - best h."]
            out.append(write_table(f"addc_{key}", header, rows,
                                   f"{label}: AUROC differences [95% CI]; heuristics chosen on these lists."))
    if gap_rows:
        out.append(write_table("addc_scorer_gap", ["dataset", "scorer trained on", "lists", "zero lookups",
                                                   "full retrieval", "gap"], gap_rows,
                               "Zero-lookup and full-retrieval AUROC on validation lists 1100-1149."))
    return "\n\n".join(out) if out else "cutoff-first section: not available"


SIZE_RULES = ["most_rows_first", "busiest_first", "busiest_first_ordered"]
NICE.update({"most_rows_first": "most rows first", "busiest_first": "busiest first",
             "busiest_first_ordered": "busiest first (ordered)", "learned_sage_eig_v5h": "learned SAGE (hidden counts)",
             "learned_mlp_eig_v5h": "learned MLP (hidden counts)"})


def addendum_d_section():
    """Row counts visible to everyone vs hidden from everyone; rounds of 32 and 8."""
    from wtl.metrics import bootstrap_p, holm
    out = []
    for split, label in (("val", "validation lists 1200-1249"), ("test", "test lists 100-199")):
        # Zero-lookup floors that know row counts (scripts/retrieval/count_baseline.py), by list seed.
        rows, floors = [], {}
        for d, t in DATASETS:
            c = load(odir(d, t) / f"counts_d_{split}.json")
            if not c:
                continue
            floors[d] = {L["seed"]: L for L in c["lists"]}
            m = lambda k: np.mean([L[k]["auroc"] for L in c["lists"] if L[k]["auroc"] is not None])
            rows.append([SHORT[d], len(c["lists"])] + [f"{m(k):.3f}" for k in ("zero", "counts", "counts_gnn", "lgbm")])
        if rows:
            out.append(write_table(f"addd_counts_{split}", ["dataset", "lists", "scorer, no lookups", "row counts only",
                                                            "counts + scorer (logistic)", "counts + scorer (LightGBM)"],
                                   rows, f"{label}: AUROC with no lookups at all when row counts are known."))
        for setting, ours, pool in (("hid", "learned_sage_eig_v5h", HEUR), ("vis", "learned_sage_eig_v3", HEUR + SIZE_RULES)):
            for rs in (32, 8):
                rows, tests = [], []
                for d, t in DATASETS:
                    lists = frontier(d, t, f"d_{setting}{rs}_{split}")
                    if not lists:
                        continue
                    for b in (0.25, 0.5, 1.0, 2.0):
                        bh = best_heuristic(lists, b, pool=pool)
                        if bh is None:
                            continue
                        r = paired(lists, ours, bh, b)
                        mu, _ = mean_of(lists, ours, b)
                        hm, _ = mean_of(lists, bh, b)
                        z = np.mean([L["zero"]["auroc"] for L in lists if L["zero"]["auroc"] is not None])
                        row = [SHORT[d], b, len(lists), f"{z:.3f}", f"{NICE.get(bh, bh)} {hm:.3f}", f"{mu:.3f}", fmt_d(r)]
                        if setting == "hid":
                            row += [fmt_d(paired(lists, "learned_mlp_eig_v5h", bh, b)),
                                    fmt_d(paired(lists, ours, "learned_mlp_eig_v5h", b))]
                        else:
                            b7 = best_heuristic(lists, b)
                            f = floors.get(d, {})
                            best_floor = max(("counts", "counts_gnn", "lgbm"), key=lambda k: np.mean(
                                [f[L["seed"]][k]["auroc"] for L in lists if L["seed"] in f and f[L["seed"]][k]["auroc"] is not None])) if f else None
                            v = [at(L, ours, b) - f[L["seed"]][best_floor]["auroc"] for L in lists if best_floor and L["seed"] in f
                                 and at(L, ours, b) is not None and f[L["seed"]][best_floor]["auroc"] is not None]
                            fl = None
                            if len(v) >= 2:
                                lo, hi = bootstrap_ci(v)
                                fl = {"mean": float(np.mean(v)), "lo": lo, "hi": hi}
                                NUMBERS[f"addd_{split}_{setting}{rs}_{SHORT[d]}_b{b}_minus_floor"] = fl["mean"]
                            row += [fmt_d(paired(lists, ours, b7, b)), fmt_d(paired(lists, "learned_sage_eig_v5nosize", b7, b)),
                                    fmt_d(paired(lists, "learned_sage_eig_v5nosize", ours, b)), fmt_d(fl)]
                        rows.append(row)
                        if b in (0.25, 0.5):
                            tests.append((d, b, r, bootstrap_p(diffs(lists, ours, bh, b))))
                        if r:
                            NUMBERS[f"addd_{split}_{setting}{rs}_{SHORT[d]}_b{b}"] = r["mean"]
                if not rows:
                    continue
                adj = holm([x[3] for x in tests])
                sig = {(d, b): a for (d, b, _, _), a in zip(tests, adj)}
                key = {SHORT[d]: d for d, _ in DATASETS}
                for row in rows:
                    a = sig.get((key[row[0]], row[1]))
                    row.append("—" if a is None else f"{a:.4f}" + (" yes" if a <= 0.05 else " no"))
                pos = sum(a <= 0.05 and x[2]["mean"] > 0 for x, a in zip(tests, adj))
                neg = sum(a <= 0.05 and x[2]["mean"] < 0 for x, a in zip(tests, adj))
                head = ["dataset", "b", "lists", "zero", "best rule", "learned", "learned - best rule"]
                head += (["MLP - best rule", "SAGE - MLP"] if setting == "hid" else
                         ["learned - best of the original 7", "no-size value - best of 7", "no-size - learned", "learned - best count-aware floor"])
                out.append(write_table(f"addd_{setting}{rs}_{split}", head + ["Holm p (b = 0.25, 0.5)"], rows,
                                       f"{label}, row counts {'HIDDEN from' if setting == 'hid' else 'VISIBLE to'} everyone, "
                                       f"planning rounds of {rs}: AUROC [95% CI]. Holm over {len(tests)} comparisons: {pos} wins, {neg} losses."))
    return "\n\n".join(out) if out else "counts section: not available"


def addendum_e_section():
    """Pairing-only rewiring, rel-trial with RelBench's settings, graph-free seeds, synthetic message passing."""
    out, rows = [], []
    for d, t in DATASETS:
        res = [load(odir(d, t) / f"rdl_full_drop_ep20_seed{s}{TAG.get(d, '')}_eval_within.json") for s in (0, 1, 2)]
        res = [r for r in res if r]
        if not res:
            continue
        for p in ("1.0", "0.25"):
            dl = {v: [r["val"][v][p]["roc_auc"] - r["val"]["base"][p]["roc_auc"] for r in res] for v in ("rwwithin", "rwnontarget")}
            rows.append([SHORT[d], p, len(res), ms([r["val"]["base"][p]["roc_auc"] for r in res]), ms(dl["rwwithin"], 4), ms(dl["rwnontarget"], 4)])
            NUMBERS[f"adde_within_{SHORT[d]}_p{p}"] = float(np.mean(dl["rwwithin"]))
    if rows:
        out.append(write_table("adde_within", ["dataset", "rows revealed", "scorer seeds", "AUROC", "shuffle within each person",
                                               "shuffle across people"], rows,
                               "Validation: change in AUROC when entities are re-paired with rows. Within each person: only the "
                               "pairing changes. Across people: people also get other people's entities."))
    d, t = "rel-trial", "study-outcome"
    ours = [load(odir(d, t) / f"rdl_full_drop_ep20_seed{s}.json") for s in (0, 1, 2)]
    rb = [load(odir(d, t) / f"rdl_full_drop_ep20_seed{s}_mean_rb.json") for s in (0, 1, 2)]
    if all(rb) and all(ours):
        g = lambda rs, p: ms([r["val"][p]["roc_auc"] for r in rs])
        out.append(write_table("adde_trial", ["scorer settings", "seeds", "AUROC, all rows", "AUROC, 25% of rows", "AUROC, own row"],
                               [["ours: lr 0.005, sum, 128 neighbors", 3, g(ours, "1.0"), g(ours, "0.25"), g(ours, "0.0")],
                                ["RelBench's: lr 0.0001, mean, 64 neighbors", 3, g(rb, "1.0"), g(rb, "0.25"), g(rb, "0.0")]],
                               "Rel-trial scorers, validation."))
    rows = []
    for cell in ("snone-w0", "snone-w1", "smid-w0", "smid-w1", "shigh-w0", "shigh-w1"):
        f = Path("outputs") / f"synth-{cell}" / "user-label" / "frontier_gridh.json"
        if not f.exists() or f.stat().st_size == 0:
            continue
        lists = json.loads(f.read_text())["lists"]
        for b in (0.25, 0.5, 1.0, 2.0, 4.0):
            def seed_mean(kind, other):
                v = [paired(lists, f"learned_{kind}_eig_{tg}", f"learned_{other}_eig_{tg}", b) for tg in ("v5h", "v5hs1", "v5hs2")]
                return ms([x["mean"] for x in v if x]) if any(v) else "n/a"
            bh = best_heuristic(lists, b, pool=["random", "case_local", "uncertainty", "coverage", "breadth_then_share"])
            rows.append([cell.split("-")[0][1:], "pairing" if cell.endswith("w1") else "means", b, NICE.get(bh, bh),
                         fmt_d(paired(lists, "learned_sage_eig_v5h", bh, b)), seed_mean("sage", "mlp"), seed_mean("gat", "mlp"),
                         fmt_d(paired(lists, "learned_sage_eig_v5h", "learned_sage_eig_v5h@noshare", b))])
    if rows:
        out.append(write_table("adde_synth", ["sharing", "label", "b", "best rule", "learned SAGE - best rule", "SAGE - MLP (3 seeds)",
                                              "GAT - MLP (3 seeds)", "learned SAGE: shared - unshared"], rows,
                               "Synthetic databases, hidden counts, no size inputs, rounds of 8, validation lists 200-249."))
    return "\n\n".join(out) if out else "pairing section: not available"


def final_lists(d, t, setting, rs, split):
    """The final run of one information setting: rel-trial uses the RelBench-settings scorer."""
    return frontier(d, t, f"frb_{setting}{rs}_{split}" if d == "rel-trial" else f"d_{setting}{rs}_{split}")


def ours_of(d, setting):
    if setting == "hid":
        return "learned_sage_eig_v5hrb" if d == "rel-trial" else "learned_sage_eig_v5h"
    return "learned_sage_eig_v3rb" if d == "rel-trial" else "learned_sage_eig_v3"


def addendum_f_section():
    """The final hidden/visible comparisons (rel-trial with the RelBench scorer), other value models and
    targets, value seeds and scorer seeds, all with hidden counts."""
    from wtl.metrics import bootstrap_p, holm
    out = []
    # 1. Final primary tables: D's runs with rel-trial replaced by F2's; Holm over the 12 comparisons of each setting.
    for setting in ("hid", "vis"):
        pool = HEUR + (SIZE_RULES if setting == "vis" else [])
        for rs in (32, 8):
            for split in ("test", "val"):
                rows, tests = [], []
                for d, t in DATASETS:
                    lists = final_lists(d, t, setting, rs, split)
                    if not lists:
                        continue
                    ours = ours_of(d, setting)
                    for b in (0.25, 0.5, 1.0, 2.0):
                        bh = best_heuristic(lists, b, pool=pool)
                        r = paired(lists, ours, bh, b) if bh else None
                        if not r:
                            continue
                        z = np.mean([L["zero"]["auroc"] for L in lists if L["zero"]["auroc"] is not None])
                        rows.append([SHORT[d], b, len(lists), f"{z:.3f}", f"{NICE.get(bh, bh)} {mean_of(lists, bh, b)[0]:.3f}",
                                     f"{mean_of(lists, ours, b)[0]:.3f}", fmt_d(r)])
                        if b in (0.25, 0.5):
                            tests.append((SHORT[d], b, r, bootstrap_p(diffs(lists, ours, bh, b))))
                        NUMBERS[f"final_{split}_{setting}{rs}_{SHORT[d]}_b{b}"] = r["mean"]
                if not rows:
                    continue
                adj = {(x[0], x[1]): a for x, a in zip(tests, holm([x[3] for x in tests]))}
                for row in rows:
                    a = adj.get((row[0], row[1]))
                    row.append("—" if a is None else f"{a:.4f}" + (" yes" if a <= 0.05 else " no"))
                pos = sum(adj[(x[0], x[1])] <= 0.05 and x[2]["mean"] > 0 for x in tests)
                neg = sum(adj[(x[0], x[1])] <= 0.05 and x[2]["mean"] < 0 for x in tests)
                NUMBERS[f"final_{split}_{setting}{rs}_wins"], NUMBERS[f"final_{split}_{setting}{rs}_losses"] = pos, neg
                out.append(write_table(f"final_{setting}{rs}_{split}", ["dataset", "b", "lists", "zero", "best heuristic", "learned",
                                                                       "learned - best heuristic", "Holm p (b = 0.25, 0.5)"], rows,
                                       f"Final comparison, {split}, row counts {'hidden' if setting == 'hid' else 'visible'}, rounds of {rs}: "
                                       f"{pos} wins and {neg} losses of {len(tests)} after Holm."))
    # 2. Every value model, target and allocation with hidden counts.
    cols = [("sage:eig:{n}", "SAGE"), ("gat:eig:{n}k", "GAT"), ("transformer:eig:{n}k", "list transformer"), ("mlp:eig:{n}", "MLP"),
            ("lgbm:eig:{n}k", "LightGBM"), ("sage:batch:{n}b", "DIME-style"), ("knn:batch:{n}b", "ACO-style")]
    inst = [("inst_sage_eig_{n}", "per person, EIG"), ("inst_sage_batch_{n}b", "per person, DIME-style")]
    for name, label in (("f_hid32_test", "test lists 100-199, rounds of 32"), ("f_hid8_test", "test lists 100-199, rounds of 8"),
                        ("f_hid32_val", "validation lists 1200-1249, rounds of 32")):
        rows, seed_rows, win, lose, total = [], [], 0, 0, 0
        for d, t in DATASETS:
            lists = frontier(d, t, name)
            if not lists:
                continue
            n = "v5hrb" if d == "rel-trial" else "v5h"
            for b in (0.25, 0.5, 1.0, 2.0):
                bh = best_heuristic(lists, b)
                row = [SHORT[d], b, f"{NICE.get(bh, bh)} {mean_of(lists, bh, b)[0]:.3f}"]
                for c, _ in cols:
                    k, tg, nm = c.format(n=n).split(":")
                    r = paired(lists, f"learned_{k}_{tg}_{nm}", bh, b)
                    row.append(fmt_s(r))
                    if b in (0.25, 0.5) and r:
                        total += 1; win += r["lo"] > 0; lose += r["hi"] < 0
                for c, _ in inst:
                    row.append(fmt_s(paired(lists, c.format(n=n), bh, b)))
                rows.append(row)
                if b in (0.25, 0.5):
                    cells = [fmt_s(paired(lists, f"learned_{k}_eig_{n}{s}", bh, b)) for k in ("sage", "mlp") for s in ("", "t1", "t2")]
                    seed_rows.append([SHORT[d], b] + cells)
        if rows:
            NUMBERS[f"{name}_cells"] = [total, int(win), int(lose)]
            out.append(write_table(f"addf_{name[2:]}", ["dataset", "b", "best heuristic"] + [x for _, x in cols + inst], rows,
                                   f"hidden counts, {label}: each learned policy minus the best heuristic, AUROC. * = 95% CI "
                                   f"excludes 0. List-level learned policies at b = 0.25, 0.5: {win} of {total} above, {lose} below."))
            out.append(write_table(f"addf_seeds_{name[2:]}", ["dataset", "b", "SAGE seed 0", "SAGE seed 1", "SAGE seed 2", "MLP seed 0",
                                                              "MLP seed 1", "MLP seed 2"], seed_rows,
                                   f"value-model seeds, hidden counts, {label}."))
    # 3. Scorer seeds.
    rows = []
    for d, t in DATASETS:
        for b in (0.25, 0.5, 1.0):
            cells = []
            for s in (0, 1, 2):
                lists = final_lists(d, t, "hid", 32, "test") if s == 0 else frontier(d, t, f"f_sc{s}_test")
                pol = ours_of(d, "hid") if s == 0 else f"learned_sage_eig_v5hsc{s}"
                bh = best_heuristic(lists, b) if lists else None
                cells.append(fmt_s(paired(lists, pol, bh, b)) if bh else "n/a")
            rows.append([SHORT[d], b] + cells)
    out.append(write_table("addf_scorer_seeds", ["dataset", "b", "scorer seed 0", "scorer seed 1", "scorer seed 2"], rows,
                           "The pipeline repeated per scorer seed, hidden counts, rounds of 32, test lists 100-199: "
                           "learned minus the best heuristic, AUROC."))
    # 4. Count floors with the final scorers.
    rows = []
    for d, t in DATASETS:
        c = load(odir(d, t) / ("counts_frb_test.json" if d == "rel-trial" else "counts_d_test.json"))
        lists = final_lists(d, t, "vis", 32, "test")
        if not c or not lists:
            continue
        m = lambda k: np.mean([L[k]["auroc"] for L in c["lists"] if L[k]["auroc"] is not None])
        full = np.mean([L["full"]["auroc"] for L in lists if L["full"]["auroc"] is not None])
        fl = max(m("counts"), m("counts_gnn"), m("lgbm"))
        rows.append([SHORT[d], f"{m('zero'):.3f}", f"{m('counts'):.3f}", f"{m('counts_gnn'):.3f}", f"{m('lgbm'):.3f}", f"{full:.3f}",
                     f"{full - fl:+.3f}"])
        NUMBERS[f"floor_{SHORT[d]}"] = [float(m("zero")), float(m("counts")), float(fl), float(full)]
    out.append(write_table("final_floors", ["dataset", "scorer, no lookups", "row counts only", "counts + scorer (logistic)",
                                            "counts + scorer (LightGBM)", "scorer, everything fetched", "room above the count floor"], rows,
                           "Test lists 100-199: what can be ranked with no lookups when row counts are free."))
    return "\n\n".join(out)


G_SETTINGS = [("gh0", "hidden, whole tables"), ("gh10", "hidden, pages of 10"), ("gv0", "visible, whole tables"), ("gv10", "visible, pages of 10")]
G_SELECTED = {"gh0": "learned_mlp_eig_gh0", "gh10": "learned_mlp_eig_gh10", "gv0": "learned_mlp_batch_gv0", "gv10": "learned_mlp_batch_gv10"}


def old_scorer(d):
    return "rdl_full_drop_ep20_seed0" + ("_fix" if d == "rel-event" else "_mean_rb" if d == "rel-trial" else "")


def g_pool(N):
    return HEUR + (SIZE_RULES if N[1] == "v" else []) + (["finish_first"] if N.endswith("10") else [])


NICE.update({"finish_first": "finish first"})


def addendum_g_section():
    """A scorer that is told what has not been looked up, whole-table and paged pulls (validation only)."""
    from wtl.metrics import bootstrap_p, holm
    out, rows = [], []
    # 1. Selection on validation lists 1300-1329.
    cands = [(k, tg) for k in ("sage", "mlp") for tg in ("eig", "eig_cutoff", "batch", "cutoff")]
    nice_t = {"eig": "EIG", "eig_cutoff": "EIG at the cutoff", "batch": "DIME-style", "cutoff": "label, at the cutoff"}
    for k, tg in cands:
        row = [{"sage": "SAGE", "mlp": "MLP"}[k], nice_t[tg]]
        for N, _ in G_SETTINGS:
            v = []
            for d, t in DATASETS:
                L = frontier(d, t, f"{N}_sel")
                for b in (0.25, 0.5):
                    r = paired(L, f"learned_{k}_{tg}_{N}", best_heuristic(L, b, pool=g_pool(N)), b) if L else None
                    if r:
                        v.append(r["mean"])
            row.append((f"{np.mean(v):+.4f}" if len(v) == 12 else "n/a") + (" (selected)" if G_SELECTED[N] == f"learned_{k}_{tg}_{N}" else ""))
        rows.append(row)
    out.append(write_table("addg_selection", ["value model", "target"] + [x for _, x in G_SETTINGS], rows,
                           "validation lists 1300-1329: mean over six datasets and b = 0.25, 0.5 of "
                           "(learned - best heuristic), AUROC."))
    # 2. Go / no-go on validation lists 1400-1449.
    rows, verdict = [], []
    for N, lab in G_SETTINGS:
        tests = []
        for d, t in DATASETS:
            L = frontier(d, t, f"{N}_conf")
            if len(L) < 50:
                continue
            for b in (0.25, 0.5, 1.0, 2.0):
                bh = best_heuristic(L, b, pool=g_pool(N))
                r = paired(L, G_SELECTED[N], bh, b)
                tests.append((N, lab, SHORT[d], b, bh, mean_of(L, bh, b)[0], r, bootstrap_p(diffs(L, G_SELECTED[N], bh, b))))
        prim = [x for x in tests if x[3] in (0.25, 0.5)]
        adj = {(x[2], x[3]): a for x, a in zip(prim, holm([x[7] for x in prim]))} if prim else {}
        for x in tests:
            a = adj.get((x[2], x[3]))
            rows.append([lab, x[2], x[3], f"{NICE.get(x[4], x[4])} {x[5]:.3f}", fmt_d(x[6]), "—" if a is None else f"{a:.3f}"])
        w = [x for x in prim if adj[(x[2], x[3])] <= 0.05 and x[6]["mean"] > 0]
        lo = [x for x in prim if adj[(x[2], x[3])] <= 0.05 and x[6]["mean"] < 0]
        go = len({x[2] for x in w}) >= 3 and len(w) > len(lo)
        verdict.append([lab, len(prim), f"{np.mean([x[6]['mean'] for x in prim]):+.4f}" if prim else "n/a", len(w),
                        len({x[2] for x in w}), len(lo), "go" if go else "no go"])
        NUMBERS[f"addg_conf_{N}"] = [len(prim), len(w), len(lo)]
    out.append(write_table("addg_gonogo", ["setting", "comparisons", "mean (learned - best heuristic)", "wins (Holm)", "datasets won",
                                           "losses (Holm)", "verdict"], verdict,
                           "validation lists 1400-1449, b = 0.25 and 0.5."))
    out.append(write_table("addg_conf", ["setting", "dataset", "b", "best heuristic", "learned - best heuristic", "Holm p"], rows,
                           "validation lists 1400-1449, selected candidate per setting, AUROC [95% CI]."))
    # 3. The scorer that knows what is missing against the old scorer, on the same fetched rows (lists 1400-1449).
    rows = []
    for N, lab in G_SETTINGS:
        for d, t in DATASETS:
            L = frontier(d, t, f"{N}_conf")
            if len(L) < 50:
                continue
            o = old_scorer(d)
            mu = lambda key, extra: np.mean([(x[key + "_extra"][o] if extra else x[key])["auroc"] for x in L if x[key]["auroc"] is not None])
            cells = [fmt_d(paired(L, p, f"{p}@{o}", b)) for p in ("case_local_ordered",) for b in (0.25, 0.5, 1.0, 2.0)]
            rows.append([lab, SHORT[d], f"{mu('zero', True):.3f} → {mu('zero', False):.3f}", f"{mu('full', True):.3f} → {mu('full', False):.3f}"] + cells)
            NUMBERS[f"addg_aware_{N}_{SHORT[d]}"] = [float(mu("zero", True)), float(mu("zero", False)), float(mu("full", True)),
                                                     float(mu("full", False))] + [paired(L, "case_local_ordered", f"case_local_ordered@{o}", b)["mean"] for b in (0.25, 0.5, 1.0, 2.0)]
    out.append(write_table("addg_aware", ["setting", "dataset", "zero lookups: old → aware", "everything fetched: old → aware",
                                          "same rows, b = 0.25", "b = 0.5", "b = 1", "b = 2"], rows,
                           "The scorer told what has not been looked up vs the old scorer, AUROC, validation lists "
                           "1400-1449. Last four columns: aware - old on the rows fetched by case-local (ordered) [95% CI]."))
    return "\n\n".join(out)


def h_scorers(d, s):
    u = "_fix" if d == "rel-event" else "_mean_rb" if d == "rel-trial" else ""
    return {"A": f"rdl_full_drop_ep20_seed{s}{u}", "B": f"rdl_random_drop_ep20_seed{s}{u}", "C": f"rdl_pulls_drop_ep20_seed{s}{u}",
            "D": f"rdl_pulls_drop_ep20_seed{s}_aware-hidden{u}", "E": f"rdl_pulls_drop_ep20_seed{s}_aware-visible{u}"}


def h_table(d, t, setting, seeds=(0, 1, 2)):
    """{scorer: {(policy, b or 'zero' / 'full'): {list seed: mean AUROC over scorer seeds}}} for one dataset and setting."""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for s in seeds:
        lists, names = frontier(d, t, f"h_{setting}_test_sc{s}"), h_scorers(d, s)
        for L in lists:
            for x in ("ABCD" if setting == "hid" else "ABCDE"):
                for key in ("zero", "full"):
                    r = L[key] if x == "A" else L[key + "_extra"].get(names[x], {})
                    if r.get("auroc") is not None:
                        acc[x][(key, key)][L["seed"]].append(r["auroc"])
                for pol in [p for p in L["policies"] if "@" not in p]:
                    for b in BUDGETS:
                        v = at(L, pol if x == "A" else f"{pol}@{names[x]}", b)
                        if v is not None:
                            acc[x][(pol, b)][L["seed"]].append(v)
    return {x: {k: {q: float(np.mean(v)) for q, v in m.items()} for k, m in by.items()} for x, by in acc.items()}


def h_diff(T, a, b_, key):
    """Paired difference over lists between scorers a and b_ (each already averaged over seeds) on the same fetched rows."""
    if a not in T or b_ not in T or key not in T[a] or key not in T[b_]:
        return None, []
    v = [T[a][key][q] - T[b_][key][q] for q in T[a][key] if q in T[b_][key]]
    if len(v) < 2:
        return None, v
    lo, hi = bootstrap_ci(v)
    return {"mean": float(np.mean(v)), "lo": lo, "hi": hi, "n": len(v)}, v


H_NAMES = {"A": "complete graphs (A)", "B": "random hiding (B)", "C": "lookup-shaped views (C)", "D": "+ told what is missing (D)",
           "E": "+ counts (E)"}


def addendum_h_section():
    """Five scorers on the same fetched rows, test lists 200-299, three seeds."""
    from wtl.metrics import bootstrap_p, holm
    out, tabs = [], {}
    for d, t in DATASETS:
        for st in ("hid", "vis"):
            T = h_table(d, t, st)
            if T:
                tabs[(d, st)] = T
    if not tabs:
        return "scorer section: not available"
    pol = "case_local_ordered"
    # 1. Primary contrasts (hidden) with Holm, then the same contrasts at larger budgets.
    for a, b_ in (("D", "A"), ("D", "C"), ("D", "B"), ("C", "A"), ("B", "A")):
        rows, tests = [], []
        for d, t in DATASETS:
            T = tabs.get((d, "hid"))
            if not T:
                continue
            cells = []
            for b in (0.25, 0.5, 1.0, 2.0):
                r, v = h_diff(T, a, b_, (pol, b))
                cells.append(fmt_d(r) if r else "n/a")
                if b in (0.25, 0.5) and r:
                    tests.append((SHORT[d], b, r, bootstrap_p(v)))
                if r:
                    NUMBERS[f"addh_{a}{b_}_{SHORT[d]}_b{b}"] = [r["mean"], r["lo"], r["hi"]]
            z, f = h_diff(T, a, b_, ("zero", "zero"))[0], h_diff(T, a, b_, ("full", "full"))[0]
            rows.append([SHORT[d], fmt_d(z) if z else "n/a"] + cells + [fmt_d(f) if f else "n/a"])
        adj = holm([x[3] for x in tests]) if tests else []
        pos = sum(p_ <= 0.05 and x[2]["mean"] > 0 for x, p_ in zip(tests, adj))
        neg = sum(p_ <= 0.05 and x[2]["mean"] < 0 for x, p_ in zip(tests, adj))
        NUMBERS[f"addh_{a}{b_}_holm"] = [len(tests), pos, neg]
        for x, p_ in zip(tests, adj):
            NUMBERS[f"addh_{a}{b_}_{x[0]}_b{x[1]}_holm"] = p_
        out.append(write_table(f"addh_{a}_minus_{b_}", ["dataset", "zero lookups", "b = 0.25", "b = 0.5", "b = 1", "b = 2", "everything fetched"],
                               rows, f"hidden counts, test lists 200-299, mean of 3 scorer seeds, rows fetched by case-local (ordered): "
                                     f"{H_NAMES[a]} minus {H_NAMES[b_]}, AUROC [95% CI]. Holm over {len(tests)} (b = 0.25, 0.5): {pos} gains, {neg} losses."))
    # Main-text version: levels of A and D, then D - A and D - C with Holm marks.
    rows = []
    for d, t in DATASETS:
        T = tabs.get((d, "hid"))
        if not T or "D" not in T:
            continue
        lv = lambda x, k: f"{np.mean(list(T[x][k].values())):.3f}"
        def cell(a, b_, key):
            r, _ = h_diff(T, a, b_, key)
            h = NUMBERS.get(f"addh_{a}{b_}_{SHORT[d]}_b{key[1]}_holm")
            return "n/a" if not r else fmt_s(r) + (" (H)" if h is not None and h <= 0.05 else "")
        rows.append([SHORT[d], lv("A", ("zero", "zero")), lv("A", (pol, 0.25)), cell("C", "A", (pol, 0.25)), cell("C", "A", (pol, 0.5)),
                     cell("D", "A", (pol, 0.25)), cell("D", "A", (pol, 0.5)), cell("D", "C", (pol, 0.25)), cell("D", "C", (pol, 0.5)),
                     cell("D", "A", ("full", "full"))])
    out.append(write_table("aware_compact", ["dataset", "A, no lookups", "A, b = 0.25", "C - A, b = 0.25", "C - A, b = 0.5", "D - A, b = 0.25", "D - A, b = 0.5",
                                             "D - C, b = 0.25", "D - C, b = 0.5", "D - A, all rows"], rows,
                           "Hidden counts, test lists 200-299, mean of 3 scorer seeds, rows fetched by case-local (ordered). A: trained on complete graphs; "
                           "C: trained on lookup-shaped views; D: C plus told what is missing. (H): significant after Holm."))
    # 2. Levels.
    for st in ("hid", "vis"):
        rows = []
        for d, t in DATASETS:
            T = tabs.get((d, st))
            if not T:
                continue
            for x in ("ABCD" if st == "hid" else "ABCDE"):
                lv = lambda k: f"{np.mean(list(T[x][k].values())):.3f}" if x in T and k in T[x] else "n/a"
                rows.append([SHORT[d], H_NAMES[x], lv(("zero", "zero"))] + [lv((pol, b)) for b in (0.25, 0.5, 1.0, 2.0, 4.0)] + [lv(("full", "full"))])
        out.append(write_table(f"addh_levels_{st}", ["dataset", "scorer trained on", "zero", "b = 0.25", "b = 0.5", "b = 1", "b = 2", "b = 4", "full"],
                               rows, f"counts {'hidden' if st == 'hid' else 'visible'}: AUROC of each scorer on the rows fetched by "
                                     f"case-local (ordered), test lists 200-299, mean of 3 scorer seeds."))
    # 3. Every heuristic: D - A (hidden).
    rows = []
    pols = ["random", "case_local", "case_local_ordered", "coverage", "breadth_then_share_ordered"]
    for d, t in DATASETS:
        T = tabs.get((d, "hid"))
        if T:
            for b in (0.25, 0.5, 1.0):
                rows.append([SHORT[d], b] + [fmt_d(h_diff(T, "D", "A", (p_, b))[0]) if h_diff(T, "D", "A", (p_, b))[0] else "n/a" for p_ in pols])
    out.append(write_table("addh_heuristics", ["dataset", "b"] + [NICE[p_] for p_ in pols], rows,
                           "hidden counts: (D) minus (A) on the rows fetched by each heuristic, AUROC [95% CI]."))
    # 4. Visible counts: E against the count-aware floors, zero lookups and b = 0.25 (best size heuristic's rows).
    rows = []
    for d, t in DATASETS:
        T, c = tabs.get((d, "vis")), load(odir(d, t) / "counts_h_test.json")
        if not T or not c or "E" not in T:
            continue
        m = {k: {L["seed"]: L[k]["auroc"] for L in c["lists"] if L[k]["auroc"] is not None} for k in ("zero", "counts", "counts_gnn", "lgbm")}
        best = max(("counts", "counts_gnn", "lgbm"), key=lambda k: np.mean(list(m[k].values())))
        z = T["E"][("zero", "zero")]
        v = [z[q] - m[best][q] for q in z if q in m[best]]
        lo, hi = bootstrap_ci(v)
        mu = lambda x, k: f"{np.mean(list(T[x][k].values())):.3f}" if k in T[x] else "n/a"
        bp = max((p_ for p_, b in T["E"] if b == 0.25), key=lambda p_: np.mean(list(T["E"][(p_, 0.25)].values())))
        rows.append([SHORT[d], f"{np.mean(list(m['zero'].values())):.3f}", f"{np.mean(list(m['counts'].values())):.3f}", f"{np.mean(list(m[best].values())):.3f}",
                     mu("E", ("zero", "zero")), fmt_d({"mean": float(np.mean(v)), "lo": lo, "hi": hi}), f"{NICE.get(bp, bp)} {mu('E', (bp, 0.25))}",
                     mu("E", ("full", "full")), mu("A", ("full", "full"))])
        NUMBERS[f"addh_vis_{SHORT[d]}"] = [float(np.mean(list(m["zero"].values()))), float(np.mean(list(m["counts"].values()))), float(np.mean(list(m[best].values()))),
                                           float(np.mean(list(z.values()))), float(np.mean(list(T["E"][("full", "full")].values())))]
    if rows:
        out.append(write_table("addh_visible", ["dataset", "old scorer, no lookups", "counts only", "best count floor", "count-aware scorer (E), no lookups",
                                                "E - best floor", "E at b = 0.25 (best heuristic)", "E, everything fetched", "A, everything fetched"], rows,
                               "visible counts, test lists 200-299: how far counts alone go."))
    # Figure: AUROC against budget for scorers A, C, D (hidden), one panel per dataset.
    fig, axes = plt.subplots(2, 3, figsize=(9, 3.6))
    col = {"A": "#898781", "C": "#eb6834", "D": "#2a78d6"}
    lab = {"A": "trained on complete graphs", "C": "trained on lookup-shaped views", "D": "also told what is missing"}
    for ax, (d, t) in zip(axes.ravel(), DATASETS):
        T = tabs.get((d, "hid"))
        if T:
            xs = [0.125] + BUDGETS
            for x in ("A", "C", "D"):
                if x not in T:
                    continue
                ys = [np.mean(list(T[x][k].values())) if k in T[x] else np.nan for k in [("zero", "zero")] + [(pol, b) for b in BUDGETS]]
                ax.plot(xs, ys, marker="o", ms=4, lw=1.8, color=col[x], label=lab[x])
                ax.axhline(np.mean(list(T[x][("full", "full")].values())), color=col[x], ls=":", lw=1)
            ax.set_xscale("log", base=2)
            ax.set_xticks(xs, ["0"] + [f"{b:g}" for b in BUDGETS])
            ax.minorticks_off()
        ax.set_title(d, fontsize=8)
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("lookups per prospect", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("test AUROC per list", fontsize=8)
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    savefig(fig, "aware_scorer")
    return "\n\n".join(out)


def size_figures():
    """The row-count figures: what the old win is made of (visible counts, b = 1/4) and the frontiers with the count floor."""
    d3 = []
    for d, t in DATASETS:
        lists = final_lists(d, t, "vis", 32, "test")
        c = load(odir(d, t) / ("counts_frb_test.json" if d == "rel-trial" else "counts_d_test.json"))
        if not lists:
            continue
        b = 0.25
        b7 = best_heuristic(lists, b)
        sz = best_heuristic(lists, b, pool=SIZE_RULES)
        row = {"d": SHORT[d], "learned": paired(lists, ours_of(d, "vis"), b7, b), "size": paired(lists, sz, b7, b),
               "nosize": paired(lists, "learned_sage_eig_v5nosize", b7, b)}
        if c:
            f = {L["seed"]: max((L[k]["auroc"] for k in ("counts",) if L[k]["auroc"] is not None), default=None) for L in c["lists"]}
            v = [f[L["seed"]] - at(L, b7, b) for L in lists if f.get(L["seed"]) is not None and at(L, b7, b) is not None]
            if len(v) > 1:
                lo, hi = bootstrap_ci(v)
                row["counts"] = {"mean": float(np.mean(v)), "lo": lo, "hi": hi}
        d3.append(row)
    if not d3:
        return "size figures: not available"
    fig, ax = plt.subplots(figsize=(8, 2.5))
    series = [("learned", "learned value, sees row counts", "#c2185b"), ("nosize", "learned value, row counts removed", "#e8a0bf"),
              ("size", "best size heuristic (e.g. most rows first)", "#2a78d6"), ("counts", "row counts only, no lookups at all", "#898781")]
    w = 0.2
    for j, (k, lab, col) in enumerate(series):
        for i, r in enumerate(d3):
            x = r.get(k)
            if x:
                ax.bar(i + (j - 1.5) * w, x["mean"], w, color=col, yerr=[[x["mean"] - x["lo"]], [x["hi"] - x["mean"]]], capsize=2,
                       label=lab if not ax.get_legend_handles_labels()[1].count(lab) else None)
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xticks(range(len(d3)), [r["d"] for r in d3])
    ax.set_ylabel("AUROC minus the best of the\noriginal seven heuristics", fontsize=8)
    style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    savefig(fig, "size_effect")
    rows = [[r["d"]] + [fmt_d(r[k]) if r.get(k) else "n/a" for k, _, _ in series] for r in d3]
    md = write_table("size_effect", ["dataset"] + [lab for _, lab, _ in series], rows,
                     "Visible counts, rounds of 32, b = 0.25, test lists 100-199: AUROC minus the best of the original seven heuristics.")
    # Frontiers with the count floor (rel-stack, rel-hm, rel-amazon).
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.5))
    for ax, d in zip(axes, ("rel-stack", "rel-hm", "rel-amazon")):
        t = dict(DATASETS)[d]
        lists = final_lists(d, t, "vis", 32, "test")
        c = load(odir(d, t) / "counts_d_test.json")
        if not lists or not c:
            continue
        pols = [("case_local_ordered" if d == "rel-stack" else "case_local", "best original heuristic", "#898781"),
                ("busiest_first_ordered" if d == "rel-stack" else "most_rows_first", "size heuristic", "#2a78d6"),
                (ours_of(d, "vis"), "learned (sees counts)", "#c2185b"), ("learned_sage_eig_v5nosize", "learned (counts removed)", "#e8a0bf")]
        for p_, lab, col in pols:
            ax.plot(BUDGETS, [mean_of(lists, p_, b)[0] for b in BUDGETS], marker="o", ms=4, lw=1.8, color=col, label=lab)
        fl = max(np.mean([L[k]["auroc"] for L in c["lists"] if L[k]["auroc"] is not None]) for k in ("counts", "counts_gnn", "lgbm"))
        ax.axhline(fl, color="#1baf7a", lw=1.4, ls="-.", label="row counts, no lookups")
        ax.axhline(np.mean([L["zero"]["auroc"] for L in lists if L["zero"]["auroc"] is not None]), color="#52514e", ls=":", lw=1, label="scorer, no lookups")
        ax.axhline(np.mean([L["full"]["auroc"] for L in lists if L["full"]["auroc"] is not None]), color="#52514e", ls="--", lw=1, label="everything fetched")
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS, [f"{b:g}" for b in BUDGETS])
        ax.minorticks_off()
        ax.set_title(d, fontsize=8)
        ax.set_xlabel("lookups per prospect", fontsize=8)
        style(ax)
    axes[0].set_ylabel("test AUROC per list", fontsize=8)
    h_, l_ = axes[-1].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=7, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.24))
    savefig(fig, "size_frontiers")
    # Hidden counts: learned minus best heuristic per dataset (the final comparison).
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for j, b in enumerate((0.25, 0.5, 1.0)):
        for i, (d, t) in enumerate(DATASETS):
            lists = final_lists(d, t, "hid", 32, "test")
            if not lists:
                continue
            r = paired(lists, ours_of(d, "hid"), best_heuristic(lists, b), b)
            ax.bar(i + (j - 1) * 0.26, r["mean"], 0.26, yerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], capsize=2,
                   color=["#c2185b", "#e07aa6", "#f4c2d7"][j], label=f"{b:g} lookups/prospect" if i == 0 else None)
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xticks(range(6), [SHORT[d] for d, _ in DATASETS])
    ax.set_ylabel("AUROC gain over\nbest heuristic", fontsize=8)
    style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=3)
    savefig(fig, "hidden_gain")
    # Overlap of the researched prospects (descriptive, validation 1200-1219).
    rows = []
    for d, t in DATASETS:
        f = odir(d, t) / "frontier_ov.json"
        if not f.exists():
            continue
        lists = json.loads(f.read_text())["lists"]
        ours = ours_of(d, "vis")
        ov = {}
        for p_ in ("case_local", "most_rows_first", "busiest_first", "busiest_first_ordered", "learned_sage_eig_v5nosize"):
            v = []
            for L in lists:
                g = lambda q: next((set(np.flatnonzero(np.array(r["spent"]) > 0)) for r in L["policies"].get(q, []) if abs(r["budget"] - 0.25) < 1e-9 and "spent" in r), None)
                a, b_ = g(ours), g(p_)
                if a and b_:
                    v.append(len(a & b_) / max(len(a), 1))
            ov[p_] = f"{100 * np.mean(v):.0f}%" if v else "n/a"
        rows.append([SHORT[d]] + [ov[k] for k in ("most_rows_first", "busiest_first_ordered", "case_local", "learned_sage_eig_v5nosize")])
    if rows:
        md += "\n\n" + write_table("overlap", ["dataset", "most rows first", "busiest first (ordered)", "case-local", "learned, row counts removed"], rows,
                                   "Of the prospects the size-using learned policy researches at b = 0.25, the share each policy also researches "
                                   "(validation lists 1200-1219; 32 of 128 prospects at most, so random overlap is about 25%).")
    return md


def gain_section():
    """Which inputs the LightGBM value model (EIG target, sizes included) uses: share of total gain per input."""
    import lightgbm as lgb
    from wtl.value import action_feature_names
    rows = []
    for d, t in DATASETS:
        f, j = odir(d, t) / "value_lgbm_eig_v3.txt", odir(d, t) / "value_lgbm_eig_v3.json"
        if not f.exists() or not j.exists():
            continue
        names = action_feature_names(json.loads(j.read_text())["tables"])
        g = lgb.Booster(model_file=str(f)).feature_importance("gain")
        g = g / g.sum()
        top = np.argsort(-g)[:3]
        rows.append([SHORT[d], f"{100 * g[names.index('log_rows')]:.0f}%"] + [f"{names[i]} ({100 * g[i]:.0f}%)" for i in top])
        NUMBERS[f"gain_log_rows_{SHORT[d]}"] = float(g[names.index("log_rows")])
    return write_table("value_gain", ["dataset", "share of gain from log_rows", "top input", "second", "third"], rows,
                       "LightGBM value model (EIG target, trained with row counts): share of total split gain. log_rows = log(1 + rows "
                       "the pull would return).")


def final_compact():
    """Main-text tables of the final comparisons: the four information settings, and every learned variant with hidden counts."""
    from wtl.metrics import bootstrap_p, holm
    out, rows = [], []
    cols = [("hid", 32), ("hid", 8), ("vis", 32), ("vis", 8)]
    res = {}
    for st, rs in cols:
        pool, tests = HEUR + (SIZE_RULES if st == "vis" else []), []
        for d, t in DATASETS:
            lists = final_lists(d, t, st, rs, "test")
            for b in (0.25, 0.5, 1.0):
                bh = best_heuristic(lists, b, pool=pool) if lists else None
                r = paired(lists, ours_of(d, st), bh, b) if bh else None
                res[(st, rs, d, b)] = r
                if r and b in (0.25, 0.5):
                    tests.append((d, b, r, bootstrap_p(diffs(lists, ours_of(d, st), bh, b))))
        for (d, b, r, _), a in zip(tests, holm([x[3] for x in tests])):
            r["holm"] = a
    for d, t in DATASETS:
        for b in (0.25, 0.5):
            cells = []
            for st, rs in cols:
                r = res.get((st, rs, d, b))
                cells.append("n/a" if not r else fmt_s(r) + (" (H)" if r.get("holm", 1) <= 0.05 else ""))
            rows.append([SHORT[d], b] + cells)
    out.append(write_table("final_compact", ["dataset", "b", "hidden, rounds of 32", "hidden, rounds of 8", "visible, rounds of 32", "visible, rounds of 8"],
                           rows, "Learned value (SAGE, EIG) minus the best heuristic, test lists 100-199, AUROC. * = 95% CI excludes 0; (H) = "
                                 "significant after Holm over the column's 12 comparisons at b = 0.25 and 0.5."))
    rows = []
    for d, t in DATASETS:
        lists = frontier(d, t, "f_hid8_test")
        if not lists:
            continue
        n = "v5hrb" if d == "rel-trial" else "v5h"
        for b in (0.25, 0.5):
            bh = best_heuristic(lists, b)
            pols = [f"learned_sage_eig_{n}", f"learned_gat_eig_{n}k", f"learned_transformer_eig_{n}k", f"learned_mlp_eig_{n}", f"learned_lgbm_eig_{n}k", f"learned_sage_batch_{n}b",
                    f"learned_knn_batch_{n}b", f"inst_sage_eig_{n}", f"inst_sage_batch_{n}b"]
            rows.append([SHORT[d], b] + [fmt_s(paired(lists, p_, bh, b)) for p_ in pols])
    out.append(write_table("addf_compact", ["dataset", "b", "SAGE", "GAT", "transf.", "MLP", "LightGBM", "DIME-style", "ACO-style", "per person, EIG", "per person, DIME"],
                           rows, "Hidden counts, rounds of 8, test lists 100-199: each learned policy minus the best heuristic, AUROC."))
    # Where the graph is, in the scorer: GNN minus graph-free, and the two shuffles.
    rows = []
    for d, t in DATASETS:
        fl = [load(odir(d, t) / f"flat_lgbm{'_fix' if d == 'rel-event' else '_g'}_seed{s_}.json") for s_ in (0, 1, 2)]
        fl = [f for f in fl if f and "gnn" in f["val"]["1.0"]]
        ew = [load(odir(d, t) / f"rdl_full_drop_ep20_seed{s_}{TAG.get(d, '')}_eval_within.json") for s_ in (0, 1, 2)]
        ew = [r for r in ew if r]
        dl = lambda v: ms([r["val"][v]["1.0"]["roc_auc"] - r["val"]["base"]["1.0"]["roc_auc"] for r in ew], 4) if ew else "n/a"
        g = lambda p_: ms([f["val"][p_]["gnn_minus_flat_list_auroc"]["mean"] for f in fl]) if fl else "n/a"
        rows.append([SHORT[d], len(fl), g("1.0"), g("0.5"), dl("rwwithin"), dl("rwnontarget")])
    out.append(write_table("graph_audit", ["dataset", "seeds", "GNN - graph-free, all rows", "GNN - graph-free, half the rows", "shuffle within a person",
                                           "shuffle across people"], rows,
                           "Validation AUROC, all rows revealed unless stated: the GNN minus a graph-free LightGBM on identical rows, and the change "
                           "when the GNN's non-target links are re-paired (3 scorer seeds)."))
    # Synthetic grid with hidden counts (figure).
    cells = ["snone-w0", "snone-w1", "smid-w0", "smid-w1", "shigh-w0", "shigh-w1"]
    lab = {"snone": "0%", "smid": "18%", "shigh": "49%"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    pal = {"snone": "#898781", "smid": "#2a78d6", "shigh": "#c2185b"}
    path = Path("outputs") / "synth" / "summary.json"
    S = json.loads(path.read_text()) if path.exists() else {}
    for i, c in enumerate(cells):
        v = S.get(f"synth-{c}", {}).get("scorer_seeds", {})
        g = [x["1.0"]["mean"] for x in v.values() if "1.0" in x]
        if g:
            axes[0].bar(i, np.mean(g), 0.7, yerr=np.std(g, ddof=1) if len(g) > 1 else 0, capsize=2, color=pal[c.split("-")[0]], alpha=1 if c.endswith("w1") else 0.45)
    axes[0].set_xticks(range(6), [f"{lab[c.split('-')[0]]}\n{'pairing' if c.endswith('w1') else 'means'}" for c in cells], fontsize=7)
    axes[0].set_title("(a) scorer: GNN minus graph-free", fontsize=8)
    for c in cells:
        f = Path("outputs") / f"synth-{c}" / "user-label" / "frontier_gridh.json"
        if not f.exists() or f.stat().st_size == 0:
            continue
        lists = json.loads(f.read_text())["lists"]
        key, ls = c.split("-")[0], "-" if c.endswith("w1") else "--"
        lb = f"{lab[key]} shared, {'pairing' if c.endswith('w1') else 'means'}"
        y1, y2 = [], []
        for b in BUDGETS:
            v = [paired(lists, f"learned_sage_eig_{tg}", f"learned_mlp_eig_{tg}", b) for tg in ("v5h", "v5hs1", "v5hs2")]
            y1.append(np.mean([x["mean"] for x in v if x]))
            x = paired(lists, "learned_sage_eig_v5h", "learned_sage_eig_v5h@noshare", b)
            y2.append(x["mean"] if x else np.nan)
        axes[1].plot(BUDGETS, y1, marker="o", ms=3, lw=1.5, ls=ls, color=pal[key], label=lb)
        axes[2].plot(BUDGETS, y2, marker="o", ms=3, lw=1.5, ls=ls, color=pal[key], label=lb)
    axes[1].set_title("(b) value model: message passing minus none", fontsize=8)
    axes[2].set_title("(c) learned policy: sharing minus no sharing", fontsize=8)
    for ax in axes:
        ax.axhline(0, color="#52514e", lw=0.8)
        style(ax)
    for ax in axes[1:]:
        ax.set_xscale("log", base=2); ax.set_xticks(BUDGETS, [f"{b:g}" for b in BUDGETS]); ax.minorticks_off()
        ax.set_xlabel("lookups per prospect", fontsize=8)
        ax.set_ylim(-0.03, 0.04)
    axes[0].set_ylabel("AUROC difference", fontsize=8)
    axes[2].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    savefig(fig, "synth_hidden")
    return "\n\n".join(out)


def paper_tables():
    """Narrow versions of the widest tables for the paper's appendix: stars instead of intervals, b = 0.25 and 0.5 (and 1)."""
    out, rows = [], []
    for d, t in DATASETS:                                                    # the registered test day
        lists = frontier(d, t, f"test_{d}")
        for b in (0.25, 0.5, 1.0) if lists else ():
            bh = best_heuristic(lists, b)
            z = np.mean([L["zero"]["auroc"] for L in lists if L["zero"]["auroc"] is not None])
            f = np.mean([L["full"]["auroc"] for L in lists if L["full"]["auroc"] is not None])
            mu = lambda q: "—" if mean_of(lists, q, b)[0] is None else f"{mean_of(lists, q, b)[0]:.3f}"
            rows.append([SHORT[d], b, f"{z:.3f}", f"{f:.3f}", f"{NICE.get(bh, bh)} {mean_of(lists, bh, b)[0]:.3f}",
                         fmt_d(paired(lists, "learned_sage_eig_v3", bh, b)), mu("eig_greedy_all"), mu("oracle_greedy_all")])
    out.append(write_table("p_test_main", ["dataset", "b", "zero", "full", "best heuristic", "learned SAGE - best heuristic", "exact EIG", "oracle (labels)"], rows,
                           "Registered test day (lists 0-99), AUROC per list."))
    rows = []
    for d, t in DATASETS:                                                    # value seeds on the registered lists
        lists = frontier(d, t, f"test2_{d}")
        for b in (0.25, 0.5) if lists else ():
            bh = best_heuristic(lists, b)
            rows.append([SHORT[d], b] + [fmt_s(paired(lists, f"learned_{k}_eig_v3{s_}", bh, b)) for k, s_ in T2_SEEDS])
    out.append(write_table("p_test2_seeds", ["dataset", "b", "SAGE seed 0", "SAGE seed 1", "SAGE seed 2", "MLP seed 0", "MLP seed 1", "MLP seed 2"], rows,
                           "Registered comparison rerun with three value-model seeds (learned minus best heuristic)."))
    rows = []
    for d, t in DATASETS:                                                    # cutoff-first (post hoc)
        lists = frontier(d, t, f"test4_{d}")
        for b in (0.25, 0.5) if lists else ():
            bh, bc = best_heuristic(lists, b), best_heuristic(lists, b, pool=CUTOFF)
            rows.append([SHORT[d], b, fmt_s(paired(lists, "learned_sage_eig_v3", bh, b)), fmt_s(paired(lists, bc, bh, b)),
                         fmt_s(paired(lists, "learned_sage_eig_v3", bc, b))])
    out.append(write_table("p_addc_test4", ["dataset", "b", "learned - best of the original 7", "cutoff-first - best of 7", "learned - cutoff-first"], rows,
                           "Post hoc, test lists 0-99: the cutoff-first heuristic."))
    rows = []
    for d, t in DATASETS:                                                    # the decomposition with counts visible
        lists, c = final_lists(d, t, "vis", 32, "test"), load(odir(d, t) / ("counts_frb_test.json" if d == "rel-trial" else "counts_d_test.json"))
        if not lists or not c:
            continue
        ours = ours_of(d, "vis")
        best_f = max(("counts", "counts_gnn", "lgbm"), key=lambda k: np.mean([L[k]["auroc"] for L in c["lists"] if L[k]["auroc"] is not None]))
        fl = {L["seed"]: L[best_f]["auroc"] for L in c["lists"] if L[best_f]["auroc"] is not None}
        for b in (0.25, 0.5):
            b7, bs = best_heuristic(lists, b), best_heuristic(lists, b, pool=HEUR + SIZE_RULES)
            v = [at(L, ours, b) - fl[L["seed"]] for L in lists if L["seed"] in fl and at(L, ours, b) is not None]
            lo, hi = bootstrap_ci(v)
            has = any("learned_sage_eig_v5nosize" in L["policies"] for L in lists)
            rows.append([SHORT[d], b, fmt_s(paired(lists, ours, b7, b)), fmt_s(paired(lists, ours, bs, b)),
                         fmt_s(paired(lists, "learned_sage_eig_v5nosize", b7, b)) if has else "—",
                         fmt_s(paired(lists, "learned_sage_eig_v5nosize", ours, b)) if has else "—", fmt_s({"mean": float(np.mean(v)), "lo": lo, "hi": hi})])
    out.append(write_table("p_vis32", ["dataset", "b", "learned - best of 7", "learned - best incl. size", "no-size value - best of 7", "no-size - learned", "learned - best count floor"], rows,
                           "Visible counts, rounds of 32, test lists 100-199: the decomposition."))
    rows = []
    for N, lab in G_SETTINGS:
        for d, t in DATASETS:
            L = frontier(d, t, f"{N}_conf")
            for b in (0.25, 0.5) if len(L) >= 50 else ():
                bh = best_heuristic(L, b, pool=g_pool(N))
                rows.append([lab, SHORT[d], b, f"{NICE.get(bh, bh)} {mean_of(L, bh, b)[0]:.3f}", fmt_s(paired(L, G_SELECTED[N], bh, b))])
    half = (len(rows) + 1) // 2
    two = [list(a) + list(b) for a, b in zip(rows[:half], rows[half:] + [[""] * 5] * (half - len(rows[half:])))]
    h5 = ["setting", "dataset", "b", "best heuristic", "learned - best"]
    out.append(write_table("p_gonogo", h5 + h5, two, "Go / no-go lists 1400-1449: selected candidate per setting, AUROC."))
    return "\n\n".join(out)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    parts = [("Datasets and call lists", datasets_section()),
             ("Scorers: architectures, training regimes, graph-free and own-row baselines", scorer_section()),
             ("Graph-free scorer vs GNN on identical rows", flat_section()),
             ("Graph-structure ablations of the scorer", ablation_section()),
             ("Pre-registered test-day evaluation", test_section()),
             ("Learned values with and without message passing", kinds_section()),
             ("Value models without the lookup-prospect graph", value_ablation_section()),
             ("No-sharing control", sharing_section()),
             ("Scorers under chosen lookups", extra_scorers_section()),
             ("Subsets and who gets researched", subsets_section()),
             ("What policies spend lookups on", fetch_section()),
             ("Sharing vs gain across datasets", cross_dataset_sharing()),
             ("Table values", table_value_section()),
             ("List size", robustness_section()),
             ("Multiple comparisons (Holm-Bonferroni), first test day", holm_section()),
             ("When the learned value helps", applicability_section()),
             ("Test-day replication: value-model seeds and AFA baselines", test2_section()),
             ("Scorer seeds: the full pipeline repeated", scorer_seed_section()),
             ("Heterogeneous prices", pages_section()),
             ("Two-step what-if probe", lookahead_section()),
             ("Planning time", timing_section()),
             ("Synthetic sharing x wiring grid", synth_section()),
             ("Recalibrating the scorer (post hoc)", calibration_section()),
             ("Cutoff-first triage, no-cutoff value, partial-view scorer", addendum_c_section()),
             ("Row counts visible or hidden", addendum_d_section()),
             ("Pairing, rel-trial settings, synthetic message passing", addendum_e_section()),
             ("Final comparisons and hidden-count reruns", addendum_f_section()),
             ("A scorer that knows what is missing, paged lookups", addendum_g_section()),
             ("Scorers that know what is missing (test)", addendum_h_section()),
             ("Final comparisons, compact", final_compact()),
             ("Paper-sized tables", paper_tables()),
             ("What the value model uses", gain_section()),
             ("Row-count figures", size_figures()),
             ("Compact main-text tables", compact_tables()),
             ("Rollout frames", rollout_figures())]
    for d, t in DATASETS:
        frontier_figure(d, t, f"test_{d}", f"frontier_test_{SHORT[d]}",
                        ["case_local", "coverage", "breadth_then_share", "learned_sage_eig_v3", "learned_mlp_eig_v3",
                         "eig_greedy_all", "oracle_greedy_all"], f"{d} test day")
    doc = ["# Results (generated by scripts/analysis/make_report.py; do not edit by hand)", ""]
    for title, body in parts:
        doc += [f"## {title}", "", body, ""]
    doc += ["## Figures", ""] + [f"- figures/{p.name}" for p in sorted(FIG.glob("*.png")) if "rollout_" not in p.name]
    doc += ["", "## Missing inputs (not yet run or not synced)", ""] + [f"- {m}" for m in sorted(set(MISSING))]
    (OUT / "RESULTS.md").write_text(encoding="utf-8", data="\n".join(doc) + "\n")
    (OUT / "numbers.json").write_text(encoding="utf-8", data=json.dumps(NUMBERS, indent=2))
    print(f"wrote {OUT}/RESULTS.md, {len(list(TAB.glob('*.md')))} tables, {len(list(FIG.glob('*.pdf')))} figures; "
          f"{len(set(MISSING))} missing inputs")


if __name__ == "__main__":
    main()
