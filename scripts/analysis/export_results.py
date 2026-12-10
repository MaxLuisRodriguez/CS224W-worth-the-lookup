"""Build the curated, public `results/` folder from the private outputs and report tables.

Writes small files behind every number in the paper and the blog, and nothing else:
  results/test_day/<dataset>.json        the pre-registered test day: per list, every policy's metrics per budget,
                                         plus each prospect's label and its zero- and full-information scores
  results/test_replication/<dataset>.json  the same test lists rerun with value-model seeds and AFA baselines
  results/scorer_seeds/<dataset>.json    the whole pipeline with scorer seeds 1 and 2 (heuristics + learned value)
  results/validation_scores/<dataset>.json  labels and full-information scores on validation lists 950-969
  results/tables/*.csv                   every results table (as in the paper), one CSV each
  results/synthetic/summary.json         the synthetic sharing x wiring grid
Follow-up analyses (new lists; AUROC records only, to keep the files small):
  results/matched_counts/<dataset>.json  counts hidden from / visible to every policy, rounds of 32 and 8, test lists
                                         100-199, plus the no-lookup models that use row counts (post Sections 6-7)
  results/policy_variants/<dataset>.json every value model with counts hidden, scorer seeds 1 and 2, and the
                                         per-person policy with counts visible (post Section 7)
  results/scorer_training/<dataset>.json scorers trained on complete graphs, random hiding, lookup-shaped views and
                                         views plus state, evaluated on the same rows, three seeds (post Section 8)
  results/graph_audit/<dataset>.json     graph-free LightGBM vs the GNN and the rewiring tests (post Section 9.1)
  results/synthetic/policies/<db>.json   learned policies on the synthetic databases, counts hidden (post Section 9.3)
  results/synthetic/scorers/<db>.json    GNN vs graph-free scorer, complete-graph and random-hiding GNN training
No run arguments, database ids, paths or machine details are copied.

How to run (from the repo root, after make_report.py):
    python scripts/analysis/export_results.py --out release/results
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

DATASETS = [("rel-event", "user-ignore"), ("rel-stack", "user-engagement"), ("rel-trial", "study-outcome"),
            ("rel-avito", "user-clicks"), ("rel-hm", "user-churn"), ("rel-amazon", "user-churn")]
SCORER = {"rel-event": "GraphSAGE, full training, seed 0 (users.joinedAt and the target row's age removed)"}
REC_KEYS = ("budget", "cost", "auroc", "ap", "p_at_k", "plan_s", "rounds")


def r4(v):
    return None if v is None else (round(v, 4) if isinstance(v, float) else v)


def metrics(m):
    return {k: r4(m.get(k)) for k in ("auroc", "ap", "p_at_k")}


def frontier(d, t, name):
    """A frontier's lists from frontier_<name>.json or its shards (non-empty files; a list seed counts once)."""
    base = Path("outputs") / d / t
    one = base / f"frontier_{name}.json"
    files = [one] if one.exists() and one.stat().st_size else sorted(
        p for p in base.glob(f"frontier_{name}_s*.json")
        if p.stem[len(f"frontier_{name}_s"):].isdigit() and p.stat().st_size)
    lists, seen = [], set()
    for p in files:
        for L in json.loads(p.read_text())["lists"]:
            if L["seed"] not in seen:
                seen.add(L["seed"]); lists.append(L)
    return sorted(lists, key=lambda L: L["seed"])


def compact(L, prospects=False):
    out = {"list_seed": L["seed"], "full_cost": L["full_cost"], "shared": r4(L["shared"]),
           "zero": metrics(L["zero"]), "full": metrics(L["full"]),
           "policies": {name: [{k: r4(r[k]) for k in REC_KEYS if k in r} for r in recs]
                        for name, recs in L["policies"].items() if "@" not in name}}
    if prospects and "prospects" in L:
        P = L["prospects"]
        out["prospects"] = {"y": P["y"], "zero_scores": [r4(s) for s in P["zero_scores"]],
                            "full_scores": [r4(s) for s in P["full_scores"]]}
    return out


DB = {d: t for d, t in DATASETS}
SYNTH = [f"synth-s{s}-w{w}" for s in ("none", "mid", "high") for w in (0, 1)]


def regime(run):
    """A scorer run name -> the training regime it stands for (post Section 8)."""
    if "aware-visible" in run:
        return "views_plus_state_visible"
    if "aware-hidden" in run:
        return "views_plus_state"
    if "rdl_pulls" in run:
        return "lookup_views"
    if "rdl_random" in run:
        return "random_hiding"
    return "complete_graph"


def lean(L, rename=None):
    """One list with AUROC records only; `rename` maps the scorer after '@' in a policy name (or None to keep it)."""
    def name(n):
        if "@" not in n or rename is None:
            return n
        head, _, run = n.rpartition("@")
        return f"{head}@{rename(run)}"
    out = {"list_seed": L["seed"], "full_cost": L["full_cost"], "shared": r4(L["shared"]),
           "zero_auroc": r4(L["zero"].get("auroc")), "full_auroc": r4(L["full"].get("auroc")),
           "policies": {name(n): [[r4(r["budget"]), r["cost"], r4(r.get("auroc"))] for r in recs]
                        for n, recs in L["policies"].items()}}
    for key in ("zero_extra", "full_extra"):
        if key in L:
            out[key.replace("_extra", "_auroc_other_scorers")] = {
                (rename(k) if rename else k): r4(v.get("auroc")) for k, v in L[key].items()}
    if "full_cost_noshare" in L:
        out["full_cost_noshare"] = L["full_cost_noshare"]
    return out


def lean_run(d, t, name, rename=None):
    lists = frontier(d, t, name)
    return [lean(L, rename) for L in lists] if lists else None


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() and p.stat().st_size else None


def round_all(x):
    if isinstance(x, dict):
        return {k: round_all(v) for k, v in x.items()}
    if isinstance(x, list):
        return [round_all(v) for v in x]
    return r4(x)


def export_followups(out):
    """The files behind the post's follow-up analyses (Sections 6-9)."""
    note = ("Each list: list_seed, full_cost, shared, zero_auroc, full_auroc, and per policy a list of "
            "[budget (lookups per prospect), lookups paid, AUROC].")
    for d, t in DATASETS:
        o = Path("outputs") / d / t
        meta = {"dataset": d, "task": t, "list_size": 128, "format": note}
        fin = (lambda s, rs: f"frb_{s}{rs}_test") if d == "rel-trial" else (lambda s, rs: f"d_{s}{rs}_test")
        counts = load_json(o / ("counts_frb_test.json" if d == "rel-trial" else "counts_d_test.json"))
        write(out / "matched_counts" / f"{d}.json", {
            **meta, "split": "test", "lists": "100-199",
            "scorer": "RelBench configuration (mean aggregation, lr 0.0001)" if d == "rel-trial" else "complete-graph GNN, seed 0",
            **{f"{lab}_rounds_of_{rs}": lean_run(d, t, fin(s, rs)) for s, lab in (("hid", "hidden_counts"), ("vis", "visible_counts"))
               for rs in (32, 8)},
            "no_lookup_count_models": None if not counts else {
                "tables": counts.get("tables"),
                "lists": [{"list_seed": L["seed"], **{k: r4(L[k]["auroc"]) for k in ("zero", "counts", "counts_gnn", "lgbm") if k in L}}
                          for L in counts["lists"]]}})
        write(out / "policy_variants" / f"{d}.json", {
            **meta, "split": "test", "lists": "100-199",
            "hidden_counts_all_value_models_rounds_of_8": lean_run(d, t, "f_hid8_test"),
            "hidden_counts_all_value_models_rounds_of_32": lean_run(d, t, "f_hid32_test"),
            "hidden_counts_scorer_seed_1": lean_run(d, t, "f_sc1_test"),
            "hidden_counts_scorer_seed_2": lean_run(d, t, "f_sc2_test"),
            "per_person_visible_counts_rounds_of_32": lean_run(d, t, "i2_vis32_test"),
            "per_person_visible_counts_rounds_of_8": lean_run(d, t, "i2_vis8_test")})
        write(out / "scorer_training" / f"{d}.json", {
            **meta, "split": "test", "lists": "200-299", "base_scorer": "complete_graph",
            **{f"{lab}_scorer_seed_{s}": lean_run(d, t, f"h_{st}_test_sc{s}", regime)
               for st, lab in (("hid", "hidden_counts"), ("vis", "visible_counts")) for s in (0, 1, 2)},
            "value_models_with_views_plus_state_scorer": {
                "split": "validation", "lists": "1400-1449",
                **{g: {"counts": "hidden" if g.startswith("gh") else "visible",
                       "rows_per_pull": "all" if g.endswith("h0") or g.endswith("v0") else 10,
                       "base_scorer": "views_plus_state" if g.startswith("gh") else "views_plus_state_visible",
                       "lists_data": lean_run(d, t, f"{g}_conf", regime)}
                   for g in ("gh0", "gh10", "gv0", "gv10")}}})
        tag = "_fix" if d == "rel-event" else ""
        flat = [load_json(o / f"flat_lgbm{'_fix' if d == 'rel-event' else '_g'}_seed{s}.json") for s in (0, 1, 2)]
        within = [load_json(o / f"rdl_full_drop_ep20_seed{s}{tag}_eval_within.json") for s in (0, 1, 2)]
        struct = [load_json(o / f"rdl_full_drop_ep20_seed{s}{tag}_eval_structure.json") for s in (0, 1, 2)]
        write(out / "graph_audit" / f"{d}.json", {
            "dataset": d, "task": t, "split": "validation",
            "format": "Keys of 'val' are the share p of rows revealed (1.0 = complete information).",
            "graph_free_vs_gnn": [None if f is None else {"seed": s, "val": round_all(f["val"]),
                                                         "top_features": round_all(f.get("top_features", [])[:15])}
                                  for s, f in enumerate(flat)],
            "rewiring": [None if w is None else {"seed": s, "variants": w["variants"], "val": round_all(w["val"]),
                                                 **({"val_all_edges": round_all(x["val"])} if x else {})}
                         for s, (w, x) in enumerate(zip(within, struct))]})
    for c in SYNTH:
        o = Path("outputs") / c / "user-label"
        gridh = frontier(c, "user-label", "gridh")
        if gridh:
            write(out / "synthetic" / "policies" / f"{c}.json",
                  {"database": c, "split": "validation", "lists": "200-249", "counts": "hidden", "round_size": 8,
                   "format": note + " '@noshare' = the same policy with the shared cache turned off.",
                   "lists_data": [lean(L) for L in gridh]})
        sc = {"complete_graph_gnn": [], "random_hiding_gnn": []}
        for s in (0, 1, 2):
            f0, f1 = load_json(o / f"flat_lgbm_seed{s}.json"), load_json(o / f"flat_lgbm_rnd_seed{s}.json")
            if f0:
                sc["complete_graph_gnn"].append({"seed": s, "val": round_all(f0["val"])})
            if f1:
                sc["random_hiding_gnn"].append({"seed": s, "val": round_all(f1["val"])})
        if any(sc.values()):
            write(out / "synthetic" / "scorers" / f"{c}.json",
                  {"database": c, "split": "validation",
                   "format": "Keys of 'val' are the share p of rows revealed; each holds the graph-free LightGBM "
                             "('flat'), the GNN ('gnn') and their per-list AUROC difference.", **sc})


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


def md_table_to_csv(md_path, csv_path):
    """Convert one markdown table (with an optional caption line above it) to CSV."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    rows = [l for l in lines if l.startswith("|")]
    if len(rows) < 3:
        return False
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [cells[0]] + cells[2:]                                   # drop the |---| separator row
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(cells)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="release/results")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    for d, t in DATASETS:
        meta = {"dataset": d, "task": t, "list_size": 128,
                "scorer": SCORER.get(d, "GraphSAGE, full training, seed 0")}
        test = frontier(d, t, f"test_{d}")
        write(out / "test_day" / f"{d}.json", {**meta, "split": "test", "lists": [compact(L, True) for L in test]})
        rep = frontier(d, t, f"test2_{d}")
        write(out / "test_replication" / f"{d}.json",
              {**meta, "split": "test", "note": "same test lists rerun; neighborhoods over the sampling caps resampled",
               "lists": [compact(L) for L in rep]})
        seeds = {f"scorer_seed_{s}": [compact(L) for L in frontier(d, t, f"test_sc{s}_{d}")] for s in (1, 2)}
        write(out / "scorer_seeds" / f"{d}.json", {**meta, "split": "test", **seeds})
        val = frontier(d, t, "valscores")
        write(out / "validation_scores" / f"{d}.json",
              {**meta, "split": "validation", "lists": [{"list_seed": L["seed"],
                                                          "y": L["prospects"]["y"],
                                                          "full_scores": [r4(s) for s in L["prospects"]["full_scores"]]}
                                                         for L in val if "prospects" in L]})
        print(d, len(test), "test lists,", len(rep), "replication,", [len(v) for v in seeds.values()], "seed runs,",
              len(val), "validation lists")
    n = 0
    for p in sorted(Path("report/tables").glob("*.md")):
        n += md_table_to_csv(p, (out / "tables").joinpath(p.stem + ".csv")) if (out / "tables").mkdir(
            parents=True, exist_ok=True) is None else 0
    export_followups(out)
    synth = Path("outputs/synth/summary.json")
    if synth.exists():
        write(out / "synthetic" / "summary.json", json.loads(synth.read_text()))
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{n} tables; {sum(1 for f in out.rglob('*') if f.is_file())} files, {total / 1e6:.1f} MB in {out}")


if __name__ == "__main__":
    main()
