"""Run the full pipeline on synthetic grid cells (wtl.synth): scorer, graph-free scorer, value models, frontier.

What this answers:
    In data where entity sharing and wiring signal are set by hand, when does graph structure help
    (a) the scorer (GNN vs a graph-free model on the same rows) and (b) the lookup policy (a learned value with
    message passing vs without vs graph-blind, and lists with vs without shared entities)?

Steps per cell (each skipped when its output exists, so the script can be re-run after an interruption):
    1. train_rdl.py      GraphSAGE scorer, full neighborhoods, drop mode     rdl_full_drop_ep<E>_seed0
    2. train_flat.py     graph-free LightGBM, paired against step 1          flat_lgbm_seed0
    3. gen_value_data.py value data on training-day lists                   value_data_v2_0
    4. train_value.py    sage and mlp values, eig target, v3 loss           value_*_eig_v3
    5. train_value.py    graph-blind sage value (--ablate blind)            value_sage_eig_v3blind
    6. run_frontier.py   validation lists, heuristics + learned values, --share both, flat scorer on the same rows
                                                                             frontier_grid
With --extra_seeds 1 2 (seed robustness, after the steps above):
    7. train_rdl.py + train_flat.py with each extra seed                    rdl_..._seed<s>, flat_lgbm_seed<s>
    8. train_value.py sage and mlp with each extra seed (same value data)   value_*_eig_v3s<s>
    9. run_frontier.py   heuristics + every seed of both value kinds (seed-0 scorer)   frontier_seeds

How to run (from the repo root, PYTHONPATH=src):
    python scripts/synthetic/synth_grid.py --cells synth-snone-w0 synth-smid-w1 ...       (default: all six cells)
    python scripts/synthetic/synth_grid.py --smoke                                       (tiny settings, for testing)

Writes outputs/<cell>/user-label/... and a log per step in outputs/<cell>/user-label/logs/.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

CELLS = [f"synth-s{s}-w{w}" for s in ("none", "mid", "high") for w in ("0", "1")]
TASK = "user-label"
HEUR = "random case_local uncertainty coverage breadth_then_share"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="+", default=CELLS)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--value_lists", type=int, default=100)
    parser.add_argument("--candidates", type=int, default=96)
    parser.add_argument("--value_epochs", type=int, default=20)
    parser.add_argument("--frontier_lists", type=int, default=50)
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.25, 0.5, 1, 2, 4])
    parser.add_argument("--extra_seeds", type=int, nargs="*", default=[])
    parser.add_argument("--smoke", action="store_true", help="tiny settings to test the plumbing")
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.value_lists, args.candidates, args.value_epochs, args.frontier_lists = 1, 2, 16, 2, 2
        args.budgets = [0.25, 0.5]
    py = sys.executable
    # The steps live in sibling stage folders (scripts/scorer, scripts/value, scripts/retrieval).
    scripts = Path(__file__).resolve().parent.parent
    where = {p.name: p for p in scripts.glob("*/*.py")}
    for cell in args.cells:
        out = Path("outputs") / cell / TASK
        (out / "logs").mkdir(parents=True, exist_ok=True)
        d = ["--dataset", cell, "--task", TASK]
        run = f"rdl_full_drop_ep{args.epochs}_seed0"
        steps = [
            ("train_rdl", f"{run}.json", ["train_rdl.py", *d, "--train_reveal", "full", "--epochs", str(args.epochs),
                                          "--seed", "0"] + (["--max_steps", "10"] if args.smoke else [])),
            ("train_flat", "flat_lgbm_seed0.json", ["train_flat.py", *d, "--compare_run", run, "--seed", "0"]
             + (["--max_batches", "3", "--max_rounds", "20"] if args.smoke else [])),
            ("gen_value", "value_data_v2_0.pt", ["gen_value_data.py", *d, "--run", run, "--lists", str(args.value_lists),
                                                 "--candidates", str(args.candidates), "--name", "v2_0"]),
            ("train_value", "value_summary_v3.json", ["train_value.py", *d, "--data", "v2_0", "--kinds", "sage", "mlp",
                                                      "--targets", "eig", "--epochs", str(args.value_epochs),
                                                      "--seed", "0", "--tag", "v3", "--loss", "standardized"]),
            ("train_value_blind", "value_summary_v3blind.json",
             ["train_value.py", *d, "--data", "v2_0", "--kinds", "sage", "--targets", "eig", "--epochs",
              str(args.value_epochs), "--seed", "0", "--tag", "v3blind", "--loss", "standardized", "--ablate", "blind"]),
            ("frontier", "frontier_grid.json",
             ["run_frontier.py", *d, "--run", run, "--name", "grid", "--lists", str(args.frontier_lists),
              "--budgets", *map(str, args.budgets),
              "--policies", *HEUR.split(), "learned_sage_eig_v3", "learned_mlp_eig_v3", "learned_sage_eig_v3blind",
              "--value_models", "sage:eig:v3", "mlp:eig:v3", "sage:eig:v3blind",
              "--share", "both", "--extra_scorers", "flat:flat_lgbm_seed0"]),
        ]
        for sd in args.extra_seeds:
            rs = f"rdl_full_drop_ep{args.epochs}_seed{sd}"
            steps += [
                (f"train_rdl_s{sd}", f"{rs}.json", ["train_rdl.py", *d, "--train_reveal", "full", "--epochs",
                                                   str(args.epochs), "--seed", str(sd)]
                 + (["--max_steps", "10"] if args.smoke else [])),
                (f"train_flat_s{sd}", f"flat_lgbm_seed{sd}.json", ["train_flat.py", *d, "--compare_run", rs,
                                                                   "--seed", str(sd)]
                 + (["--max_batches", "3", "--max_rounds", "20"] if args.smoke else [])),
                (f"train_value_s{sd}", f"value_summary_v3s{sd}.json",
                 ["train_value.py", *d, "--data", "v2_0", "--kinds", "sage", "mlp", "--targets", "eig", "--epochs",
                  str(args.value_epochs), "--seed", str(sd), "--tag", f"v3s{sd}", "--loss", "standardized"]),
            ]
        if args.extra_seeds:
            tags = ["v3"] + [f"v3s{sd}" for sd in args.extra_seeds]
            steps.append(("frontier_seeds", "frontier_seeds.json",
                          ["run_frontier.py", *d, "--run", run, "--name", "seeds", "--lists", str(args.frontier_lists),
                           "--budgets", *map(str, args.budgets), "--policies", *HEUR.split(),
                           *[f"learned_{k}_eig_{t}" for k in ("sage", "mlp") for t in tags],
                           "--value_models", *[f"{k}:eig:{t}" for k in ("sage", "mlp") for t in tags]]))
        for name, marker, cmd in steps:
            if (out / marker).exists():
                print(f"{cell}: {name} done already", flush=True)
                continue
            start = time.time()
            with open(out / "logs" / f"{name}.log", "w") as log:
                rc = subprocess.run([py, str(where[cmd[0]]), *cmd[1:]], stdout=log, stderr=subprocess.STDOUT,
                                    env=os.environ).returncode
            print(f"{cell}: {name} exit {rc} | {(time.time() - start) / 60:.1f} min", flush=True)
            if rc != 0:
                print(f"{cell}: stopping this cell; see {out / 'logs' / (name + '.log')}", flush=True)
                break


if __name__ == "__main__":
    main()
