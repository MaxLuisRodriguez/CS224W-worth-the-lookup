"""Evaluate an already-trained scorer under changed graph structure, without retraining (structure ablation).

What this answers:
    Does a normally trained GNN rely on the graph's wiring? For example, if the edges between a prospect's
    rows and the entities behind them are shuffled at test time (rewire=nontarget), how much does validation
    AUROC drop? A large drop means the trained model uses which entity hangs under which row; no drop means it
    only uses the prospect's own rows and their counts. train_rdl.py --rewire answers the companion question
    (can a model trained on rewired graphs do as well?).

Paired by design: every variant is scored on the SAME sampled batches and the same reveal draws as the
unchanged model ("base"), because the neighbor sampler is not reproducible across separate runs (two
evaluations of one model can differ by ~0.01 AUROC on rel-f1 from sampling alone).

How to run (from the repo root), after train_rdl.py has saved the run:
    python scripts/scorer/eval_run.py --dataset rel-event --task user-ignore --run rdl_full_drop_ep20_seed0_fix \
        --variant rwnontarget:rewire=nontarget --variant nofriends:ignore_tables=user_friends --name structure

Reads outputs/<dataset>/<task>/<run>.json and .pt. Writes outputs/<dataset>/<task>/<run>_eval_<name>.json:
{"val": {variant: {p: {roc_auc, list_auroc, list_ap, list_p@13, ...}}}}, with variant "base" included.
"""
import argparse
import json
from pathlib import Path

import torch

from wtl.data import make_loader
from wtl.metrics import call_list_metrics
from wtl.reveal import random_reveal
from wtl.runs import load_run

# Settings that can change at test time without retraining (they change the graph, not the weights).
TEST_TIME = ("rewire", "ignore_tables")


def parse_variant(text: str):
    """'nofriends:ignore_tables=user_friends' -> ('nofriends', {'ignore_tables': ('user_friends',)}).

    Several settings are separated by '&', e.g. 'both:rewire=nontarget&ignore_tables=user_friends'.
    """
    name, spec = text.split(":", 1)
    settings = {}
    for part in spec.split("&"):
        key, value = part.split("=", 1)
        if key not in TEST_TIME:
            raise ValueError(f"{key} needs retraining (use train_rdl.py); test-time settings: {TEST_TIME}")
        settings[key] = tuple(v for v in value.split(",") if v) if key == "ignore_tables" else value
    return name, settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="rel-f1")
    parser.add_argument("--task", default="driver-top3")
    parser.add_argument("--run", required=True)
    parser.add_argument("--variant", action="append", default=[], help="name:key=value[&key=value]")
    parser.add_argument("--eval_p", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.25, 0.0])
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--name", required=True, help="label for the output file")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task, data, model = load_run(args.dataset, args.task, args.run, device)
    variants = {"base": {"rewire": model.rewire, "ignore_tables": model.ignore_tables}}
    variants.update(parse_variant(v) for v in args.variant)
    hide = json.loads((Path("outputs") / args.dataset / args.task / f"{args.run}.json").read_text())["args"]["hide"]
    val_loader, val_table = make_loader(data, task, "val", batch_size=args.batch_size)
    y_val = val_table.df[task.target_col].astype(int).to_numpy()
    entity = task.entity_table

    results = {"args": vars(args), "variants": {k: {s: list(v) if isinstance(v, tuple) else v
                                                    for s, v in d.items()} for k, d in variants.items()},
               "val": {k: {} for k in variants}}
    for p in args.eval_p:
        torch.manual_seed(1234)                     # same reveal draws as train_rdl.py's evaluation
        probs = {k: [] for k in variants}
        with torch.no_grad():
            for batch in val_loader:                # one sampled batch, scored under every variant
                batch = batch.to(device)
                revealed = None if p >= 1.0 else random_reveal(batch, entity, p)
                for name, settings in variants.items():
                    model.rewire = settings.get("rewire", "none")
                    model.ignore_tables = tuple(settings.get("ignore_tables", ()))
                    probs[name].append(torch.sigmoid(model(batch, entity, revealed=revealed, hide=hide)).cpu())
        for name in variants:
            scores = torch.cat(probs[name]).numpy()
            official = task.evaluate(scores, val_table)
            lists = call_list_metrics(y_val, scores, list_size=min(128, len(y_val)))
            results["val"][name][str(p)] = {"roc_auc": official["roc_auc"],
                                            **{f"list_{k}": v for k, v in lists.items()}}
            print(f"{name:>14} p={p:.2f} val AUROC {official['roc_auc']:.4f} call-list AUROC {lists['auroc']:.4f} "
                  f"P@13 {lists['p@13']:.3f}", flush=True)

    out = Path("outputs") / args.dataset / args.task / f"{args.run}_eval_{args.name}.json"
    out.write_text(json.dumps(results, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
