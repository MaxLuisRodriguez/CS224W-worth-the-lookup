"""Step 1: make training data for the learned lookup value.

Question it answers: in many realistic mid-research situations, how much would each possible next lookup
actually help? We answer it with the labels, on TRAINING days only (validation and test days are never
touched here), so a model can later learn to predict it without labels.

How it works, per call list:
  1. Sample a call list from a training day and pick a "behavior" policy at random (random, case-local,
     coverage, uncertainty-first, breadth-then-share), mixed with some purely random lookups, so the
     recorded situations are varied.
  2. Run it, and stop at several spends (0, N/8, N/4, N/2, N, 2N lookups). At each stop, record the
     label-free state (wtl.value.state_features) and pick up to --candidates legal lookups at random.
  3. For each picked lookup, reveal it hypothetically (no cost, nothing changes), re-score the list, and
     record every prospect's cross-entropy drop. Training targets (batch, single, cutoff) are computed
     from these drops later, so one data set serves every target.

How to run (GPU recommended: every candidate costs one forward pass):
    python scripts/value/gen_value_data.py --dataset rel-event --task user-ignore --run rdl_full_drop_ep20_seed0_fix --lists 200

Writes outputs/<dataset>/<task>/value_data_<name>.pt: a list of states, each with the features, the
candidates' rows in the feature matrix, their per-prospect loss drops, and the prospects' ranks.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wtl.lookup import CallList, sample_call_list
from wtl.metrics import list_metrics
from wtl.policies import POLICIES
from wtl.runs import load_run
from wtl.value import load_value_policy, state_features

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="rel-f1")
parser.add_argument("--task", default="driver-top3")
parser.add_argument("--run", default="rdl_full_drop_ep20_seed0")
parser.add_argument("--lists", type=int, default=50)
parser.add_argument("--size", type=int, default=128)
parser.add_argument("--candidates", type=int, default=96)       # lookups scored per state
parser.add_argument("--stops", type=float, nargs="+", default=[0, 0.125, 0.25, 0.5, 1, 2])
parser.add_argument("--epsilon", type=float, default=0.2)       # share of behavior lookups chosen at random
parser.add_argument("--first_seed", type=int, default=0)
parser.add_argument("--name", default="train")
# Behavior policies that drive the list between stops, used in turn (list i gets behaviors[i % len]).
parser.add_argument("--behaviors", nargs="+", default=["random", "case_local", "coverage", "uncertainty", "breadth_then_share"])
# Round 2 (DAgger-style): trained value models to add as behaviors, "kind:target[:tag]" as in run_frontier.py.
# Their names (learned_<kind>_<target>) can then be listed in --behaviors, so the new situations are the
# ones the learned policy itself reaches.
parser.add_argument("--value_models", nargs="*", default=[])
# Which pulls are legal (wtl.lookup.CallList): "all" hides which tables are empty.
parser.add_argument("--pulls", default="existing", choices=["existing", "all"])
# Rows per pull (0 = all of them; wtl.lookup.CallList).
parser.add_argument("--page", type=int, default=0)
parser.add_argument("--chunk", type=int, default=8)             # what-if lookups per message-passing call
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
task, data, model = load_run(args.dataset, args.task, args.run, device)
entity = task.entity_table
tables = sorted(data.node_types)
for spec in args.value_models:
    name, policy = load_value_policy(Path("outputs") / args.dataset / args.task, spec, tables, device)
    POLICIES[name] = policy
BEHAVIORS = args.behaviors


def per_prospect_loss(p: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    """Each prospect's binary cross-entropy (no averaging), as numpy."""
    return F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y, reduction="none").cpu().numpy()


states = []
out = Path("outputs") / args.dataset / args.task / f"value_data_{args.name}.pt"
# Resume: if this file exists (e.g. the machine stopped mid-run), keep its lists and skip their seeds. The file
# is saved after each finished list, so it never holds half a list.
if out.exists():
    states = torch.load(out, weights_only=False)["states"]
    print(f"resuming {out}: {len({s['list'] for s in states})} lists already done", flush=True)
done = {s["list"] for s in states}
for seed in range(args.first_seed, args.first_seed + args.lists):
    if seed in done:
        continue
    start = time.time()
    rng = np.random.default_rng(seed)
    # A training-day list. Seeds are offset so these lists never coincide with the frontier's seeds anyway.
    batch, _, _ = sample_call_list(data, task, "train", args.size, 100_000 + seed)
    batch = batch.to(device)
    cl = CallList(batch, entity, pulls=args.pulls, page=args.page)
    behavior = POLICIES[BEHAVIORS[seed % len(BEHAVIORS)]]
    for stop in args.stops:
        target = round(stop * cl.n)
        # Advance the behavior policy to this spend, in rounds of 8, with epsilon-random lookups mixed in.
        while cl.cost < target:
            k = min(8, target - cl.cost)
            picks = behavior(cl, k, model, rng)
            if rng.random() < args.epsilon:
                picks = POLICIES["random"](cl, k, model, rng)
            if not picks:
                break
            for action, who in picks:
                cl.apply(action, who)
        # Record the state and score a random sample of legal lookups.
        s = state_features(cl, model, tables)
        n_act = len(s["actions"])
        if n_act == 0:
            break
        pick = rng.choice(n_act, size=min(args.candidates, n_act), replace=False)
        base = per_prospect_loss(torch.tensor(s["p"], device=device), cl.y)
        drops, d_auroc, d_p13 = [], [], []
        m0 = list_metrics(cl.y.cpu().numpy(), s["p"])
        # Score every picked what-if lookup together (same numbers as one cl.scores call each, faster).
        after = cl.scores_many(model, [s["actions"][j][0] for j in pick], chunk=args.chunk)
        for p_after in after:
            drops.append(base - per_prospect_loss(p_after, cl.y))
            m1 = list_metrics(cl.y.cpu().numpy(), p_after.cpu().numpy())
            d_auroc.append((m1["auroc"] or 0) - (m0["auroc"] or 0))
            d_p13.append(m1["p_at_k"] - m0["p_at_k"])
        states.append({"list": seed, "stop": stop, "behavior": BEHAVIORS[seed % len(BEHAVIORS)],
                       "P": s["P"], "H": s["H"].half(), "A": s["A"], "edges": s["edges"],
                       "cand": torch.tensor(pick), "drops": torch.tensor(np.stack(drops), dtype=torch.float32),
                       # Scores after each candidate lookup, for the label-free "eig" targets (wtl.value.targets).
                       "p_after": after.float().cpu(), "y": cl.y.cpu(),
                       "d_auroc": torch.tensor(d_auroc), "d_p13": torch.tensor(d_p13),
                       "rank": torch.tensor(s["rank"])})
    torch.save({"args": vars(args), "tables": tables, "states": states}, out)
    print(f"list {seed}: {len(states)} states so far | {time.time() - start:.0f} s", flush=True)
print("saved", out)
