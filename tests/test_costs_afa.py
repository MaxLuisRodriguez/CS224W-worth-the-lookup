"""Heterogeneous lookup prices, the per-instance acquisition baseline, and planning-time records.

The new options must leave every existing result unchanged (unit cost is the default), charge exactly the
documented prices, and keep the per-instance baseline to one lookup per prospect per round, each one informing
the prospect it is charged to.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch

from wtl.lookup import CallList, PAGE_SIZE, fetch_all, pages
from wtl.policies import POLICIES, all_actions, case_local, case_local_cheapest, coverage, coverage_per_cost
from wtl.value import action_prices, per_instance_policy, state_features, targets


def _run_policy():
    """run_policy from scripts/retrieval/run_frontier.py (a script, so loaded by path)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "retrieval" / "run_frontier.py"
    spec = importlib.util.spec_from_file_location("run_frontier", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run_policy


def test_pages():
    assert pages(0) == 1 and pages(1) == 1 and pages(PAGE_SIZE) == 1 and pages(PAGE_SIZE + 1) == 2


def test_unit_prices_are_one_and_pages_match_rows(small_list):
    batch, entity, model = small_list
    unit, paged = CallList(batch, entity), CallList(batch, entity, "pages")
    for action, _ in all_actions(unit):
        assert unit.price(action) == 1
    for i, t in paged.legal_pulls():
        n_rows = int((paged.owner[t] == i).sum())
        assert paged.price(("pull", i, t)) == pages(n_rows)
    # Charging: the cost grows by exactly the price; spend is charged to the prospect.
    i, t = paged.legal_pulls()[0]
    c = paged.apply(("pull", i, t), i)
    assert c == paged.price(("pull", i, t)) and paged.cost == c and paged.spent[i] == c


def test_full_cost_under_pages_at_least_unit(small_list):
    batch, entity, model = small_list
    fu, fp = CallList(batch, entity), CallList(batch, entity, "pages")
    fetch_all(fu), fetch_all(fp)
    assert fp.cost >= fu.cost
    # Prices change what is charged, never what is seen.
    assert torch.allclose(fu.scores(model), fp.scores(model))


def test_value_features_know_the_price(small_list):
    """action_prices() computed from the value model's features equals CallList.price for every lookup."""
    batch, entity, model = small_list
    cl = CallList(batch, entity, "pages")
    rng = np.random.default_rng(0)
    for action, who in POLICIES["case_local"](cl, 6, model, rng):        # pull a few rows so enrichments exist
        cl.apply(action, who)
    tables = sorted(batch.node_types)
    s = state_features(cl, model, tables)
    prices = action_prices(s["A"].numpy())
    assert len(prices) == len(s["actions"])
    for (action, _), pr in zip(s["actions"], prices):
        assert pr == cl.price(action)


def test_cost_aware_heuristics_reduce_to_originals_under_unit_cost(small_list):
    batch, entity, model = small_list
    a, b = CallList(batch, entity), CallList(batch, entity)
    rng = np.random.default_rng(0)
    for _ in range(3):
        pa, pb = coverage(a, 5, model, rng), coverage_per_cost(b, 5, model, rng)
        assert pa == pb
        for action, who in pa:
            a.apply(action, who), b.apply(action, who)
    a, b = CallList(batch, entity), CallList(batch, entity)
    for _ in range(3):
        pa, pb = case_local(a, 5, model, rng), case_local_cheapest(b, 5, model, rng)
        assert pa == pb
        for action, who in pa:
            a.apply(action, who), b.apply(action, who)


def test_page_targets_divide_by_price():
    rng = np.random.default_rng(0)
    drops, p = rng.normal(size=(5, 8)), rng.uniform(0.1, 0.9, size=8)
    p_after = rng.uniform(0.1, 0.9, size=(5, 8))
    rank, cost = np.arange(8), np.array([1, 2, 3, 1, 4.0])
    for base in ("eig", "batch"):
        v = targets(drops, rank, base, p=p, p_after=p_after)
        vp = targets(drops, rank, base + "_pages", p=p, p_after=p_after, cost=cost)
        assert np.allclose(vp, v / cost, rtol=1e-5)


def test_per_instance_policy_one_pick_per_prospect(small_list):
    batch, entity, model = small_list
    tables = sorted(batch.node_types)
    # Any value function works for these guarantees; use a fixed random one.
    policy = per_instance_policy(lambda s: np.random.default_rng(1).normal(size=len(s["actions"])), tables)
    cl = CallList(batch, entity)
    rng = np.random.default_rng(0)
    for _ in range(4):
        s = state_features(cl, model, tables)
        informs = {}
        for a, i in s["edges"].t().tolist():
            informs.setdefault(s["actions"][a][0], set()).add(i)
        before = cl.spent.copy()
        picks = policy(cl, 6, model, rng)
        assert picks and len(picks) <= 6
        who = [i for _, i in picks]
        assert len(set(who)) == len(who)                      # at most one lookup per prospect per round
        assert len({a for a, _ in picks}) == len(picks)       # no lookup proposed twice
        for action, i in picks:
            assert i in informs[action]                       # each pick informs the prospect it is charged to
        # Least-researched prospects go first: nobody picked has spent more than anyone skipped who had options.
        skipped = [i for i in range(cl.n) if i not in who and any(i in v for v in informs.values())]
        if skipped:
            assert max(before[who]) <= min(before[skipped])
        for action, i in picks:
            cl.apply(action, i)


def test_run_policy_records_time_and_respects_prices(small_list):
    batch, entity, model = small_list
    run_policy = _run_policy()
    budgets = [0.5, 1.0]
    # Unit cost: spends exactly each budget (the old behavior) and records planning time.
    cl = CallList(batch, entity)
    recs = run_policy(cl, POLICIES["case_local"], budgets, model, np.random.default_rng(0), 4)
    for r, b in zip(recs, budgets):
        assert r["cost"] == round(b * cl.n) and r["plan_s"] >= 0 and r["rounds"] >= 1
    assert recs[1]["plan_s"] >= recs[0]["plan_s"] and recs[1]["rounds"] >= recs[0]["rounds"]
    # Pages: never spends past a budget.
    for name in ("case_local", "coverage_per_cost", "case_local_cheapest", "breadth_then_share"):
        cl = CallList(batch, entity, "pages")
        recs = run_policy(cl, POLICIES[name], budgets, model, np.random.default_rng(0), 4)
        for r, b in zip(recs, budgets):
            assert r["cost"] <= round(b * cl.n)
