"""Platt calibration: recovers a known map, keeps the ranking, and plugs into the EIG target and the what-if policy."""
import numpy as np
import torch

from wtl.calibration import Platt, ece, logit
from wtl.lookup import CallList
from wtl.policies import POLICIES, calibrated_eig_policies
from wtl.value import bernoulli_kl, targets


def test_platt_recovers_a_known_map_and_lowers_ece():
    rng = np.random.default_rng(0)
    p_true = rng.uniform(0.02, 0.98, 20000)
    y = (rng.uniform(size=p_true.size) < p_true).astype(int)
    # A miscalibrated scorer: overconfident and shifted, p = sigmoid(2 * logit(p_true) - 1).
    p_bad = 1 / (1 + np.exp(-(2 * logit(p_true) - 1)))
    g = Platt.fit(p_bad, y)
    assert abs(g.a - 0.5) < 0.05 and abs(g.c - 0.5) < 0.1      # the inverse map
    assert ece(y, g(p_bad)) < ece(y, p_bad) / 3


def test_platt_keeps_the_order_and_identity_is_identity():
    p = np.linspace(0.01, 0.99, 50)
    g = Platt(0.7, -0.4)
    assert np.all(np.diff(g(p)) > 0)                            # increasing: rankings (AUROC) unchanged
    assert np.allclose(Platt()(p), p, atol=1e-9)


def test_eigcal_target():
    rng = np.random.default_rng(1)
    p, p_after = rng.uniform(0.1, 0.9, 8), rng.uniform(0.1, 0.9, (5, 8))
    drops, rank = np.zeros((5, 8)), np.arange(8)
    ident = targets(drops, rank, "eigcal", p=p, p_after=p_after, calib=Platt())
    assert np.allclose(ident, targets(drops, rank, "eig", p=p, p_after=p_after), rtol=1e-5)
    g = Platt(0.5, 0.3)
    cal = targets(drops, rank, "eigcal", p=p, p_after=p_after, calib=g)
    assert np.allclose(cal, bernoulli_kl(g(p_after), g(p)[None, :]).sum(1), rtol=1e-5)


def test_calibrated_whatif_policies_spend_their_budget(small_list):
    batch, entity, model = small_list
    pols = calibrated_eig_policies(Platt(0.8, 0.2))
    for name, pol in pols.items():
        cl = CallList(batch, entity)
        rng = np.random.default_rng(0)
        while cl.cost < 8:
            picks = pol(cl, min(4, 8 - cl.cost), model, rng)
            assert picks
            for a, who in picks:
                cl.apply(a, who)
        assert cl.cost == 8
    # With the identity map, the calibrated reference picks exactly what the uncalibrated one picks.
    a, b = CallList(batch, entity), CallList(batch, entity)
    pa = calibrated_eig_policies(Platt())["eig_greedy_cal"](a, 4, model, np.random.default_rng(3))
    pb = POLICIES["eig_greedy"](b, 4, model, np.random.default_rng(3))
    assert pa == pb
