"""The call-list metric does what we claim.

Precision@k asks: of the k prospects ranked highest, what share are real positives? These two tests check
the two extremes on a tiny 5-prospect list with 2 positives.
"""
from wtl.metrics import precision_at_k

#
# A perfect ranking puts both positives in the top 2.
#
def test_perfect_ranking_puts_positives_on_top():
    """If the two positives get the two highest scores, precision@2 must be 1.0."""
    y = [1,0,1,0,0]
    scores = [0.9, 0.1, 0.8, 0.3, 0.2] # the two positives have the two highest scores

    assert precision_at_k(y,scores, k = 2) == 1.0

#
# The worst ranking puts both positives at the bottom.
# 

def test_worst_ranking_puts_positives_last():
    """If the two positives get the two lowest scores, precision@2 must be 0.0."""
    y = [1,0,1,0,0]
    scores = [0.1, 0.9, 0.2, 0.8, 0.7]   # the two positives have the two lowest scores

    assert precision_at_k(y, scores, k=2) == 0.0

def test_bootstrap_p_and_holm():
    import numpy as np
    from wtl.metrics import bootstrap_ci, bootstrap_p, holm
    rng = np.random.default_rng(0)
    clear = rng.normal(0.1, 0.05, size=100)            # mean far from 0
    null = rng.normal(0.0, 0.05, size=100)
    assert bootstrap_p(clear) < 0.001
    assert bootstrap_p(null) > 0.05 or (bootstrap_ci(null)[0] > 0 or bootstrap_ci(null)[1] < 0)
    # Holm: known small example, monotone, never below the raw p-value.
    adj = holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert all(a >= p for a, p in zip(adj, [0.01, 0.04, 0.03, 0.005]))
