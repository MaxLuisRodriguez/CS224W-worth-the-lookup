"""Post-hoc calibration of the scorer's probabilities (Platt scaling) and the expected calibration error.

Why this exists:
    The learned lookup value targets the expected information gain, sum_i KL(Bern(p_after_i) || Bern(p_i)). That
    equals the expected drop in the list's cross-entropy only if the scorer's probabilities are calibrated (of the
    prospects scored about 0.3, about 30% are positive). The two datasets where the method lost on the test day
    had the worst-calibrated scorers. A Platt map g(p) = sigmoid(a * logit(p) + c), fitted on validation days,
    corrects the probabilities without changing the scorer's ranking of prospects (g is increasing when a > 0), so
    a calibrated run differs from an uncalibrated one only in which lookups the information-gain criterion picks.

Used by scripts/scorer/fit_calibration.py (fit on validation lists), wtl.policies (calibrated EIG what-if references) and
wtl.value (the "eigcal" training target).
"""
import json
from pathlib import Path

import numpy as np

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Platt:
    """g(p) = sigmoid(a * logit(p) + c). The identity map is a = 1, c = 0."""

    def __init__(self, a: float = 1.0, c: float = 0.0):
        self.a, self.c = float(a), float(c)

    def __call__(self, p):
        z = self.a * logit(p) + self.c
        return 1.0 / (1.0 + np.exp(-z))

    @classmethod
    def fit(cls, p, y):
        """Maximum-likelihood fit of a and c on (probability, label) pairs (logistic regression on logit(p))."""
        from sklearn.linear_model import LogisticRegression
        x = logit(p).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(x, np.asarray(y).astype(int))
        return cls(lr.coef_[0, 0], lr.intercept_[0])

    def to_dict(self):
        return {"kind": "platt", "a": self.a, "c": self.c}

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["a"], d["c"])


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error: 10 equal-width probability bins, |mean prediction - observed rate|, weighted."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if len(y) == 0:
        return float("nan")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).mean()
                     for k in range(bins) if (idx == k).any()))
