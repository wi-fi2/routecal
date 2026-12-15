"""Probability calibration (Platt and isotonic), fit on out-of-fold predictions only, and its metrics."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .models import logistic

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


class Platt:
    """A logistic regression on the logit of the score: two parameters, monotone, smooth."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> Platt:
        self.lr_ = logistic(1e6, max_iter=1000).fit(_logit(p)[:, None], y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.lr_.predict_proba(_logit(p)[:, None])[:, 1]


class Isotonic:
    """A monotone step function: flexible, can overfit small calibration sets."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> Isotonic:
        self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.iso_.predict(p)


CALIBRATORS = {"platt": Platt, "isotonic": Isotonic}


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error: bin-size-weighted mean |observed rate - mean prediction|, equal-width bins."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in np.unique(bins):
        m = bins == b
        total += m.sum() * abs(y[m].mean() - p[m].mean())
    return float(total / len(p))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def reliability_table(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return [
        {"bin": f"{b / n_bins:.1f}-{(b + 1) / n_bins:.1f}", "n": int((bins == b).sum()), "mean_p": float(p[bins == b].mean()),
         "observed": float(y[bins == b].mean())}
        for b in np.unique(bins)
    ]
