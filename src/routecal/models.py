"""Classifiers that predict whether a tier's model answers a prompt correctly, and their tuning grids."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_JOBS = 4  # parallel fits; the spec caps this project at four cores

# Small grids, searched inside the inner folds of each outer training set. The first entry is the
# default used when tuning is off. Kept small on purpose: the machine this ran on was shared.
GRIDS: dict[str, list[dict]] = {
    "logreg": [{"C": 0.1}, {"C": 1.0}],
    "hgb": [{"learning_rate": 0.1, "max_leaf_nodes": 31, "max_iter": 200, "min_samples_leaf": 40}],
    "lgbm": [
        {"learning_rate": 0.1, "num_leaves": 31, "n_estimators": 200, "min_child_samples": 40},
        {"learning_rate": 0.1, "num_leaves": 15, "n_estimators": 200, "min_child_samples": 100},
    ],
    "xgb": [{"learning_rate": 0.1, "max_depth": 6, "n_estimators": 200, "min_child_weight": 5}],
}


def logistic(c: float, max_iter: int = 3000) -> LogisticRegression:
    """LogisticRegression with inverse regularisation c; scikit-learn 1.10 renamed C to alpha = 1 / C."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(max_iter=max_iter, alpha=1.0 / c)
    return LogisticRegression(max_iter=max_iter, C=c)


def make_model(name: str, params: dict | None = None, seed: int = 0, n_jobs: int = 1):
    """A fresh classifier. n_jobs is per model; validate runs several single-threaded fits in parallel."""
    params = dict(GRIDS[name][0] if params is None else params)
    if name == "logreg":
        return make_pipeline(StandardScaler(), logistic(params["C"]))
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=n_jobs, random_state=seed, verbose=-1, **params
        )
    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=n_jobs, random_state=seed, eval_metric="logloss", **params
        )
    raise ValueError(f"unknown model {name!r}")


def fit_predict(model, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """Fit a fresh copy and return P(correct) on x_test. A constant label gets its constant rate."""
    if len(np.unique(y_train)) < 2:
        return np.full(len(x_test), float(y_train[0]))
    m = clone(model).fit(x_train, y_train)
    return m.predict_proba(x_test)[:, 1]


def safe_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    return float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))
