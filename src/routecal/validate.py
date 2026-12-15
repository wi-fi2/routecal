"""Splits and the nested cross-validation loop.

Three outer splits:
- random:  KFold over prompts. Near-duplicates can sit on both sides. Kept to measure leakage.
- grouped: GroupKFold over near-duplicate clusters. In-distribution: every benchmark is on both sides.
- lobo:    leave one benchmark out. The test benchmark is never seen in training, and training rows
           whose near-duplicate cluster appears in the test benchmark are dropped.

Inside each outer training set, an inner GroupKFold (by cluster) does three jobs: it picks
hyperparameters, it produces the out-of-fold predictions the calibrators are fit on, and it
produces the out-of-fold predictions the routing threshold is chosen on. The feature pipeline is
refit in every inner and outer fold, so nothing about a test row reaches the model through features.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, KFold

from .calibrate import CALIBRATORS
from .features import STRUCTURAL, RouterFeatures, structural_features
from .models import GRIDS, N_JOBS, fit_predict, make_model, safe_log_loss
from .policy import choose_threshold

TIER_NAMES = ["cheap", "mid", "frontier"]
ROUTED = ["cheap", "mid"]  # tiers with a classifier; the frontier tier is the fallback


def labels(study: pd.DataFrame) -> np.ndarray:
    return study[[f"correct_{t}" for t in TIER_NAMES]].to_numpy()


def costs(study: pd.DataFrame) -> np.ndarray:
    return study[[f"cost_{t}" for t in TIER_NAMES]].to_numpy(dtype=float)


def with_structural(study: pd.DataFrame) -> pd.DataFrame:
    if set(STRUCTURAL) <= set(study.columns):
        return study
    return pd.concat([study.reset_index(drop=True), structural_features(study.text)], axis=1)


Split = tuple[str, np.ndarray, np.ndarray]


def random_splits(n: int, n_splits: int = 5, seed: int = 0) -> list[Split]:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(f"random-{i}", tr, te) for i, (tr, te) in enumerate(kf.split(np.arange(n)))]


def grouped_splits(groups: np.ndarray, n_splits: int = 5) -> list[Split]:
    gkf = GroupKFold(n_splits=n_splits)
    return [(f"grouped-{i}", tr, te) for i, (tr, te) in enumerate(gkf.split(groups, groups=groups))]


def lobo_splits(benchmarks: np.ndarray, groups: np.ndarray) -> list[Split]:
    out = []
    for b in sorted(np.unique(benchmarks)):
        test = np.flatnonzero(benchmarks == b)
        test_groups = np.unique(groups[test])
        train = np.flatnonzero((benchmarks != b) & ~np.isin(groups, test_groups))
        out.append((b, train, test))
    return out


def shared_groups(train: np.ndarray, test: np.ndarray, groups: np.ndarray) -> np.ndarray:
    return np.intersect1d(groups[train], groups[test])


@dataclass
class FoldResult:
    name: str
    train: np.ndarray
    test: np.ndarray
    raw: dict[str, np.ndarray] = field(default_factory=dict)  # model -> (n_test, len(ROUTED)) P(correct)
    calibrated: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)  # model -> calibrator -> same shape
    thresholds: dict[str, dict[str, float]] = field(default_factory=dict)  # model -> "raw"/calibrator -> threshold
    params: dict[str, list[dict]] = field(default_factory=dict)  # model -> chosen params per routed tier
    seconds: float = 0.0


def featurise(study, emb, tr, te, feature_kwargs=None, seed=0) -> tuple[np.ndarray, np.ndarray, RouterFeatures]:
    """Fit the feature pipeline on rows `tr` only, and transform `tr` (out-of-fold neighbours) and `te`.

    `feature_kwargs["precomputed_neighbours"]` (n_rows, 4) replaces the neighbour feature with values
    computed elsewhere. It exists only for the leakage experiment, to reproduce the bug of computing
    the feature on the whole dataset before splitting."""
    fk = dict(feature_kwargs or {})
    pre = fk.pop("precomputed_neighbours", None)
    if pre is not None:
        fk["use_knn"] = False
    f = RouterFeatures(seed=seed, **fk)
    y_all, groups = labels(study), study.cluster.to_numpy()
    x_tr = f.fit_transform(study.iloc[tr], None if emb is None else emb[tr], y_all[tr], groups[tr])
    x_te = f.transform(study.iloc[te], None if emb is None else emb[te]) if len(te) else np.empty((0, x_tr.shape[1]))
    if pre is not None:
        x_tr, x_te = np.hstack([x_tr, pre[tr]]), np.hstack([x_te, pre[te]])
    return x_tr, x_te, f


def inner_oof(study, emb, train, models, grids, feature_kwargs=None, inner_folds=3, seed=0) -> dict[str, np.ndarray]:
    """Out-of-fold P(correct) on `train` for every model, grid entry and routed tier: (configs, n_train, tiers).

    The feature pipeline is refit in each inner fold."""
    y_all, groups = labels(study), study.cluster.to_numpy()
    tier_cols = [TIER_NAMES.index(t) for t in ROUTED]
    oof = {m: np.zeros((len(grids[m]), len(train), len(ROUTED))) for m in models}
    for itr, iva in GroupKFold(n_splits=inner_folds).split(train, groups=groups[train]):
        x_tr, x_va, _ = featurise(study, emb, train[itr], train[iva], feature_kwargs, seed)
        y_tr = y_all[train[itr]]
        tasks = [(m, ci, j) for m in models for ci in range(len(grids[m])) for j in range(len(ROUTED))]
        preds = Parallel(n_jobs=N_JOBS)(
            delayed(fit_predict)(make_model(m, grids[m][ci], seed), x_tr, y_tr[:, tier_cols[j]], x_va) for m, ci, j in tasks
        )
        for (m, ci, j), p in zip(tasks, preds):
            oof[m][ci, iva, j] = p
    return oof


def select(oof: np.ndarray, y_train: np.ndarray) -> list[int]:
    """Per routed tier, the grid entry with the lowest out-of-fold log loss."""
    tier_cols = [TIER_NAMES.index(t) for t in ROUTED]
    losses = [[safe_log_loss(y_train[:, col], oof[ci, :, j]) for ci in range(oof.shape[0])] for j, col in enumerate(tier_cols)]
    return [int(np.argmin(lo)) for lo in losses]


def run_fold(
    split: Split,
    study: pd.DataFrame,
    emb: np.ndarray | None,
    models: list[str],
    feature_kwargs: dict | None = None,
    nested: bool = True,
    inner_folds: int = 3,
    max_drop: float = 0.01,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> FoldResult:
    name, train, test = split
    t0 = time.time()
    y_all, cost_all, groups = labels(study), costs(study), study.cluster.to_numpy()
    tier_cols = [TIER_NAMES.index(t) for t in ROUTED]
    if len(shared_groups(train, test, groups)) and not name.startswith("random"):
        raise AssertionError(f"fold {name}: a near-duplicate cluster is on both sides")

    grids = {m: (GRIDS[m] if nested else GRIDS[m][:1]) for m in models}
    best = {m: [0] * len(ROUTED) for m in models}
    if nested:
        oof = inner_oof(study, emb, train, models, grids, feature_kwargs, inner_folds, seed)
        best = {m: select(oof[m], y_all[train]) for m in models}

    x_tr, x_te, _ = featurise(study, emb, train, test, feature_kwargs, seed)
    tasks = [(m, j) for m in models for j in range(len(ROUTED))]
    outer = Parallel(n_jobs=N_JOBS)(
        delayed(fit_predict)(make_model(m, grids[m][best[m][j]], seed), x_tr, y_all[train, tier_cols[j]], x_te) for m, j in tasks
    )
    res = FoldResult(name=name, train=train, test=test)
    for m in models:
        res.params[m] = [grids[m][b] for b in best[m]]
        raw = np.column_stack([outer[tasks.index((m, j))] for j in range(len(ROUTED))])
        res.raw[m] = raw
        if nested:
            inner_p = np.column_stack([oof[m][best[m][j], :, j] for j in range(len(ROUTED))])
            res.thresholds[m] = {"raw": choose_threshold(inner_p, y_all[train], cost_all[train], max_drop)}
            res.calibrated[m] = {}
            for cname, cls in CALIBRATORS.items():
                cals = [cls().fit(inner_p[:, j], y_all[train, col]) for j, col in enumerate(tier_cols)]
                res.calibrated[m][cname] = np.column_stack([c.predict(raw[:, j]) for j, c in enumerate(cals)])
                train_cal = np.column_stack([c.predict(inner_p[:, j]) for j, c in enumerate(cals)])
                res.thresholds[m][cname] = choose_threshold(train_cal, y_all[train], cost_all[train], max_drop)
    res.seconds = time.time() - t0
    log(f"  fold {name}: train {len(train)}, test {len(test)}, {res.seconds:.0f}s")
    return res


def run_cv(splits: list[Split], study: pd.DataFrame, emb: np.ndarray | None, models: list[str], **kwargs) -> list[FoldResult]:
    return [run_fold(s, study, emb, models, **kwargs) for s in splits]


def predictions_frame(results: list[FoldResult]) -> pd.DataFrame:
    """Long table of out-of-fold predictions: one row per (test row, model, calibration, tier)."""
    rows = []
    for r in results:
        for m, raw in r.raw.items():
            variants = {"raw": raw, **r.calibrated.get(m, {})}
            for cname, p in variants.items():
                for j, tier in enumerate(ROUTED):
                    rows.append(pd.DataFrame({"row": r.test, "fold": r.name, "model": m, "calibration": cname, "tier": tier,
                                              "p": p[:, j], "threshold": r.thresholds.get(m, {}).get(cname, np.nan)}))
    return pd.concat(rows, ignore_index=True)
