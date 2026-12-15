"""The served model: a versioned artifact with a feature-schema hash, and a drift check against training."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import __version__
from .calibrate import CALIBRATORS
from .data import TIERS
from .embedder import EMBED_MAX_TOKENS, EMBED_MODEL, EMBED_REVISION, embed_texts
from .features import STRUCTURAL, RouterFeatures, structural_features
from .models import GRIDS, make_model
from .policy import assign, choose_threshold
from .validate import ROUTED, TIER_NAMES, costs, featurise, inner_oof, labels, select, with_structural

ARTIFACT_FORMAT = 1
DRIFT_COLUMNS = [*STRUCTURAL, "p_cheap", "p_mid"]
PSI_ALERT = 0.25  # the usual rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift


def schema_hash(feature_names: list[str], use_embeddings: bool) -> str:
    spec = {
        "format": ARTIFACT_FORMAT,
        "input": "text",
        "structural": STRUCTURAL,
        "features": feature_names,
        "embedder": f"{EMBED_MODEL}@{EMBED_REVISION}:{EMBED_MAX_TOKENS}" if use_embeddings else None,
        "routed": ROUTED,
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class Router:
    features: RouterFeatures
    models: list  # one fitted classifier per routed tier
    calibrators: list
    threshold: float
    model_name: str
    calibration: str
    tiers: dict[str, str] = field(default_factory=lambda: dict(TIERS))
    version: str = __version__
    schema: str = ""
    trained_at: str = ""
    reference: pd.DataFrame | None = None  # a sample of training-time drift columns
    notes: dict = field(default_factory=dict)

    def probabilities(self, texts: list[str], emb: np.ndarray | None = None) -> np.ndarray:
        frame = pd.concat([pd.DataFrame({"text": texts}), structural_features(texts)], axis=1)
        if self.features.use_embeddings and emb is None:
            emb = embed_texts(texts)
        x = self.features.transform(frame, emb)
        raw = np.column_stack([m.predict_proba(x)[:, 1] for m in self.models])
        return np.column_stack([c.predict(raw[:, j]) for j, c in enumerate(self.calibrators)])

    def route(self, texts: list[str], threshold: float | None = None, emb: np.ndarray | None = None) -> list[dict]:
        t = self.threshold if threshold is None else threshold
        p = self.probabilities(texts, emb)
        tiers = assign(p, t)
        return [
            {"tier": TIER_NAMES[k], "model": self.tiers[TIER_NAMES[k]], "threshold": t,
             "p_correct": {tier: float(p[i, j]) for j, tier in enumerate(ROUTED)}}
            for i, k in enumerate(tiers)
        ]


def train_router(
    study: pd.DataFrame,
    emb: np.ndarray | None,
    model_name: str = "lgbm",
    calibration: str = "isotonic",
    max_drop: float = 0.01,
    feature_kwargs: dict | None = None,
    reference_frac: float = 0.05,
    seed: int = 0,
) -> Router:
    """Fit the served router.

    A random `reference_frac` of near-duplicate clusters is held out and never trained on: the served
    model's predictions on it are the drift reference, so a batch from the training distribution
    looks like the reference. (Out-of-fold predictions would not do: the final model, fit on more
    rows, is more confident than the fold models.) On the remaining rows, inner folds pick the
    hyperparameters and produce the out-of-fold predictions the calibrators and the threshold are fit on.
    """
    study = with_structural(study)
    fk = dict(feature_kwargs or {})
    if emb is None:
        fk.update(use_embeddings=False, use_knn=False)
    y, cost, groups = labels(study), costs(study), study.cluster.to_numpy()
    rng = np.random.default_rng(seed)
    clusters = np.unique(groups)
    ref_clusters = rng.choice(clusters, size=max(1, int(reference_frac * len(clusters))), replace=False)
    is_ref = np.isin(groups, ref_clusters)
    rows, ref_rows = np.flatnonzero(~is_ref), np.flatnonzero(is_ref)

    oof = inner_oof(study, emb, rows, [model_name], {model_name: GRIDS[model_name]}, fk, seed=seed)[model_name]
    best = select(oof, y[rows])
    inner_p = np.column_stack([oof[best[j], :, j] for j in range(len(ROUTED))])
    x, _, features = featurise(study, emb, rows, np.array([], dtype=int), fk, seed)
    tier_cols = [TIER_NAMES.index(t) for t in ROUTED]
    models = [make_model(model_name, GRIDS[model_name][best[j]], seed, n_jobs=4).fit(x, y[rows, col])
              for j, col in enumerate(tier_cols)]
    cals = [CALIBRATORS[calibration]().fit(inner_p[:, j], y[rows, col]) for j, col in enumerate(tier_cols)]
    cal_p = np.column_stack([c.predict(inner_p[:, j]) for j, c in enumerate(cals)])
    threshold = choose_threshold(cal_p, y[rows], cost[rows], max_drop)
    router = Router(
        features=features, models=models, calibrators=cals, threshold=threshold, model_name=model_name, calibration=calibration,
        schema=schema_hash(features.feature_names_, features.use_embeddings),
        trained_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        notes={"params": [GRIDS[model_name][b] for b in best], "max_drop": max_drop, "n_train": int(len(rows)),
               "n_reference": int(len(ref_rows))},
    )
    texts = study.text.iloc[ref_rows].tolist()
    router.reference = batch_frame(router, texts, None if emb is None else emb[ref_rows])
    return router


def save(router: Router, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"format": ARTIFACT_FORMAT, "version": router.version, "schema": router.schema, "router": router}, path)


def load(path: Path) -> Router:
    blob = joblib.load(path)
    if blob.get("format") != ARTIFACT_FORMAT:
        raise ValueError(f"{path}: artifact format {blob.get('format')}, this code reads {ARTIFACT_FORMAT}")
    router: Router = blob["router"]
    expected = schema_hash(router.features.feature_names_, router.features.use_embeddings)
    if blob["schema"] != expected or router.schema != expected:
        raise ValueError(f"{path}: feature schema {blob['schema']} does not match this code's {expected}; retrain the model")
    return router


# --- drift -----------------------------------------------------------------------------------


def psi(reference: np.ndarray, batch: np.ndarray, bins: int = 10) -> float:
    """Population stability index of `batch` against `reference`.

    A column of whole numbers with at most `bins` distinct reference values (a flag, a small count, a
    constant) gets one bin per reference value plus an "other" bin for values the reference never
    took. Any other column is
    cut at the reference's deciles into right-closed bins, so a value that holds many reference rows
    (a mostly-zero share, say) keeps a bin of its own instead of merging with its neighbours. Quantile
    edges alone collapse on such columns: a 90/10 flag ends up in one bin and its PSI is 0 whatever
    the batch looks like. (Calibrated probabilities are not treated as levels even when the
    reference holds few: isotonic regression interpolates between its steps on new data.)
    """
    reference, batch = np.asarray(reference, float), np.asarray(batch, float)
    levels = np.unique(reference)
    if len(levels) <= bins and np.all(levels == np.round(levels)):
        ref_frac, new_frac = _level_shares(reference, levels), _level_shares(batch, levels)
    else:
        cuts = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))[:-1]
        ref_frac = np.bincount(np.searchsorted(cuts, reference, side="left"), minlength=len(cuts) + 1) / len(reference)
        new_frac = np.bincount(np.searchsorted(cuts, batch, side="left"), minlength=len(cuts) + 1) / max(len(batch), 1)
    eps = 1e-4
    ref_frac, new_frac = np.clip(ref_frac, eps, None), np.clip(new_frac, eps, None)
    return float(np.sum((new_frac - ref_frac) * np.log(new_frac / ref_frac)))


def _level_shares(x: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Share of x equal to each level, then the share equal to none of them."""
    idx = np.clip(np.searchsorted(levels, x), 0, len(levels) - 1)
    which = np.where(levels[idx] == x, idx, len(levels))
    return np.bincount(which, minlength=len(levels) + 1) / max(len(x), 1)


def drift_report(reference: pd.DataFrame, batch: pd.DataFrame, columns: list[str] | None = None) -> dict:
    columns = [c for c in (columns or DRIFT_COLUMNS) if c in reference and c in batch]
    per = {}
    for c in columns:
        ks = ks_2samp(reference[c], batch[c])
        per[c] = {"psi": psi(reference[c].to_numpy(), batch[c].to_numpy()), "ks": float(ks.statistic), "ks_p": float(ks.pvalue)}
    alerts = sorted([c for c, v in per.items() if v["psi"] > PSI_ALERT], key=lambda c: -per[c]["psi"])
    return {"n_reference": len(reference), "n_batch": len(batch), "psi_alert": PSI_ALERT, "alerts": alerts,
            "max_psi": max((v["psi"] for v in per.values()), default=0.0), "columns": per}


def batch_frame(router: Router, texts: list[str], emb: np.ndarray | None = None) -> pd.DataFrame:
    p = router.probabilities(texts, emb)
    return structural_features(texts).assign(p_cheap=p[:, 0], p_mid=p[:, 1])


def stage_drift(study: pd.DataFrame, emb, out: Path, log=print, sample: int = 2000, seed: int = 0) -> dict:
    """Structural-feature drift of each benchmark against the rest, and of a random split as a control."""
    from .evaluate import write_json

    study = with_structural(study)
    rng = np.random.default_rng(seed)
    report = {}

    def sample_rows(mask: np.ndarray) -> pd.DataFrame:
        idx = np.flatnonzero(mask)
        return study.iloc[rng.choice(idx, size=min(sample, len(idx)), replace=False)]

    control = rng.random(len(study)) < 0.2
    r = drift_report(sample_rows(~control), sample_rows(control), STRUCTURAL)
    report["control: random 20% vs rest"] = {k: r[k] for k in ("n_reference", "n_batch", "alerts", "max_psi")}
    for b in sorted(study.benchmark.unique()):
        m = (study.benchmark == b).to_numpy()
        r = drift_report(sample_rows(~m), sample_rows(m), STRUCTURAL)
        report[f"{b} vs other benchmarks"] = {k: r[k] for k in ("n_reference", "n_batch", "alerts", "max_psi")}
        log(f"  drift {b}: max PSI {r['max_psi']:.2f}, {len(r['alerts'])} alerts")
    write_json(out / "drift.json", report)
    return report
