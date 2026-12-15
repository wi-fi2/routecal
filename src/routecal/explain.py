"""SHAP: which features drive the predicted chance that the cheap and mid tiers succeed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .models import make_model
from .validate import ROUTED, TIER_NAMES, featurise, labels, with_structural


def feature_group(name: str) -> str:
    for prefix, group in (("tfidf_svd_", "tf-idf components"), ("emb_pca_", "embedding components"), ("knn_", "neighbour difficulty")):
        if name.startswith(prefix):
            return group
    return name


def stage_explain(study: pd.DataFrame, emb, out: Path, log=print, sample: int = 2000, seed: int = 0) -> dict:
    """Fit LightGBM on all rows and explain a random sample with TreeSHAP."""
    import shap

    from .evaluate import write_json

    study = with_structural(study)
    y = labels(study)
    rows = np.arange(len(study))
    x, _, feats = featurise(study, emb, rows, np.array([], dtype=int), seed=seed)
    names = feats.feature_names_
    pick = np.random.default_rng(seed).choice(len(study), size=min(sample, len(study)), replace=False)
    report = {}
    for tier in ROUTED:
        log(f"  shap {tier}")
        model = make_model("lgbm", seed=seed, n_jobs=4).fit(x, y[:, TIER_NAMES.index(tier)])
        values = shap.TreeExplainer(model).shap_values(x[pick])
        values = values[1] if isinstance(values, list) else values
        mean_abs = pd.Series(np.abs(values).mean(axis=0), index=names)
        grouped = mean_abs.groupby([feature_group(n) for n in names]).sum().sort_values(ascending=False)
        report[tier] = {"top_features": mean_abs.sort_values(ascending=False).head(15).round(5).to_dict(),
                        "by_group": grouped.round(5).to_dict()}
        _plot(values, x[pick], names, out.parent / "docs" / f"shap_{tier}.png", f"SHAP: P({tier} tier correct)")
    write_json(out / "shap.json", report)
    return report


def _plot(values, x, names, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    path.parent.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(values, x, feature_names=names, max_display=15, show=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close("all")
