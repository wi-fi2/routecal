"""The experiments behind the README's numbers. Each stage writes small JSON/CSV files to results/."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import policy
from .calibrate import brier, ece, reliability_table
from .features import NeighbourDifficulty, cached_embeddings
from .models import safe_log_loss
from .validate import (
    ROUTED,
    TIER_NAMES,
    costs,
    grouped_splits,
    labels,
    lobo_splits,
    predictions_frame,
    random_splits,
    run_cv,
    with_structural,
)

MAIN_MODELS = ["logreg", "hgb", "lgbm", "xgb"]
MAX_DROP = 0.01
N_BOOT = 1000


def load(data_dir: Path, embeddings: bool = True) -> tuple[pd.DataFrame, np.ndarray | None]:
    study = with_structural(pd.read_parquet(data_dir / "study.parquet"))
    emb = cached_embeddings(study.text.tolist(), data_dir / "embeddings.npz") if embeddings else None
    return study, emb


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")


def stack(results, model: str, variant: str = "raw") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool the test predictions of all folds: (rows, P (n, 2), per-row threshold chosen on training)."""
    rows = np.concatenate([r.test for r in results])
    p = np.vstack([r.raw[model] if variant == "raw" else r.calibrated[model][variant] for r in results])
    t = np.concatenate([np.full(len(r.test), r.thresholds.get(model, {}).get(variant, np.nan)) for r in results])
    return rows, p, t


def classifier_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for j, tier in enumerate(ROUTED):
        yt = y[:, TIER_NAMES.index(tier)]
        out[tier] = {"auc": float(roc_auc_score(yt, p[:, j])), "log_loss": safe_log_loss(yt, p[:, j]),
                     "ece": ece(p[:, j], yt), "brier": brier(p[:, j], yt), "base_rate": float(yt.mean())}
    return out


def fixed_outcome(p: np.ndarray, t: np.ndarray, y: np.ndarray, cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correctness and cost when each row is routed with its own fold's pre-chosen threshold."""
    tier = policy.assign(p, t)
    rows = np.arange(len(p))
    return y[rows, tier][:, None].astype(np.float32), cost[rows, tier][:, None]


def operating_points(curves: dict, y: np.ndarray, cost: np.ndarray, n_boot: int = N_BOOT) -> dict:
    return policy.bootstrap_operating_points(curves, y, cost, max_drop=MAX_DROP, n_boot=n_boot)


def singles(y: np.ndarray, cost: np.ndarray) -> dict:
    return {t: {"accuracy": float(y[:, i].mean()), "mean_cost_usd": float(cost[:, i].mean())} for i, t in enumerate(TIER_NAMES)}


def length_scores(study: pd.DataFrame) -> np.ndarray:
    """Length heuristic: short prompts go to the mid tier, long ones to the frontier; never the cheap tier."""
    s = -study.log_chars.to_numpy()
    return np.column_stack([np.full(len(s), -np.inf), s])


# --- stages -----------------------------------------------------------------------------------


def stage_leakage(study, emb, out: Path, log=print) -> dict:
    """Same model and features, different splits; plus two ways of computing the neighbour feature wrongly."""
    y, cost, groups = labels(study), costs(study), study.cluster.to_numpy()
    # The bug: neighbour difficulty computed once on the whole dataset before splitting. Every row,
    # test rows included, then counts its own label among its neighbours.
    whole = NeighbourDifficulty(leaky=True).fit_transform(emb, y, groups)
    configs = [
        ("random", random_splits(len(study)), {}),
        ("random + neighbour feature computed before splitting", random_splits(len(study)), {"precomputed_neighbours": whole}),
        ("random + neighbour feature in-sample on training rows only", random_splits(len(study)), {"leaky_knn": True}),
        ("grouped by near-duplicate cluster", grouped_splits(groups), {}),
        ("leave-one-benchmark-out", lobo_splits(study.benchmark.to_numpy(), groups), {}),
    ]
    report = {}
    for name, splits, fk in configs:
        log(f"leakage: {name}")
        res = run_cv(splits, study, emb, ["lgbm"], feature_kwargs=fk, nested=False, log=log)
        rows, p, _ = stack(res, "lgbm")
        k, c = policy.outcome_matrices(p, y[rows], cost[rows], policy.thresholds_for(p, n=200))
        ops = operating_points({"lgbm": (k, c, None)}, y[rows], cost[rows])
        report[name] = {"classifier": classifier_metrics(p, y[rows]), "router": ops["lgbm"], "n": int(len(rows))}
    write_json(out / "leakage.json", report)
    return report


def stage_lobo(study, emb, out: Path, data_dir: Path, models=MAIN_MODELS, log=print, n_boot: int = N_BOOT) -> dict:
    splits = lobo_splits(study.benchmark.to_numpy(), study.cluster.to_numpy())
    res = run_cv(splits, study, emb, models, nested=True, log=log)
    preds = predictions_frame(res)
    preds.to_parquet(data_dir / "lobo_predictions.parquet", index=False)
    write_json(out / "lobo_params.json", {r.name: r.params for r in res})
    return summarise_nested(res, study, out, prefix="lobo", models=models, n_boot=n_boot, log=log)


def stage_grouped(study, emb, out: Path, log=print, n_boot: int = N_BOOT) -> dict:
    res = run_cv(grouped_splits(study.cluster.to_numpy()), study, emb, ["lgbm"], nested=True, log=log)
    return summarise_nested(res, study, out, prefix="grouped", models=["lgbm"], n_boot=n_boot, log=log)


def summarise_nested(res, study, out: Path, prefix: str, models, n_boot: int, log=print) -> dict:
    y, cost = labels(study), costs(study)
    rows = np.concatenate([r.test for r in res])
    yr, cr = y[rows], cost[rows]
    report = {"n": int(len(rows)), "singles": singles(yr, cr), "calibration": {}, "operating_points": {}}
    curves_csv = []
    for m in models:
        report["calibration"][m] = {}
        for variant in ["raw", "platt", "isotonic"]:
            _, p, t = stack(res, m, variant)
            report["calibration"][m][variant] = classifier_metrics(p, yr)
            thr = policy.thresholds_for(p, n=200)
            k, c = policy.outcome_matrices(p, yr, cr, thr)
            kf, cf = fixed_outcome(p, t, yr, cr)
            log(f"  bootstrap {m}/{variant}")
            ops = operating_points({"curve": (k, c, None), "fixed": (kf, cf, 0)}, yr, cr, n_boot)
            report["operating_points"][f"{m}/{variant}"] = {
                "best_threshold_on_test_curve": ops["curve"],
                "threshold_chosen_on_training_folds": {k2: v for k2, v in ops["fixed"].items() if k2.startswith("fixed")},
            }
            if variant == "isotonic":
                report["operating_points"]["random_matched_cost"] = ops["random_matched_cost"]
                curve = {"method": f"{m}/{variant}", "accuracy": k.mean(0), "cost": c.mean(0), "threshold": thr}
                curves_csv.append(pd.DataFrame(curve))
            if m == "lgbm" and variant == "isotonic":
                report["reliability_lgbm_isotonic"] = {tier: reliability_table(p[:, j], yr[:, TIER_NAMES.index(tier)])
                                                       for j, tier in enumerate(ROUTED)}
                report["per_benchmark"] = per_benchmark(study, rows, p, t, yr, cr)
    # the length heuristic: threshold on prompt length, chosen per fold on its training rows
    ls = length_scores(study)
    lp = ls[rows]
    lt = np.concatenate([np.full(len(r.test), policy.choose_threshold(ls[r.train], y[r.train], cost[r.train], MAX_DROP)) for r in res])
    thr = policy.thresholds_for(lp[:, 1], n=200)
    k, c = policy.outcome_matrices(lp, yr, cr, thr)
    kf, cf = fixed_outcome(lp, lt, yr, cr)
    ops = operating_points({"curve": (k, c, None), "fixed": (kf, cf, 0)}, yr, cr, n_boot)
    report["operating_points"]["length_heuristic"] = {
        "best_threshold_on_test_curve": ops["curve"],
        "threshold_chosen_on_training_folds": {k2: v for k2, v in ops["fixed"].items() if k2.startswith("fixed")},
    }
    curves_csv.append(pd.DataFrame({"method": "length_heuristic", "accuracy": k.mean(0), "cost": c.mean(0), "threshold": thr}))
    ma, mc = policy.mixture_curve(yr.mean(0), cr.mean(0))
    curves_csv.append(pd.DataFrame({"method": "random_mixture", "accuracy": ma, "cost": mc, "threshold": np.nan}))
    curves = pd.concat(curves_csv, ignore_index=True)
    curves.to_csv(out / f"{prefix}_curves.csv", index=False, float_format="%.6g")
    write_json(out / f"{prefix}.json", report)
    return report


def per_benchmark(study, rows, p, t, yr, cr) -> list[dict]:
    bench = study.benchmark.to_numpy()[rows]
    out = []
    for b in sorted(np.unique(bench)):
        m = bench == b
        k, c = policy.outcome_matrices(p[m], yr[m], cr[m], policy.thresholds_for(p[m], n=200))
        ref_acc, ref_cost = yr[m, 2].mean(), cr[m, 2].mean()
        saving, _ = policy.best_saving(k.mean(0), c.mean(0), ref_acc, ref_cost, MAX_DROP)
        kf, cf = fixed_outcome(p[m], t[m], yr[m], cr[m])
        row = {"benchmark": b, "n": int(m.sum()), "frontier_accuracy": float(ref_acc),
               "saving_at_drop_best_threshold": saving,
               "fixed_threshold_saving": float(1 - cf.mean() / ref_cost), "fixed_threshold_drop": float(ref_acc - kf.mean())}
        for j, tier in enumerate(ROUTED):
            yt = yr[m, TIER_NAMES.index(tier)]
            row[f"auc_{tier}"] = float(roc_auc_score(yt, p[m, j])) if 0 < yt.mean() < 1 else float("nan")
            row[f"ece_{tier}"] = ece(p[m, j], yt)
        out.append(row)
    return out


HEADLINE_METHODS = [f"{m}/{c}" for m in ("lgbm", "xgb", "hgb", "logreg") for c in ("isotonic", "platt", "raw")]


def stage_headline(study, out: Path, data_dir: Path, log=print, n_boot: int = N_BOOT) -> dict:
    """The deployable operating point on held-out benchmarks, against random routing at the same cost.

    Each LOBO fold applies the threshold its training benchmarks chose (inner out-of-fold, <= 1 pt
    drop there) to the held-out benchmark. This reads the cached LOBO predictions written by the lobo
    stage and fits nothing. Pooled numbers carry a paired bootstrap over prompts; per-benchmark numbers
    are point estimates, summarised as min / median / max and an unweighted mean over the six.
    """
    preds = pd.read_parquet(data_dir / "lobo_predictions.parquet")
    y, cost = labels(study), costs(study)
    bench = study.benchmark.to_numpy()
    methods = {}
    for name in HEADLINE_METHODS:
        m, cal = name.split("/")
        d = preds[(preds.model == m) & (preds.calibration == cal)]
        wide = d.pivot(index="row", columns="tier", values="p")[list(ROUTED)]
        rows = wide.index.to_numpy()
        thr = d[d.tier == ROUTED[0]].set_index("row").threshold.reindex(rows).to_numpy()
        methods[name] = (rows, wide.to_numpy(), thr)
    # the length heuristic, its cut-off chosen per fold on the training benchmarks the same way
    ls = length_scores(study)
    lrows, lthr = [], []
    for _, train, test in lobo_splits(bench, study.cluster.to_numpy()):
        lrows.append(test)
        lthr.append(np.full(len(test), policy.choose_threshold(ls[train], y[train], cost[train], MAX_DROP)))
    lrows = np.concatenate(lrows)
    methods["length_heuristic"] = (lrows, ls[lrows], np.concatenate(lthr))

    report = {"n": int(len(y)), "max_drop": MAX_DROP, "n_boot": n_boot, "methods": {}}
    for name, (rows, p, thr) in methods.items():
        log(f"  headline {name}")
        tier = policy.assign(p, thr)
        kr, cr_ = y[rows, tier].astype(float), cost[rows, tier]
        pooled = policy.paired_vs_random(kr, cr_, y[rows], cost[rows], n_boot=n_boot)
        per = []
        for b in sorted(np.unique(bench)):
            mb = bench[rows] == b
            yb, cb = y[rows][mb], cost[rows][mb]
            ref_acc, ref_cost = yb[:, 2].mean(), cb[:, 2].mean()
            acc, spend = kr[mb].mean(), cr_[mb].mean()
            rand = float(policy.random_accuracy_at_cost(yb.mean(0), cb.mean(0), spend))
            per.append({"benchmark": b, "n": int(mb.sum()), "saving": float(1 - spend / ref_cost), "drop": float(ref_acc - acc),
                        "random_drop": float(ref_acc - rand), "gain_over_random": float(acc - rand)})
        spread = {k: {"min": float(np.min([r[k] for r in per])), "median": float(np.median([r[k] for r in per])),
                      "max": float(np.max([r[k] for r in per])), "macro_mean": float(np.mean([r[k] for r in per]))}
                  for k in ("saving", "drop", "random_drop", "gain_over_random")}
        report["methods"][name] = {"pooled": pooled, "per_benchmark": per, "across_benchmarks": spread}
    write_json(out / "headline.json", report)
    return report


def stage_ablation(study, emb, out: Path, log=print) -> dict:
    y, cost = labels(study), costs(study)
    splits = lobo_splits(study.benchmark.to_numpy(), study.cluster.to_numpy())
    configs = {
        "structural": {"use_tfidf": False, "use_embeddings": False, "use_knn": False},
        "+ tfidf": {"use_tfidf": True, "use_embeddings": False, "use_knn": False},
        "+ tfidf + embeddings": {"use_tfidf": True, "use_embeddings": True, "use_knn": False},
        "+ tfidf + embeddings + neighbours": {},
    }
    report = {}
    for name, fk in configs.items():
        log(f"ablation: {name}")
        res = run_cv(splits, study, emb, ["lgbm"], feature_kwargs=fk, nested=False, log=log)
        rows, p, _ = stack(res, "lgbm")
        k, c = policy.outcome_matrices(p, y[rows], cost[rows], policy.thresholds_for(p, n=200))
        ops = operating_points({"lgbm": (k, c, None)}, y[rows], cost[rows])
        report[name] = {"classifier": classifier_metrics(p, y[rows]), "router": ops["lgbm"]}
    write_json(out / "ablation.json", report)
    return report


EXCLUSION_REASONS = {
    "grade-school-math": "graded: scores in steps of 0.25; gpt-4 scores 0.5 on a response that states the right answer",
    "mtbench": "judge scores between 0 and 1",
    "mtbench-math": "judge scores between 0 and 1",
    "mtbench-reference": "judge scores between 0 and 1",
    "consensus_summary": "graded scores",
    "chinese_idioms": "graded scores",
    "test-match": "a harness self-test",
}


def _seconds_from_log(path: Path, pattern: str) -> float | None:
    import re

    if not path.exists():
        return None
    found = re.findall(pattern, path.read_text())
    return float(found[-1]) if found else None


def stage_manifest(data_dir: Path, out: Path, artifact: Path = Path("artifacts/router.joblib")) -> dict:
    """results/manifest.json: where the study set came from, what was left out and why, and run facts.

    Counts are recomputed from the local Parquet files; durations are read from the logs the runs were
    piped into (data/*.log), when they exist."""
    import hashlib
    import platform
    import subprocess

    from . import data

    wide = pd.read_parquet(data_dir / "routerbench_0shot.parquet", columns=["eval_name"])
    wide["benchmark"] = wide.eval_name.map(data.benchmark_of)
    long = pd.read_parquet(data_dir / "routerbench_long.parquet", columns=["eval_name", "score"])
    study = pd.read_parquet(data_dir / "study.parquet", columns=["benchmark", "cluster"])
    excluded_evals = sorted(data.GRADED_EVALS | data.DROPPED_EVALS)
    excluded = []
    for e in excluded_evals:
        rows = wide[wide.eval_name == e]
        scores = sorted(float(v) for v in long[long.eval_name == e].score.dropna().unique())
        excluded.append({"eval": e, "benchmark": rows.benchmark.iloc[0], "prompts": int(len(rows)), "distinct_scores": scores,
                         "reason": EXCLUSION_REASONS[e]})
    sizes = study.cluster.value_counts()
    multi = sizes[sizes > 1]
    man = {
        "source": {"repo": data.REPO, "revision": data.REVISION, "file": data.FILENAME, "sha256": data.SHA256,
                   "prompts": int(len(wide)), "models": len(data.MODELS)},
        "excluded": {"prompts": int(sum(x["prompts"] for x in excluded)), "by_eval": excluded},
        "study": {"prompts": int(len(study)), "by_benchmark": {k: int(v) for k, v in study.benchmark.value_counts().items()}},
        "near_duplicates": {"clusters_with_more_than_one_prompt": int(len(multi)), "prompts_in_them": int(multi.sum()),
                            "largest_cluster": int(multi.max()) if len(multi) else 0,
                            "clusters_spanning_two_benchmarks": int((study.groupby("cluster").benchmark.nunique() > 1).sum())},
        "redistributed": "no RouterBench rows; only aggregate results and model-level summaries (results/models.csv)",
    }
    if artifact.exists():
        man["served_artifact"] = {"path": str(artifact), "bytes": artifact.stat().st_size,
                                  "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
    durations = {
        "embedding_seconds (data/embed.log)": _seconds_from_log(data_dir / "embed.log", r"\)\s+([0-9.]+)\s*$"),
        "first_full_eval_seconds (data/eval.log)": _seconds_from_log(data_dir / "eval.log", r"done in (\d+)s"),
        "leakage_rerun_seconds (data/eval_leakage.log)": _seconds_from_log(data_dir / "eval_leakage.log", r"done in (\d+)s"),
    }
    man["durations"] = {k: v for k, v in durations.items() if v is not None}
    try:
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout)
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError, ValueError):
        mem, cpu = None, platform.processor()
    man["machine_this_manifest_was_written_on"] = {"cpu": cpu, "memory_bytes": mem, "os": platform.platform()}
    write_json(out / "manifest.json", man)
    return man


def plot_frontier(out: Path, prefix: str = "lobo") -> Path:
    """Cost-quality curves from results/<prefix>_curves.csv and the single-tier points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = pd.read_csv(out / f"{prefix}_curves.csv")
    report = json.loads((out / f"{prefix}.json").read_text())
    ref_cost = report["singles"]["frontier"]["mean_cost_usd"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    style = {"random_mixture": dict(color="0.6", ls="--", lw=1), "length_heuristic": dict(color="0.35", ls=":", lw=1.5)}
    for method, g in curves.groupby("method", sort=False):
        idx = policy.pareto_front(g.cost.to_numpy(), g.accuracy.to_numpy())
        g = g.iloc[idx]
        ax.plot(100 * g.cost / ref_cost, 100 * g.accuracy, label=method.replace("_", " "), **style.get(method, dict(lw=1.5)))
    for tier, v in report["singles"].items():
        ax.scatter(100 * v["mean_cost_usd"] / ref_cost, 100 * v["accuracy"], color="k", zorder=3, s=15)
        ax.annotate(f"always {tier}", (100 * v["mean_cost_usd"] / ref_cost, 100 * v["accuracy"]), fontsize=8,
                    xytext=(4, -10), textcoords="offset points")
    ax.axhline(100 * (report["singles"]["frontier"]["accuracy"] - MAX_DROP), color="0.8", lw=0.8)
    ax.set_xlabel("cost, % of always-gpt-4")
    ax.set_ylabel("accuracy, %")
    title = "held-out benchmarks (leave-one-benchmark-out)" if prefix == "lobo" else "in-distribution (grouped 5-fold)"
    ax.set_title(f"Cost-quality frontier, {title}", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    path = out.parent / "docs" / f"frontier_{prefix}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def run(stage: str, data_dir: Path, out: Path, log=lambda m: print(m, flush=True)) -> None:
    t0 = time.time()
    everything = ["lobo", "headline", "leakage", "ablation", "grouped", "explain", "drift", "manifest", "plot", "report"]
    stages = everything if stage == "all" else [stage]
    needs_emb = bool(set(stages) - {"plot", "report", "headline", "manifest"})
    study, emb = load(data_dir, embeddings=needs_emb) if set(stages) - {"plot", "report", "manifest"} else (None, None)
    for s in stages:
        log(f"== {s}")
        if s == "leakage":
            stage_leakage(study, emb, out, log)
        elif s == "lobo":
            stage_lobo(study, emb, out, data_dir, log=log)
        elif s == "grouped":
            stage_grouped(study, emb, out, log)
        elif s == "headline":
            stage_headline(study, out, data_dir, log=log)
        elif s == "manifest":
            stage_manifest(data_dir, out)
        elif s == "ablation":
            stage_ablation(study, emb, out, log)
        elif s == "plot":
            for prefix in ("lobo", "grouped"):
                plot_frontier(out, prefix)
        elif s == "report":
            from .report import write

            log(f"wrote {write(out)}")
        elif s == "explain":
            from .explain import stage_explain

            stage_explain(study, emb, out, log)
        elif s == "drift":
            from .ops import stage_drift

            stage_drift(study, emb, out, log)
        else:
            raise ValueError(f"unknown stage {s!r}")
    log(f"done in {time.time() - t0:.0f}s")
