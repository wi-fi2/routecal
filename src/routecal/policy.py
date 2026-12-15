"""Routing policy, the cost-quality curve, operating points, and bootstrap intervals.

Tiers are ordered by price: 0 = cheap, 1 = mid, 2 = frontier. The router has a probability of success
for each non-frontier tier. At threshold t a prompt goes to the cheapest tier whose probability is at
least t, and to the frontier model when none is. Raising t never moves a prompt to a cheaper tier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FRONTIER = 2


def assign(p: np.ndarray, t: float | np.ndarray) -> np.ndarray:
    """p: (n, n_tiers - 1) success probabilities of the non-frontier tiers, cheapest first.
    t: one threshold, or one per row."""
    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=float)
    ok = p >= (t[:, None] if t.ndim else t)
    first = np.argmax(ok, axis=1)
    return np.where(ok.any(axis=1), first, p.shape[1])


def thresholds_for(*ps: np.ndarray, n: int = 400) -> np.ndarray:
    """A threshold grid that spans the scores: quantiles of every score, plus 'route everything to frontier'."""
    values = np.concatenate([np.asarray(p, dtype=float).ravel() for p in ps])
    values = values[np.isfinite(values)]
    grid = np.quantile(values, np.linspace(0, 1, n))
    return np.unique(np.concatenate([grid, [values.min(), np.nextafter(values.max(), np.inf)]]))


def outcome_matrices(p: np.ndarray, correct: np.ndarray, cost: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, T) matrices of the chosen model's correctness and cost at each threshold."""
    rows = np.arange(len(p))
    k = np.empty((len(p), len(thresholds)), dtype=np.float32)
    c = np.empty((len(p), len(thresholds)), dtype=np.float64)
    for j, t in enumerate(thresholds):
        tier = assign(p, t)
        k[:, j] = correct[rows, tier]
        c[:, j] = cost[rows, tier]
    return k, c


def curve(p: np.ndarray, correct: np.ndarray, cost: np.ndarray, thresholds: np.ndarray | None = None) -> pd.DataFrame:
    thresholds = thresholds_for(p) if thresholds is None else thresholds
    k, c = outcome_matrices(p, correct, cost, thresholds)
    shares = np.stack([np.bincount(assign(p, t), minlength=correct.shape[1]) / len(p) for t in thresholds])
    out = pd.DataFrame({"threshold": thresholds, "accuracy": k.mean(axis=0), "cost": c.mean(axis=0)})
    for i in range(correct.shape[1]):
        out[f"share_{i}"] = shares[:, i]
    return out


def pareto_front(cost: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """Indices of points no other point beats on both cost and accuracy, sorted by cost (accuracy rises)."""
    order = np.lexsort((-acc, cost))
    keep, best = [], -np.inf
    for i in order:
        if acc[i] > best:
            keep.append(i)
            best = acc[i]
    return np.array(keep, dtype=int)


def best_saving(acc: np.ndarray, cost: np.ndarray, ref_acc: float, ref_cost: float, max_drop: float) -> tuple[float, int]:
    """Largest cost saving (fraction of ref_cost) among points within max_drop accuracy of the reference."""
    ok = np.asarray(acc) >= ref_acc - max_drop - 1e-12
    if not ok.any():
        return 0.0, -1
    savings = np.where(ok, 1 - np.asarray(cost) / ref_cost, -np.inf)
    j = int(np.argmax(savings))
    return float(max(savings[j], 0.0)), j


def best_accuracy_at_cost(acc: np.ndarray, cost: np.ndarray, budget: float) -> float:
    ok = np.asarray(cost) <= budget + 1e-15
    return float(np.max(np.asarray(acc)[ok])) if ok.any() else float("nan")


def choose_threshold(p: np.ndarray, correct: np.ndarray, cost: np.ndarray, max_drop: float) -> float:
    """The threshold that saves most while staying within max_drop of always-frontier on these rows."""
    thresholds = thresholds_for(p)
    k, c = outcome_matrices(p, correct, cost, thresholds)
    _, j = best_saving(k.mean(0), c.mean(0), correct[:, FRONTIER].mean(), cost[:, FRONTIER].mean(), max_drop)
    return float(thresholds[j]) if j >= 0 else float(thresholds[-1])


def mixture_curve(acc1: np.ndarray, cost1: np.ndarray, steps: int = 1001) -> tuple[np.ndarray, np.ndarray]:
    """Expected accuracy and cost of routing at random between two tiers, for every pair and mixing rate.

    acc1, cost1: the accuracy and mean cost of each tier on its own.
    """
    q = np.linspace(0, 1, steps)
    accs, costs = [], []
    for i in range(len(acc1)):
        for j in range(i + 1, len(acc1)):
            accs.append((1 - q) * acc1[i] + q * acc1[j])
            costs.append((1 - q) * cost1[i] + q * cost1[j])
    return np.concatenate(accs), np.concatenate(costs)


def random_accuracy_at_cost(acc1: np.ndarray, cost1: np.ndarray, budget: float | np.ndarray) -> np.ndarray:
    """Expected accuracy of the best random mixture of tiers that spends exactly `budget` per prompt.

    The upper edge of mixture_curve: a straight line between neighbouring tiers on the accuracy-cost
    Pareto front, interpolated exactly (no grid)."""
    ma, mc = mixture_curve(np.asarray(acc1, float), np.asarray(cost1, float), steps=2)
    front = pareto_front(mc, ma)
    return np.interp(budget, mc[front], ma[front])


def paired_vs_random(
    correct_r: np.ndarray,
    cost_r: np.ndarray,
    correct: np.ndarray,
    cost: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    chunk: int = 50,
) -> dict[str, dict]:
    """A router's realised outcome against always-frontier and against random routing at the same cost.

    correct_r, cost_r: (n,) the routed model's correctness and cost on each prompt, with the threshold
    fixed in advance. correct, cost: (n, tiers) every tier's correctness and cost. On each bootstrap
    resample of prompts the router, the single tiers and the random mixture are all recomputed on the
    same prompts (a paired bootstrap); the random mixture spends what the router spent on that resample.
    The fitted models and thresholds stay fixed, so the interval leaves out refit uncertainty.
    """
    correct_r, cost_r = np.asarray(correct_r, np.float64), np.asarray(cost_r, np.float64)
    correct, cost = np.asarray(correct, np.float64), np.asarray(cost, np.float64)

    def stats(w: np.ndarray) -> dict[str, np.ndarray]:
        total = w.sum(axis=1)
        acc, cst = w @ correct_r / total, w @ cost_r / total
        tier_acc, tier_cost = (w @ correct) / total[:, None], (w @ cost) / total[:, None]
        rand = np.array([random_accuracy_at_cost(tier_acc[i], tier_cost[i], cst[i]) for i in range(len(w))])
        ref_acc, ref_cost = tier_acc[:, FRONTIER], tier_cost[:, FRONTIER]
        return {"accuracy": acc, "saving": 1 - cst / ref_cost, "drop": ref_acc - acc,
                "random_drop": ref_acc - rand, "gain_over_random": acc - rand}

    point = {k: float(v[0]) for k, v in stats(np.ones((1, len(correct_r)))).items()}
    rng = np.random.default_rng(seed)
    n = len(correct_r)
    draws: dict[str, list[np.ndarray]] = {k: [] for k in point}
    for start in range(0, n_boot, chunk):
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(chunk, n_boot - start)).astype(np.float64)
        for k, v in stats(w).items():
            draws[k].append(v)
    out = {}
    for k, est in point.items():
        lo, hi = np.percentile(np.concatenate(draws[k]), [2.5, 97.5])
        out[k] = {"estimate": est, "lo": float(lo), "hi": float(hi)}
    return out


def operating_points(
    acc: np.ndarray, cost: np.ndarray, ref_acc: float, ref_cost: float, max_drop: float, budgets: tuple[float, ...], fixed: int | None
) -> dict[str, float]:
    """Summary statistics of one cost-quality curve against always-frontier.

    saving_at_drop: best cost saving within max_drop accuracy (threshold read off this curve).
    retained_at_X_cost: best accuracy at <= X of frontier cost, as a fraction of frontier accuracy.
    fixed_*: the column `fixed`, a threshold chosen in advance on other data.
    """
    out = {"saving_at_drop": best_saving(acc, cost, ref_acc, ref_cost, max_drop)[0]}
    for b in budgets:
        out[f"retained_at_{b:g}_cost"] = best_accuracy_at_cost(acc, cost, b * ref_cost) / ref_acc
    if fixed is not None:
        out["fixed_saving"] = 1 - cost[fixed] / ref_cost
        out["fixed_drop"] = ref_acc - acc[fixed]
    return out


def bootstrap_operating_points(
    curves: dict[str, tuple[np.ndarray, np.ndarray, int | None]],
    correct: np.ndarray,
    cost: np.ndarray,
    max_drop: float = 0.01,
    budgets: tuple[float, ...] = (0.25, 0.5),
    n_boot: int = 1000,
    seed: int = 0,
    chunk: int = 50,
) -> dict[str, dict]:
    """Operating points of several methods on the same rows, with 95% percentile bootstrap intervals.

    curves: method -> (K, C, fixed): the (n, T) correctness and cost matrices from outcome_matrices,
    and the column of a threshold fixed in advance (or None). Prompts are resampled with replacement;
    every method and the always-frontier reference are evaluated on the same resample, so the
    best-of-curve statistics re-pick their threshold on each resample. "random_matched_cost" is the
    expected value of routing at random between two tiers.
    """
    rng = np.random.default_rng(seed)
    n = len(correct)
    names = [*curves, "random_matched_cost"]
    draws: dict[str, list[dict]] = {m: [] for m in names}
    point: dict[str, dict] = {}

    def evaluate(w: np.ndarray, sink: dict[str, list[dict]]) -> None:
        singles_acc = _weighted_mean(w, correct.astype(np.float32))
        singles_cost = _weighted_mean(w, cost.astype(np.float64))
        means = {name: (_weighted_mean(w, k), _weighted_mean(w, c)) for name, (k, c, _) in curves.items()}
        for r in range(len(w)):
            ref_acc, ref_cost = singles_acc[r, FRONTIER], singles_cost[r, FRONTIER]
            for name, (_, _, fixed) in curves.items():
                acc, cst = means[name][0][r], means[name][1][r]
                sink[name].append(operating_points(acc, cst, ref_acc, ref_cost, max_drop, budgets, fixed))
            ma, mc = mixture_curve(singles_acc[r], singles_cost[r])
            sink["random_matched_cost"].append(operating_points(ma, mc, ref_acc, ref_cost, max_drop, budgets, None))

    full: dict[str, list[dict]] = {m: [] for m in names}
    evaluate(np.ones((1, n), dtype=np.float32), full)
    point = {m: full[m][0] for m in names}
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        evaluate(rng.multinomial(n, np.full(n, 1 / n), size=b).astype(np.float32), draws)
    out = {}
    for m in names:
        out[m] = {}
        for key, value in point[m].items():
            v = np.array([d[key] for d in draws[m]], dtype=float)
            v = v[~np.isnan(v)]  # nan: the curve never reaches that budget on this resample
            lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))
            out[m][key] = {"estimate": float(value), "lo": float(lo), "hi": float(hi)}
    return out


def _weighted_mean(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (w @ x) / w.sum(axis=1, keepdims=True)
