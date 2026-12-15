import numpy as np
import pytest

from routecal import policy


def _toy(n=500, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.random((n, 2))
    correct = (rng.random((n, 3)) < np.array([0.4, 0.6, 0.85])).astype(float)
    cost = np.column_stack([np.full(n, 1.0), np.full(n, 3.0), np.full(n, 40.0)]) * (1 + rng.random((n, 1)))
    return p, correct, cost


def test_assign_picks_the_cheapest_tier_that_clears_the_threshold():
    p = np.array([[0.9, 0.9], [0.2, 0.8], [0.2, 0.3], [0.8, 0.1]])
    assert policy.assign(p, 0.5).tolist() == [0, 1, 2, 0]
    assert policy.assign(p, np.array([0.95, 0.1, 0.1, 0.1])).tolist() == [2, 0, 0, 0]


def test_raising_the_threshold_never_moves_a_prompt_to_a_cheaper_tier():
    p, _, _ = _toy()
    prev = policy.assign(p, -1.0)
    assert (prev == 0).all()
    for t in np.linspace(0, 1.01, 300):
        cur = policy.assign(p, t)
        assert np.all(cur >= prev)
        prev = cur
    assert (prev == 2).all()


def test_curve_ends_at_always_cheap_and_always_frontier():
    p, correct, cost = _toy()
    c = policy.curve(p, correct, cost)
    assert c.share_0.iloc[0] == 1.0 and c.accuracy.iloc[0] == pytest.approx(correct[:, 0].mean())
    assert c.share_2.iloc[-1] == 1.0 and c.accuracy.iloc[-1] == pytest.approx(correct[:, 2].mean())
    assert c.cost.iloc[-1] == pytest.approx(cost[:, 2].mean())


def test_frontier_share_rises_with_the_threshold():
    p, correct, cost = _toy()
    c = policy.curve(p, correct, cost)
    assert np.all(np.diff(c.share_2.to_numpy()) >= -1e-12)


def test_pareto_front_is_monotone():
    rng = np.random.default_rng(3)
    cost, acc = rng.random(400), rng.random(400)
    idx = policy.pareto_front(cost, acc)
    assert np.all(np.diff(cost[idx]) >= 0)
    assert np.all(np.diff(acc[idx]) > 0)
    for i in range(400):  # every point is dominated by (or is) a front point
        assert np.any((cost[idx] <= cost[i]) & (acc[idx] >= acc[i]))


def test_best_saving_respects_the_drop_limit():
    acc = np.array([0.70, 0.79, 0.80, 0.81])
    cost = np.array([10.0, 40.0, 60.0, 100.0])
    saving, j = policy.best_saving(acc, cost, ref_acc=0.80, ref_cost=100.0, max_drop=0.01)
    assert j == 1 and saving == pytest.approx(0.6)
    assert policy.best_saving(acc, cost, ref_acc=0.95, ref_cost=100.0, max_drop=0.01) == (0.0, -1)


def test_chosen_threshold_meets_the_constraint_on_its_own_rows():
    p, correct, cost = _toy()
    p = p * 0.5 + 0.5 * correct[:, :2]  # informative scores
    t = policy.choose_threshold(p, correct, cost, max_drop=0.01)
    tier = policy.assign(p, t)
    rows = np.arange(len(p))
    assert correct[rows, tier].mean() >= correct[:, 2].mean() - 0.01 - 1e-12
    assert cost[rows, tier].mean() < cost[:, 2].mean()


def test_random_mixture_interpolates_between_tiers():
    acc, cost = policy.mixture_curve(np.array([0.4, 0.6, 0.8]), np.array([1.0, 2.0, 10.0]), steps=11)
    assert acc.min() == pytest.approx(0.4) and acc.max() == pytest.approx(0.8)
    assert np.any(np.isclose(acc, 0.7) & np.isclose(cost, 6.0))  # half mid, half frontier


def test_bootstrap_of_always_frontier_saves_nothing_and_loses_nothing():
    p, correct, cost = _toy(300)
    thr = np.array([2.0])  # above every score: everything to the frontier
    k, c = policy.outcome_matrices(p, correct, cost, thr)
    out = policy.bootstrap_operating_points({"frontier": (k, c, 0)}, correct, cost, n_boot=50)
    assert out["frontier"]["fixed_saving"]["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert out["frontier"]["fixed_drop"]["hi"] == pytest.approx(0.0, abs=1e-6)
    s = out["random_matched_cost"]["saving_at_drop"]
    assert s["lo"] <= s["estimate"] <= s["hi"]


def test_an_oracle_router_saves_more_than_random():
    p, correct, cost = _toy(2000)
    oracle = correct[:, :2]
    thr = policy.thresholds_for(oracle)
    k, c = policy.outcome_matrices(oracle, correct, cost, thr)
    out = policy.bootstrap_operating_points({"oracle": (k, c, None)}, correct, cost, n_boot=50)
    assert out["oracle"]["saving_at_drop"]["lo"] > out["random_matched_cost"]["saving_at_drop"]["hi"]


def test_random_accuracy_at_cost_follows_the_pareto_line_between_tiers():
    acc, cost = np.array([0.4, 0.6, 0.8]), np.array([1.0, 2.0, 10.0])
    assert policy.random_accuracy_at_cost(acc, cost, cost).tolist() == pytest.approx(acc.tolist())
    assert policy.random_accuracy_at_cost(acc, cost, 6.0) == pytest.approx(0.7)  # halfway from mid to frontier
    # a dominated tier (dearer and worse than another) is never part of the line
    assert policy.random_accuracy_at_cost(np.array([0.4, 0.3, 0.8]), cost, 2.0) == pytest.approx(0.4 + 0.4 / 9)


def test_paired_vs_random_gives_zero_for_always_frontier_and_credit_to_an_oracle():
    _, correct, cost = _toy(n=2000)
    rows = np.arange(len(correct))
    always = policy.paired_vs_random(correct[:, 2], cost[:, 2], correct, cost, n_boot=50)
    for k in ("saving", "drop", "random_drop", "gain_over_random"):
        assert abs(always[k]["estimate"]) < 1e-9 and abs(always[k]["lo"]) < 1e-9 and abs(always[k]["hi"]) < 1e-9

    # an oracle: the cheapest tier that is right, else the frontier
    tier = np.where(correct[:, 0] == 1, 0, np.where(correct[:, 1] == 1, 1, 2))
    oracle = policy.paired_vs_random(correct[rows, tier], cost[rows, tier], correct, cost, n_boot=50)
    assert oracle["saving"]["estimate"] > 0.5 and oracle["drop"]["estimate"] <= 0
    assert oracle["gain_over_random"]["lo"] > 0.1
    assert oracle["gain_over_random"]["estimate"] == pytest.approx(oracle["random_drop"]["estimate"] - oracle["drop"]["estimate"])
