import numpy as np
import pytest

from routecal.calibrate import Isotonic, Platt, brier, ece


def test_ece_by_hand():
    # two bins of 15: [0.2, 0.2] with outcomes [0, 1] -> |0.5 - 0.2| ; [0.9, 0.9] with [1, 1] -> |1 - 0.9|
    p = np.array([0.2, 0.2, 0.9, 0.9])
    y = np.array([0, 1, 1, 1])
    assert ece(p, y) == pytest.approx(0.5 * 0.3 + 0.5 * 0.1)


def test_ece_is_zero_when_rates_match_and_large_when_they_do_not():
    rng = np.random.default_rng(0)
    p = rng.random(200_000)
    y = rng.random(200_000) < p
    assert ece(p, y) < 0.01
    assert ece(np.clip(p + 0.3, 0, 1), y) > 0.2


def test_brier_by_hand():
    assert brier(np.array([1.0, 0.0, 0.5]), np.array([1, 1, 0])) == pytest.approx((0 + 1 + 0.25) / 3)


def test_platt_recovers_a_sigmoid_distortion():
    rng = np.random.default_rng(1)
    true_p = rng.uniform(0.05, 0.95, 50_000)
    y = rng.random(50_000) < true_p
    logit = np.log(true_p / (1 - true_p))
    overconfident = 1 / (1 + np.exp(-3 * logit))
    cal = Platt().fit(overconfident, y)
    assert ece(cal.predict(overconfident), y) < 0.01 < ece(overconfident, y)


def test_isotonic_is_monotone_and_fixes_a_shift():
    rng = np.random.default_rng(2)
    true_p = rng.random(50_000)
    y = rng.random(50_000) < true_p
    shifted = true_p**3
    cal = Isotonic().fit(shifted, y)
    grid = np.linspace(0, 1, 101)
    assert np.all(np.diff(cal.predict(grid)) >= 0)
    assert ece(cal.predict(shifted), y) < 0.01 < ece(shifted, y)
    assert brier(cal.predict(shifted), y) < brier(shifted, y)


def test_calibrators_keep_probabilities_in_range():
    p = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    y = np.array([0, 0, 1, 1, 1])
    for cls in (Platt, Isotonic):
        out = cls().fit(p, y).predict(np.array([-0.5, 0.0, 0.3, 1.0, 1.5]).clip(0, 1))
        assert np.all((out >= 0) & (out <= 1))
