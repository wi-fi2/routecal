import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from routecal import ops
from routecal.api import create_app
from routecal.features import STRUCTURAL, structural_features

from .conftest import make_study


@pytest.fixture(scope="module")
def router(study_emb):
    study, _ = study_emb
    # no embeddings: the served model then needs no torch, which keeps this test fast and offline
    return ops.train_router(study, None, model_name="lgbm", feature_kwargs={"svd_dim": 8}, reference_frac=0.3)


def test_router_routes_to_a_known_tier(router, study_emb):
    study, _ = study_emb
    out = router.route(study.text.head(20).tolist())
    assert {d["tier"] for d in out} <= {"cheap", "mid", "frontier"}
    for d in out:
        assert d["model"] == router.tiers[d["tier"]]
        assert all(0 <= v <= 1 for v in d["p_correct"].values())


def test_threshold_extremes(router):
    texts = ["What is the capital of France?\nA) Paris\nB) Rome\nAnswer:"]
    assert router.route(texts, threshold=0.0)[0]["tier"] == "cheap"
    assert router.route(texts, threshold=1.000001)[0]["tier"] == "frontier"


def test_artifact_round_trip_and_schema_guard(router, tmp_path):
    path = tmp_path / "router.joblib"
    ops.save(router, path)
    loaded = ops.load(path)
    texts = ["Is this a question?", "def f(x): return x"]
    np.testing.assert_allclose(loaded.probabilities(texts), router.probabilities(texts))
    assert loaded.schema == router.schema and len(router.schema) == 16

    loaded.features.feature_names_ = [*loaded.features.feature_names_, "a_new_feature"]
    ops.save(loaded, tmp_path / "stale.joblib")
    with pytest.raises(ValueError, match="feature schema"):
        ops.load(tmp_path / "stale.joblib")


def test_api_health_and_route(router):
    client = TestClient(create_app(router))
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["schema_hash"] == router.schema
    r = client.post("/route", json={"prompt": "Which planet is largest?\nA) Mars\nB) Jupiter\nAnswer:"})
    assert r.status_code == 200
    body = r.json()
    assert body["tier"] in {"cheap", "mid", "frontier"} and set(body["p_correct"]) == {"cheap", "mid"}
    assert client.post("/route", json={"prompt": "x", "threshold": 0.0}).json()["tier"] == "cheap"


def test_api_rejects_bad_requests(router):
    client = TestClient(create_app(router))
    assert client.post("/route", json={"prompt": ""}).status_code == 422
    assert client.post("/route", json={"prompt": "hi", "threshold": 1.5}).status_code == 422
    assert client.post("/route", json={}).status_code == 422


def test_psi_is_small_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert ops.psi(ref, rng.normal(size=5000)) < 0.02
    assert ops.psi(ref, rng.normal(loc=1.0, size=5000)) > ops.PSI_ALERT
    assert ops.psi(np.zeros(100), np.zeros(50)) < 1e-3
    assert ops.psi(np.zeros(100), np.ones(50)) > ops.PSI_ALERT


@pytest.mark.parametrize("minority", [0.10, 0.058])  # 0.058: the share of has_answer_cue = 0 in the served reference
def test_psi_sees_a_reversed_binary_feature(minority):
    """Regression: on a flag whose minority share is below a decile, every quantile edge but the minimum is 1,
    so the old binning put all rows in one bin and reported PSI 0 for any batch (MBPP: KS 0.942, PSI 0.0)."""
    n = 1000
    k = round(minority * n)
    ref = np.r_[np.zeros(n - k), np.ones(k)]
    flipped = 1 - ref
    a, b = 1 - minority, minority
    expected = 2 * (a - b) * np.log(a / b)  # the two bins swap shares
    assert ops.psi(ref, flipped) == pytest.approx(expected, rel=1e-3)
    assert ops.psi(ref, flipped) > 10 * ops.PSI_ALERT
    assert ops.psi(ref, ref[::2]) < 1e-6


def test_psi_counts_unseen_levels_and_point_masses():
    ref = np.r_[np.zeros(500), np.ones(500)]
    assert ops.psi(ref, np.full(200, 2.0)) > ops.PSI_ALERT  # a level the reference never took: the "other" bin
    rng = np.random.default_rng(0)
    mostly_zero = np.where(rng.random(5000) < 0.95, 0.0, rng.random(5000))  # continuous, 95% zeros
    assert ops.psi(mostly_zero, np.where(rng.random(5000) < 0.95, 0.0, rng.random(5000))) < 0.02
    assert ops.psi(mostly_zero, np.where(rng.random(5000) < 0.5, 0.0, rng.random(5000))) > ops.PSI_ALERT


def test_drift_report_is_quiet_in_distribution_and_flags_a_shift(router):
    # A reference of 1,000 generated prompts: the router fixture's own reference is ~100 rows, too few
    # for a stable 10-bin PSI (fresh batches from the same generator then cross 0.25 by chance).
    reference, _ = make_study(n=1000, seed=2)
    fresh, _ = make_study(n=500, seed=1)
    quiet = ops.drift_report(reference, fresh, STRUCTURAL)
    assert quiet["alerts"] == [] and quiet["max_psi"] < 0.1
    long_prompts = [t + " lorem" * 400 for t in fresh.text.head(100)]
    assert "log_chars" in ops.drift_report(reference, structural_features(long_prompts), STRUCTURAL)["alerts"]

    # the served path: the artifact's reference against a batch scored by the router
    shifted = ops.drift_report(router.reference, ops.batch_frame(router, long_prompts))
    assert set(shifted["columns"]) == set(ops.DRIFT_COLUMNS)
    assert "log_chars" in shifted["alerts"]
    assert isinstance(pd.DataFrame(shifted["columns"]).T, pd.DataFrame)


def test_router_process_never_imports_torch():
    """The embedder runs in its own process: on macOS, torch next to LightGBM's OpenMP runtime hangs or crashes."""
    import subprocess
    import sys

    code = "import sys, routecal.ops, routecal.api, lightgbm; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"
