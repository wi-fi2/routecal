import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from routecal import ops
from routecal.api import create_app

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


def test_drift_report_flags_shifted_columns(router):
    fresh, _ = make_study(seed=1)  # fresh prompts from the same generator
    report = ops.drift_report(router.reference, ops.batch_frame(router, fresh.text.tolist()))
    assert report["alerts"] == []
    long_prompts = [t + " lorem" * 400 for t in fresh.text.head(100)]
    shifted = ops.drift_report(router.reference, ops.batch_frame(router, long_prompts))
    assert "log_chars" in shifted["alerts"]
    assert isinstance(pd.DataFrame(shifted["columns"]).T, pd.DataFrame)


def test_router_process_never_imports_torch():
    """The embedder runs in its own process: on macOS, torch next to LightGBM's OpenMP runtime hangs or crashes."""
    import subprocess
    import sys

    code = "import sys, routecal.ops, routecal.api, lightgbm; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"
