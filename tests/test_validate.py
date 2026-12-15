import numpy as np
import pytest

from routecal import validate


def test_lobo_holds_out_exactly_one_benchmark_and_no_shared_clusters():
    bench = np.array(["a", "a", "b", "b", "c", "c", "c"])
    groups = np.array([0, 1, 1, 2, 3, 4, 5])  # cluster 1 spans benchmarks a and b
    splits = {name: (tr, te) for name, tr, te in validate.lobo_splits(bench, groups)}
    assert set(splits) == {"a", "b", "c"}
    for name, (tr, te) in splits.items():
        assert set(bench[te]) == {name}
        assert name not in set(bench[tr])
        assert len(validate.shared_groups(tr, te, groups)) == 0
    assert 2 not in splits["a"][0]  # row 2 (benchmark b) shares cluster 1 with the held-out benchmark a


def test_grouped_splits_keep_clusters_together(study_emb):
    study, _ = study_emb
    groups = study.cluster.to_numpy()
    for _, tr, te in validate.grouped_splits(groups):
        assert len(validate.shared_groups(tr, te, groups)) == 0


def test_random_splits_do_separate_near_duplicates(study_emb):
    """The reason the leakage experiment exists: random KFold puts near-duplicates on both sides."""
    study, _ = study_emb
    groups = study.cluster.to_numpy()
    shared = sum(len(validate.shared_groups(tr, te, groups)) for _, tr, te in validate.random_splits(len(study)))
    assert shared > 0


def test_run_fold_refuses_a_grouped_split_that_leaks(study_emb):
    study, emb = study_emb
    groups = study.cluster.to_numpy()
    dup = int(np.flatnonzero(np.bincount(groups) > 1)[0])
    a, b = np.flatnonzero(groups == dup)[:2]
    train = np.setdiff1d(np.arange(len(study)), [b])
    with pytest.raises(AssertionError, match="both sides"):
        validate.run_fold(("grouped-x", train, np.array([b])), study, emb, ["logreg"], nested=False, log=lambda _: None)


def test_nested_fold_outputs(study_emb):
    study, emb = study_emb
    split = next(s for s in validate.lobo_splits(study.benchmark.to_numpy(), study.cluster.to_numpy()) if s[0] == "gamma")
    fk = {"svd_dim": 8, "pca_dim": 4, "k": 5}
    res = validate.run_fold(split, study, emb, ["logreg", "lgbm"], feature_kwargs=fk, nested=True, log=lambda _: None)
    for m in ("logreg", "lgbm"):
        assert res.raw[m].shape == (len(split[2]), 2)
        for cname in ("platt", "isotonic"):
            p = res.calibrated[m][cname]
            assert np.all((p >= 0) & (p <= 1))
            assert np.isfinite(res.thresholds[m][cname])
        assert len(res.params[m]) == 2
    frame = validate.predictions_frame([res])
    assert set(frame.calibration) == {"raw", "platt", "isotonic"}
    assert set(frame.row) == set(split[2])
