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


def test_neighbours_computed_before_splitting_leak_test_labels(study_emb):
    """The bug the leakage experiment reproduces: the test rows' own labels reach their features."""
    from routecal.features import NeighbourDifficulty

    study, emb = study_emb
    y, groups = validate.labels(study), study.cluster.to_numpy()
    train, test = np.arange(0, 240), np.arange(240, len(study))
    whole = NeighbourDifficulty(k=5, leaky=True).fit_transform(emb, y, groups)
    _, x_te, _ = validate.featurise(study, emb, train, test, {"precomputed_neighbours": whole, "svd_dim": 8})
    y2 = y.copy()
    y2[test] = 1 - y2[test]
    whole2 = NeighbourDifficulty(k=5, leaky=True).fit_transform(emb, y2, groups)
    _, x_te2, _ = validate.featurise(study, emb, train, test, {"precomputed_neighbours": whole2, "svd_dim": 8})
    assert not np.array_equal(x_te, x_te2)  # test labels changed the test features: leakage
    _, clean, _ = validate.featurise(study, emb, train, test, {"svd_dim": 8})
    flipped = study.copy()
    cols = ["correct_cheap", "correct_mid", "correct_frontier"]
    flipped.loc[test, cols] = 1 - flipped.loc[test, cols]
    _, clean2, _ = validate.featurise(flipped, emb, train, test, {"svd_dim": 8})
    np.testing.assert_array_equal(clean, clean2)  # the real pipeline: they do not
