import numpy as np

from routecal.features import STRUCTURAL, NeighbourDifficulty, RouterFeatures, structural_features, top_k_neighbours
from routecal.validate import featurise, labels


def test_structural_features_are_deterministic_and_named():
    texts = ["What is 2 + 2?", "def f(x):\n    return x\n", "这是一个问题吗？"]
    a, b = structural_features(texts), structural_features(texts)
    assert list(a.columns) == STRUCTURAL
    assert a.equals(b)
    assert a.loc[0, "ends_with_question"] == 1.0
    assert a.loc[1, "code_markers"] > 0
    assert a.loc[2, "cjk_frac"] > 0.5


def test_top_k_returns_the_nearest_rows():
    base = np.eye(4, dtype=np.float32)
    idx, sim = top_k_neighbours(base[[2]], base, k=1)
    assert idx[0, 0] == 2 and np.isclose(sim[0, 0], 1.0)


def _flip_changes_feature(emb, y, groups, row, flip_row, leaky=False):
    nd = NeighbourDifficulty(k=3, inner_folds=3, leaky=leaky)
    before = nd.fit_transform(emb, y, groups)[row].copy()
    y2 = y.copy()
    y2[flip_row] = 1 - y2[flip_row]
    after = NeighbourDifficulty(k=3, inner_folds=3, leaky=leaky).fit_transform(emb, y2, groups)[row]
    return not np.allclose(before, after)


def test_neighbour_feature_never_sees_the_rows_own_label():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(60, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    y = rng.integers(0, 2, size=(60, 3))
    groups = np.arange(60)
    for row in range(0, 60, 7):
        assert not _flip_changes_feature(emb, y, groups, row, row)
    # the bug the leakage experiment measures: in-sample neighbours include the row itself
    assert any(_flip_changes_feature(emb, y, groups, row, row, leaky=True) for row in range(0, 60, 7))


def test_neighbour_feature_never_sees_a_near_duplicates_label():
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(60, 8)).astype(np.float32)
    emb[1] = emb[0]  # an exact duplicate, in the same cluster
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    y = rng.integers(0, 2, size=(60, 3))
    groups = np.arange(60)
    groups[1] = groups[0]
    assert not _flip_changes_feature(emb, y, groups, 0, 1)
    ungrouped = np.arange(60)  # without the cluster, the duplicate's label leaks whenever they land in different folds
    assert _flip_changes_feature(emb, y, ungrouped, 0, 1) or _flip_changes_feature(emb, y, ungrouped, 1, 0)


def test_features_fit_on_training_rows_only(study_emb):
    """Rewriting every test row (text, embedding, labels) must not change a single training feature."""
    study, emb = study_emb
    train, test = np.arange(0, 240), np.arange(240, len(study))
    x_tr, x_te, _ = featurise(study, emb, train, test)

    altered = study.copy()
    altered.loc[test, "text"] = "completely different text " * 5
    altered.loc[test, [c for c in altered.columns if c.startswith("correct_")]] = 1
    emb2 = emb.copy()
    emb2[test] = emb2[test][::-1]
    x_tr2, x_te2, _ = featurise(altered, emb2, train, test)
    np.testing.assert_array_equal(x_tr, x_tr2)
    assert not np.array_equal(x_te, x_te2)


def test_test_rows_features_do_not_depend_on_test_labels(study_emb):
    study, emb = study_emb
    train, test = np.arange(0, 240), np.arange(240, len(study))
    _, x_te, _ = featurise(study, emb, train, test)
    flipped = study.copy()
    for c in ("correct_cheap", "correct_mid", "correct_frontier"):
        flipped.loc[test, c] = 1 - flipped.loc[test, c]
    _, x_te2, _ = featurise(flipped, emb, train, test)
    np.testing.assert_array_equal(x_te, x_te2)


def test_feature_names_match_columns(study_emb):
    study, emb = study_emb
    f = RouterFeatures(svd_dim=8, pca_dim=4)
    x = f.fit_transform(study, emb, labels(study), study.cluster.to_numpy())
    assert x.shape[1] == len(f.feature_names_)
    assert f.feature_names_[-1] == "knn_sim"
