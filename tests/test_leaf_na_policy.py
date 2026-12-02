import pytest
from mltreelib import ModelTree


def test_leaf_na_policy_invalid():
    with pytest.raises(ValueError, match="leaf_na_policy must be"):
        ModelTree(leaf_na_policy="non_existent_policy")


def test_leaf_na_policy_drop_fallback():
    # 20 samples: 16 complete, 4 NA with extreme y
    x = [[float(i)] for i in range(16)] + [[None]] * 4
    # complete rows: y = 2 + 3 * x
    y = [2.0 + 3.0 * float(i) for i in range(16)] + [100.0] * 4

    tree = ModelTree(max_depth=0, min_rows=5, l1=0.0, l2=0.0, leaf_na_policy="drop_fallback")
    tree.fit(x, y)

    leaves = tree.leaves()
    assert len(leaves) == 1
    # Check predictions:
    # Observed point evaluates linear fit (2 + 3 * 5 = 17)
    p_obs = tree.predict([[5.0]])[0]
    assert abs(p_obs - 17.0) < 1e-4

    # NA point falls back to 0D response mean: 792 / 20 = 39.6
    p_na = tree.predict([[None]])[0]
    assert abs(p_na - 39.6) < 1e-4


def test_leaf_na_policy_impute_local():
    # 20 samples:
    # Feature 0: 0, 2, ..., 28 (mean = 14.0) in 15 rows, 5 None
    # Feature 1: 100% None in all 20 rows (feature subsetting drops feature 1)
    x = [[float(i * 2), None] for i in range(15)] + [[None, None]] * 5
    # y = 5 + 2 * x0
    y = [5.0 + 2.0 * float(i * 2) for i in range(15)] + [33.0] * 5

    tree = ModelTree(max_depth=0, min_rows=5, l1=0.0, l2=0.0, leaf_na_policy="impute_local")
    tree.fit(x, y)

    # Prediction with NA in feature 0 imputes local leaf mean 14.0:
    # 5 + 2 * 14.0 = 33.0
    p_na = tree.predict([[None, None]])[0]
    assert abs(p_na - 33.0) < 1e-3


def test_leaf_na_policy_indicator():
    x = [[float(i)] for i in range(15)] + [[None]] * 5
    y = [2.0 + 3.0 * float(i) for i in range(15)] + [50.0] * 5

    tree = ModelTree(max_depth=0, min_rows=5, l1=0.0, l2=0.0, leaf_na_policy="indicator")
    tree.fit(x, y)

    # Indicator learns missingness displacement term
    p_na = tree.predict([[None]])[0]
    assert abs(p_na - 50.0) < 1e-3


def _na_data(n_missing):
    """60 complete rows follow y = 1 + 2*x1 + 3*x2; rows missing x2 follow y = 10 + 2*x1."""
    x = [[(i % 10) / 10, ((i * 7) % 13) / 13] for i in range(60)]
    y = [1 + 2 * a + 3 * b for a, b in x]
    for i in range(n_missing):
        a = (i % 10) / 10
        x.append([a, None])
        y.append(10 + 2 * a)
    return x, y


def test_default_policy_is_drop_fallback_on_every_surface():
    from mltreelib import LeafControl

    assert LeafControl().leaf_na_policy == "drop_fallback"
    # The default ModelTree behaves as drop_fallback (secondary model fitted).
    tree = ModelTree(max_depth=0, min_rows=5, l1=0.0, l2=0.0)
    tree.fit(*_na_data(40))
    assert tree.leaves()[0]["na_fallback"] is not None


def test_drop_fallback_secondary_model_beats_leaf_mean():
    x, y = _na_data(40)
    tree = ModelTree(max_depth=0, min_rows=5, l1=0.0, l2=0.0)
    tree.fit(x, y)
    leaf = tree.leaves()[0]
    assert leaf["cols"] == ["x0", "x1"] or len(leaf["cols"]) == 2
    fb = leaf["na_fallback"]
    assert fb["n"] == 40 and len(fb["cols"]) == 1
    p_na, p_obs = tree.predict([[0.5, None], [0.5, 0.5]])
    assert abs(p_na - 11.0) < 1e-6 and abs(p_obs - 3.5) < 1e-6
    mean_fallback = leaf["mean"]
    assert abs(p_na - 11.0) < abs(mean_fallback - 11.0) / 5
    assert "Secondary model for rows with missing values (n=40" in tree.leaf_summary(0)


def test_drop_fallback_too_few_missing_rows_use_leaf_mean():
    x, y = _na_data(2)
    tree = ModelTree(max_depth=0, min_rows=5, l1=0.0, l2=0.0)
    tree.fit(x, y)
    leaf = tree.leaves()[0]
    assert leaf["na_fallback"] is None
    assert abs(tree.predict([[0.5, None]])[0] - leaf["mean"]) < 1e-9


def test_almost_missing_column_warns_in_training_log_at_verbose_zero():
    x = [[i / 50, (float(i) if i < 2 else None)] for i in range(50)]
    y = [1 + a for a, _ in x]
    tree = ModelTree(max_depth=0, min_rows=5, verbose=0)
    tree.fit(x, y)
    log = tree.training_log()
    assert any("[warning]" in line and "96% missing" in line for line in log), log
    assert tree.leaves()[0]["na_warnings"]
    assert "Warning:" in tree.leaf_summary(0)


def test_impute_local_and_indicator_still_work_when_chosen():
    x, y = _na_data(40)
    for policy in ("impute_local", "indicator"):
        tree = ModelTree(max_depth=0, min_rows=5, l1=0.0, l2=0.0, leaf_na_policy=policy)
        tree.fit(x, y)
        assert tree.leaves()[0]["na_fallback"] is None
        p_na = tree.predict([[0.5, None]])[0]
        # indicator learns the regime; impute_local fills x2 with the leaf mean (finite, pooled)
        assert abs(p_na - 11.0) < (1e-6 if policy == "indicator" else 10.0)
