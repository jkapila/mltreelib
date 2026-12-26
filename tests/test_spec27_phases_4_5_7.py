import math
import random

import pytest
from mltreelib import ModelTree


def test_expectile_linear_leaf_fit_predict():
    x = [[i * 0.1, math.sin(i * 0.1)] for i in range(80)]
    y = [3.0 + 2.0 * row[0] - 1.5 * row[1] for row in x]

    tree = ModelTree(
        max_depth=3,
        min_rows=10,
        leaf="linear",
        leaf_family="expectile",
        expectile_tau=0.75,
    )
    tree.fit(x, y)
    preds = tree.predict(x)

    assert len(preds) == 80
    assert all(math.isfinite(p) for p in preds)
    assert tree.expectile_tau == 0.75
    assert tree.leaf_family == "expectile"


def test_expectile_constant_leaf():
    x = [[float(i)] for i in range(50)]
    y = [float(i * 2) for i in range(50)]

    tree = ModelTree(
        max_depth=2,
        min_rows=10,
        leaf="expectile",
        expectile_tau=0.5,
    )
    tree.fit(x, y)
    preds = tree.predict(x)

    assert len(preds) == 50
    assert all(math.isfinite(p) for p in preds)


def test_expectile_level_monotonicity():
    x = [[float(i % 10)] for i in range(100)]
    # Asymmetric noise
    y = [5.0 + 2.0 * row[0] + (10.0 if i % 4 == 0 else -2.0) for i, row in enumerate(x)]

    tree_low = ModelTree(
        max_depth=1,
        min_rows=20,
        leaf="linear",
        leaf_family="expectile",
        expectile_tau=0.1,
    )
    tree_high = ModelTree(
        max_depth=1,
        min_rows=20,
        leaf="linear",
        leaf_family="expectile",
        expectile_tau=0.9,
    )

    tree_low.fit(x, y)
    tree_high.fit(x, y)

    preds_low = tree_low.predict(x)
    preds_high = tree_high.predict(x)

    mean_low = sum(preds_low) / len(preds_low)
    mean_high = sum(preds_high) / len(preds_high)
    assert mean_low < mean_high, f"Expected mean_low ({mean_low}) < mean_high ({mean_high})"


def test_nnls_positive_coefficients():
    # Negative relationship: y = 20 - 3*x1 + 4*x2
    x = [[float(i), float(80 - i)] for i in range(80)]
    y = [20.0 - 3.0 * row[0] + 4.0 * row[1] for row in x]

    tree = ModelTree(
        max_depth=2,
        min_rows=15,
        leaf="linear",
        non_negative=True,
        non_negative_intercept=False,
    )
    tree.fit(x, y)
    preds = tree.predict(x)
    assert len(preds) == 80

    for leaf in tree.leaves():
        if leaf.get("coef") is not None:
            # Slope coefficients should be >= 0
            for idx, c in enumerate(leaf["coef"]):
                assert c >= -1e-6, f"Slope coefficient {idx} ({c}) must be non-negative"


def test_nnls_all_non_negative_including_intercept():
    x = [[float(i)] for i in range(50)]
    y = [float(5 + 2 * i) for i in range(50)]

    tree = ModelTree(
        max_depth=2,
        min_rows=10,
        leaf="linear",
        non_negative=True,
        non_negative_intercept=True,
    )
    tree.fit(x, y)

    for leaf in tree.leaves():
        if leaf.get("coef") is not None:
            for idx, c in enumerate(leaf["coef"]):
                assert c >= -1e-6, f"Coefficient {idx} ({c}) must be non-negative"
        if leaf.get("intercept") is not None:
            assert leaf["intercept"] >= -1e-6, f"Intercept ({leaf['intercept']}) must be non-negative"


def test_negative_binomial_count_regression():
    x = [[i * 0.05] for i in range(60)]
    y = [round(math.exp(1.0 + 0.4 * row[0]) + (i % 3)) for i, row in enumerate(x)]

    tree = ModelTree(
        max_depth=2,
        min_rows=10,
        leaf="linear",
        leaf_family="negative_binomial",
    )
    tree.fit(x, y)
    preds = tree.predict(x)

    assert len(preds) == 60
    assert all(p >= 0.0 for p in preds)
    assert tree.leaf_family == "negative_binomial"


def test_beta_bounded_regression():
    x = [[i * 0.1 - 3.0] for i in range(60)]
    # Logit link
    y = [1.0 / (1.0 + math.exp(-0.5 * row[0])) for row in x]
    # Bound strictly inside (0, 1)
    y = [max(0.01, min(0.99, val)) for val in y]

    tree = ModelTree(
        max_depth=2,
        min_rows=10,
        leaf="linear",
        leaf_family="beta",
    )
    tree.fit(x, y)
    preds = tree.predict(x)

    assert len(preds) == 60
    assert all(0.0 < p < 1.0 for p in preds)
    assert tree.leaf_family == "beta"


def _counts(alpha, n=1500, seed=0):
    rng = random.Random(seed)
    X = [[rng.uniform(0.0, 2.0)] for _ in range(n)]
    y = []
    for x in X:
        mean = math.exp(0.5 + 0.6 * x[0])
        if alpha:
            mean = rng.gammavariate(1.0 / alpha, alpha * mean)
        # Poisson draw by Knuth's product method.
        count, product = 0, rng.random()
        while product > math.exp(-mean):
            count, product = count + 1, product * rng.random()
        y.append(float(count))
    return X, y


def _count_model(X, y, **kwargs):
    model = ModelTree(
        leaf="linear", leaf_family="negative_binomial", max_depth=0, leaf_cols="all", l2=0.0, **kwargs
    )
    model.fit(X, y)
    return model


def test_negative_binomial_reports_dispersion_and_poisson_test():
    model = _count_model(*_counts(0.5))
    info = model.leaves()[0]["family_fit"]
    assert info["estimated"] and not info["at_bound"]
    assert info["dispersion_parameter"] == pytest.approx(0.5, abs=0.12)
    assert info["poisson_p_value"] < 1e-6
    assert "dispersion alpha=" in model.summary()


def test_negative_binomial_zero_dispersion_boundary():
    # Alternating 2 and 3 is far less spread than Poisson.
    X = [[float(i % 7)] for i in range(200)]
    info = _count_model(X, [2.0 + i % 2 for i in range(200)]).leaves()[0]["family_fit"]
    assert info["dispersion_parameter"] == 0.0 and info["at_bound"]
    assert info["poisson_p_value"] > 0.5


def test_negative_binomial_cdf_uses_the_leaf_dispersion():
    X, y = _counts(1.0)
    model = _count_model(X, y)
    alpha = model.leaves()[0]["family_fit"]["dispersion_parameter"]
    mean = model.predict([[1.0]])[0]
    size = 1.0 / alpha
    p_zero = (size / (size + mean)) ** size
    assert model.cdf([[1.0]], 0.0)[0] == pytest.approx(p_zero, rel=1e-9)


def test_fixed_dispersion_is_reported_as_fixed():
    info = _count_model(*_counts(0.5), nb_alpha=0.25).leaves()[0]["family_fit"]
    assert info["dispersion_parameter"] == 0.25 and not info["estimated"]


def test_saturated_leaf_cannot_estimate_dispersion():
    model = _count_model([[0.0], [1.0]], [1.0, 3.0])
    assert "too few to estimate dispersion" in model.summary()


def test_beta_precision_is_reported():
    rng = random.Random(1)
    X = [[rng.uniform(0.0, 1.0)] for _ in range(1500)]
    y = []
    for x in X:
        mu = 1.0 / (1.0 + math.exp(0.5 - x[0]))
        y.append(min(max(rng.betavariate(mu * 20.0, (1.0 - mu) * 20.0), 1e-9), 1 - 1e-9))
    model = ModelTree(leaf="linear", leaf_family="beta", max_depth=0, leaf_cols="all", l2=0.0)
    model.fit(X, y)
    info = model.leaves()[0]["family_fit"]
    assert info["dispersion_parameter"] == pytest.approx(20.0, rel=0.2)
    assert info["poisson_p_value"] is None
    assert "precision phi=" in model.summary()


def test_negative_binomial_fit_survives_save_load_and_family_retrain(tmp_path):
    X, y = _counts(0.3, n=200)
    model = _count_model(X, y, nb_alpha=0.3)
    model.save(str(tmp_path / "nb"))
    loaded = ModelTree.load(str(tmp_path / "nb"))
    assert loaded.leaves()[0]["family_fit"] == model.leaves()[0]["family_fit"]
    assert loaded.cdf([[1.0]], 2.0) == model.cdf([[1.0]], 2.0)
    model.retrain(X, y, leaf_family="poisson")
    assert model.leaves()[0]["family_fit"] is None


@pytest.mark.parametrize("family", ["poisson", "gamma", "tweedie", "tobit", "heteroscedastic", "expectile", "binomial"])
def test_non_negative_is_refused_where_least_squares_is_wrong(family):
    x = [[i / 20, (i % 7) / 7] for i in range(80)]
    y = [float(i % 2) if family == "binomial" else 1.0 + i / 10 for i in range(80)]
    with pytest.raises(ValueError, match="non.negative"):
        ModelTree(max_depth=0, leaf="linear", leaf_family=family, non_negative=True).fit(x, y)


def test_leaf_monotone_gives_non_negative_poisson_slopes():
    x = [[i / 40, (i * 7 % 40) / 40] for i in range(80)]
    y = [float(round(math.exp(0.5 + 1.2 * a - 0.8 * b))) for a, b in x]
    tree = ModelTree(max_depth=0, leaf="linear", leaf_family="poisson", l2=0.0, leaf_monotone=[1, 1]).fit(x, y)
    coef = tree.leaves()[0]["coef"]
    assert coef[0] > 0.5
    assert coef[1] == pytest.approx(0.0, abs=1e-9)
    assert sum(tree.predict(x)) == pytest.approx(sum(y), rel=1e-6)
