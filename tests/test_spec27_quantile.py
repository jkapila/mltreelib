"""Tests for Spec 27 Phase 2: Quantile regression, linear leaf, and crossing diagnostics."""

import random

import numpy as np
import pytest
from mltreelib import (
    LeafControl,
    ModelTree,
    detect_quantile_crossings,
    fit_quantiles,
)


def test_leaf_control_accepts_quantile_family_and_tau():
    ctrl = LeafControl(leaf="linear", leaf_family="quantile", tau=0.85)
    assert ctrl.leaf == "linear"
    assert ctrl.leaf_family == "quantile"
    assert ctrl.tau == 0.85

    # Check flat kwargs on ModelTree
    tree = ModelTree(leaf="linear", leaf_family="quantile", tau=0.75, max_depth=2)
    assert tree.params["leaf"] == "linear"
    assert tree.params["leaf_family"] == "quantile"
    assert tree.params["tau"] == 0.75


def test_model_tree_quantile_linear_leaf_fit_and_monotonicity():
    # Synthetic linear dataset: y = 2.0 + 3.0 * x + noise
    X = [[float(i) / 20.0] for i in range(100)]
    y = [2.0 + 3.0 * row[0] + ((i % 5) - 2) * 0.5 for i, row in enumerate(X)]

    # Fit tau = 0.1, 0.5, 0.9
    tree_10 = ModelTree(leaf="linear", leaf_family="quantile", tau=0.1, max_depth=2, min_rows=15)
    tree_50 = ModelTree(leaf="linear", leaf_family="quantile", tau=0.5, max_depth=2, min_rows=15)
    tree_90 = ModelTree(leaf="linear", leaf_family="quantile", tau=0.9, max_depth=2, min_rows=15)

    tree_10.fit(X, y)
    tree_50.fit(X, y)
    tree_90.fit(X, y)

    eval_X = [[0.5], [1.5], [2.5], [3.5], [4.5]]
    preds_10 = tree_10.predict(eval_X)
    preds_50 = tree_50.predict(eval_X)
    preds_90 = tree_90.predict(eval_X)

    assert len(preds_10) == 5
    assert len(preds_50) == 5
    assert len(preds_90) == 5

    # Quantile ordering: Q_0.1 <= Q_0.5 <= Q_0.9 on typical points
    for p10, p50, p90 in zip(preds_10, preds_50, preds_90):
        assert p10 <= p50 + 0.1, f"Expected Q_0.1 ({p10}) <= Q_0.5 ({p50})"
        assert p50 <= p90 + 0.1, f"Expected Q_0.5 ({p50}) <= Q_0.9 ({p90})"


def test_quantile_minimum_support_fallback():
    # Small dataset where leaf rows < P + 1
    X = [[float(i), float(i * 2), float(i * 3)] for i in range(10)]
    y = [float(i) for i in range(10)]

    tree = ModelTree(leaf="linear", leaf_family="quantile", tau=0.5, max_depth=3, min_rows=2)
    tree.fit(X, y)

    preds = tree.predict(X)
    assert len(preds) == 10
    assert all(isinstance(p, float) for p in preds)


def test_detect_quantile_crossings_python_binding():
    taus = [0.1, 0.5, 0.9]

    # Monotone predictions (no crossings)
    clean_preds = [
        [1.0, 2.0, 3.0],
        [0.5, 1.5, 2.5],
        [2.0, 3.0, 4.0],
    ]
    rep_clean = detect_quantile_crossings(clean_preds, taus)
    assert rep_clean["n_crossings"] == 0
    assert rep_clean["n_violating_rows"] == 0
    assert rep_clean["crossing_rate"] == 0.0
    assert rep_clean["max_violation"] == 0.0
    assert rep_clean["crossings"] == []

    # Crossing at row 1
    crossed_preds = [
        [1.0, 2.0, 3.0],
        [0.5, 2.8, 2.0],  # Q_0.5 (2.8) > Q_0.9 (2.0)
        [2.0, 3.0, 4.0],
    ]
    rep_crossed = detect_quantile_crossings(crossed_preds, taus)
    assert rep_crossed["n_crossings"] == 1
    assert rep_crossed["n_violating_rows"] == 1
    assert rep_crossed["crossing_rate"] > 0.0
    assert abs(rep_crossed["max_violation"] - 0.8) < 1e-6
    assert rep_crossed["crossings"] == [(1, 1, 2)]


def _heteroscedastic(n=2000, seed=0):
    rng = random.Random(seed)
    X = [[rng.uniform(0.0, 3.0)] for _ in range(n)]
    y = [1.0 + 2.0 * x[0] + rng.gauss(0.0, 0.5 + 0.5 * x[0]) for x in X]
    return X, y


def test_fit_quantiles_recovers_known_conditional_quantiles():
    X, y = _heteroscedastic()
    curves = fit_quantiles(X, y, [0.9, 0.1, 0.5], leaf="linear", max_depth=0, leaf_cols="all", l2=0.0)
    assert curves.taus == [0.1, 0.5, 0.9]
    low, mid, high = curves.predict([[1.0], [2.0]])
    for i, x in enumerate([1.0, 2.0]):
        half_width = 1.2815515655 * (0.5 + 0.5 * x)
        assert mid[i] == pytest.approx(1.0 + 2.0 * x, abs=0.15)
        assert high[i] - mid[i] == pytest.approx(half_width, abs=0.25)
        assert mid[i] - low[i] == pytest.approx(half_width, abs=0.25)
    info = curves.models[0.9].leaves()[0]["family_fit"]
    assert info["tau"] == 0.9
    assert 0.0 < info["pinball_loss"] < info["null_pinball_loss"]
    again = fit_quantiles(X, y, [0.1, 0.5, 0.9], leaf="linear", max_depth=0, leaf_cols="all", l2=0.0)
    assert again.predict([[1.0]]) == curves.predict([[1.0]])


def test_fit_quantiles_reports_crossings_and_can_order_them():
    X, y = _heteroscedastic(n=40, seed=3)
    kwargs = {"leaf": "linear", "max_depth": 0, "leaf_cols": "all", "l2": 0.0}
    far = [[-30.0], [40.0]]
    raw = fit_quantiles(X, y, [0.45, 0.55], **kwargs)
    ordered = fit_quantiles(X, y, [0.45, 0.55], enforce_monotone=True, **kwargs)
    low, high = ordered.predict(far)
    assert all(a <= b for a, b in zip(low, high))
    assert raw.crossings(far)["n_crossings"] == sum(a > b for a, b in zip(*raw.predict(far)))


@pytest.mark.parametrize(
    "taus, kwargs", [([], {}), ([0.5, 0.5], {}), ([0.0], {}), ([0.5], {"tau": 0.3})]
)
def test_fit_quantiles_rejects_bad_input(taus, kwargs):
    with pytest.raises(ValueError):
        fit_quantiles([[0.0], [1.0]], [0.0, 1.0], taus, **kwargs)


def test_quantile_leaf_without_enough_rows_says_why():
    X = [[float(i), float(i * i), float(i % 2)] for i in range(3)]
    model = ModelTree(leaf="linear", leaf_family="quantile", max_depth=0, leaf_cols="all")
    model.fit(X, [1.0, 2.0, 4.0])
    assert "minimum support rule" in model.summary()
    assert model.leaves()[0]["family_fit"] is None


@pytest.mark.parametrize(
    "kwargs",
    [{"l1": 1.0}, {"non_negative": True}, {"leaf_monotone": [1]}, {"nb_alpha": 1.0}, {"beta_phi": 2.0}],
)
@pytest.mark.parametrize("family", ["quantile", "huber"])
def test_unsupported_options_are_errors(family, kwargs):
    model_args = dict(leaf="linear", leaf_family=family, max_depth=0, leaf_cols="all", **kwargs)
    with pytest.raises(ValueError):
        ModelTree(**model_args).fit([[0.0], [1.0], [2.0]], [0.0, 1.0, 2.0])


def test_quantile_fit_is_optimal_with_several_features():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6)) * [0.1, 1.0, 10.0, 1.0, 5.0, 0.5]
    y = X @ rng.normal(size=6) + rng.standard_t(3, 300)
    design = np.c_[np.ones(300), X]
    for tau in (0.1, 0.5, 0.9):
        model = ModelTree(
            leaf="linear", leaf_family="quantile", tau=tau, max_depth=0, leaf_cols="all", l2=0.0
        )
        model.fit(X.tolist(), y.tolist())
        leaf = model.leaves()[0]

        def loss(beta, tau=tau):
            r = y - design @ beta
            return np.sum(np.where(r >= 0, tau, tau - 1) * r)

        fit = np.r_[leaf["intercept"], leaf["coef"]]
        # An optimal quantile plane interpolates as many rows as it has coefficients.
        active = np.argsort(np.abs(y - design @ fit))[:7]
        assert loss(fit) <= loss(np.linalg.solve(design[active], y[active])) * (1 + 1e-6)


def test_zero_weight_rows_do_not_count_as_support():
    X = [[float(i), float(i * i % 7)] for i in range(20)]
    y = [float(i) for i in range(20)]
    model = ModelTree(leaf="linear", leaf_family="quantile", max_depth=0, leaf_cols="all")
    model.fit(X, y, w=[1.0, 1.0] + [0.0] * 18)
    assert "minimum support rule" in model.summary()


def test_quantile_standard_errors_follow_the_units_of_y():
    X, y = _heteroscedastic(n=200)

    def standard_errors(scale):
        model = ModelTree(
            leaf="linear", leaf_family="quantile", max_depth=0, leaf_cols="all", l2=0.0
        )
        model.fit(X, [v * scale for v in y])
        row = next(line for line in model.summary().splitlines() if line.startswith("x0"))
        return row.split()[3]  # t value: unit free

    assert standard_errors(1e-6) == standard_errors(1.0) == standard_errors(1e6)
