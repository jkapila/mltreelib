import math

import pytest
from mltreelib import ModelTree


@pytest.mark.parametrize("solver", ["lbfgs", "ccd", "cmaes", "shade", "nes", "ga"])
@pytest.mark.parametrize("l2", [0.0, 1.0])
def test_nb_l1_rejects_instead_of_ignoring(solver, l2):
    with pytest.raises(ValueError, match="irls.*L1"):
        ModelTree(leaf="linear", leaf_family="negative_binomial", solver=solver,
                  l1=1.0, l2=l2, max_depth=0).fit(
            [[i / 40.0] for i in range(40)], [float(i % 5) for i in range(40)])


@pytest.mark.parametrize("family", ["negative_binomial", "softmax"])
def test_unsupported_group_family_raises(family):
    with pytest.raises(ValueError, match="group.*gaussian"):
        ModelTree(leaf="linear", leaf_family=family, solver="ccd", groups={"x": [1]},
                  group_l2=1.0, max_depth=0).fit(
            [[i / 40.0] for i in range(40)], [float(i % 3) for i in range(40)])



def test_stochastic_guard_counts_selected_leaf_columns():
    from mltreelib import LeafControl
    x = [[float(i * (j + 1) % 17) for j in range(30)] for i in range(40)]
    y = [float(i % 5) for i in range(40)]
    model = ModelTree(leaf="linear", solver="cmaes", leaf_cols="path", l2=1.0,
                      max_depth=0)
    model.fit(x, y)
    model.retrain(x, y, control=LeafControl(leaf="linear", solver="cmaes",
                                          leaf_features=[0], l2=1.0))
    assert all(math.isfinite(v) for v in model.predict(x))


@pytest.mark.parametrize("solver", ["ccd", "cmaes", "shade", "nes", "ga"])
def test_softmax_rejects_ignored_solver(solver):
    with pytest.raises(ValueError, match="irls.*lbfgs"):
        ModelTree(leaf="linear", leaf_family="softmax", solver=solver, max_depth=0).fit(
            [[float(i % 7)] for i in range(60)], [float(i % 3) for i in range(60)])


@pytest.mark.parametrize("solver", ["auto", "irls", "lbfgs"])
def test_softmax_rejects_l1_penalty(solver):
    with pytest.raises(ValueError, match="L1"):
        ModelTree(leaf="linear", leaf_family="softmax", solver=solver, l1=1.0, max_depth=0).fit(
            [[float(i % 7)] for i in range(60)], [float(i % 3) for i in range(60)])


def test_softmax_default_summary_names_multinomial():
    model = ModelTree(leaf="linear", leaf_family="softmax", max_depth=0)
    model.fit([[float(i % 7)] for i in range(60)], [float(i % 3) for i in range(60)])
    summary = model.leaf_summary(0)
    assert "multinomial logit (class 0 is the reference)" in summary
    assert "one-vs-rest" not in summary.lower()


@pytest.mark.parametrize(
    "family",
    ["binomial", "poisson", "probit", "gamma", "tweedie", "tobit", "softmax",
     "quantile", "huber", "expectile", "negative_binomial", "beta", "survival",
     "heteroscedastic", "aft", "cure", "spline"],
)
@pytest.mark.parametrize("solver", ["auto", "ccd"])
def test_grouped_non_gaussian_rejected(family, solver):
    x = [[float(i) / 40] for i in range(40)]
    y = [float(i % 3) for i in range(40)]
    with pytest.raises(ValueError, match="group.*gaussian"):
        ModelTree(leaf="linear", leaf_family=family, solver=solver,
                  groups={"x": [1]}, group_l2=1.0, max_depth=0).fit(x, y)


def test_grouped_gaussian_auto_matches_ccd():
    x = [[float(i) / 40] for i in range(40)]
    y = [float(i) / 20 for i in range(40)]
    options = {"leaf": "linear", "groups": {"x": [1]}, "group_l2": 0.1, "max_depth": 0}
    auto = ModelTree(solver="auto", **options).fit(x, y)
    ccd = ModelTree(solver="ccd", **options).fit(x, y)
    assert auto.predict(x) == ccd.predict(x)


@pytest.mark.parametrize("family", ["binomial", "poisson", "gamma"])
def test_retrain_rejects_grouped_non_gaussian(family):
    from mltreelib import LeafControl

    x = [[float(i) / 40] for i in range(40)]
    y = [float(i % 3) for i in range(40)]
    tree = ModelTree(max_depth=0).fit(x, y)
    control = LeafControl(leaf="linear", family=family, groups={"x": [1]}, group_l2=1.0)
    with pytest.raises(ValueError, match="group.*gaussian"):
        tree.retrain(x, y, control=control)
