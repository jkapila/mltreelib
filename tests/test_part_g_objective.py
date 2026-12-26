"""Sum-form penalties on the columns supplied by the caller."""

import math

import pytest
from mltreelib import ModelTree


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_irls_raw_l1_uses_given_columns(family):
    x = [[-2.0], [2.0]] * 20
    y = ([-1.0, 7.0] if family == "gaussian" else [1.0, 9.0]) * 20
    tree = ModelTree(max_depth=0, leaf="linear", leaf_family=family,
                     solver="irls", standardize=False, l1=8.0, l2=0.0)
    tree.fit(x, y)
    expected = 1.95 if family == "gaussian" else math.log(8.9 / 1.1) / 4.0
    assert tree.leaves()[0]["coef"][0] == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("l1,l2,group_l2", [(8.0, 0.0, 0.0), (8.0, 4.0, 0.0), (0.0, 0.0, 8.0)])
@pytest.mark.parametrize("standardize", [False, True])
def test_ccd_raw_penalties_use_given_columns(l1, l2, group_l2, standardize):
    x = [[-2.0], [2.0]] * 20
    y = [-1.0, 7.0] * 20
    tree = ModelTree(max_depth=0, leaf="linear", solver="ccd", standardize=standardize,
                     l1=l1, l2=l2, group_l2=group_l2,
                     groups={"x": [1]} if group_l2 else None)
    tree.fit(x, y)
    scale = 2.0 if standardize else 1.0
    expected = (320.0 - (l1 + group_l2) * scale) / (160.0 + l2 * scale * scale)
    assert tree.leaves()[0]["coef"][0] == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("l2", [0.0, 4.0])
def test_nb_elastic_net_satisfies_fixed_shape_score(standardize, l2):
    model = ModelTree(leaf="linear", leaf_family="negative_binomial", nb_alpha=0.5,
                      max_depth=0, l1=8.0, l2=l2, standardize=standardize)
    model.fit([[-2.0], [2.0]] * 40, [1.0, 9.0] * 40)
    leaf = model.leaves()[0]
    coef, intercept = leaf["coef"][0], leaf["intercept"]
    lo, hi = math.exp(intercept - 2 * coef), math.exp(intercept + 2 * coef)
    a = 40 * (lo - 1) / (1 + 0.5 * lo)
    b = 40 * (hi - 9) / (1 + 0.5 * hi)
    scale = 2.0 if standardize else 1.0
    assert abs(a + b) < 1e-5
    assert abs(-2*a + 2*b + 8*scale + l2*scale*scale*coef) < 1e-5


@pytest.mark.parametrize("solver", ["cmaes", "shade", "nes", "ga"])
def test_stochastic_high_dimensional_penalties_change_fit(solver):
    x = [[math.sin((i+1)*(j+1)*0.17) for j in range(20)] for i in range(100)]
    y = [2.0 + 3.0*row[0] for row in x]
    norms = []
    for l1 in [0.0, 150.0]:
        model = ModelTree(leaf="linear", solver=solver, max_depth=0, l1=l1, l2=0.0)
        model.fit(x, y)
        norms.append(sum(abs(v) for v in model.leaves()[0]["coef"]))
    assert norms[1] < norms[0] * 0.5


@pytest.mark.parametrize("solver", ["irls", "lbfgs", "ccd", "cmaes", "shade", "nes", "ga"])
def test_linear_convergence_is_public_data(solver):
    x = [[i / 20.0] for i in range(40)]
    y = [1 + 2*row[0] for row in x]
    model = ModelTree(leaf="linear", solver=solver, max_depth=0)
    model.fit(x, y)
    status = model.leaves()[0]["convergence"]
    assert isinstance(status["converged"], bool)
    assert status["iterations"] >= 0
    assert math.isfinite(status["final_objective_gap"])
    assert status["final_objective_gap"] >= 0
    if solver == "ga":
        assert status["converged"] is False
        assert status["stop_reason"] == "iteration_limit"
    assert f'converged={str(status["converged"]).lower()}' in model.leaf_summary(0)
    assert "final_objective_gap=" in model.leaf_summary(0)
    assert any("final_objective_gap=" in line for line in model.training_log())
    report = model.report().to_dict()["diagnostics"]
    assert report["converged"] == status["converged"]
    assert report["linear_leaves"]["0"] == status
    restored = ModelTree.from_json(model.to_json())
    assert restored.leaves()[0]["convergence"] == status
    model.retrain(x, y)
    assert sum(line.startswith("[linear convergence]") for line in model.training_log()) == 1


@pytest.mark.parametrize("family", [
    "binomial", "probit", "poisson", "gamma", "tweedie",
    "negative_binomial", "softmax", "quantile", "expectile", "huber", "beta",
])
def test_linear_convergence_is_public_data_for_families(family):
    x = [[math.sin(i * 0.31)] for i in range(80)]
    if family in ("binomial", "probit"):
        y = [float(i % 3 == 0) for i in range(80)]
    elif family == "softmax":
        y = [float(i % 3) for i in range(80)]
    elif family == "beta":
        y = [0.3 + 0.1 * row[0] + 0.02 * math.cos(i) for i, row in enumerate(x)]
    else:
        y = [float(1 + i % 4) for i in range(80)]
    extra = {"nb_alpha": 0.5} if family == "negative_binomial" else {}
    model = ModelTree(leaf="linear", leaf_family=family, solver="irls", max_depth=0, **extra)
    model.fit(x, y)
    status = model.leaves()[0]["convergence"]
    assert isinstance(status["converged"], bool)
    assert status["iterations"] >= 0
    assert math.isfinite(status["final_objective_gap"])
    assert model.report().to_dict()["diagnostics"]["linear_leaves"]["0"] == status
    assert "final_objective_gap=" in model.leaf_summary(0)
    assert any("final_objective_gap=" in line for line in model.training_log())


@pytest.mark.parametrize("solver", ["auto", "irls", "lbfgs"])
def test_softmax_multinomial_matches_class_frequencies_and_roundtrips(solver):
    x = [[-2.0]] * 3 + [[2.0]] * 3 + [[None], [float("nan")]]
    y = [0, 1, 2, 0, 1, 2, 0, 1]
    weights = [6, 1, 3, 1, 7, 2, 2, 3]
    # class_smooth=0: this checks the fitted model itself.
    model = ModelTree(leaf="linear", leaf_family="softmax", solver=solver, l2=0, max_depth=0, class_smooth=0)
    model.fit(x, y, sample_weight=weights)

    query = [[-2.0], [2.0], [None], [float("nan")]]
    probabilities = model.predict_proba(query)
    for row, expected in zip(probabilities, [[0.6, 0.1, 0.3], [0.1, 0.7, 0.2], [0.36, 0.44, 0.2], [0.36, 0.44, 0.2]]):
        assert row == pytest.approx(expected, abs=1e-7)
    assert model.predict(query) == [0, 1, 1, 1]
    assert x[:7] == [[-2.0]] * 3 + [[2.0]] * 3 + [[None]]
    assert math.isnan(x[7][0])
    assert y == [0, 1, 2, 0, 1, 2, 0, 1]
    assert weights == [6, 1, 3, 1, 7, 2, 2, 3]

    status = model.leaves()[0]["convergence"]
    assert status["converged"] is True
    assert math.isfinite(status["final_objective_gap"])
    assert "class 0 is the reference" in model.leaf_summary(0)
    assert "converged=true" in model.leaf_summary(0)
    assert model.report().to_dict()["diagnostics"]["linear_leaves"]["0"] == status
    assert len([line for line in model.training_log() if line.startswith("[linear convergence]")]) == 1
    snapshot = model.to_json()
    model.fit(x, y, sample_weight=weights)
    assert model.to_json() == snapshot
    restored = ModelTree.from_json(snapshot)
    assert restored.predict_proba(query) == probabilities
    assert restored.leaf_summary(0) == model.leaf_summary(0)


def test_softmax_multinomial_reports_frequency_fallback():
    model = ModelTree(leaf="linear", leaf_family="softmax", n_classes=3, max_depth=0)
    model.fit([[-2.0], [-2.0], [2.0], [2.0]], [0, 1, 1, 1])
    assert model.predict_proba([[-2.0], [None]]) == [[0.25, 0.75, 0.0]] * 2
    assert "class frequencies" in model.leaf_summary(0)
    assert "absent class" in model.leaf_summary(0)
    assert model.report().to_dict()["diagnostics"]["converged"] is False
