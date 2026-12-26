"""Regression cases for grouped CCD stability and failed fits."""

import math

import numpy as np
import pytest
from mltreelib import ModelTree


@pytest.mark.parametrize("rho", [-0.6, -0.9])
def test_negative_correlation_matches_ridge(rho):
    rng = np.random.default_rng(42)
    a = rng.normal(size=30)
    b = rng.normal(size=30)
    a -= a.mean()
    b -= b.mean()
    a /= np.linalg.norm(a)
    b -= a * np.dot(a, b)
    b /= np.linalg.norm(b)
    x = np.column_stack([a, rho * a + math.sqrt(1.0 - rho * rho) * b])
    y = 0.7 + 1.3 * x[:, 0] - 0.9 * x[:, 1]
    models = []
    for solver, groups in [("ccd", {"g": [1, 2]}), ("irls", None)]:
        model = ModelTree(
            leaf="linear", solver=solver, groups=groups, group_l2=0.0,
            max_depth=0, min_rows=5, l2=0.5, standardize=False,
        )
        model.fit(x.tolist(), y.tolist())
        models.append(model)
    actual = models[0].leaves()[0]
    expected = models[1].leaves()[0]
    assert actual["convergence"]["converged"] is True
    assert np.all(np.isfinite(actual["coef"]))
    assert actual["coef"] == pytest.approx(expected["coef"], abs=1e-6)
    assert actual["intercept"] == pytest.approx(expected["intercept"], abs=1e-6)


def test_overflow_objective_reports_failure_and_falls_back():
    x = [[float(i)] for i in range(30)]
    y = [1e200 if i % 2 else -1e200 for i in range(30)]
    model = ModelTree(leaf="linear", solver="ccd", max_depth=0, min_rows=5)
    model.fit(x, y)
    status = model.leaves()[0]["convergence"]
    assert status["converged"] is False
    assert "non-finite" in status["stop_reason"]
    assert all(math.isfinite(value) for value in model.predict(x))
