"""Leaf standardization (#59): badly scaled designs fit correctly and never return the start point."""

from __future__ import annotations

import numpy as np
import pytest
from mltreelib import ModelTree


def _badly_scaled(seed: int = 3, n: int = 2000):
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.normal(size=n), rng.normal(size=n) * 1e5])
    eta = -0.3 + 1.2 * x[:, 0] + 0.8 * x[:, 1] / 1e5
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float)
    return x, y


def _leaf(x, y, **kw):
    t = ModelTree(max_depth=0, leaf="linear", min_rows=5, prune="none", **kw)
    t.fit(x, y)
    return t, t.leaves()[0]


def _logit_irls(x, y, iters=60):
    a = np.column_stack([np.ones(len(y)), x])
    b = np.zeros(a.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-a @ b))
        w = mu * (1 - mu)
        b = b + np.linalg.solve(a.T @ (a * w[:, None]), a.T @ (y - mu))
    cov = np.linalg.inv(a.T @ (a * w[:, None]))
    return b, np.sqrt(np.diag(cov))


@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("solver", [None, "irls"])
def test_badly_scaled_logistic_leaf_is_not_zero(standardize, solver):
    x, y = _badly_scaled()
    kw = {"leaf_family": "binomial", "l2": 0.0, "standardize": standardize}
    if solver:
        kw["leaf_solver"] = solver
    _, leaf = _leaf(x, y, **kw)
    z = (x - x.mean(0)) / x.std(0)
    b, _ = _logit_irls(z, y)
    ref = np.array([b[0] - (b[1:] * x.mean(0) / x.std(0)).sum(), *(b[1:] / x.std(0))])
    got = np.array([leaf["intercept"], *leaf["coef"]])
    assert np.all(got[1:] != 0.0)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-8)


def test_standardized_fit_equals_manual_standardization_logistic():
    x, y = _badly_scaled()
    tree, leaf = _leaf(x, y, leaf_family="binomial", l2=0.0)
    mu, sd = x.mean(0), x.std(0)
    b, se = _logit_irls((x - mu) / sd, y)
    t = np.eye(3)
    t[0, 1:] = -mu / sd
    t[1:, 1:] = np.diag(1 / sd)
    z = np.column_stack([np.ones(len(y)), (x - mu) / sd])
    p = 1 / (1 + np.exp(-z @ b))
    cov_std = np.linalg.inv(z.T @ (z * (p * (1 - p))[:, None]))
    se_back = np.sqrt(np.diag(t @ cov_std @ t.T))
    np.testing.assert_allclose([leaf["intercept"], *leaf["coef"]], t @ b, rtol=1e-5)
    rows = [line.split() for line in tree.leaf_summary(0).splitlines() if line.startswith(("(Intercept)", "x0", "x1"))]
    shown_se = [float(r[2]) for r in rows]
    shown_z = [float(r[3]) for r in rows]
    np.testing.assert_allclose(shown_se[:2], se_back[:2], rtol=2e-3)  # table prints 4 decimals
    np.testing.assert_allclose(shown_z, (t @ b) / se_back, atol=6e-3)


def test_gaussian_ridge_standardized_closed_form():
    rng = np.random.default_rng(7)
    n = 300
    x = np.column_stack([rng.normal(size=n), rng.normal(size=n) * 1e4 + 50])
    y = 1.0 + 2.0 * x[:, 0] + 3e-4 * x[:, 1] + rng.normal(size=n)
    lam = 0.5
    _, leaf = _leaf(x, y, l2=lam)
    mu, sd = x.mean(0), x.std(0)
    z = np.column_stack([np.ones(n), (x - mu) / sd])
    pen = lam * np.diag([0.0, 1.0, 1.0])  # l2 on unit-variance columns, intercept unpenalized
    minv = np.linalg.inv(z.T @ z + pen)
    b = minv @ z.T @ y
    rss = float(np.sum((y - z @ b) ** 2))
    df_eff = float(np.trace(minv @ z.T @ z))
    cov = rss / (n - df_eff) * minv @ (z.T @ z) @ minv
    t = np.eye(3)
    t[0, 1:] = -mu / sd
    t[1:, 1:] = np.diag(1 / sd)
    np.testing.assert_allclose([leaf["intercept"], *leaf["coef"]], t @ b, rtol=1e-9)
    np.testing.assert_allclose(leaf["fit_summary"]["std_err"], np.sqrt(np.diag(t @ cov @ t.T)), rtol=1e-8)


def test_unstandardized_ols_unchanged():
    x, y = _badly_scaled()
    y = 1.0 + x[:, 0] + 2e-5 * x[:, 1]
    _, leaf = _leaf(x, y, l2=0.0, standardize=False)
    a = np.column_stack([np.ones(len(y)), x])
    ref = np.linalg.lstsq(a, y, rcond=None)[0]
    np.testing.assert_allclose([leaf["intercept"], *leaf["coef"]], ref, rtol=1e-6)
    _, std = _leaf(x, y, l2=0.0)
    np.testing.assert_allclose([std["intercept"], *std["coef"]], ref, rtol=1e-6)


def test_missing_values_do_not_enter_standardization():
    rng = np.random.default_rng(5)
    n = 400
    x = np.column_stack([rng.normal(size=n) * 1e4, rng.normal(size=n)])
    y = 2.0 + 1e-4 * x[:, 0] - x[:, 1] + 0.01 * rng.normal(size=n)
    x[::10, 0] = np.nan
    _, leaf = _leaf(x, y, l2=0.0, leaf_na_policy="drop_fallback")
    keep = ~np.isnan(x[:, 0])
    a = np.column_stack([np.ones(keep.sum()), x[keep]])
    ref = np.linalg.lstsq(a, y[keep], rcond=None)[0]
    np.testing.assert_allclose([leaf["intercept"], *leaf["coef"]], ref, rtol=1e-6)


def test_constant_column_is_left_unscaled():
    rng = np.random.default_rng(2)
    x = np.column_stack([rng.normal(size=200), np.full(200, 4.0)])
    y = 1.0 + x[:, 0] + 0.1 * rng.normal(size=200)
    _, leaf = _leaf(x, y, l2=0.5)
    assert np.all(np.isfinite([leaf["intercept"], *leaf["coef"]]))
    assert leaf["coef"][0] == pytest.approx(1.0, abs=0.2)


def test_forced_nonconvergence_never_silent_zeros():
    x, y = _badly_scaled()
    t = ModelTree(
        max_depth=0, leaf="linear", leaf_family="binomial", leaf_solver="lbfgs",
        l2=0.0, standardize=False, min_rows=5, prune="none",
    )
    t.fit(x, y)
    leaf = t.leaves()[0]
    assert np.any(np.array(leaf["coef"]) != 0.0)
