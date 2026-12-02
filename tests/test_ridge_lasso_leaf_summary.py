"""Penalized Gaussian linear leaves report ridge inference or an l1 active-set summary."""

from __future__ import annotations

import numpy as np
import pytest
from mltreelib import ModelTree


def _data(seed: int = 7, n: int = 200):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = 1.0 + x @ np.array([2.0, -1.0, 0.5]) + rng.normal(size=n)
    return x, y


def _fit(x, y, **kw):
    t = ModelTree(max_depth=0, leaf="linear", min_rows=5, prune="none", **kw)
    t.fit(x, y)
    return t


def test_ridge_leaf_matches_closed_form() -> None:
    x, y = _data()
    lam = 0.5
    leaf = _fit(x, y, l2=lam, standardize=False).leaves()[0]
    fs = leaf["fit_summary"]
    n = len(y)
    a = np.column_stack([np.ones(n), x])
    xtx = a.T @ a
    pen = lam * np.diag([0.0, 1.0, 1.0, 1.0])  # intercept unpenalized, raw (unstandardized) X
    minv = np.linalg.inv(xtx + pen)
    beta = minv @ a.T @ y
    rss = float(np.sum((y - a @ beta) ** 2))
    df_eff = float(np.trace(minv @ xtx))
    sigma2 = rss / (n - df_eff)
    cov = sigma2 * minv @ xtx @ minv
    se = np.sqrt(np.diag(cov))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - rss / tss
    got_beta = np.array([leaf["intercept"], *leaf["coef"]])
    np.testing.assert_allclose(got_beta, beta, rtol=1e-10)
    np.testing.assert_allclose(fs["std_err"], se, rtol=1e-10)
    np.testing.assert_allclose(fs["t_value"], beta / se, rtol=1e-10)
    assert fs["effective_df"] == pytest.approx(df_eff, rel=1e-10)
    assert fs["residual_se"] == pytest.approx(np.sqrt(sigma2), rel=1e-10)
    assert fs["r_squared"] == pytest.approx(r2, rel=1e-10)
    assert fs["adj_r_squared"] == pytest.approx(1 - (1 - r2) * (n - 1) / (n - df_eff), rel=1e-10)
    assert fs["penalty"] == "ridge" and fs["n_nonzero"] is None
    assert all(0.0 <= p <= 1.0 for p in fs["p_value"])


def test_standardized_ridge_leaf_matches_closed_form() -> None:
    x, y = _data()
    lam, n = 0.5, len(y)
    leaf = _fit(x, y, l2=lam).leaves()[0]
    mu, sd = x.mean(0), x.std(0)
    z = np.column_stack([np.ones(n), (x - mu) / sd])
    xtx = z.T @ z
    minv = np.linalg.inv(xtx + lam * np.diag([0.0, 1.0, 1.0, 1.0]))
    beta = minv @ z.T @ y
    rss = float(np.sum((y - z @ beta) ** 2))
    sigma2 = rss / (n - float(np.trace(minv @ xtx)))
    cov = sigma2 * minv @ xtx @ minv
    t = np.eye(4)
    t[0, 1:] = -mu / sd
    t[1:, 1:] = np.diag(1 / sd)
    np.testing.assert_allclose([leaf["intercept"], *leaf["coef"]], t @ beta, rtol=1e-10)
    np.testing.assert_allclose(leaf["fit_summary"]["std_err"], np.sqrt(np.diag(t @ cov @ t.T)), rtol=1e-9)


def test_ridge_summary_text() -> None:
    x, y = _data()
    s = _fit(x, y, l2=0.5).leaf_summary(0)
    assert "Inference unavailable" not in s
    for needle in ("Std. Error", "Pr(>|t|)", "Effective df:", "Adjusted R-squared", "Cule, Vineis & De Iorio 2011"):
        assert needle in s


def test_unpenalized_summary_unchanged() -> None:
    x, y = _data()
    t = _fit(x, y, l2=0.0)
    s = t.leaf_summary(0)
    assert "Effective df" not in s and "ridge" not in s
    assert "F-statistic: 330.85 on 3 and 196 DF" in s and "Residual standard error: 1.0128 on 196 degrees of freedom" in s
    assert t.leaves()[0]["fit_summary"]["penalty"] is None


@pytest.mark.parametrize("l2", [0.0, 0.5])
def test_lasso_and_elastic_net_summary(l2: float) -> None:
    x, y = _data()
    x = np.column_stack([x, np.random.default_rng(3).normal(size=len(y))])  # noise column
    t = _fit(x, y, l1=2.0, l2=l2)
    s = t.leaf_summary(0)
    leaf = t.leaves()[0]
    k = int(np.count_nonzero(leaf["coef"]))
    assert "p-values not reported: naive inference is invalid after l1 selection." in s
    assert f"Nonzero coefficients: {k} of 4" in s and "Pr(>|t|)" not in s
    fs = leaf["fit_summary"]
    assert fs["n_nonzero"] == k and fs["effective_df"] == k + 1
    assert fs["penalty"] == ("elastic_net" if l2 else "lasso") and fs["std_err"] is None


def test_other_blockers_unchanged() -> None:
    x, y = _data()
    s = _fit(x, y, l2=0.5, monotone=[1, 0, 0]).leaf_summary(0)
    assert "Inference unavailable" in s and "Pr(>|t|)" not in s
