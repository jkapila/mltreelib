"""Rank-based survival trees must not depend on the unit of time (issue #54)."""

import numpy as np
import pytest
from mltreelib import ModelTree


def _data():
    rng = np.random.default_rng(0)
    n = 600
    g = rng.integers(0, 2, n)
    x2 = rng.normal(size=n)
    t = rng.exponential(1 / np.where(g == 1, 3.0, 1.0))
    c = rng.exponential(2.0, n)
    X = [[float(a), float(b)] for a, b in zip(g, x2)]
    return X, np.minimum(t, c), (t <= c).astype(float)


def _fit(scale, leaf_family="survival", prune="cp"):
    X, time, ev = _data()
    m = ModelTree(leaf_family=leaf_family, prune=prune, max_depth=3, seed=1)
    m.fit(X, list(time * scale), event=list(ev))
    times = [0.1 * scale, 0.5 * scale, 1.0 * scale]
    return m, m.predict(X, kind="survival", times=times)


def _structure(m):
    return [(sp["col"], sp["threshold"]) for sp in m.splits()]


def test_survival_structure_and_predictions_invariant_to_time_scale():
    m1, s1 = _fit(1.0)
    assert m1.n_leaves() > 1
    for scale in (0.01, 100.0):
        m, s = _fit(scale)
        assert m.n_leaves() == m1.n_leaves()
        assert _structure(m) == _structure(m1)
        np.testing.assert_allclose(np.array(s), np.array(s1), rtol=1e-12)


@pytest.mark.parametrize("leaf_family", ["aft", "cure", "spline"])
@pytest.mark.parametrize("prune", ["cp", "bic"])
def test_aft_cure_spline_structure_invariant_to_time_scale(leaf_family, prune):
    m1, _ = _fit(1.0, leaf_family=leaf_family, prune=prune)
    assert m1.n_leaves() > 1
    for scale in (0.01, 100.0):
        m, _ = _fit(scale, leaf_family=leaf_family, prune=prune)
        assert m.n_leaves() == m1.n_leaves()
        assert _structure(m) == _structure(m1)


def test_survival_splits_on_effect_with_short_durations():
    m, _ = _fit(0.01)
    assert "x0" in {c for c, _ in _structure(m)}
