"""Survival leaves compute what their names say."""

import numpy as np
from mltreelib import ModelTree


def _aft(x, time, order):
    tree = ModelTree(max_depth=0, leaf_family="aft")
    tree.fit(x[order, None].tolist(), time[order].tolist(), event=[1.0] * len(x))
    return np.array(tree.predict([[0.0], [1.0]], kind="survival", times=[2.0, 4.0]))


def test_aft_linear_leaf_does_not_depend_on_row_order():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    time = np.exp(1 + 0.8 * x + rng.normal(0, 0.1, 200))
    sorted_rows = _aft(x, time, np.argsort(time))
    np.testing.assert_allclose(_aft(x, time, np.arange(200)), sorted_rows, rtol=1e-10)
    np.testing.assert_allclose(_aft(x, time, rng.permutation(200)), sorted_rows, rtol=1e-10)
