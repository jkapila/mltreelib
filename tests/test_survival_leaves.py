"""Survival leaves compute what their names say."""

import numpy as np
import pytest
from mltreelib import LeafControl, ModelForest, ModelStump, ModelTree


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


@pytest.mark.parametrize(
    "setting, name",
    [
        ({"leaf_family": "cure"}, "cure"),
        ({"cure_fraction": 0.2}, "cure"),
        ({"leaf_family": "spline"}, "spline"),
        ({"spline_knots": 5}, "spline"),
        ({"control": {"leaf_family": "spline"}}, "spline"),
    ],
)
def test_cure_and_spline_leaves_are_refused(setting, name):
    message = f"leaf_family='{name}' is not currently implemented"
    if "leaf_family" in setting:
        with pytest.raises(ValueError, match=message):
            LeafControl(**setting)
    for build in (ModelTree, ModelStump, ModelForest):
        with pytest.raises(ValueError, match=message):
            build(**setting)
    x, t = [[float(i)] for i in range(20)], [1.0 + i for i in range(20)]
    tree = ModelTree(leaf_family="survival")
    tree.fit(x, t, event=[1.0] * 20)
    if set(setting) <= {"leaf_family", "control"}:
        with pytest.raises(ValueError, match=message):
            tree.retrain(x, (t, [1.0] * 20), **setting)


def test_aft_leaf_does_not_read_a_missing_value_as_zero():
    rng = np.random.default_rng(2)
    x = rng.normal(3.0, 1.0, size=200)
    time = np.exp(0.8 * x + rng.normal(0, 0.1, 200))
    data = dict(event=[1.0] * 200)
    aft = ModelTree(max_depth=0, leaf_family="aft").fit(x[:, None].tolist(), time.tolist(), **data)
    km = ModelTree(max_depth=0, leaf_family="survival").fit(x[:, None].tolist(), time.tolist(), **data)
    query = dict(kind="survival", times=[2.0, 10.0, 40.0])
    # without the column the leaf can only give its own survival curve
    np.testing.assert_allclose(aft.predict([[None]], **query), km.predict([[None]], **query))
