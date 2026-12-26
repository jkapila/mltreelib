"""Row order and level names must not change what a model predicts."""

import random

import pytest
from mltreelib import ModelTree

SIZES = {"a": 140, "b": 110, "c": 90, "d": 90}
EFFECT = {"a": 0.0, "b": 10.0, "c": -6.0, "d": 4.0}


def _data(seed=5):
    r = random.Random(seed)
    levels = [name for name, size in SIZES.items() for _ in range(size)]
    r.shuffle(levels)
    x = [[r.uniform(0, 5), c] for c in levels]
    y = [2 * float(a) + EFFECT[str(c)] + r.gauss(0, 0.5) for a, c in x]
    return x, y


def _predictions(x, y, seed, **params):
    order = list(range(len(x)))
    random.Random(seed).shuffle(order)
    model = ModelTree(**params)
    model.fit([x[i] for i in order], [y[i] for i in order], dtypes=["numeric", "categorical"])
    return model.predict(x)


@pytest.mark.parametrize("cat_order", ["frequency_desc", "target_mean"])
def test_tied_levels_split_the_same_in_every_row_order(cat_order):
    x, y = _data()
    params = {"max_depth": 3, "leaf": "mean", "cat_order": cat_order}
    first = _predictions(x, y, 0, **params)
    for seed in range(1, 8):
        assert _predictions(x, y, seed, **params) == pytest.approx(first, rel=1e-10)


FITS = {
    "mean": ({"leaf": "mean"}, "number"),
    "gaussian": ({"leaf": "linear"}, "number"),
    "gaussian_exhaustive": ({"split_eval": "exhaustive"}, "number"),
    "gaussian_shrunk": ({"shrinkage": 10.0}, "number"),
    "gaussian_mob": ({"split_test": "mob"}, "number"),
    "one_hot": ({"leaf_encoding": "one_hot"}, "number"),
    "sum": ({"leaf_encoding": "sum"}, "number"),
    "target": ({"leaf_encoding": "target"}, "number"),
    "m_estimate": ({"leaf_encoding": "m_estimate"}, "number"),
    "count": ({"leaf_encoding": "count"}, "number"),
    "indicator": ({"leaf_na_policy": "indicator"}, "number"),
    "poisson": ({"leaf_family": "poisson"}, "count"),
    "quantile": ({"leaf_family": "quantile"}, "number"),
    "binomial": ({"leaf_family": "binomial"}, "flag"),
    "woe": ({"leaf_family": "binomial", "leaf_encoding": "woe"}, "flag"),
    "softmax": ({"leaf_family": "softmax"}, "class"),
    "heteroscedastic": ({"leaf_family": "heteroscedastic"}, "number"),
    "aft": ({"leaf_family": "aft"}, "count"),
    "mars": ({"leaf": "mars"}, "number"),
    "knn": ({"leaf": "knn"}, "number"),
}


def _target(y, kind):
    return {
        "number": y,
        "count": [round(abs(v)) + 1 for v in y],
        "flag": [int(v > 5) for v in y],
        "class": [0 if v < 2 else 1 if v < 8 else 2 for v in y],
    }[kind]


def _distinct_data():
    """Levels of different sizes, so no baseline or split order is tied."""
    r = random.Random(11)
    sizes = {"a": 150, "b": 120, "c": 90, "d": 70}
    levels = [name for name, size in sizes.items() for _ in range(size)]
    r.shuffle(levels)
    x = [[r.uniform(0, 5), c] for c in levels]
    y = [2 * float(a) + EFFECT[str(c)] + r.gauss(0, 0.5) for a, c in x]
    return x, y


@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("name", FITS)
def test_row_order_and_level_names_do_not_change_predictions(name, depth):
    params, kind = FITS[name]
    params = dict(params, max_depth=depth)
    x, y = _distinct_data()
    y = _target(y, kind)
    first = _predictions(x, y, 0, **params)
    assert _predictions(x, y, 1, **params) == pytest.approx(first, rel=1e-6, abs=1e-9)
    # Renaming reverses the sorted order, hence every level code.
    renamed = [[a, {"a": "s", "b": "r", "c": "q", "d": "p"}[c]] for a, c in x]
    assert _predictions(renamed, y, 2, **params) == pytest.approx(first, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("variant", ["uniform_knn", "distance_knn", "dwknn"])
def test_knn_leaf_on_a_categorical_column_alone_keeps_tied_neighbours(variant):
    r = random.Random(3)
    rows = [["abc"[i % 3]] for i in range(300)]
    y = [{"a": 1.0, "b": 5.0, "c": 9.0}[row[0]] + r.gauss(0, 2) for row in rows]

    def run(seed):
        order = list(range(len(y)))
        random.Random(seed).shuffle(order)
        model = ModelTree(leaf=variant, max_depth=0)
        model.fit([rows[i] for i in order], [y[i] for i in order], dtypes=["categorical"])
        return model.predict([["a"], ["b"], ["c"]])

    first = run(0)
    assert all(run(seed) == pytest.approx(first, rel=1e-10) for seed in range(1, 5))
