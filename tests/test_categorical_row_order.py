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
    y = [2 * a + EFFECT[c] + r.gauss(0, 0.5) for a, c in x]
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
    params = dict(max_depth=3, leaf="mean", cat_order=cat_order)
    first = _predictions(x, y, 0, **params)
    for seed in range(1, 8):
        assert _predictions(x, y, seed, **params) == pytest.approx(first, rel=1e-10)
