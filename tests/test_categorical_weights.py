"""An integer sample weight must mean the same as repeating the row."""

import random

import pytest

from mltreelib import ModelTree

ENCODINGS = ("contrast", "one_hot", "sum", "target", "m_estimate", "count", "woe")


def _data():
    r = random.Random(0)
    x = [[r.uniform(0, 5), r.choice("abcdef")] for _ in range(300)]
    y = [a + "abcdef".index(c) * (1 if a > 2 else -1) + r.gauss(0, 1) for a, c in x]
    w = [float(r.randint(0, 3)) for _ in x]
    # One level is only ever seen with weight zero.
    for i in range(0, 300, 29):
        x[i][1], w[i] = "z", 0.0
    return x, y, w


def _compare(y_of=lambda v: v, proba=False, **params):
    x, y, w = _data()
    y = [y_of(v) for v in y]
    repeated = [(row, t) for row, t, k in zip(x, y, w) for _ in range(int(k))]
    params = dict(min_rows=1, **params)
    dtypes = ["numeric", "categorical"]
    a = ModelTree(**params).fit(x, y, dtypes=dtypes, sample_weight=w)
    b = ModelTree(**params).fit([r for r, _ in repeated], [t for _, t in repeated], dtypes=dtypes)
    query = [[s, c] for s in (0.5, 2.5, 4.5) for c in "abcdef"]
    predict = "predict_proba" if proba else "predict"
    assert getattr(a, predict)(query) == pytest.approx(getattr(b, predict)(query), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("split_eval", ["fast", "exhaustive"])
@pytest.mark.parametrize("cat_order", ["frequency_desc", "target_mean"])
@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("encoding", [e for e in ENCODINGS if e != "woe"])
def test_weights_equal_repeated_rows(encoding, depth, cat_order, split_eval):
    _compare(leaf="linear", leaf_encoding=encoding, max_depth=depth, cat_order=cat_order,
             split_eval=split_eval)


@pytest.mark.parametrize("split_eval", ["fast", "exhaustive", "histogram"])
@pytest.mark.parametrize("cat_order", ["frequency_desc", "target_mean"])
@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("encoding", ENCODINGS)
def test_weights_equal_repeated_rows_for_binary_targets(encoding, depth, cat_order, split_eval):
    _compare(lambda v: int(v > 3), True, leaf="linear", leaf_family="binomial", gain="deviance",
             leaf_encoding=encoding, max_depth=depth, cat_order=cat_order, split_eval=split_eval)


@pytest.mark.parametrize("params", [
    {"leaf": "mean"},
    {"leaf": "mean", "cat_search": "both"},
    {"leaf": "linear", "cat_search": "single_vs_rest"},
    {"leaf": "mean", "gain": "friedman_mse"},
    {"leaf": "mean", "gain": "mob"},
    {"leaf": "mean", "gain": "ctree"},
    {"leaf": "linear", "leaf_family": "poisson", "gain": "deviance"},
])
@pytest.mark.parametrize("cat_order", ["frequency_desc", "target_mean"])
def test_weighted_splits_equal_repeated_rows(params, cat_order):
    y_of = (lambda v: float(max(0, round(v)))) if "leaf_family" in params else (lambda v: v)
    _compare(y_of, max_depth=2, cat_order=cat_order, **params)
