"""Pruning of three or more classes depends on the classes, not their numbers."""

import itertools
import warnings

import numpy as np
import pytest
from mltreelib import ModelTree


def _data(k, n=600):
    rng = np.random.default_rng(5)
    x = rng.random((n, 4))
    true = np.minimum((x[:, 0] * k).astype(int), k - 1)
    y = np.where(rng.random(n) < 0.7, true, rng.integers(0, k, n))
    return x.tolist(), y.tolist()


def _leaves(x, y, weight=None, **kwargs):
    tree = ModelTree(max_depth=4, task="classification", **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree.fit(x, y, sample_weight=weight)
    groups = {}
    for row, leaf in enumerate(tree.apply(x)):
        groups.setdefault(leaf, []).append(row)
    return sorted(groups.values())


@pytest.mark.parametrize("k", [3, 5])
@pytest.mark.parametrize("leaf", ["mean", "linear"])
@pytest.mark.parametrize("prune", ["cp", "bic"])
def test_tree_does_not_depend_on_class_numbers(prune, leaf, k):
    x, y = _data(k)
    weight = [1.0 + i % 3 for i in range(len(y))]
    base = _leaves(x, y, weight, leaf=leaf, prune=prune)
    assert len(base) > 1
    for order in itertools.islice(itertools.permutations(range(k)), 1, 8):
        renumbered = [order[v] for v in y]
        assert _leaves(x, renumbered, weight, leaf=leaf, prune=prune) == base
    text = ["abcde"[v] for v in y]
    assert _leaves(x, text, weight, leaf=leaf, prune=prune) == base


def _deviance(counts):
    total = sum(counts)
    return -2 * sum(c * np.log(c / total) for c in counts if c)


@pytest.mark.parametrize("extra", range(0, 9))
def test_node_score_is_the_class_count_deviance(extra):
    left, right = (10 + extra, 10, 10 - extra), (10 - extra, 10, 10 + extra)
    x, y = [], []
    for side, counts in enumerate((left, right)):
        for label, count in enumerate(counts):
            x += [[float(side)]] * count
            y += [label] * count
    # BIC: deviance + (classes present - 1) * ln(rows), node by node, and
    # ln(rows of the parent) for keeping the split.
    whole = _deviance(np.add(left, right)) + 2 * np.log(60)
    parts = sum(_deviance(c) + (sum(v > 0 for v in c) - 1) * np.log(30) for c in (left, right))
    leaves = _leaves(x, y, leaf="mean", prune="bic", min_rows=5)
    assert len(leaves) == (2 if parts + np.log(60) < whole else 1)


def test_integer_weights_equal_repeated_rows():
    x, y = _data(3, 200)
    weight = [1 + i % 3 for i in range(200)]
    tree = ModelTree(max_depth=3, min_rows=1, leaf="mean", task="classification")
    tree.fit(x, y, sample_weight=weight)
    copies = [i for i in range(200) for _ in range(weight[i])]
    repeated = ModelTree(max_depth=3, min_rows=1, leaf="mean", task="classification")
    repeated.fit([x[i] for i in copies], [y[i] for i in copies])
    np.testing.assert_allclose(
        tree.predict_proba(x), repeated.predict_proba(x), rtol=1e-12
    )


def test_deviance_gain_reads_probabilities_not_class_numbers():
    # Scored from class numbers, this tree never split.
    x, y = _data(3, 200)
    kwargs = dict(gain="deviance", split_eval="exhaustive", leaf="linear")
    assert len(_leaves(x, y, prune="none", **kwargs)) > 1


@pytest.mark.parametrize("leaf", ["mean", "linear"])
def test_deviance_gain_is_refused_where_it_cannot_score(leaf):
    x, y = _data(3, 100)
    tree = ModelTree(gain="deviance", leaf=leaf, task="classification")
    with pytest.raises(ValueError, match="not currently implemented"):
        tree.fit(x, y)


def test_mob_splits_do_not_depend_on_class_numbers():
    x, y = _data(3)
    base = _leaves(x, y, gain="mob", prune="none")
    assert len(base) > 1
    for order in ((2, 0, 1), (1, 2, 0), (0, 2, 1)):
        assert _leaves(x, [order[v] for v in y], gain="mob", prune="none") == base
