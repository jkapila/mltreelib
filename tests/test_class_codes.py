"""Class codes are labels: nothing reported may be computed from their values."""

import math
import warnings

import pytest
from mltreelib import ModelTree

# Classes 0 and 2 are frequent, 1 is rare, so the mean code points at 1.
Y = [0] * 46 + [1] * 10 + [2] * 44
X = [[i / 100] for i in range(100)]
SHARES = [0.46, 0.10, 0.44]


def _fit(leaf, depth=0, y=Y):
    tree = ModelTree(
        max_depth=depth, leaf=leaf, leaf_family="softmax", gain="gini", prune="none"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree.fit(X, y)
    return tree


@pytest.mark.parametrize("leaf", ["mean", "linear", "knn", "lda", "naive_bayes"])
def test_leaf_class_statistics_come_from_the_shares(leaf):
    tree = _fit(leaf)
    for record in (tree.leaves()[0], tree.leaf_stats()[0]):
        assert record["majority_class"] == 0
        assert record["entropy"] == pytest.approx(
            -sum(p * math.log(p) for p in SHARES), rel=1e-12
        )
        assert record["gini"] == pytest.approx(
            1 - sum(p * p for p in SHARES), rel=1e-12
        )


@pytest.mark.parametrize("leaf", ["mean", "knn"])
def test_dot_and_print_name_the_class(leaf):
    tree = _fit(leaf)
    assert "class=0" in tree.to_dot()
    assert "yval" not in tree.to_dot()
    assert str(tree).rstrip().splitlines()[-1].split()[-2].startswith("0")


def test_knn_rules_name_the_class():
    text = str(_fit("knn").extract_rules())
    assert "prediction = 0.0000" in text
    assert "mean response" not in text


def test_dot_uses_the_class_labels():
    tree = ModelTree(max_depth=0, leaf="mean", task="classification")
    tree.fit(X, [["low", "mid", "top"][c] for c in Y])
    assert "class=low" in tree.to_dot()


@pytest.mark.parametrize("y", [Y, [c // 2 for c in Y]])
def test_break_down_is_refused_on_softmax_trees(y):
    tree = _fit("mean", depth=2, y=y)
    with pytest.raises(ValueError, match="not currently implemented"):
        tree.break_down([0.2])


@pytest.mark.parametrize("y", [Y, [c // 2 for c in Y]])
def test_shapley_is_refused_on_softmax_trees(y):
    tree = _fit("mean", depth=2, y=y)
    with pytest.raises(ValueError, match="not currently implemented"):
        tree.shapley([0.2])
    with pytest.raises(ValueError, match="not currently implemented"):
        tree.feature_importance(method="shapley", x=X)


@pytest.mark.parametrize(
    "kwargs, target",
    [
        (dict(task="classification"), [c // 2 for c in Y]),
        (dict(), [float(c) for c in Y]),
    ],
)
def test_yes_no_and_number_trees_keep_their_outputs(kwargs, target):
    tree = ModelTree(max_depth=0, leaf="mean", **kwargs)
    tree.fit(X, target)
    mean = sum(target) / len(target)
    assert f"yval={mean:.3f}" in tree.to_dot()
    assert tree.break_down([0.2])["baseline"] == pytest.approx(mean)
