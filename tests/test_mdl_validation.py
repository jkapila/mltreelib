"""MDL pruning must not silently apply class coding to regression targets."""

import pytest
from mltreelib import ModelTree


@pytest.mark.parametrize("task", ["auto", "regression"])
@pytest.mark.parametrize("offset", [0.0, 0.25])
@pytest.mark.parametrize("structured", [False, True])
def test_mdl_rejects_regression_targets(task, offset, structured):
    x = [[float(i)] for i in range(30)]
    y = [i + offset for i in range(30)]
    controls = {"growth_control": {"prune": "mdl"}} if structured else {"prune": "mdl"}
    with pytest.raises(ValueError, match="mdl.*classification"):
        ModelTree(task=task, leaf="mean", **controls).fit(x, y)


def test_explicit_regression_mdl_rejects_classification_gain():
    x = [[float(i)] for i in range(30)]
    y = [i + 0.25 for i in range(30)]
    with pytest.raises(ValueError, match="mdl.*classification"):
        ModelTree(
            task="regression", gain="gini", leaf="mean", prune="mdl", min_rows=3
        ).fit(x, y)


@pytest.mark.parametrize("labels", [["a"] * 20 + ["b"] * 20, [0] * 20 + [1] * 20])
def test_mdl_preserves_classification(labels):
    x = [[float(i)] for i in range(40)]
    model = ModelTree(task="classification", leaf="mean", prune="mdl", min_rows=3)
    model.fit(x, labels)
    assert model.predict(x) == labels


@pytest.mark.parametrize("prune", ["none", "cp", "bic"])
def test_other_pruners_preserve_regression(prune):
    x = [[float(i)] for i in range(40)]
    y = [0.25 if i < 20 else 10.25 for i in range(40)]
    model = ModelTree(task="regression", leaf="mean", prune=prune, min_rows=3)
    model.fit(x, y)
    assert model.predict(x) == y
