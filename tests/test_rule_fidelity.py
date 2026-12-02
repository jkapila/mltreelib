"""Rule sets describe the tree: partition fidelity, honest statistics, default rule."""

from __future__ import annotations

import random

import numpy as np
import pytest

from mltreelib import ModelTree


def _data(n: int = 400):
    rng = random.Random(1)
    x = [[rng.uniform(0, 10), rng.uniform(0, 10)] for _ in range(n)]
    y = [(5 * r[0] + 3 * r[1] if r[1] < 5 else 100 + 2 * r[0]) + rng.gauss(0, 1) for r in x]
    return x, y


def _check_partition(tree, x, y):
    rs = tree.extract_rules(x, y, simplify="none")
    leaves = tree.apply(x)
    for rule in rs.rules:
        assert rule.cover == sum(1 for leaf in leaves if leaf == rule.leaf_id)
    assert sum(r.cover for r in rs.rules) == len(x)
    np.testing.assert_allclose(rs.predict(x), tree.predict(x), rtol=0, atol=1e-12)
    # Same partition without data: no statistics needed to predict.
    np.testing.assert_allclose(
        tree.extract_rules(simplify="none").predict(x), tree.predict(x), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("leaf", ["mean", "linear"])
def test_unsimplified_rules_reproduce_regression_tree(leaf):
    x, y = _data()
    tree = ModelTree(leaf=leaf, max_depth=2, min_rows=20, seed=1)
    tree.fit(x, y)
    _check_partition(tree, x, y)


def test_unsimplified_rules_reproduce_classification_tree():
    x, yr = _data()
    y = [1.0 if v > 50 else 0.0 for v in yr]
    tree = ModelTree(family="binomial", max_depth=2, min_rows=20, seed=1)
    tree.fit(x, y)
    _check_partition(tree, x, y)


def test_rules_without_data_report_na_not_invented_numbers():
    x, y = _data()
    tree = ModelTree(leaf="mean", max_depth=2, min_rows=20, seed=1)
    tree.fit(x, y)
    rs = tree.extract_rules()
    assert all(r.confidence is None and r.errors is None and r.rmse is None for r in rs.rules)
    assert all(r.cover > 0 for r in rs.rules)
    text = str(rs)
    assert "95.0%" not in text and "n/a" in text


def test_default_rule_is_root_prediction():
    x, y = _data()
    tree = ModelTree(leaf="mean", max_depth=2, min_rows=20, seed=1)
    tree.fit(x, y)
    rs = tree.extract_rules(x, y)
    assert abs(rs.default_prediction - sum(y) / len(y)) < 1e-9
    assert rs.default_confidence is None  # regression has no class share
    yc = [1.0 if v > 50 else 0.0 for v in y]
    clf = ModelTree(family="binomial", max_depth=2, min_rows=20, seed=1)
    clf.fit(x, yc)
    cs = clf.extract_rules(x, yc)
    assert abs(cs.default_prediction - sum(yc) / len(yc)) < 1e-9
    assert 0.5 <= cs.default_confidence <= 1.0


def test_simplified_rules_are_unique_and_report_rmse():
    x, y = _data()
    tree = ModelTree(leaf="mean", max_depth=4, min_rows=10, seed=1)
    tree.fit(x, y)
    for flag in ("pessimistic", "none"):
        rs = tree.extract_rules(x, y, simplify=flag)
        keys = [tuple(sorted(r.conditions)) for r in rs.rules]
        assert len(keys) == len(set(keys))
        assert all(r.rmse is not None and r.mae is not None and r.errors is None for r in rs.rules)
    with pytest.raises(ValueError):
        tree.extract_rules(x, y, simplify="bogus")
