"""ZeroR, OneR and rule metrics (Spec 36 Part F, F3/F4)."""

from __future__ import annotations

import math
import random

import pytest

from mltreelib import ModelTree, RuleModel


def test_zeror_classification_and_regression_floor():
    x = [[float(i)] for i in range(10)]
    y = [0.0] * 3 + [1.0] * 7
    m = RuleModel(kind="zeror").fit(x, y)
    assert m.predict(x) == [1.0] * 10
    assert len(m.rules_) == 1 and "always true" in m.rules_[0]
    assert m.default_confidence_ == pytest.approx(0.7)

    yr = [1.0, 2.0, 3.5, 7.5, 10.25]
    r = RuleModel(kind="zeror", task="regression").fit(x[:5], yr)
    assert r.predict([[None]]) == [pytest.approx(sum(yr) / 5)]
    assert r.default_confidence_ is None


def test_zeror_tie_picks_smallest_class():
    m = RuleModel(kind="zeror").fit([[1.0], [2.0]], [1.0, 0.0])
    assert m.predict([[0.0]]) == [0.0]


A = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, None, None]
Y = [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1]
B = [1, 2] * 6


def test_oner_matches_hand_computation():
    # Hand trace, min_bucket=3: feature "a" closes a bucket after 3 (class 0, next
    # is 1), after 7 (class 1 has 4, next is 0); tail 8..10 is class 0 with 3 rows.
    # Cuts are midpoints 3.5 and 7.5. The two missing rows are class 1 and form
    # their own bucket. Accuracy 12/12. Feature "b" cannot split (equal values)
    # and gets 6/12, so "a" is chosen.
    x = [[a, b] for a, b in zip(A, B)]
    m = RuleModel(kind="oner", min_bucket=3).fit(x, [float(v) for v in Y], )
    assert m.chosen_feature_ == 0
    rules = m.rules_
    assert len(rules) == 4
    assert "<= 3.5000" in rules[0] and "THEN prediction = 0.0000" in rules[0]
    assert "> 3.5000" in rules[1] and "<= 7.5000" in rules[1] and "prediction = 1.0000" in rules[1]
    assert "> 7.5000" in rules[2] and "prediction = 0.0000" in rules[2]
    assert "is missing" in rules[3] and "prediction = 1.0000" in rules[3]
    assert m.predict(x) == [float(v) for v in Y]
    assert m.predict([[None, 1.0], [3.5, 1.0], [3.6, 1.0]]) == [1.0, 0.0, 1.0]


def test_oner_names_and_merges_adjacent_same_class_buckets():
    # Every row is class 0 or 1 in runs that all close, but 0,0,0 | 0,0,0 must merge.
    x = [[float(i)] for i in range(12)]
    y = [0.0] * 6 + [1.0] * 6
    m = RuleModel(kind="oner", min_bucket=3).fit(x, y, col_names=["score"])
    assert len(m.rules_) == 2
    assert "score <= 5.5000" in m.rules_[0]


def test_oner_accuracy_never_below_zeror():
    rng = random.Random(3)
    for _ in range(5):
        x = [[rng.random() for _ in range(3)] for _ in range(80)]
        y = [float(rng.random() < 0.4) for _ in x]
        acc = lambda m: sum(p == t for p, t in zip(m.predict(x), y)) / len(y)  # noqa: E731
        assert acc(RuleModel(kind="oner").fit(x, y)) >= acc(RuleModel(kind="zeror").fit(x, y))


def test_oner_categorical_by_value_and_regression_extension():
    x = [[c, float(i % 5)] for i, c in enumerate([0, 1, 2, 0, 1, 2] * 5)]
    y = [10.0 * r[0] for r in x]
    cat = RuleModel(kind="oner", task="regression", categorical=[0]).fit(x, y)
    assert cat.chosen_feature_ == 0 and len(cat.rules_) == 3
    assert cat.predict([[2, 0.0]]) == [20.0]
    # numeric regression variant: mean per bucket beats the global mean
    xs = [[float(i)] for i in range(100)]
    ys = [0.0 if i < 50 else 10.0 for i in range(100)]
    m = RuleModel(kind="oner", task="regression").fit(xs, ys)
    rmse = math.sqrt(sum((p - t) ** 2 for p, t in zip(m.predict(xs), ys)) / 100)
    assert rmse < 1.0


def test_rule_metrics_match_independent_computation():
    x = [[a, b] for a, b in zip(A, B)]
    y = [float(v) for v in Y]
    m = RuleModel(kind="oner", min_bucket=3).fit(x, y)
    rep = m.rule_metrics(x, y)
    assert rep["n_rules"] == 4
    assert [r["cover"] for r in rep["rules"]] == [3, 4, 3, 2]
    assert [r["length"] for r in rep["rules"]] == [1, 2, 1, 1]
    assert rep["rules"][0]["coverage"] == pytest.approx(3 / 12)
    assert all(r["precision"] == 1.0 for r in rep["rules"])
    assert rep["coverage"] == 1.0 and rep["mean_length"] == pytest.approx(5 / 4)
    assert rep["accuracy"] == 1.0
    assert rep["floor"]["prediction"] == 0.0 and rep["floor"]["accuracy"] == 0.5


def test_rule_metrics_on_tree_rules_and_regression_mean_outcome():
    rng = random.Random(1)
    x = [[rng.uniform(0, 10), rng.uniform(0, 10)] for _ in range(300)]
    y = [3.0 * r[0] + rng.gauss(0, 1) for r in x]
    tree = ModelTree(leaf="mean", max_depth=2, min_rows=20, seed=1).fit(x, y)
    rs = tree.extract_rules(x, y, simplify="none")
    rep = rs.metrics(x, y, "regression")
    for r, rule in zip(rep["rules"], rs.rules):
        ys = [t for row, t in zip(x, y) if r["cover"] and all(_holds(c, row) for c in rule.conditions)]
        assert r["cover"] == len(ys) == rule.cover
        assert r["precision"] == pytest.approx(sum(ys) / len(ys))
    assert rep["floor"]["rmse"] >= rep["rmse"]


def _holds(cond: str, row):
    name, op, val = cond.split()
    v = row[int(name[1:])] if name.startswith("x") else row[0]
    return v <= float(val) if op == "<=" else v > float(val)
