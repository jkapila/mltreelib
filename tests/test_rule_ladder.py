"""explain_rules (surrogate fidelity) and the rule ladder (Spec 36 Part F, F2/F4)."""

from __future__ import annotations

import random

import pytest
from mltreelib import (
    AnomalyModel,
    ClusterModel,
    ModelTree,
    RuleModel,
    explain_rules,
    rule_ladder,
)
from mltreelib.data import train_test_split


def _table(n=400, seed=2, nan=False):
    rng = random.Random(seed)
    x = [[rng.uniform(0, 10), rng.uniform(0, 10), rng.uniform(0, 10)] for _ in range(n)]
    if nan:
        for r in x[::13]:
            r[1] = None
    y = [3.0 * r[0] + (5.0 if r[2] > 5 else 0.0) + rng.gauss(0, 1) for r in x]
    return x, y


def test_explain_rules_regression_fidelity_is_r2_of_rules_vs_model():
    x, y = _table(nan=True)
    model = ModelTree(leaf="linear", max_depth=3, min_rows=20, seed=1)
    model.fit(x, y)
    ex = explain_rules(model, x, max_depth=3)
    m, r = model.predict(x), ex.rules.predict(x)
    mean = sum(m) / len(m)
    r2 = 1 - sum((a - b) ** 2 for a, b in zip(m, r)) / sum((a - mean) ** 2 for a in m)
    assert ex.fidelity == pytest.approx(r2, abs=1e-12)
    assert ex.fidelity_metric == "r2" and 0.5 < ex.fidelity <= 1.0
    assert ex.fidelity_on(x) == pytest.approx(ex.fidelity)
    assert len(ex.rules) == ex.n_rules and ex.floor_fidelity == 0.0


def test_explain_rules_classification_fidelity_is_agreement_share():
    x, y = _table()
    yc = [float(v > 8) for v in y]
    model = ModelTree(task="classification", max_depth=3, min_rows=20, seed=1)
    model.fit(x, yc)
    ex = explain_rules(model, x, max_depth=2)
    m, r = model.predict(x), [float(p >= 0.5) for p in ex.rules.predict(x)]
    assert ex.fidelity == sum(a == b for a, b in zip(m, r)) / len(x)
    assert ex.fidelity_metric == "agreement"
    top = max(m.count(0.0), m.count(1.0)) / len(m)
    assert ex.floor_fidelity == pytest.approx(top) and ex.fidelity >= ex.floor_fidelity


def test_explain_rules_non_tree_models():
    x, _ = _table()
    for model in (ClusterModel(max_depth=3, min_rows=20), AnomalyModel(seed=3)):
        model.fit(x)
        ex = explain_rules(model, x, max_depth=3)
        agree = sum(
            a == (float(b >= 0.5) if ex.binary else b) for a, b in zip(model.predict(x), ex.rules.predict(x))
        ) / len(x)
        assert ex.fidelity == agree and 0.0 <= agree <= 1.0


def test_explain_rules_does_not_modify_input():
    x, y = _table(n=100)
    model = ModelTree(max_depth=2, min_rows=10)
    model.fit(x, y)
    before = [list(r) for r in x]
    explain_rules(model, x)
    assert x == before


def _split(x, y, test_size, seed, classification):
    return train_test_split(
        len(x), test_size=test_size, seed=seed, stratify=y if classification else None
    )


def test_ladder_regression_shape_reproducible_and_counts_match():
    x, y = _table()
    a = rule_ladder(x, y, seed=5)
    assert a == rule_ladder(x, y, seed=5)
    assert [r["step"] for r in a] == [
        "zeror",
        "oner",
        "depth1",
        "depth2",
        "depth3",
        "c50",
    ]
    assert all(r["metric"] == "rmse" for r in a)
    assert (
        a[0]["n_rules"] == 1 and a[0]["mean_length"] == 0.0 and a[0]["fidelity"] is None
    )
    tr, te = _split(x, y, 0.3, 5, False)
    xt, yt = [x[i] for i in tr], [y[i] for i in tr]
    xe, ye = [x[i] for i in te], [y[i] for i in te]
    d2 = ModelTree(max_depth=2, min_rows=20)
    d2.fit(xt, yt)
    rs = d2.extract_rules(xt, yt, simplify="none")
    row = a[3]
    assert row["n_rules"] == len(rs)
    rm = rs.metrics(xe, ye, "regression")
    assert row["test"] == pytest.approx(rm["rmse"]) and row[
        "mean_length"
    ] == pytest.approx(rm["mean_length"])
    oner = RuleModel(kind="oner", task="regression").fit(xt, yt)
    assert a[1]["n_rules"] == len(oner.rules_)
    assert (
        a[0]["test"] >= a[4]["test"] - 1e-9
    )  # a depth-3 tree beats the mean on held-out rows
    assert all(0.0 <= r["fidelity"] <= 1.0 for r in a[2:])


def test_ladder_classification_uses_accuracy_and_stratified_split():
    x, y = _table()
    yc = [float(v > 12) for v in y]
    rows = rule_ladder(x, yc, seed=1, depths=(1, 2))
    assert [r["step"] for r in rows] == ["zeror", "oner", "depth1", "depth2", "c50"]
    assert all(r["metric"] == "accuracy" for r in rows)
    assert rows[0]["test"] <= max(r["test"] for r in rows[1:])


def test_explain_rules_multiclass_arbitrary_labels():
    rng = random.Random(0)
    x = [[rng.random(), rng.random()] for _ in range(300)]
    y = [float(5 + 2 * int(r[0] * 3)) for r in x]
    model = ModelTree(task="classification", max_depth=3, min_rows=10)
    model.fit(x, y)
    ex = explain_rules(model, x)
    assert ex.fidelity > 0.9 and ex.fidelity_on(x) == ex.fidelity
