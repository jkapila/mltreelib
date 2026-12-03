"""Survival rules describe stored curves without changing prediction semantics."""

import pytest
from mltreelib import ModelTree


@pytest.mark.parametrize("event, summary, fallback", [
    (1.0, "survival median_time = 4.0000", 4.0),
    (0.0, "survival median_time = not reached (S_min=1.0000)", 8.0),
])
def test_survival_rules_show_curve_summary_and_preserve_predictions(event, summary, fallback):
    x = [[float(i)] for i in range(1, 9)]
    durations = [float(i) for i in range(1, 9)]
    tree = ModelTree(leaf_family="survival", max_depth=0, min_rows=2, prune="none")
    tree.fit(x, (durations, [event] * 8))
    rules = tree.extract_rules(simplify="none")
    assert rules.rules[0].prediction == fallback
    assert rules.default_prediction == fallback
    assert rules.predict(x) == tree.predict(x)
    assert summary in str(rules.rules[0])
    assert f"default cover-weighted survival fallback = {fallback:.4f}" in str(rules)


def test_regression_rules_keep_their_prediction_label():
    tree = ModelTree(leaf="mean", max_depth=0, min_rows=2, prune="none")
    tree.fit([[float(i)] for i in range(8)], [2.5] * 8)
    rules = tree.extract_rules(simplify="none")
    assert "THEN prediction = 2.5000" in str(rules.rules[0])
    assert "default prediction = 2.5000" in str(rules)
