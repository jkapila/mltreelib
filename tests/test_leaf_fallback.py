"""A leaf that cannot train its model predicts a constant and says why."""

import json
import warnings

import pytest

from mltreelib import LeafFallbackWarning, ModelForest, ModelStump, ModelTree

X = [[float(i), "abcdefgh"[i]] for i in range(8)]
Y = [1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0]
DTYPES = ["numeric", "categorical"]


def _fit(model, x=X, y=Y, dtypes=DTYPES):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, y, dtypes=dtypes)
    return [str(w.message) for w in caught if w.category is LeafFallbackWarning]


@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_too_few_rows_predicts_the_mean_and_gives_both_numbers(family):
    model = ModelStump(leaf="linear", leaf_family=family)
    [message] = _fit(model)
    assert message == (
        "1 of 1 leaves predict their mean instead of a linear model: 1 have too few rows (leaves 0)"
    )
    response = model.predict_proba(X) if family == "binomial" else model.predict(X)
    mean = sum(Y) / len(Y)
    assert [r[1] if isinstance(r, list) else r for r in response] == pytest.approx([mean] * 8)
    [leaf] = model.leaves()
    assert leaf["constant_reason"] == "8 rows for 8 terms"
    assert f"Constant leaf: predicts the mean {mean:.4f}. No linear model: 8 rows for 8 terms." in model.summary()


def test_one_target_value_is_named_and_survives_a_snapshot():
    model = ModelTree(max_depth=0, leaf="linear", leaf_family="binomial")
    [message] = _fit(model, y=[1.0] * 8)
    assert "1 have one target value" in message
    text = model.to_json()
    assert ModelTree.from_json(text).leaves()[0]["constant_reason"] == (
        "every training row has the same target value"
    )
    old = json.loads(text)
    stack = [old]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            item.pop("constant_reason", None)
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    assert ModelTree.from_json(json.dumps(old)).leaves()[0]["constant_reason"] is None


@pytest.mark.parametrize("params", [{"leaf": "mean"}, {"leaf": "linear"}])
def test_no_warning_when_every_leaf_has_what_it_asked_for(params):
    x = [[float(i)] for i in range(40)]
    assert _fit(ModelTree(**params), x, [2.0 * i for i in range(40)], ["numeric"]) == []


def test_retrain_and_forest_warn_once():
    model = ModelTree(max_depth=0, leaf="linear")
    assert _fit(model, [[float(i), "abcdefgh"[i % 8]] for i in range(80)], [float(i) for i in range(80)]) == []
    with pytest.warns(LeafFallbackWarning, match="have too few rows"):
        model.retrain(X, Y)
    forest = ModelForest(n_estimators=5, leaf="linear", leaf_family="binomial", max_depth=0)
    [message] = _fit(forest, y=[1.0] * 8)
    assert "of 5 leaves" in message and "(across 5 trees)" in message
