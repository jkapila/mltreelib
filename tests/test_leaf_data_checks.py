"""Leaf data checks: values that do not fit their leaf are reported, never changed."""

import json
import random
import warnings
from pathlib import Path

import pytest

from mltreelib import (
    LeafDataWarning,
    LeafExtrapolationWarning,
    ModelForest,
    ModelStump,
    ModelTree,
)
from mltreelib.datasets import load_dataset

FIXTURES = Path(__file__).parent / "fixtures"
COLS = ["size", "kind"]
KW = {"col_names": COLS, "dtypes": ["numeric", "categorical"]}
MODELS = [(ModelTree, {}), (ModelStump, {}), (ModelForest, {"n_estimators": 5})]


def _data(n=400, seed=0):
    rnd = random.Random(seed)
    x = [[rnd.uniform(1, 2), rnd.choice("ab")] for _ in range(n)]
    y = [3 * a + (k == "a") + rnd.gauss(0, 0.05) for a, k in x]
    return x, y


def _fit(cls=ModelTree, x=None, y=None, **options):
    if x is None:
        x, y = _data()
    if cls is not ModelStump:
        options.setdefault("max_depth", 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LeafDataWarning)
        return cls(**options).fit(x, y, **KW)


def _messages(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    return out, [w for w in caught if issubclass(w.category, LeafDataWarning)]


@pytest.mark.parametrize(("cls", "options"), MODELS)
def test_far_value_is_reported_once_and_predictions_do_not_move(cls, options):
    on, off = _fit(cls, **options), _fit(cls, data_check="off", **options)
    rows = [[1.5, "a"], [90.0, "b"]]
    preds, seen = _messages(lambda: on.predict(rows))
    quiet, silent = _messages(lambda: off.predict(rows))
    assert preds == quiet
    assert len(seen) == 1 and "'size' = 90" in str(seen[0].message)
    # "off" keeps the extrapolation warning and drops the data lines.
    assert all("leaf's median" not in str(w.message) for w in silent)
    records = on.data_checks(rows)["rows"]
    assert [(r["row"], r["column"], r["kind"]) for r in records] == [(1, "size", "far")]


def test_one_message_carries_both_reports_and_old_filters_still_apply():
    model = _fit()
    _, seen = _messages(lambda: model.predict([[90.0, "a"]]))
    (warning,) = seen
    assert warning.category is LeafExtrapolationWarning
    text = str(warning.message)
    assert "far from their leaf's training targets" in text
    assert "does not fit its leaf" in text
    assert text.count("Predictions are unchanged; check these rows.") == 1
    assert text.endswith("Predictions are unchanged; check these rows.")


def test_fit_reports_a_repeated_far_value_and_changes_nothing():
    x, y = _data()
    for row in x[:30]:
        row[0] = 98.0
    before = [list(row) for row in x]
    with pytest.warns(LeafDataWarning, match="98 appears 30 times in 'size'"):
        model = ModelTree(max_depth=2).fit(x, y, **KW)
    assert x == before
    (column,) = model.data_checks()["columns"]
    assert (column["column"], column["value"], column["rows"], column["of"]) == ("size", 98.0, 30, 400)
    with warnings.catch_warnings():
        warnings.simplefilter("error", LeafDataWarning)
        ModelTree(max_depth=2, data_check="off").fit(x, y, **KW)


@pytest.mark.parametrize(("cls", "options"), MODELS)
def test_error_refuses_far_rows_at_prediction_only(cls, options):
    x, y = _data()
    x[0][0] = 90.0
    with pytest.warns(LeafDataWarning, match="training rows"):
        model = cls(data_check="error", **options).fit(x, y, **KW)
    with pytest.raises(ValueError, match="No predictions were returned"):
        model.predict([[90.0, "a"]])
    # A level never seen is reported, not refused.
    with pytest.warns(LeafDataWarning, match="a level their leaf never saw.*'z'"):
        model.predict([[1.5, "z"]])


@pytest.mark.parametrize("method", ["predict_interval", "quantile"])
def test_error_covers_other_prediction_methods(method):
    model = _fit(data_check="error")
    with pytest.raises(ValueError, match="No predictions were returned"):
        getattr(model, method)([[90.0, "a"]], 0.5)


@pytest.mark.parametrize(("cls", "options"), MODELS)
def test_input_limit_holds_the_input_and_says_so(cls, options):
    free, held = _fit(cls, **options), _fit(cls, input_limit=1.0, data_check="off", **options)
    far = [[90.0, "a"]]
    with pytest.warns(LeafDataWarning, match="held at the input limit"):
        limited = held.predict(far)[0]
    with pytest.warns(LeafDataWarning):
        unlimited = free.predict(far)[0]
    assert limited < 10 < unlimited
    assert far == [[90.0, "a"]]


def test_rules_refuse_a_model_with_an_input_limit():
    with pytest.raises(ValueError, match="input_limit"):
        _fit(input_limit=1.0).extract_rules()


@pytest.mark.parametrize(("cls", "options"), MODELS)
def test_row_order_does_not_change_the_records(cls, options):
    x, y = _data()
    x[3][0], x[4][0] = 90.0, -40.0
    order = list(range(len(x)))
    random.Random(1).shuffle(order)
    model = _fit(cls, x, y, **options)

    def cells(rows, names):
        found = model.data_checks(rows)["rows"]
        return sorted((names[r["row"]], r["column"], r["score"]) for r in found)

    assert cells(x, list(range(len(x)))) == cells([x[i] for i in order], order)


@pytest.mark.parametrize("cls", [ModelTree, ModelForest])
def test_snapshot_keeps_the_statistics(cls):
    model = _fit(cls)
    rows = [[90.0, "a"], [1.5, "z"]]
    again = cls.from_json(model.to_json())
    assert again.data_checks(rows) == model.data_checks(rows)


@pytest.mark.parametrize(("cls", "name"), [(ModelTree, "tree"), (ModelForest, "forest")])
def test_older_snapshot_loads_predicts_the_same_and_says_once(cls, name):
    model = cls.from_json((FIXTURES / f"leaf_checks_old_{name}.json").read_text())
    expected = json.loads((FIXTURES / "leaf_checks_old_expected.json").read_text())
    preds, seen = _messages(lambda: model.predict(expected["rows"]))
    assert preds == expected[name]
    assert sum("older version" in str(w.message) for w in seen) == 1
    _, again = _messages(lambda: model.predict(expected["rows"]))
    assert not any("older version" in str(w.message) for w in again)
    with pytest.raises(ValueError, match="refit"):
        model.data_checks()


def test_retrain_records_the_new_rows():
    model = _fit()
    x, y = _data(seed=2)
    wide = [[a * 100, k] for a, k in x]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LeafDataWarning)
        model.retrain(wide, y)
    assert not model.data_checks([[150.0, "a"]])["rows"]


@pytest.mark.parametrize(
    "options",
    [{"data_check": "loud"}, {"data_check_k": 0}, {"input_limit": -1.0}],
)
def test_bad_settings_are_refused(options):
    x, y = _data(50)
    with pytest.raises(ValueError, match=next(iter(options))):
        ModelTree(**options).fit(x, y, **KW)


def test_the_23_impossible_diamonds_are_found_at_fit():
    try:
        data = load_dataset("diamonds")
    except Exception as exc:  # no cached copy and no network
        pytest.skip(f"diamonds is not available: {exc}")
    columns = dict(data["columns"])
    y = columns.pop("price")
    names = list(columns)
    x = [list(row) for row in zip(*columns.values(), strict=True)]
    at = {n: names.index(n) for n in "xyz"}
    bad = {
        i
        for i, row in enumerate(x)
        if min(row[at[n]] for n in "xyz") <= 0 or max(row[at["y"]], row[at["z"]]) > 20
    }
    assert len(bad) == 23
    with pytest.warns(LeafDataWarning):
        model = ModelTree().fit(
            x, y, col_names=names, dtypes=[data["dtypes"][n] for n in names]
        )
    found = {r["row"] for r in model.data_checks(x)["rows"] if r["column"] in "xyz"}
    assert bad <= found


@pytest.mark.parametrize(("cls", "options"), MODELS)
def test_class_probabilities_do_not_move_either(cls, options):
    x, _ = _data()
    x[0][0] = 90.0
    y = ["big" if a > 1.5 else "small" for a, _ in x]
    on, off = (_fit(cls, x, y, data_check=mode, **options) for mode in ("warn", "off"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LeafDataWarning)
        assert on.predict_proba(x) == off.predict_proba(x)
        assert on.predict(x) == off.predict(x)


def test_new_level_in_an_unread_column_is_not_reported():
    x, y = _data()
    x = [[a, k, "p" if i % 2 else "q"] for i, (a, k) in enumerate(x)]
    names = {"col_names": [*COLS, "noise"], "dtypes": ["numeric", "categorical", "categorical"]}
    # Mean leaves on a tree that splits on "size" only.
    model = ModelTree(max_depth=1, leaf="mean").fit(x, y, **names)
    row = [[1.5, "a", "new"]]
    with warnings.catch_warnings():
        warnings.simplefilter("error", LeafDataWarning)
        model.predict(row)
    assert not model.data_checks(row)["rows"]
    (record,) = model.data_checks(row, all_columns=True)["rows"]
    assert (record["column"], record["value"]) == ("noise", "new")


@pytest.mark.parametrize(("cls", "options"), MODELS[:2])
def test_training_row_order_does_not_change_what_is_learned(cls, options):
    x, y = _data()
    x[3][0], x[4][0] = 90.0, -40.0
    for row in x[10:40]:
        row[0] = 98.0
    order = list(range(len(x)))
    random.Random(1).shuffle(order)
    a = _fit(cls, x, y, **options)
    b = _fit(cls, [x[i] for i in order], [y[i] for i in order], **options)
    probe = [[90.0, "a"], [-40.0, "b"], [98.0, "a"], [1.5, "b"]]
    assert a.data_checks(probe) == b.data_checks(probe)


def test_weights_count_only_as_zero_or_positive():
    x, y = _data()
    for row in x[:30]:
        row[0] = 98.0
    w = [0.0] * 30 + [1.0] * (len(x) - 30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LeafDataWarning)
        weighted = ModelTree(max_depth=0).fit(x, y, w=w, **KW)
        dropped = ModelTree(max_depth=0).fit(x[30:], y[30:], **KW)
        doubled = ModelTree(max_depth=0).fit(x, y, w=[2 * v for v in w], **KW)
    probe = [[98.0, "a"]]
    assert weighted.data_checks(probe) == dropped.data_checks(probe) == doubled.data_checks(probe)


def test_retrain_with_reordered_columns_names_the_right_column():
    rnd = random.Random(0)
    x = [[rnd.uniform(1, 2), rnd.uniform(1000, 2000)] for _ in range(300)]
    y = [a + b / 1000 for a, b in x]
    model = ModelTree(max_depth=1).fit(x, y, col_names=["small", "large"])
    model.retrain([[b, a] for a, b in x], y, col_names=["large", "small"])
    (record,) = model.data_checks([[1500.0, 500.0]])["rows"]
    assert record["column"] == "small"


@pytest.mark.parametrize("labels", [(0, 1), ("no", "yes")])
def test_two_class_forest_gives_one_message(labels):
    x = [[float(i % 10), float(i % 7)] for i in range(200)]
    y = [labels[int(row[0] + row[1] > 7)] for row in x]
    forest = ModelForest(n_estimators=3, max_depth=2, leaf_family="binomial", random_state=1).fit(x, y)
    for call in (forest.predict, forest.predict_proba):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            call([[900.0, 1.0]])
        assert len(seen) == 1, [str(w.message) for w in seen]
