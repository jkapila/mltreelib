import warnings

import pytest
from mltreelib import ModelTree


def _binary_data():
    x = [[float(i)] for i in range(20)]
    y = [0 if i < 10 else 1 for i in range(20)]
    return x, y


def test_integer_classification_matches_string_labels_and_restores_type():
    x, y_int = _binary_data()
    y_str = [str(v) for v in y_int]
    integer = ModelTree(task="classification", leaf="mean", max_depth=1, min_rows=2, prune="none")
    string = ModelTree(leaf="mean", max_depth=1, min_rows=2, prune="none")
    integer.fit(x, y_int)
    string.fit(x, y_str)

    assert integer.splits() == string.splits()
    assert integer.predict(x, kind="proba") == string.predict(x, kind="proba")
    labels = integer.predict(x, kind="class")
    assert integer.classes_ == [0, 1]
    assert all(type(label) is int for label in labels)


def test_boolean_classification_restores_boolean_labels():
    x, y_int = _binary_data()
    model = ModelTree(task="classification", leaf="mean", max_depth=0, min_rows=2, prune="none")
    model.fit(x, [bool(v) for v in y_int])
    assert model.classes_ == [False, True]
    assert all(type(label) is bool for label in model.predict(x, kind="class"))


def test_auto_classifies_boolean_targets():
    x, y_int = _binary_data()
    model = ModelTree(max_depth=0, min_rows=2, prune="none")
    model.fit(x, [bool(v) for v in y_int])
    assert model.classes_ == [False, True]


def test_multiclass_integer_labels_match_string_tree_and_probabilities():
    x = [[float(i)] for i in range(30)]
    y_int = [2, 10, 20] * 10
    y_str = [str(v) for v in y_int]
    integer = ModelTree(task="classification", leaf="mean", max_depth=2, min_rows=2, prune="none")
    string = ModelTree(leaf="mean", max_depth=2, min_rows=2, prune="none")
    integer.fit(x, y_int)
    string.fit(x, y_str)
    assert integer.splits() == string.splits()
    assert [str(label) for label in integer.classes_] == string.classes_
    for int_row, str_row in zip(integer.predict(x, kind="proba"), string.predict(x, kind="proba")):
        assert int_row == str_row


def test_auto_classifies_numeric_pandas_categorical_target():
    pd = pytest.importorskip("pandas")
    x = [[float(i)] for i in range(30)]
    y = pd.Series(pd.Categorical([2, 10, 20] * 10))
    model = ModelTree(leaf="mean", max_depth=1, min_rows=2, prune="none")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, y)
    assert not caught
    assert model.classes_ == [10, 2, 20]
    assert all(type(label) is int for label in model.classes_)


def test_auto_warns_for_small_integer_target_and_keeps_regression():
    x, y = _binary_data()
    model = ModelTree(max_depth=0, min_rows=2, prune="none")
    with pytest.warns(UserWarning, match=r'task="classification".*leaf_family="poisson"'):
        model.fit(x, y)
    assert model.config()["task"] == "auto"
    assert model.config()["leaf_family"] == "gaussian"


def test_float_target_stays_regression_without_warning():
    x, y = _binary_data()
    model = ModelTree(max_depth=0, min_rows=2, prune="none")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, [float(v) for v in y])
    assert not caught
    assert model.classes_ is None


def test_explicit_regression_rejects_string_labels():
    with pytest.raises(TypeError, match="task='regression'"):
        ModelTree(task="regression", max_depth=0).fit([[0.0], [1.0]], ["a", "b"])


def test_integer_classification_survives_json_round_trip(tmp_path):
    x, y = _binary_data()
    model = ModelTree(task="classification", leaf="mean", max_depth=0, min_rows=2, prune="none")
    model.fit(x, y)
    path = tmp_path / "integer-classifier.json"
    model.save(path)
    restored = ModelTree.load(path)
    assert restored.classes_ == [0, 1]
    assert restored.predict(x, kind="class") == model.predict(x, kind="class")


def test_refit_regression_clears_previous_class_labels():
    x, y = _binary_data()
    model = ModelTree(leaf="mean", max_depth=0, min_rows=2, prune="none")
    model.fit(x, [str(v) for v in y])
    assert model.classes_ == ["0", "1"]
    model.fit(x, [float(v) for v in y])
    assert model.classes_ is None


def test_task_default_and_validation():
    assert ModelTree.core_defaults()["task"] == ModelTree().config()["task"] == "auto"
    with pytest.raises(ValueError, match="task must be"):
        ModelTree(task="not-a-task")


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_missing_class_target_is_not_a_class(missing):
    x, y = _binary_data()
    y[0] = missing
    with pytest.raises(ValueError, match="missing"):
        ModelTree(task="classification").fit(x, y, y_missing="error")


def test_more_than_twenty_integer_values_do_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ModelTree(max_depth=0).fit([[float(i)] for i in range(21)], list(range(21)))
    assert not caught


@pytest.mark.parametrize("missing", [float("nan"), float("inf")])
def test_auto_integer_warning_ignores_missing_values(missing):
    x = [[float(i)] for i in range(60)]
    y = [1, 2] * 29 + [missing, missing]
    with pytest.warns(UserWarning, match=r'task="classification".*leaf_family="poisson"'):
        ModelTree().fit(x, y)


def test_numpy_scalar_targets_are_accepted():
    np = pytest.importorskip("numpy")
    x = [[float(i)] for i in range(40)]
    ModelTree(max_depth=1, min_rows=2, prune="none").fit(x, list(np.arange(40)))
    ModelTree(max_depth=1, min_rows=2, prune="none").fit(x, list(np.arange(40, dtype=np.float32)))
    clf = ModelTree(task="classification", leaf="mean", max_depth=1, min_rows=2, prune="none")
    clf.fit(x, list(np.arange(40) // 20))
    assert clf.classes_ == [0, 1]


def test_retrain_uses_stored_class_encoding():
    x = [[float(i)] for i in range(20)]
    y = [-1 if i < 10 else 1 for i in range(20)]
    for mode in ("internal", "external"):
        model = ModelTree(task="classification", leaf="mean", max_depth=1, min_rows=2, prune="none")
        model.fit(x, y)
        out = model.retrain(x, y, mode=mode)
        assert set((out if mode == "external" else model).predict(x, kind="class")) == {-1, 1}
    with pytest.raises(ValueError, match="not seen"):
        model.retrain(x, [7] * 20)


def test_numpy_bool_targets_behave_like_python_bools():
    np = pytest.importorskip("numpy")
    x = [[float(i)] for i in range(40)]
    model = ModelTree(max_depth=1, min_rows=2, prune="none")
    model.fit(x, list(np.array([False, True] * 20)))
    assert model.classes_ == [False, True]
