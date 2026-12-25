"""class_smooth pulls a class leaf's probabilities toward the training shares."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from mltreelib import LeafControl, ModelForest, ModelStump, ModelTree

LEAVES = ["mean", "linear", "knn"]


def _data(k=3, n=300, seed=4):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 3))
    y = np.where(rng.random(n) < 0.8, (x[:, 0] * k).astype(int), rng.integers(0, k, n))
    return x.tolist(), y.tolist()


def _fit(x, y, weight=None, **kwargs):
    kwargs.setdefault("max_depth", 3)
    tree = ModelTree(task="classification", **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree.fit(x, y, sample_weight=weight)
    return tree


def _proba(model, x):
    return np.array(model.predict_proba(x))


def _by_hand():
    """Two leaves of 20 rows: (15, 5, 0) and (5, 7, 8), so shares .5, .3, .2."""
    x = [[0.0]] * 20 + [[1.0]] * 20
    y = [0] * 15 + [1] * 5 + [0] * 5 + [1] * 7 + [2] * 8
    return x, y


def test_worked_example():
    x, y = _by_hand()
    tree = _fit(x, y, leaf="mean", prune="none", min_rows=5)
    np.testing.assert_allclose(
        _proba(tree, [[0.0]])[0], [15.5 / 21, 5.3 / 21, 0.2 / 21], rtol=1e-12
    )
    assert np.round(_proba(tree, [[0.0]])[0], 4).tolist() == [0.7381, 0.2524, 0.0095]
    off = _fit(x, y, leaf="mean", prune="none", min_rows=5, class_smooth=0)
    np.testing.assert_allclose(_proba(off, [[0.0]])[0], [0.75, 0.25, 0.0])


@pytest.mark.parametrize("leaf", LEAVES)
def test_formula_tree_unchanged_and_off_is_the_raw_model(leaf):
    x, y = _data()
    off = _fit(x, y, leaf=leaf, class_smooth=0)
    on = _fit(x, y, leaf=leaf, class_smooth=2.5)
    assert on.apply(x) == off.apply(x)
    leaves = np.array(off.apply(x))
    n = np.array([(leaves == i).sum() for i in leaves])[:, None]
    share = np.bincount(y) / len(y)
    want = (n * _proba(off, x) + 2.5 * share) / (n + 2.5)
    np.testing.assert_allclose(_proba(on, x), want, rtol=1e-12)
    np.testing.assert_allclose(_proba(on, x).sum(axis=1), 1.0, rtol=1e-12)
    assert on.predict(x) == np.argmax(_proba(on, x), axis=1).tolist()


@pytest.mark.parametrize("k", [3, 5])
def test_default_strength_is_one_for_three_or_more_classes(k):
    x, y = _data(k)
    default = _proba(_fit(x, y, leaf="mean"), x)
    np.testing.assert_array_equal(
        default, _proba(_fit(x, y, leaf="mean", class_smooth=1), x)
    )
    assert default.min() > 0


def test_two_class_softmax_is_smoothed_only_on_request():
    x, y = _data(2)
    def fit(**kwargs):
        tree = ModelTree(leaf="mean", leaf_family="softmax", gain="gini", **kwargs)
        tree.fit(x, y)
        return _proba(tree, x)

    np.testing.assert_array_equal(fit(), fit(class_smooth=0))
    assert not np.allclose(fit(), fit(class_smooth=5))


def test_integer_weights_equal_repeated_rows():
    x, y = _data(n=150)
    weight = [1 + i % 3 for i in range(150)]
    copies = [i for i in range(150) for _ in range(weight[i])]
    options = dict(leaf="mean", min_rows=1)
    np.testing.assert_allclose(
        _proba(_fit(x, y, weight, **options), x),
        _proba(_fit([x[i] for i in copies], [y[i] for i in copies], **options), x),
        rtol=1e-12,
    )


def test_retrain_uses_the_shares_of_the_new_rows():
    x, y = _by_hand()
    tree = _fit(x, y, leaf="mean", prune="none", min_rows=5)
    new = [0] * 20 + [1] * 10 + [2] * 10
    tree.retrain(x, new, leaf="mean")
    np.testing.assert_allclose(
        _proba(tree, [[0.0]])[0], [20.5 / 21, 0.25 / 21, 0.25 / 21], rtol=1e-12
    )
    tree.retrain(x, new, leaf="mean", class_smooth=0)
    np.testing.assert_allclose(_proba(tree, [[0.0]])[0], [1, 0, 0])


def test_honest_tree_takes_shares_from_the_estimation_rows():
    x, y = _data()
    tree = _fit(x, y, leaf="mean", honesty=True, class_smooth=1)
    stored = {
        tuple(leaf["class_smooth"]["shares"])
        for leaf in _nodes_with(json.loads(tree.to_json()), "softmax")
    }
    assert len(stored) == 1
    assert not np.allclose(stored.pop(), np.bincount(y) / len(y))


def _nodes_with(value, key):
    if isinstance(value, dict):
        if value.get(key):
            yield value
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from _nodes_with(item, key)


def test_every_surface_reports_the_same_numbers():
    x, y = _by_hand()
    options = dict(leaf="mean", prune="none", min_rows=5)
    tree = _fit(x, y, **options)
    want = _proba(tree, x)
    np.testing.assert_array_equal(
        _proba(ModelTree.from_json(tree.to_json()), x), want
    )
    leaf = tree.apply([[0.0]])[0]
    stats = {s["id"]: s for s in tree.leaves()}
    np.testing.assert_allclose(stats[leaf]["softmax_probs"], want[0])
    assert "0.7381" in tree.leaf_summary(leaf)
    assert "smoothed" in tree.leaf_summary(leaf)
    assert tree.config()["class_smooth"] is None
    stump = ModelStump(task="classification", leaf="mean")
    stump.fit(x, y)
    # One leaf holding every row: its shares are the training shares.
    np.testing.assert_allclose(_proba(stump, [[0.0]])[0], [0.5, 0.3, 0.2])
    forest = ModelForest(
        task="classification", bootstrap=False, n_estimators=2, **options
    )
    forest.fit(x, y)
    np.testing.assert_allclose(_proba(forest, x), want)


def test_knn_explanation_matches_the_prediction():
    x, y = _data()
    tree = _fit(x, y, leaf="knn")
    text = tree.explain_knn([x[0]])
    shown = ", ".join(f"{p:.4f}" for p in _proba(tree, [x[0]])[0])
    assert f"Class probabilities: [{shown}]" in text
    assert "Smoothed" in text


def test_models_saved_without_smoothing_predict_as_before():
    path = Path(__file__).parent / "fixtures" / "multiclass_snapshots_unsmoothed.json"
    saved = json.loads(path.read_text())
    for case in saved["cases"]:
        tree = ModelTree.from_json(json.dumps(case["snapshot"]))
        np.testing.assert_allclose(
            _proba(tree, saved["query"]), case["proba"], rtol=1e-12
        )
        assert tree.predict(saved["query"]) == case["response"]


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_bad_values_are_refused(value):
    with pytest.raises(ValueError, match="class_smooth"):
        ModelTree(class_smooth=value)
    with pytest.raises(ValueError, match="class_smooth"):
        LeafControl(class_smooth=value)


@pytest.mark.parametrize(
    "kwargs, target",
    [
        (dict(leaf="lda"), "three"),
        (dict(leaf="rda"), "three"),
        (dict(leaf="naive_bayes"), "three"),
        (dict(leaf="ordinal_logit"), "three"),
        (dict(), "two"),
        (dict(), "number"),
    ],
)
def test_refused_where_it_does_not_apply(kwargs, target):
    x, y = _data(2 if target == "two" else 3)
    if target == "number":
        y = [row[1] for row in x]
    tree = ModelTree(class_smooth=1.0, **kwargs)
    if target != "number":
        tree = ModelTree(class_smooth=1.0, task="classification", **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="not currently implemented"):
            tree.fit(x, y)


@pytest.mark.parametrize("leaf", ["lda", "naive_bayes", "survival"])
def test_retrain_drops_an_inherited_value_where_it_does_not_apply(leaf):
    x, y = _data()
    tree = _fit(x, y, leaf="mean", class_smooth=2)
    if leaf == "survival":
        times = [1.0 + i % 9 for i in range(len(x))]
        kwargs = dict(leaf="mean", leaf_family="survival")
        target = (times, [1.0] * len(x))
    else:
        kwargs, target = dict(leaf=leaf), y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree.retrain(x, target, **kwargs)
        with pytest.raises(ValueError, match="not currently implemented"):
            tree.retrain(x, target, class_smooth=2, **kwargs)


def test_retrain_keeps_an_unsmoothed_tree_unsmoothed():
    x, y = _by_hand()
    tree = _fit(x, y, leaf="mean", prune="none", min_rows=5, class_smooth=0)
    tree.retrain(x, y, leaf="mean")
    np.testing.assert_allclose(_proba(tree, [[0.0]])[0], [0.75, 0.25, 0.0])


@pytest.mark.parametrize("k", [2, 3])
def test_mars_softmax_leaves_are_refused(k):
    x, y = _data(k)
    message = "leaf='mars' with leaf_family='softmax' is not currently implemented"
    options = dict(leaf="mars", leaf_family="softmax")
    for build in (ModelTree, LeafControl, ModelStump, ModelForest):
        with pytest.raises(ValueError, match=message):
            build(**options).fit(x, y)
    tree = ModelTree(leaf="mean", leaf_family="softmax", gain="gini", max_depth=2)
    tree.fit(x, y)
    with pytest.raises(ValueError, match=message):
        tree.retrain(x, y, leaf="mars")
    if k == 3:
        with pytest.raises(ValueError, match=message):
            _fit(x, y, leaf="mars")
