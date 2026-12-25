"""retrain refits each leaf on the rows that reach it, and only those."""

import warnings

import numpy as np
import pytest
from mltreelib import LeafFallbackWarning, ModelTree

TIMES = [1, 3, 8]


def _data(n=600):
    rng = np.random.default_rng(3)
    x = np.column_stack([rng.uniform(0, 10, n), rng.normal(size=n), rng.random(n)])
    y = np.where(x[:, 0] > 5, 3, -2) * x[:, 1] + x[:, 0] + rng.normal(0, 0.3, n)
    time = np.maximum(rng.exponential(np.where(x[:, 0] > 5, 10.0, 2.5)), 0.01)
    event = (rng.random(n) < 0.7).astype(float)
    return x.tolist(), y.tolist(), time.tolist(), event.tolist()


def _grow(x, y):
    tree = ModelTree(max_depth=3, min_rows=40)
    tree.fit(x, y)
    return tree


def _flat(values):
    return np.array(values, dtype=float).ravel()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(leaf="mean"),
        dict(leaf="linear"),
        dict(leaf="linear", leaf_family="binomial"),
        dict(leaf="mars"),
        dict(leaf="knn"),
        dict(leaf_family="survival"),
    ],
    ids=["mean", "linear", "binomial", "mars", "knn", "survival"],
)
def test_each_leaf_equals_a_model_fitted_on_its_rows(kwargs):
    x, y, time, event = _data()
    tree = _grow(x, y)
    leaves = tree.apply(x)
    survival = kwargs.get("leaf_family") == "survival"
    if kwargs.get("leaf_family") == "binomial":
        y = [float(v > 4) for v in y]
    ask = dict(kind="survival", times=TIMES) if survival else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree.retrain(x, (time, event) if survival else y, **kwargs)
        assert tree.apply(x) == leaves
        assert len(set(leaves)) > 1
        for leaf in set(leaves):
            rows = [i for i, other in enumerate(leaves) if other == leaf]
            part = [x[i] for i in rows]
            one = ModelTree(max_depth=0, **kwargs)
            target = [y[i] for i in rows]
            if survival:
                target = ([time[i] for i in rows], [event[i] for i in rows])
            one.fit(part, target)
            np.testing.assert_allclose(
                _flat(tree.predict(part, **ask)),
                _flat(one.predict(part, **ask)),
                rtol=1e-10,
            )


@pytest.mark.parametrize("how", ["weight", "time"])
def test_skipped_rows_keep_everybody_elses_event(how):
    x, y, time, event = _data()
    skip = range(0, 600, 7)
    keep = [i for i in range(600) if i not in skip]
    ask = dict(kind="survival", times=TIMES)

    want = _grow(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want.retrain(
            [x[i] for i in keep],
            ([time[i] for i in keep], [event[i] for i in keep]),
            leaf_family="survival",
        )
        got = _grow(x, y)
        if how == "weight":
            weight = [0.0 if i in skip else 1.0 for i in range(600)]
            got.retrain(x, (time, event), leaf_family="survival", w=weight)
        else:
            gaps = [None if i in skip else t for i, t in enumerate(time)]
            got.retrain(x, (gaps, event), leaf_family="survival")
    assert got.predict(x, **ask) == want.predict(x, **ask)


def test_events_of_the_wrong_length_are_refused():
    x, y, time, event = _data()
    tree = _grow(x, y)
    with pytest.raises(ValueError, match="event needs one value per row"):
        tree.retrain(x, (time, event[:-1]), leaf_family="survival")


def test_a_leaf_without_rows_keeps_its_model_of_the_same_kind():
    x, y, _, _ = _data()
    tree = _grow(x, y)
    low = [i for i in range(600) if x[i][0] < 2]
    high = [r for r in x if r[0] > 8]
    before = tree.predict(high)
    with pytest.warns(LeafFallbackWarning, match="no rows for leaves"):
        tree.retrain([x[i] for i in low], [y[i] for i in low])
    assert tree.predict(high) == before


@pytest.mark.parametrize(
    "kwargs", [dict(leaf="mean"), dict(leaf_family="survival")], ids=["kind", "family"]
)
def test_a_leaf_without_rows_cannot_change_kind_and_nothing_changes(kwargs):
    x, y, time, event = _data()
    tree = _grow(x, y)
    low = [i for i in range(600) if x[i][0] < 2]
    target = [y[i] for i in low]
    if "leaf_family" in kwargs:
        target = ([time[i] for i in low], [event[i] for i in low])
    saved = tree.to_json()
    with pytest.raises(ValueError, match="nothing was changed"):
        tree.retrain([x[i] for i in low], target, **kwargs)
    assert tree.to_json() == saved


@pytest.mark.parametrize(
    "kwargs",
    [dict(leaf_family="survival"), dict(leaf="mean")],
    ids=["survival", "mean"],
)
def test_no_fallback_warning_for_leaves_that_fit_no_line(kwargs):
    x, y, time, event = _data()
    tree = _grow(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", LeafFallbackWarning)
        tree.retrain(x, (time, event) if "leaf_family" in kwargs else y, **kwargs)


@pytest.mark.parametrize("labels", [("churn", "stay"), (1, 0)], ids=["text", "number"])
def test_a_classification_tree_takes_survival_leaves(labels):
    x, _, time, event = _data()
    tree = ModelTree(max_depth=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree.fit(x, [labels[row[0] > 5] for row in x])
        tree.retrain(x, (time, event), leaf_family="survival")
    median = tree.predict(x[:5])
    assert all(isinstance(v, float) for v in median)
    survival = _flat(tree.predict(x[:5], kind="survival", times=TIMES))
    assert np.all((survival >= 0) & (survival <= 1))
