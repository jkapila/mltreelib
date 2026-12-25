import pickle
import random
import warnings
from typing import Any

import pytest
from mltreelib import LeafExtrapolationWarning, ModelForest, ModelTree

DTYPES = ["numeric", "categorical", "numeric"]


def data(n=300, seed=0) -> tuple[list[list[Any]], list[float]]:
    rng = random.Random(seed)
    x = [
        [rng.uniform(-3, 3), rng.choice("abc"), rng.uniform(0, 1) if i % 9 else None]
        for i in range(n)
    ]
    # One level that most bags of this size never see.
    x[0][1] = "rare"
    y = [2 * a + (b == "a") + rng.gauss(0, 0.2) for a, b, _ in x]  # ty: ignore[unsupported-operator]
    return x, y


def coded(x):
    """Code the string column once, as the forest does for all its members."""
    levels = {}
    return [[a, levels.setdefault(b, len(levels)), c] for a, b, c in x]


def classes(y, names):
    ordered = sorted(y)
    cuts = [ordered[len(y) * k // len(names)] for k in range(1, len(names))]
    return [names[sum(v >= c for c in cuts)] for v in y]


def hand_bag(forest, x, y, **options):
    """Refit every member as a plain ModelTree from the forest's rows and seed."""
    share = forest.config()["features_per_split"] / len(x[0])
    if forest.config()["kind"] == "rf":
        options["col_sample"] = share
    for rows, seed in zip(forest.sample_indices, forest.member_seeds):
        tree = ModelTree(split_eval="histogram", seed=seed, **options)
        yield tree.fit([x[i] for i in rows], [y[i] for i in rows], dtypes=DTYPES)


@pytest.mark.parametrize("kind", ["bagging", "rf"])
@pytest.mark.parametrize("leaf", ["linear", "mean"])
def test_regression_equals_a_hand_built_bag(kind, leaf):
    x, y = data()
    x = coded(x)
    forest = ModelForest(kind=kind, n_estimators=12, leaf=leaf).fit(x, y, dtypes=DTYPES)
    total = [0.0] * len(x)
    for tree in hand_bag(forest, x, y, leaf=leaf):
        total = [t + p for t, p in zip(total, tree.predict(x))]
    assert forest.predict(x) == [t / 12 for t in total]


def test_two_level_strings_equal_a_hand_built_bag():
    # The case of examples/guides/manual_regression_forest.py: raw strings, and
    # each hand-built tree numbers them in its own first-seen order.
    x, y = data()
    x = [[a, "left" if b == "a" else "right", c] for a, b, c in x]
    forest = ModelForest(kind="bagging", n_estimators=12).fit(x, y, dtypes=DTYPES)
    total = [0.0] * len(x)
    for tree in hand_bag(forest, x, y):
        total = [t + p for t, p in zip(total, tree.predict(x))]
    assert forest.predict(x) == pytest.approx([t / 12 for t in total], rel=1e-12)


def test_classification_equals_a_hand_built_bag():
    x, y = data()
    x = coded(x)
    labels = classes(y, ["no", "yes"])
    forest = ModelForest(n_estimators=9, task="classification").fit(
        x, labels, dtypes=DTYPES
    )
    trees = list(hand_bag(forest, x, labels, task="classification"))
    proba = [tree.predict_proba(x) for tree in trees]
    total = [0.0] * len(x)
    for member in proba:
        total = [t + p for t, p in zip(total, member)]
    assert forest.predict_proba(x) == [t / 9 for t in total]
    votes = [sum(p >= 0.5 for p in row) for row in zip(*proba)]
    assert forest.predict(x) == ["yes" if v >= 5 else "no" for v in votes]
    assert forest.classes_ == ["no", "yes"]
    assert set(forest.oob_score()) == {"log_loss", "accuracy", "rows"}


def test_multiclass_keeps_every_class_when_a_bag_misses_one():
    x, y = data()
    labels = classes(y, ["lo", "mid", "hi"])
    labels[5] = "once"
    forest = ModelForest(kind="bagging", n_estimators=8, task="classification").fit(
        x, labels, dtypes=DTYPES
    )
    assert any(5 not in rows for rows in forest.sample_indices)
    proba = forest.predict_proba(x)
    assert all(len(row) == 4 and sum(row) == pytest.approx(1) for row in proba)
    assert set(forest.predict(x)) <= set(labels)


def test_bootstrap_repeats_rows_and_oob_means_never_drawn():
    x, y = data()
    forest = ModelForest(n_estimators=6).fit(x, y, dtypes=DTYPES)
    assert all(len(r) == len(x) > len(set(r)) for r in forest.sample_indices)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oob = forest.oob_predictions()
        score = forest.oob_score()
    preds = [m.predict(x) for m in forest.members]
    for row, value in enumerate(oob):
        left_out = [
            p[row] for p, s in zip(preds, forest.sample_indices) if row not in s
        ]
        if left_out:
            assert value == pytest.approx(sum(left_out) / len(left_out), rel=1e-12)
        else:
            assert value is None
    scored = [(v, t) for v, t in zip(oob, y) if v is not None]
    rmse = (sum((v - t) ** 2 for v, t in scored) / len(scored)) ** 0.5
    assert score["rows"] == len(scored)
    assert score["rmse"] == pytest.approx(rmse, rel=1e-12)


def test_thread_count_and_round_trip_change_nothing(tmp_path):
    x, y = data()
    one, four = (
        ModelForest(n_estimators=8, random_state=3, n_jobs=n).fit(x, y, dtypes=DTYPES)
        for n in (1, 4)
    )
    assert one.predict(x) == four.predict(x)
    assert one.member_seeds == four.member_seeds
    assert one.sample_indices == four.sample_indices
    path = tmp_path / "forest.json"
    one.save(path)
    for loaded in (
        ModelForest.load(path),
        ModelForest.from_json(one.to_json()),
        pickle.loads(pickle.dumps(one)),
    ):
        assert loaded.predict(x) == one.predict(x)
        assert loaded.sample_indices == one.sample_indices
        assert loaded.oob_score() == one.oob_score()
        assert loaded.to_json() == one.to_json()


def test_one_warning_per_call_and_predictions_are_not_clipped():
    x = [[i / 10, "a", 0.0] for i in range(100)]
    y = [3 * row[0] for row in x]
    forest = ModelForest(n_estimators=5, max_depth=1, max_features="all").fit(
        x, y, dtypes=DTYPES
    )
    far = [[500.0, "a", 0.0], [-500.0, "a", 0.0]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        preds = forest.predict(far)
    [warning] = [w for w in caught if w.category is LeafExtrapolationWarning]
    text = str(warning.message)
    assert "2 of 2 rows" in text and "(5 of 5 members)" in text
    assert "member " in text and "row " in text and "Column 'x0'" in text
    assert preds[0] > max(y) and preds[1] < min(y)


def test_missing_values_are_kept_and_inputs_untouched():
    x, y = data()
    for row in x[::7]:
        row[0] = None
    before = [list(row) for row in x]
    forest = ModelForest(n_estimators=4).fit(x, y, dtypes=DTYPES)
    assert x == before
    assert len(forest.predict([[None, None, None]])) == 1


def test_members_are_full_model_trees():
    x, y = data()
    forest = ModelForest(n_estimators=4, gain="mob", monotone=[1, 0, 0]).fit(
        x, y, dtypes=DTYPES
    )
    member = forest.members[0]
    assert "gain: Mob" in forest.summary()
    assert member.extract_rules()
    assert "ModelTree Summary" in member.summary()
    assert len(forest.apply(x)[0]) == 4
    with pytest.raises(ValueError, match="training rows"):
        member.predict_adjusted(x)
    assert sum(v for _, v in forest.feature_importances()) == pytest.approx(1)


def test_importances_sum_to_one_when_only_some_members_split():
    x = [[float(i)] for i in range(20)]
    y = [0.0] * 19 + [50.0]
    forest = ModelForest(n_estimators=20, max_depth=1, min_rows=1, leaf="mean", prune="none").fit(x, y)
    split = sum(m.n_leaves() > 1 for m in forest.members)
    assert 0 < split < 20
    assert sum(v for _, v in forest.feature_importances()) == pytest.approx(1)


def test_report_has_every_section_and_names_the_rule():
    x, y = data()
    text = (
        ModelForest(kind="bagging", n_estimators=3).fit(x, y, dtypes=DTYPES).summary()
    )
    for part in ("OBJECTIVE", "LEARNER", "CONTROLLER", "DIAGNOSTICS"):
        assert part in text
    assert "uniform mean of 3 independent bagged model trees" in text
    assert "OOB error is not unbiased" in text


@pytest.mark.parametrize(
    "options, message",
    [
        ({"kind": "boost"}, "kind must be"),
        ({"kind": "bagging", "max_features": "sqrt"}, "max_features"),
        ({"kind": "rf", "col_sample": 0.5}, "max_features"),
        ({"kind": "rf", "max_features": 9}, "max_features"),
        ({"max_samples": 1.5}, "max_samples"),
        ({"n_estimators": 0}, "n_estimators"),
        ({"honesty": True}, "bootstrap"),
        ({"leaf_family": "survival"}, "not supported"),
    ],
)
def test_invalid_requests(options, message):
    x, y = data(60)
    with pytest.raises(ValueError, match=message):
        ModelForest(**options).fit(x, y, dtypes=DTYPES)


def test_default_kind_is_bagging():
    assert ModelForest().config()["kind"] == "bagging"


def test_unfitted_and_no_oob():
    x, y = data(60)
    with pytest.raises(ValueError, match="not fitted"):
        ModelForest().predict(x)
    with pytest.raises(ValueError, match="seed"):
        ModelForest(seed=1)
    full = ModelForest(n_estimators=2, bootstrap=False).fit(x, y, dtypes=DTYPES)
    with pytest.raises(ValueError, match="out-of-bag"):
        full.oob_score()
    with pytest.raises(ValueError, match="classification"):
        full.predict_proba(x)


def test_a_loaded_forest_keeps_its_options_and_can_be_refitted():
    x, y = data()
    labels = classes(y, ["no", "yes"])
    for target, options in ((y, {}), (labels, {"task": "classification"})):
        forest = ModelForest(n_estimators=4, **options).fit(x, target, dtypes=DTYPES)
        loaded = ModelForest.from_json(forest.to_json())
        assert loaded.config() == forest.config()
        again = loaded.fit(x, target, dtypes=DTYPES)
        assert again.predict(x) == forest.predict(x)
