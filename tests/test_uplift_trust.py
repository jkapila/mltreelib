"""Spec 43: an uplift tree splits on a difference in effect and says how sure it is."""

import json
import random
import warnings
from pathlib import Path

import pytest
from mltreelib import LeafControl, ModelTree, UpliftWarning

FIXTURES = Path(__file__).parent / "fixtures"
NAMES = ["age", "channel", "spend"]
DTYPES = ["numeric", "categorical", "numeric"]


def trial(n=2000, high=1.0, low=-1.0, seed=0, assign=lambda row: 0.5):
    """Effect ``high`` for age <= 0.5 and ``low`` above; spend drives the outcome only."""
    r = random.Random(seed)
    x = [[r.random(), r.choice(["web", "phone", "shop"]), r.random()] for _ in range(n)]
    t = [int(r.random() < assign(row)) for row in x]
    y = [
        2 * row[2] + (high if row[0] <= 0.5 else low) * ti + r.gauss(0, 1)
        for row, ti in zip(x, t)
    ]
    return x, y, t


def fit(x, y, t, **options):
    weights = options.pop("sample_weight", None)
    propensity = options.pop("propensity", None)
    tree = ModelTree(gain="causal", **options)
    return tree.fit(
        x,
        (y, t),
        col_names=NAMES,
        dtypes=DTYPES,
        sample_weight=weights,
        propensity=propensity,
    )


def messages(x, y, t, **options):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        tree = fit(x, y, t, **options)
    return tree, [str(w.message) for w in seen if issubclass(w.category, UpliftWarning)]


def cuts(tree):
    return [
        (s["col"], round(s["threshold"], 9), s["missing_left"]) for s in tree.splits()
    ]


def test_causal_defaults_are_shown_and_explicit_settings_win():
    shown = ModelTree(gain="causal").config()
    assert (shown["split_test"], shown["prune"], shown["leaf"], shown["honesty"]) == (
        "effect",
        "none",
        "mean",
        False,
    )
    assert (shown["min_arm_rows"], shown["min_arm_events"], shown["correction"]) == (
        20,
        5,
        "none",
    )
    mine = ModelTree(
        gain="causal",
        split_test="none",
        prune="cp",
        leaf="linear",
        min_arm_rows=3,
        min_arm_events=0,
    )
    got = mine.config()
    assert (
        got["split_test"],
        got["prune"],
        got["leaf"],
        got["min_arm_rows"],
        got["min_arm_events"],
    ) == (
        "none",
        "cp",
        "linear",
        3,
        0,
    )
    x, y, t = trial(400)
    assert (
        ModelTree(leaf="linear", control=LeafControl(leaf="linear")).config()[
            "split_test"
        ]
        == "none"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ModelTree(gain="causal").fit(
            x, (y, t), dtypes=DTYPES, control=LeafControl(leaf="linear")
        )
    assert tree.config()["leaf"] == "linear"
    assert "min_arm_rows" not in ModelTree().config()


def test_split_needs_a_difference_in_effect_not_in_outcome():
    # spend moves the outcome strongly and no column changes the effect.
    tree, seen = messages(*trial(high=1.0, low=1.0))
    assert tree.n_leaves() == 1
    assert any(
        "no reliable difference in effect was found" in m and "Overall effect" in m
        for m in seen
    )
    # +1 and -1 cancel in the mean outcome; the effect test finds them.
    tree, seen = messages(*trial())
    assert [c[0] for c in cuts(tree)] == ["age"] and abs(cuts(tree)[0][1] - 0.5) < 0.02
    assert not seen


def test_noiseless_effects_still_split():
    x = [[i / 100, "a", 0.0] for i in range(100)] * 2
    t = [0] * 100 + [1] * 100
    y = [ti * (2.0 if row[0] < 0.5 else 5.0) for row, ti in zip(x, t)]
    tree = fit(x, y, t, max_depth=1)
    assert sorted(set(tree.predict([x[0], x[99]], kind="uplift"))) == [2.0, 5.0]


def test_row_order_category_names_and_outcome_units_do_not_change_splits():
    x, y, t = trial()
    y = [v + (1.5 if row[1] == "web" else 0.0) * ti for v, row, ti in zip(y, x, t)]
    base = fit(x, y, t)
    assert base.n_leaves() > 2
    order = list(range(len(x)))
    random.Random(3).shuffle(order)
    shuffled = fit([x[i] for i in order], [y[i] for i in order], [t[i] for i in order])
    names = {"web": "z", "phone": "a", "shop": "m"}
    renamed = [[a, names[c], s] for a, c, s in x]
    assert cuts(shuffled) == cuts(base)
    assert shuffled.predict(x, kind="uplift") == pytest.approx(
        base.predict(x, kind="uplift"), rel=1e-9
    )
    assert fit(renamed, y, t).predict(renamed, kind="uplift") == pytest.approx(
        base.predict(x, kind="uplift")
    )
    scaled = fit(x, [1000 * v + 7 for v in y], t)
    assert cuts(scaled) == cuts(base)


def test_every_leaf_keeps_the_floors_and_inputs_are_not_modified():
    x, y, t = trial(600)
    x[3][0] = None
    x[4][2] = float("nan")
    before = (repr(x), list(y), list(t))
    tree = fit(x, y, t)
    assert (repr(x), list(y), list(t)) == before
    assert all(
        leaf["n_treated"] >= 20 and leaf["n_control"] >= 20 for leaf in tree.leaves()
    )
    assert fit(x, y, t).predict(x, kind="uplift") == tree.predict(x, kind="uplift")


def test_interval_only_for_honest_leaves():
    x, y, t = trial()
    adaptive = fit(x, y, t)
    for leaf in adaptive.leaves():
        assert leaf["effect_se"] > 0 and leaf["effect_ci"] is None
    assert "no interval" in str(adaptive) and "honesty=True gives one" in str(adaptive)
    assert (
        "standard error=" in adaptive.summary()
        and "95% interval [" not in adaptive.summary()
    )
    honest = fit(x, y, t, honesty=True)
    for leaf in honest.leaves():
        low, high = leaf["effect_ci"]
        assert low < leaf["effect"] < high
        # Student t, not the normal 1.96.
        assert (high - low) / 2 / leaf["effect_se"] > 1.96
    assert "95% interval [" in honest.summary() and "did not choose the splits" in str(
        honest
    )


def test_standard_error_is_welch_and_says_so_with_weights():
    t = [0, 1] * 50
    y = [float(i % 7) * (3 if ti else 1) for i, ti in enumerate(t)]
    x = [[0.0, "a", 0.0] for _ in t]
    arms = [[v for v, ti in zip(y, t) if ti == arm] for arm in (1, 0)]
    var = [
        sum((v - sum(a) / len(a)) ** 2 for v in a) / (len(a) - 1) / len(a) for a in arms
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = fit(x, y, t)
        weighted = fit(x, y, t, sample_weight=[1.0 + (i % 3) for i in range(100)])
    assert tree.leaves()[0]["effect_se"] == pytest.approx(sum(var) ** 0.5)
    assert "unequal variances (Welch)" in str(tree)
    assert "weighted sandwich" in str(weighted)


@pytest.mark.parametrize("split_test", ["chow", "mob", "ctree"])
def test_tests_of_the_outcome_are_refused(split_test):
    x, y, t = trial(200)
    with pytest.raises(
        ValueError, match="not currently implemented.*split_test='effect'"
    ):
        fit(x, y, t, split_test=split_test)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"bonferroni": True}, "already corrects"),
        ({"correction": "doubly_robust", "leaf": "linear"}, "use leaf='mean'"),
        ({"correction": "ipw"}, "doubly_robust"),
        (
            {"correction": "doubly_robust", "overlap_limits": (0.9, 0.1)},
            "overlap_limits",
        ),
        ({"propensity": [0.5]}, "one probability"),
    ],
)
def test_bad_uplift_options_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        fit(*trial(200), **options)


def test_uplift_options_need_causal_and_both_arms():
    x, y, t = trial(200)
    with pytest.raises(ValueError, match="needs gain='causal'"):
        ModelTree(split_test="effect").fit(x, y, dtypes=DTYPES)
    with pytest.raises(ValueError, match="both treated and control"):
        fit(x, y, [1] * 200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = fit(x, y, t)
    with pytest.raises(ValueError, match="not currently implemented for causal trees"):
        tree.retrain(x, (y, t))


def test_thin_leaves_and_non_random_treatment_warn_once_each():
    x, y, t = trial(40)
    _, seen = messages(x, [int(v > 1) for v in y], t, min_arm_rows=1, min_arm_events=0)
    assert sum("too few rows to trust the effect" in m for m in seen) == 1
    x, y, t = trial(high=1.0, low=1.0, assign=lambda row: 0.2 + 0.6 * row[2])
    _, seen = messages(x, y, t)
    related = [m for m in seen if "treatment is related to" in m]
    assert (
        len(related) == 1
        and "spend" in related[0]
        and "correction='doubly_robust'" in related[0]
    )
    assert "confounded" not in " ".join(seen)


def test_correction_removes_the_bias_and_reports_rows_left_out():
    x, y, t = trial(
        4000,
        high=1.0,
        low=1.0,
        assign=lambda row: 0.02 if row[2] < 0.05 else 0.2 + 0.6 * row[2],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = fit(x, y, t, max_depth=0)
    fixed, seen = messages(
        x, y, t, max_depth=0, correction="doubly_robust", overlap_limits=(0.25, 0.75)
    )
    assert plain.leaves()[0]["effect"] > 1.25
    assert abs(fixed.leaves()[0]["effect"] - 1.0) < 0.15
    left_out = [m for m in seen if "left out of the effect estimate" in m]
    assert (
        len(left_out) == 1
        and "of 4000 rows" in left_out[0]
        and "remaining rows" in left_out[0]
    )
    assert not any("treatment is related" in m for m in seen)
    leaf = fixed.leaves()[0]
    assert leaf["n_treated"] + leaf["n_control"] < 4000 == leaf["n"]
    assert (
        "doubly robust" in str(fixed)
        and fixed.config()["correction"] == "doubly_robust"
    )
    again, _ = messages(
        x, y, t, max_depth=0, correction="doubly_robust", overlap_limits=(0.25, 0.75)
    )
    assert again.predict(x[:5], kind="uplift") == fixed.predict(x[:5], kind="uplift")


def test_passed_probabilities_are_used():
    x, y, t = trial(4000, high=1.0, low=1.0, assign=lambda row: 0.2 + 0.6 * row[2])
    p = [0.2 + 0.6 * row[2] for row in x]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = fit(x, y, t, max_depth=0, propensity=p)
    assert tree.config()["correction"] == "doubly_robust"
    assert abs(tree.leaves()[0]["effect"] - 1.0) < 0.1


@pytest.mark.parametrize("index", [0, 1, 2])
def test_snapshots_saved_before_keep_their_settings_and_predictions(index):
    data = json.loads((FIXTURES / "causal_snapshots_519c006.json").read_text())
    old = data["models"][index]
    tree = ModelTree.from_json(json.dumps(old["snapshot"]))
    assert tree.predict(data["query"], kind="uplift") == pytest.approx(
        old["uplift"], rel=1e-12
    )
    assert tree.predict(data["query"]) == pytest.approx(old["response"], rel=1e-12)
    assert tree.config()["split_test"] in ("none", "chow")
    again = ModelTree.from_json(tree.to_json())
    assert again.predict(data["query"], kind="uplift") == tree.predict(
        data["query"], kind="uplift"
    )


def test_non_causal_fits_predict_as_before():
    r = random.Random(1)
    x = [
        [
            r.random(),
            r.random(),
            r.choice("abcde"),
            r.gauss(0, 1),
            r.choice([None, 1.0, 2.0, 3.0]),
        ]
        for _ in range(1500)
    ]
    dtypes = ["numeric", "numeric", "categorical", "numeric", "numeric"]
    y = [3 * v[0] + (v[2] in "ab") * 2 + v[1] * v[3] + r.gauss(0, 0.5) for v in x]
    binary = [int(v > 2.5) for v in y]
    counts = [min(2, max(0, int(v))) for v in y]
    weights = [r.choice([1.0, 2.0, 0.5]) for _ in x]
    missing = [None if i % 97 == 0 else v for i, v in enumerate(y)]
    configs = {
        "default": ({}, y, {}),
        "mean": ({"leaf": "mean"}, y, {}),
        "linear": ({"leaf": "linear", "max_depth": 3}, y, {}),
        "mars": ({"leaf": "mars", "max_depth": 2}, y, {}),
        "chow": ({"split_test": "chow"}, y, {}),
        "mob": ({"split_test": "mob", "max_depth": 3}, y, {}),
        "ctree": ({"split_test": "ctree", "max_depth": 3}, y, {}),
        "honest": ({"honesty": True}, y, {}),
        "weights": ({}, y, {"sample_weight": weights}),
        "ymiss": ({}, missing, {}),
        "binary": ({"task": "classification"}, binary, {}),
        "softmax": ({"task": "classification"}, counts, {}),
        "poisson": ({"leaf_family": "poisson", "max_depth": 3}, counts, {}),
        "extra": ({"extratrees": True}, y, {}),
    }
    before = json.loads((FIXTURES / "noncausal_predictions_519c006.json").read_text())
    for name, (options, target, fit_options) in configs.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ModelTree(**options).fit(x, target, dtypes=dtypes, **fit_options)
        got = tree.predict(x[:40])
        flat = [v for row in got for v in (row if isinstance(row, list) else [row])]
        want = [
            v for row in before[name] for v in (row if isinstance(row, list) else [row])
        ]
        assert flat == pytest.approx(want, rel=1e-9), name


def test_one_leaf_tree_does_not_blame_a_split():
    x = [[float(i % 10)] for i in range(400)]
    treated = [i // 10 % 2 for i in range(400)]
    outcome = [float(i % 3) for i in range(400)]
    tree = ModelTree(gain="causal").fit(x, (outcome, treated))
    assert tree.n_leaves() == 1
    assert "chose the split" not in str(tree)
    assert "no interval" in str(tree)
