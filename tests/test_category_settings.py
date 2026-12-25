"""min_level_rows, cat_smooth and level names (behaviour a user can see)."""

import json
import pickle
import random
import warnings

import pytest
from cat_cases import FIXTURE, run
from mltreelib import GrowthControl, ModelForest, ModelStump, ModelTree, RuleModel

CAT = ["categorical"]


def fit(x, y, w=None, dtypes=CAT, **kw):
    kw = dict(dict(max_depth=1, min_rows=1, leaf="mean", prune="none"), **kw)
    return ModelTree(**kw).fit(x, y, w, dtypes=dtypes)


def rows(*groups):
    """(level, n_rows, target) groups as x, y."""
    x = [[level] for level, n, _ in groups for _ in range(n)]
    y = [target for _, n, target in groups for _ in range(n)]
    return x, y


def test_default_trees_are_those_of_the_earlier_release():
    old, new = json.loads(FIXTURE.read_text()), run()
    plain = [name for name in old if not name.startswith("target_mean")]
    assert {name: new[name] for name in plain} == {name: old[name] for name in plain}


def test_switching_both_off_gives_the_plain_target_mean():
    old = json.loads(FIXTURE.read_text())
    assert run({"min_level_rows": 0, "cat_smooth": 0.0}) == old


def test_smoothing_moves_a_rare_extreme_level_down_the_order():
    # node mean 130/41; m=0 scores a=10, b=6; m=10 scores a=3.79, b=5.06.
    x, y = rows(("a", 1, 10), ("b", 20, 6), ("c", 20, 0))
    first = dict(cat_order="target_mean", cat_search="single_vs_rest", min_level_rows=0)
    assert fit(x, y, cat_smooth=0, **first).splits()[0]["levels"] == ["a"]
    assert fit(x, y, cat_smooth=10, **first).splits()[0]["levels"] == ["b"]


def test_smoothing_uses_weights_and_the_rows_missing_the_level():
    # a leads while the node mean is above 4; rows missing the level pull it below.
    groups = (("a", 5, 8), ("b", 20, 6), ("c", 20, 3))
    kw = dict(cat_order="target_mean", cat_search="single_vs_rest", min_level_rows=0)
    assert fit(*rows(*groups), **kw).splits()[0]["levels"] == ["a"]
    x, y = rows(*groups, (None, 60, 3))
    assert fit(x, y, **kw).splits()[0]["levels"] == ["b"]
    w = [8.0 if row == ["a"] else 1.0 for row in x]
    assert fit(x, y, w, **kw).splits()[0]["levels"] == ["a"]


@pytest.mark.parametrize("search", ["cumulative", "single_vs_rest", "both"])
@pytest.mark.parametrize("order", ["frequency_desc", "target_mean", [0, 1, 2, 3]])
def test_a_rare_level_goes_right_and_still_counts_there(order, search):
    x, y = rows(("a", 3, 100), ("b", 20, 5), ("c", 20, 1), (None, 4, 2))
    tree = fit(x, y, cat_order=order, cat_search=search, min_level_rows=10)
    [split] = tree.splits()
    assert "a" not in split["levels"]
    left = [v for row, v in zip(x, y) if row[0] in split["levels"]]
    left += [v for row, v in zip(x, y) if row[0] is None and split["missing_left"]]
    right_mean = (sum(y) - sum(left)) / (len(y) - len(left))
    assert tree.predict([["a"]]) == pytest.approx([right_mean])


def test_all_eligible_against_the_rare_levels_is_a_candidate():
    x, y = rows(("a", 12, 0), ("b", 12, 0), ("z", 3, 50))
    tree = fit(x, y, min_level_rows=10)
    assert tree.splits()[0]["levels"] == ["a", "b"]
    assert tree.predict([["a"], ["z"]]) == [0.0, 50.0]


def test_rows_not_weight_make_a_level_eligible():
    x, y = rows(("a", 3, 100), ("b", 20, 5), ("c", 20, 1))
    w = [50.0 if row == ["a"] else 1.0 for row in x]
    assert "a" not in fit(x, y, w, min_level_rows=10).splits()[0]["levels"]
    assert fit(x, y, w).splits()[0]["levels"] == ["a"]


def test_no_eligible_level_means_no_split_in_that_column():
    x, y = rows(("a", 4, 0), ("b", 4, 9))
    assert fit(x, y, min_level_rows=5).splits() == []
    assert len(fit(x, y, min_level_rows=4).splits()) == 1


def test_the_minimum_is_ten_under_target_mean_unless_set():
    x, y = rows(("a", 9, 9), ("b", 9, 0))
    assert fit(x, y).splits()
    assert fit(x, y, cat_order="target_mean").splits() == []
    for off in (0, 1, 9):
        assert fit(x, y, cat_order="target_mean", min_level_rows=off).splits()


@pytest.mark.parametrize("name", ["classes", "causal", "survival", "generic", "family", "protected"])
def test_the_minimum_applies_to_every_scan(name):
    # z is rare and extreme, so without the minimum it is split off on the left.
    r = random.Random(1)
    x = [[r.choice("abc") if i % 40 else "z", r.randint(0, 1)] for i in range(400)]
    big = [30 if row[0] == "z" else "abc".index(row[0]) for row in x]
    lead = dict(cat_order=[3, 0, 1, 2])
    kw, y = {
        "classes": (dict(lead, task="classification"), [2 if row[0] == "z" else int(row[0] == "b") for row in x]),
        "causal": (dict(lead, gain="causal", treatments=[float(row[1]) for row in x],
                        min_arm_rows=1, min_arm_events=0),
                   [float(v * row[1]) for v, row in zip(big, x)]),
        "survival": (dict(gain="logrank", events=[1] * len(x)), [40.0 - v for v in big]),
        "generic": (dict(lead, gain="tweedie"), big),
        "family": (dict(lead, leaf="linear", leaf_family="poisson", gain="deviance",
                        split_eval="exhaustive"), big),
        "protected": (dict(lead, fairness_penalty=1e-6, protected_col=1),
                      [int(row[0] in "za") for row in x]),
    }[name]
    dtypes = ["categorical", "float"]
    # The causal scan orders by frequency, where only single_vs_rest can put z left.
    searches = ("single_vs_rest",) if name == "causal" else ("cumulative", "single_vs_rest", "both")
    for search in searches:
        options = dict(dtypes=dtypes, max_depth=3, min_rows=2, cat_search=search, **kw)
        for floor, expected in ((0, True), (15, False)):
            tree = fit(x, y, min_level_rows=floor, **options)
            levels = [s["levels"] for s in tree.splits() if s["col"] == "x0"]
            assert levels and any("z" in left for left in levels) is expected, (search, floor)


def test_row_order_renaming_and_target_shift_change_no_split():
    r = random.Random(2)
    x = [[r.choice("abcdefgh")] for _ in range(300)]
    y = [(ord(row[0]) * 5) % 11 + r.randint(0, 3) for row in x]
    kw = dict(max_depth=3, cat_order="target_mean", min_level_rows=20)
    base = fit(x, y, **kw)
    order = r.sample(range(300), 300)
    assert repr(fit([x[i] for i in order], [y[i] for i in order], **kw)) == repr(base)
    renamed = [["x" + row[0]] for row in x]
    assert repr(fit(renamed, y, **kw)).replace("x", "") == repr(base).replace("x", "")
    shifted = fit(x, [v + 1000 for v in y], **kw)
    assert [s["levels"] for s in shifted.splits()] == [s["levels"] for s in base.splits()]


@pytest.mark.parametrize("kw, y, kind", [
    (dict(task="classification"), [0, 1, 2] * 20, "more than two classes"),
    (dict(gain="entropy"), [0, 1, 2] * 20, "more than two classes"),
    (dict(gain="logrank", events=[1] * 60), [1.0, 2.0, 3.0] * 20, "survival targets"),
    (dict(gain="causal", treatments=[0.0, 1.0] * 30), [1.0, 2.0, 3.0] * 20, "causal targets"),
    ({}, [[1.0, 2.0]] * 60, "vector targets"),
])
def test_target_mean_refuses_targets_it_cannot_order(kw, y, kind):
    x = [["a"], ["b"]] * 30
    with pytest.raises(ValueError, match=f"not currently implemented for {kind}"):
        fit(x, y, cat_order="target_mean", **kw)
    fit(x, y, **kw)  # the default order is fine


def test_target_mean_takes_two_classes_and_ordered_classes():
    x = [["a"], ["b"]] * 30
    fit(x, ["no", "yes"] * 30, cat_order="target_mean", task="classification")
    xn = [[row[0], i % 7] for i, row in enumerate(x)]
    fit(xn, [0, 1, 2] * 20, dtypes=["categorical", "float"], cat_order="target_mean",
        leaf="ordinal_logit", task="classification")


def test_own_splitters_refuse_an_explicit_minimum():
    x, y = rows(("a", 20, 0), ("b", 20, 1))
    for gain in ("mob", "ctree"):
        with pytest.raises(ValueError, match="min_level_rows is not currently implemented"):
            fit(x, y, gain=gain, min_level_rows=5)


def test_bad_smoothing_is_refused_and_unused_smoothing_warns_once():
    x, y = rows(("a", 20, 0), ("b", 20, 1))
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cat_smooth"):
            fit(x, y, cat_smooth=bad)
    for model in (ModelTree(cat_smooth=3.0), ModelForest(n_estimators=3, cat_smooth=3.0)):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            model.fit(x, y, dtypes=CAT)
        assert sum("cat_smooth has no effect" in str(w.message) for w in seen) == 1
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="cat_smooth")
        ModelTree(cat_order="target_mean", cat_smooth=3.0).fit(x, y, dtypes=CAT)


def test_every_surface_carries_the_settings_and_the_same_defaults():
    names = ("min_level_rows", "cat_smooth")
    for config in (ModelTree().config(), ModelTree.core_defaults()):
        assert [config[n] for n in names] == [None, 10.0]
    control = GrowthControl(min_level_rows=7, cat_smooth=2.0)
    x, y = rows(("a", 20, 0), ("b", 20, 1))
    tree = fit(x, y, cat_order="target_mean", growth_control=control)
    forest = ModelForest(n_estimators=2, cat_order="target_mean", growth_control=control)
    forest.fit(x, y, dtypes=CAT)
    for model in (tree, ModelTree.from_json(tree.to_json()), pickle.loads(pickle.dumps(tree)),
                  *forest.members):
        assert [model.config()[n] for n in names] == [7, 2.0]
    with pytest.raises(ValueError, match="min_level_rows"):
        ModelStump(min_level_rows=3)


def test_an_older_snapshot_loads_and_predicts_as_before():
    x, y = rows(("a", 20, 0), ("b", 20, 1), ("c", 20, 5))
    tree = fit(x, y, cat_order="target_mean", cat_smooth=0, min_level_rows=0)
    data = json.loads(tree.to_json())

    def strip(node):
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k not in ("cat_smooth", "min_level_rows")}
        return [strip(v) for v in node] if isinstance(node, list) else node

    old = ModelTree.from_json(json.dumps(strip(data)))
    assert old.predict(x) == tree.predict(x)
    assert old.config()["min_level_rows"] is None and old.config()["cat_smooth"] == 0.0
    assert old.splits() == tree.splits()
    assert "min_level_rows" not in str(old.report()) and "min_level_rows" in str(tree.report())


ODD = ["red, dark", 'say "hi"', "[x]", " pad ", "{y}", "plain name", "it's"]


@pytest.mark.parametrize("levels", [ODD, [3, 7, 11, 12, 20, 25, 31], list("abcdefg")])
def test_rules_predict_as_the_tree_through_a_round_trip(levels):
    r = random.Random(4)
    x = [[levels[r.randrange(7)], r.randint(0, 9)] for _ in range(300)]
    y = [(levels.index(row[0]) * 3) % 7 + row[1] // 4 for row in x]
    tree = fit(x, y, dtypes=["categorical", "float"], max_depth=3, min_rows=5, leaf="linear")
    for model in (tree, ModelTree.from_json(tree.to_json()), pickle.loads(pickle.dumps(tree))):
        rules = model.extract_rules(simplify="none")
        assert rules.predict(x) == pytest.approx(tree.predict(x), rel=1e-12)
        assert str(rules) == str(tree.extract_rules(simplify="none"))


@pytest.mark.parametrize("levels", [["1", "2", "3"], ["red, dark", "blue", "green"]])
def test_a_rule_model_takes_level_names_through_its_round_trip(levels):
    x, y = rows((levels[2], 20, 0), (levels[0], 20, 9), (levels[1], 20, 4))
    tree = fit(x, y, max_depth=2)
    model = RuleModel("tree", simplify="none").fit(tree)
    for rules in (model, RuleModel.from_json(model.to_json())):
        assert rules.predict(x) == tree.predict(x)
        assert rules.rule_metrics(x, y)["rmse"] == 0.0


def test_names_appear_wherever_a_split_is_read():
    x, y = rows(("red, dark", 20, 0), ("blue", 20, 9))
    tree = fit(x, y, leaf="mean")
    [split] = tree.splits()
    name = split["levels"][0]
    shown = '"red, dark"' if name == "red, dark" else name
    assert tree.root_split()["levels"] == [name]
    assert set(split) == {"col", "threshold", "missing_left", "gain", "levels"}
    rules = tree.extract_rules(x, y, simplify="none")
    assert f"x0 in [{shown}]" in str(rules)
    assert any(f"x0 in [{shown}]" in c for r in rules.rules for c in r.conditions)
    assert f"x0 in {{{shown}}}" in repr(tree) and f"x0 in {{{shown}}}" in tree.summary()
    assert shown.replace('"', '\\"') in tree.to_dot()
    assert tree.split_paths() == [["x0"], ["x0"]]


@pytest.mark.parametrize("levels, shown", [([4, 8], ["4", "8"]), ([False, True], ["False", "True"])])
def test_numbers_and_booleans_keep_their_own_value(levels, shown):
    x, y = rows((levels[0], 20, 0), (levels[1], 20, 9))
    forest = ModelForest(n_estimators=2, max_depth=1, min_rows=1, leaf="mean", bootstrap=False)
    forest.fit(x, y, dtypes=CAT)
    for tree in (fit(x, y), *forest.members):
        [value] = tree.splits()[0]["levels"]
        assert value in levels and type(value) is type(levels[0])
        assert any(f"x0 in [{s}]" in str(tree.extract_rules()) for s in shown)
        assert any(f"x0 in {{{s}}}" in repr(tree) for s in shown)


@pytest.mark.parametrize("rule", ["mob", "ctree"])
@pytest.mark.parametrize("setting", ["gain", "split_test"])
def test_target_order_warns_where_it_is_not_used(setting, rule):
    x, y = rows(("a", 20, 0), ("b", 20, 1))
    with pytest.warns(UserWarning, match="target_mean.* has no effect"):
        ModelTree(**{setting: rule}, cat_order="target_mean").fit(x, y, dtypes=CAT)
