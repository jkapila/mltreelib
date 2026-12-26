"""ModelStump is exactly a depth-0 ModelTree with growth options refused."""

import re
from random import Random

import pytest
from mltreelib import GrowthControl, LeafControl, ModelStump, ModelTree

RNG = Random(7)
X = [[RNG.uniform(0, 5), RNG.uniform(0, 5)] for _ in range(80)]
LINEAR = [3 * a - 2 * b + RNG.gauss(0, 0.5) for a, b in X]
BINARY = [int(a + RNG.gauss(0, 1) > 2.5) for a, _ in X]


def _choices(option):
    with pytest.raises(ValueError) as error:
        ModelTree(max_depth=0, **{option: "not-a-choice"}).fit(X, LINEAR)
    return re.findall(r"'([a-z_]+)'", str(error.value).split("got")[0])


CLASSIFIERS = ("ordinal_logit", "ordinal_probit", "lda", "rda", "naive_bayes")


def _case(leaf, family):
    if family in ("binomial", "probit") or leaf in ("prob", "odds", "log_odds", *CLASSIFIERS):
        return {"task": "classification"}, BINARY, {}
    if family == "softmax":
        return {"task": "classification"}, [int(a) % 3 for a, _ in X], {}
    if family in ("poisson", "tweedie"):
        return {}, [float(int(a + b)) for a, b in X], {}
    if family == "gamma":
        return {}, [1.0 + a + b for a, b in X], {}
    if family == "tobit":
        return {}, [max(0.0, v) for v in LINEAR], {}
    if family == "survival":
        return (
            {},
            [0.1 + a for a, _ in X],
            {"event": [i % 4 != 0 for i in range(len(X))]},
        )
    return {}, LINEAR, {}


LEAVES = _choices("leaf")
FAMILIES = _choices("leaf_family")
CASES = [(leaf, None) for leaf in LEAVES] + [("linear", family) for family in FAMILIES]


def test_catalogue_was_read():
    assert {"linear", "mean", "prob", *CLASSIFIERS} <= set(LEAVES)
    assert {"gaussian", "binomial", "survival"} <= set(FAMILIES)


@pytest.mark.parametrize(("leaf", "family"), CASES)
def test_matches_depth_zero_tree(leaf, family):
    options, y, fit_options = _case(leaf, family)
    options["leaf"] = leaf
    if family:
        options["leaf_family"] = family
    stump = ModelStump(**options).fit(X, y, **fit_options)
    tree = ModelTree(max_depth=0, **options).fit(X, y, **fit_options)
    assert stump.predict(X) == tree.predict(X)
    assert stump.leaves() == tree.leaves()
    assert stump.report().to_dict() == tree.report().to_dict()
    assert stump.config() == tree.config()
    assert stump.summary() == tree.summary().replace(
        "ModelTree Summary", "ModelStump Summary"
    )


@pytest.mark.parametrize(
    "options",
    [
        {"max_depth": 2},
        {"min_rows": 5},
        {"gain": "mob"},
        {"prune": "none"},
        {"preset": "fast"},
    ],
)
def test_growth_options_raise(options):
    with pytest.raises(ValueError, match="Use ModelTree"):
        ModelStump(**options)


def test_growth_controls_raise():
    with pytest.raises(ValueError, match="Use ModelTree"):
        ModelStump(growth_control=GrowthControl(min_rows=5))
    with pytest.raises(TypeError, match="GrowthControl"):
        ModelStump(control=GrowthControl(min_rows=5))
    with pytest.raises(ValueError, match="extratrees"):
        ModelStump().fit(X, LINEAR, extratrees=True)


def test_leaf_control_is_accepted():
    stump = ModelStump(control=LeafControl(leaf="linear", l2=0.0)).fit(X, LINEAR)
    tree = ModelTree(max_depth=0, control=LeafControl(leaf="linear", l2=0.0)).fit(
        X, LINEAR
    )
    assert stump.predict(X) == tree.predict(X)


def test_fit_and_retrain_return_self():
    stump = ModelStump()
    assert stump.fit(X, LINEAR) is stump
    assert stump.retrain(X, LINEAR) is stump


def test_small_data_fits():
    stump = ModelStump(leaf="linear", l2=0.0).fit(
        [[1.0], [2.0], [3.0]], [3.0, 5.0, 7.0]
    )
    assert stump.predict([[4.0]])[0] == pytest.approx(9.0)


def test_missing_weights_and_categorical_match_tree():
    rows = [
        [a if i % 7 else None, "red" if i % 2 else "blue"] for i, (a, _) in enumerate(X)
    ]
    weights = [1.0 + (i % 3) for i in range(len(X))]
    options = {"dtypes": ["numeric", "categorical"], "w": weights}
    stump = ModelStump().fit(rows, LINEAR, **options)
    tree = ModelTree(max_depth=0).fit(rows, LINEAR, **options)
    assert stump.predict(rows) == tree.predict(rows)


def test_save_and_load(tmp_path):
    stump = ModelStump(
        leaf="linear", leaf_family="binomial", task="classification"
    ).fit(X, BINARY)
    path = tmp_path / "stump.json"
    stump.save(path)
    for loaded in (
        ModelStump.load(path),
        ModelStump.from_json(stump.to_json()),
        ModelStump.from_bytes(stump.to_bytes()),
    ):
        assert isinstance(loaded, ModelStump)
        assert loaded.predict_proba(X) == stump.predict_proba(X)
    assert isinstance(ModelTree.load(path), ModelTree)


def test_tree_snapshot_with_splits_is_refused():
    tree = ModelTree(max_depth=2, min_rows=10).fit(X, LINEAR)
    with pytest.raises(ValueError, match="with splits"):
        ModelStump.from_json(tree.to_json())


def test_repr_and_summary_name_the_class():
    stump = ModelStump(leaf="linear").fit(X, LINEAR, col_names=["a", "b"])
    assert repr(stump) == "ModelStump(leaf='linear', leaf_family='gaussian')"
    assert "ModelStump Summary" in stump.summary()


def test_split_methods_are_not_offered():
    for name in ("shapley", "break_down", "splits", "extract_rules", "to_dot"):
        assert not hasattr(ModelStump, name)
