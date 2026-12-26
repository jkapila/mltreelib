"""Every model, kind and leaf does one of three things with a categorical column.

It uses it (renaming the levels changes nothing and the colours come apart),
it warns and names the column it leaves out, or it refuses with a clear error.
The lists come from the library's own definitions, so a new entry fails here
until its rule is decided.

Renaming, not reordering rows: string levels are coded in name order, so only a
renaming that changes that order shows whether codes are read as numbers.
"""

import inspect
import random
import re
import warnings
from pathlib import Path

import mltreelib as M
import pytest
from mltreelib import ModelTree
from mltreelib.rules import _BASELINES

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "crates" / "mltreelib-core" / "src"
EFFECT = (10.0, 20.0, 60.0)
# Three namings whose sorted order differs; unequal counts, so no name-based tie.
NAMINGS = (("a", "b", "c"), ("c", "a", "b"), ("b", "c", "a"))
NOT_YET = "not currently implemented"


def _rows():
    r = random.Random(1)
    colours = [0] * 300 + [1] * 200 + [2] * 100
    r.shuffle(colours)
    sizes = [r.uniform(0, 10) for _ in colours]
    y = [3 * max(0.0, a - 5) + EFFECT[c] + r.gauss(0, 0.5) for a, c in zip(sizes, colours)]
    return sizes, colours, y


SIZES, COLOURS, Y = _rows()
YB = [int(random.Random(i).random() < (0.1, 0.9, 0.2)[c]) for i, c in enumerate(COLOURS)]
Y3 = [c if random.Random(1000 + i).random() < 0.9 else i % 3 for i, c in enumerate(COLOURS)]
COUNTS = [float(int(v / 5) + 1) for v in Y]
UNIT = [min(0.95, max(0.05, v / 80)) for v in Y]
EVENTS = [int(i % 4 != 0) for i in range(len(Y))]
DTYPES = ["numeric", "categorical"]
NAMES = ["size", "colour"]


def _x(naming):
    return [[a, naming[c]] for a, c in zip(SIZES, COLOURS)]


def _query(naming):
    return [[2.0, naming[c]] for c in range(3)]


def _rust_variants(path, name):
    body = re.search(rf"pub enum {name} \{{(.*?)\n\}}", (CORE / path).read_text(), re.DOTALL).group(1)  # ty: ignore[missing-union-attribute]
    return re.findall(r"^    ([A-Z]\w*)", body, re.MULTILINE)


def _snake(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


CLASSIFIERS = [_snake(v) for v in _rust_variants("leaf_classical.rs", "ClassifierKind")]
LEAVES = [_snake(v) for v in _rust_variants("leaf.rs", "LeafKind") if v != "Classifier"] + CLASSIFIERS
# Cure and spline are refused at fit; see test_survival_leaves.py.
FAMILIES = [
    f
    for f in (_snake(v) for v in _rust_variants("family.rs", "LeafFamily"))
    if f not in ("cure", "spline")
]
IGNORING_LEAVES = {"mars", "ordinal_logit", "ordinal_probit", "lda", "rda"}


def _predict_tree(naming, y, proba=False, fit=None, **params):
    model = ModelTree(**params).fit(_x(naming), y, dtypes=DTYPES, col_names=NAMES, **(fit or {}))
    q = _query(naming)
    return model.predict_proba(q) if proba else model.predict(q)


def _flat(values):
    return [v for row in values for v in (row if isinstance(row, list) else [row])]


def _same_under_renaming(run):
    first = _flat(run(NAMINGS[0]))
    for naming in NAMINGS[1:]:
        assert _flat(run(naming)) == pytest.approx(first, rel=1e-9, abs=1e-9)
    return run(NAMINGS[0])


@pytest.mark.parametrize("leaf", LEAVES)
def test_every_leaf_uses_or_warns(leaf):
    binary = leaf in ("prob", "odds", "log_odds", *CLASSIFIERS)
    params = {"leaf": leaf, "max_depth": 0}
    if leaf in ("mean", "median", "quantile", "expectile", "huber", "prob", "odds", "log_odds"):
        params["max_depth"] = 2  # a constant leaf reads categories through the splits
    if leaf in ("prob", "odds", "log_odds"):
        params["leaf_family"] = "binomial"
    y = YB if binary else Y
    if leaf in IGNORING_LEAVES:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _predict_tree(NAMINGS[0], y, binary and leaf != "mars", **params)
        messages = [str(w.message) for w in caught if "categorical" in str(w.message)]
        assert len(messages) == 1
        assert "colour" in messages[0] and NOT_YET in messages[0] and "split" in messages[0]
        return
    proba = leaf in CLASSIFIERS
    red, green, blue = _flat(_same_under_renaming(lambda n: _predict_tree(n, y, proba, **params)))
    if binary:
        assert green > red and green > blue
    else:
        assert blue > green > red


@pytest.mark.parametrize("family", FAMILIES)
def test_every_leaf_family_uses_the_column(family):
    y = {"binomial": YB, "probit": YB, "softmax": Y3, "beta": UNIT, "poisson": COUNTS,
         "gamma": COUNTS, "tweedie": COUNTS, "negative_binomial": COUNTS}.get(family, Y)
    params = {"leaf": "linear", "leaf_family": family, "max_depth": 0}
    if family in ("survival", "aft"):
        params["events"] = EVENTS
    if family == "survival":
        params["max_depth"] = 2  # the response is one value per leaf: categories act in splits
    proba = family in ("binomial", "probit", "softmax")
    out = _same_under_renaming(lambda n: _predict_tree(n, y, proba, **params))
    if family == "softmax":
        assert [row.index(max(row)) for row in out] == [0, 1, 2]
    elif proba:
        assert out[1] > out[0] and out[1] > out[2]
    else:
        assert len({round(float(v), 6) for v in _flat(out)}) > 1


@pytest.mark.parametrize("name", ["ModelForest", "ModelStump", "mob", "ctree"])
def test_tree_wrappers_and_gains_use_the_column(name):
    def run(naming):
        if name == "ModelForest":
            model = M.ModelForest(n_estimators=10)
        elif name == "ModelStump":
            model = M.ModelStump()
        else:
            model = ModelTree(leaf="mean", max_depth=4, gain=name)
        model.fit(_x(naming), Y, dtypes=DTYPES, col_names=NAMES)
        return model.predict(_query(naming))  # ty: ignore[missing-union-attribute]

    red, green, blue = _same_under_renaming(run)
    assert blue > green > red


@pytest.mark.parametrize("leaf", sorted(IGNORING_LEAVES))
def test_one_warning_per_fit_for_forests_and_retrain(leaf):
    y = Y if leaf == "mars" else YB
    x = _x(NAMINGS[0])
    tree = ModelTree(leaf=leaf, max_depth=2)
    fits = [
        lambda: M.ModelStump(leaf=leaf).fit(x, y, dtypes=DTYPES, col_names=NAMES),
        lambda: tree.fit(x, y, dtypes=DTYPES, col_names=NAMES),
        lambda: tree.retrain(x, y),
        lambda: M.ModelForest(n_estimators=5, leaf=leaf).fit(x, y, dtypes=DTYPES, col_names=NAMES),
    ]
    for fit in fits:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit()
        assert sum(NOT_YET in str(w.message) for w in caught) == 1


def _refuses(fit):
    with pytest.raises(ValueError, match=rf"categorical column '(colour|x1)' is {NOT_YET}"):
        fit()


def _text_and_declared(fit):
    """`fit(x, dtypes)` must refuse text, and integer codes declared categorical."""
    _refuses(lambda: fit(_x(NAMINGS[0]), None))
    _refuses(lambda: fit([[a, c] for a, c in zip(SIZES, COLOURS)], DTYPES))


ANOMALY = M.AnomalyModel._snapshot_engines
CLUSTER = M.ClusterModel._snapshot_engines
_COMPONENT_ARMS = re.findall(
    r'^            ("\w+"(?: \| "\w+")*) =>',
    (ROOT / "crates" / "mltreelib-py" / "src" / "component.rs").read_text(),
    re.MULTILINE,
)
COMPONENT = [kind for arm in _COMPONENT_ARMS for kind in re.findall(r'"(\w+)"', arm)]


def test_core_clustering_tree_refuses_categories_as_its_only_input():
    text = [[c] for c in "ab" * 30]
    _refuses(lambda: M.PredictiveClusteringTree().fit(text, col_names=["colour"]))
    _refuses(lambda: M.PredictiveClusteringTree().fit([[c] for c in (0, 1) * 30], col_names=["colour"], dtypes=["categorical"]))


@pytest.mark.parametrize("family", ["aft"])
def test_aft_leaf_uses_the_column_inside_the_leaf(family):
    out = _same_under_renaming(lambda n: ModelTree(leaf="linear", leaf_family=family, max_depth=0, events=EVENTS)
                               .fit(_x(n), Y, dtypes=DTYPES).predict(_query(n), kind="risk"))
    assert len({round(v, 6) for v in out}) == 3


@pytest.mark.parametrize("kind", ANOMALY)
def test_every_anomaly_kind_uses_or_refuses(kind):
    if kind in ("det", "density", "density_estimation"):
        def run(naming):
            model = M.AnomalyModel(kind=kind).fit(_x(naming), dtypes=DTYPES)
            return model.score_samples(_query(naming))

        red, _, blue = _same_under_renaming(run)
        assert blue > red  # the rarest colour is the most unusual
    elif kind in ("context", "sequence"):
        _refuses(lambda: M.AnomalyModel(kind=kind).fit(_x(NAMINGS[0]), col_names=NAMES))
    else:
        _text_and_declared(lambda x, d: M.AnomalyModel(kind=kind).fit(x, col_names=NAMES, dtypes=d))


@pytest.mark.parametrize("kind", CLUSTER)
def test_every_cluster_kind_uses_or_refuses(kind):
    if kind in ("pct", "predictive", "clus"):
        def run(naming):
            model = M.ClusterModel(kind=kind).fit(_x(naming), y=[[v] for v in Y], dtypes=DTYPES)
            inner = model._inner
            assert inner is not None
            return inner.predict_prototype(_query(naming))

        red, green, blue = _flat(_same_under_renaming(run))
        assert blue > green > red
        only = [[naming] for naming in ("a", "b") * 30]
        _refuses(lambda: M.ClusterModel(kind=kind).fit(only, col_names=["colour"]))
    else:
        _text_and_declared(lambda x, d: M.ClusterModel(kind=kind).fit(x, col_names=NAMES, dtypes=d))


def test_component_kinds_are_listed():
    assert {"pca", "truncated_svd", "whitening", "fastica", "nmf", "factor_analysis"} <= set(COMPONENT)


@pytest.mark.parametrize("kind", COMPONENT)
def test_every_component_kind_refuses(kind):
    _text_and_declared(lambda x, d: M.ComponentModel(kind=kind).fit(x, dtypes=d))


@pytest.mark.parametrize("kind", [M.RuleModel().kind, *_BASELINES])
def test_every_rule_kind_refuses(kind):
    _text_and_declared(lambda x, d: M.RuleModel(kind=kind).fit(x, YB, dtypes=d))


def _trie(naming):
    model = M.TrieKNN(task="regression")
    model.fit(_x(naming), Y, col_names=NAMES, dtypes=DTYPES)
    return model.predict(_query(naming))


USES = {"TrieKNN": _trie}
# Covered above through the kinds, or tree models.
COVERED = {
    "ModelTree", "ModelStump", "ModelForest", "AnomalyModel", "AnomalyTree", "ClusterModel",
    "ClusterTree", "ComponentModel", "RuleModel", "DensityEstimationTree",
    "PredictiveClusteringTree",
}
REFUSES = {
    "ExtendedIsolationTree": lambda x: M.ExtendedIsolationTree().fit(x, col_names=NAMES),
    "HalfSpaceTree": lambda x: M.HalfSpaceTree().fit(x),
    "RandomCutTree": lambda x: M.RandomCutTree().fit(x),
    "ActiveAnomalyTree": lambda x: M.ActiveAnomalyTree().fit(x),
    "ContextAnomalyTree": lambda x: M.ContextAnomalyTree().fit(x),
    "CLTree": lambda x: M.CLTree().fit(x, col_names=NAMES),
    "HDBSCAN": lambda x: M.HDBSCAN().fit(x),
    "UnsupervisedRandomForest": lambda x: M.UnsupervisedRandomForest().fit(x, 2),
    "MarsRegressor": lambda x: M.MarsRegressor().fit(x, Y),
    "GamRegressor": lambda x: M.GamRegressor().fit(x, Y),
}


def test_every_exported_model_has_a_rule():
    models = {
        name for name in M.__all__
        if inspect.isclass(getattr(M, name)) and hasattr(getattr(M, name), "fit")
        and not name.endswith(("Encoder", "Scaler", "Mapper"))  # they exist to encode
    }
    assert models == set(USES) | COVERED | set(REFUSES)


@pytest.mark.parametrize("name", sorted(REFUSES))
def test_model_classes_that_refuse(name):
    with pytest.raises(ValueError, match=rf"categorical column '.*' is {NOT_YET}"):
        REFUSES[name](_x(NAMINGS[0]))


@pytest.mark.parametrize("name", ["MarsRegressor", "GamRegressor"])
def test_regressors_refuse_declared_integer_categories(name):
    with pytest.raises(ValueError, match=rf"categorical column 'x1' is {NOT_YET}"):
        getattr(M, name)().fit([[a, c] for a, c in zip(SIZES, COLOURS)], Y, dtypes=DTYPES)


@pytest.mark.parametrize("name", sorted(USES))
def test_model_classes_that_use_categories(name):
    _same_under_renaming(USES[name])


def test_gritbot_reads_categories_as_groups():
    def run(naming):
        x = _x(naming) + [[500.0, naming[0]]]
        found = M.GritBot().scan(x, col_names=NAMES, dtypes=DTYPES)
        return sorted(str((f.get("row_idx"), f.get("row"), f.get("col_idx"), f.get("column"))) for f in found)

    first = run(NAMINGS[0])
    assert first
    assert all(run(naming) == first for naming in NAMINGS[1:])
