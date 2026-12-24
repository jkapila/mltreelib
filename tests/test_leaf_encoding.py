"""Linear leaves read a categorical column through contrasts, not level codes."""

import itertools
import random
import warnings

import pytest
from mltreelib import LeafControl, ModelForest, ModelStump, ModelTree

COLOURS = {"red": 10.0, "green": 20.0, "blue": 60.0}


def _colours(order=tuple(COLOURS), **params):
    rows = [[c] for c in order for _ in range(2)]
    y = [COLOURS[c] for [c] in rows]
    model = ModelTree(max_depth=0, l2=0.0, min_rows=1, **params)
    return model.fit(rows, y, dtypes=["categorical"], col_names=["colour"])


@pytest.mark.parametrize("order", itertools.permutations(COLOURS))
def test_a_linear_leaf_recovers_every_level_in_any_row_order(order):
    model = _colours(order)
    assert model.predict([[c] for c in COLOURS]) == pytest.approx([10, 20, 60])


def test_coefficients_are_named_contrasts_against_the_baseline():
    model = _colours()
    [leaf] = model.leaves()
    # All levels are equally common: the first by name is the baseline.
    assert leaf["baselines"] == ["colour=blue"]
    assert leaf["cols"] == ["colour[green]", "colour[red]"]
    assert leaf["intercept"] == pytest.approx(60)
    assert leaf["coef"] == pytest.approx([-40, -50])
    text = model.summary()
    assert "colour[red]" in text and "baseline colour=blue" in text
    assert model.config()["leaf_encoding"] == "contrast"


@pytest.mark.parametrize("cell", ["pink", None])
def test_an_unseen_or_missing_level_is_not_scored_as_the_baseline(cell):
    assert _colours().predict([[cell]]) == pytest.approx([30])


def _groups():
    r = random.Random(3)
    x, y = [], []
    for name, size, effect in (("a", 30, 0.0), ("b", 20, 1.2), ("c", 14, -0.8)):
        for _ in range(size):
            v = round(r.uniform(-2, 2), 3)
            eta = 0.5 + 0.6 * v + effect
            x.append([v, name])
            y.append(eta)
    return x, y


# statsmodels 0.14 (OLS / GLM) on the design [1, x, c == "b", c == "c"].
REFERENCE = {
    "gaussian": (
        [0.6097119429245852, 0.540027662241006, 1.1171343391903203, -0.6865941439915484],
        [0.07964892553364092, 0.052034051842475976, 0.12546434894563585, 0.13771429213073313],
        [0.8797257740450881, 1.9968601132354085, 0.19313163005353978],
    ),
    "binomial": (
        [0.3074665992667791, 0.3154454171092672, 1.9656956529748317, -0.40019452076136836],
        [0.38493055197556464, 0.27094923808593685, 0.8536009849872642, 0.6631731587416297],
        [0.614244499893343, 0.9191523197990912, 0.5162429792025466],
    ),
    "poisson": (
        [0.595298644186296, 0.37376860335714973, 0.6538961389324676, -1.0488206762167507],
        [0.13895740917928945, 0.09425878365814476, 0.18090902166190134, 0.3259078520976779],
        [2.1862395027768624, 4.204179227834566, 0.7659505018288146],
    ),
}


def _reference_targets():
    """The targets the reference fits used (see the constants above)."""
    np = pytest.importorskip("numpy")
    r = random.Random(3)
    x, y = [], {name: [] for name in REFERENCE}
    for name, size, effect in (("a", 30, 0.0), ("b", 20, 1.2), ("c", 14, -0.8)):
        for _ in range(size):
            v = round(r.uniform(-2, 2), 3)
            eta = 0.5 + 0.6 * v + effect
            y["gaussian"].append(round(eta + r.gauss(0, 0.4), 3))
            y["binomial"].append(int(r.random() < 1 / (1 + np.exp(-eta))))
            y["poisson"].append(int(np.random.RandomState(len(x)).poisson(np.exp(eta * 0.7))))
            x.append([v, name])
    return x, y


@pytest.mark.parametrize("family", REFERENCE)
def test_contrast_leaves_match_reference_fits(family):
    x, y = _reference_targets()
    coef, se, predicted = REFERENCE[family]
    model = ModelTree(max_depth=0, leaf_family=family, l2=0.0)
    model.fit(x, y[family], dtypes=["numeric", "categorical"])
    [leaf] = model.leaves()
    assert leaf["cols"] == ["x0", "x1[b]", "x1[c]"]
    assert [leaf["intercept"], *leaf["coef"]] == pytest.approx(coef, rel=1e-6)
    query = [[0.5, "a"], [0.5, "b"], [0.5, "c"]]
    if family == "binomial":
        got = [p if isinstance(p, float) else p[1] for p in model.predict_proba(query)]
    else:
        got = model.predict(query)
    assert got == pytest.approx(predicted, rel=1e-6)
    shown = model.summary()
    for name, error in zip(["(Intercept)", "x0", "x1[b]", "x1[c]"], se):
        [line] = [row for row in shown.splitlines() if row.startswith(name + " ")]
        assert float(line.split()[2]) == pytest.approx(error, abs=5e-5)


@pytest.mark.parametrize("encoding", ["contrast", "one_hot", "sum", "target", "m_estimate", "count"])
def test_every_encoding_survives_a_save_and_load(encoding, tmp_path):
    x, y = _groups()
    model = ModelTree(max_depth=1, leaf_encoding=encoding)
    model.fit(x, y, dtypes=["numeric", "categorical"])
    path = tmp_path / "model.json"
    model.save(path)
    restored = ModelTree.load(path)
    query = x + [[0.0, "unseen"], [0.0, None]]
    assert restored.predict(query) == model.predict(query)
    assert restored.config()["leaf_encoding"] == encoding


def test_target_built_columns_report_no_inference():
    x, y = _groups()
    model = ModelTree(max_depth=0, leaf_encoding="target", l2=0.0)
    model.fit(x, y, dtypes=["numeric", "categorical"])
    text = model.summary()
    [row] = [line for line in text.splitlines() if line.startswith("x1~target")]
    assert "NaN" in row
    assert "no valid standard error" in text


@pytest.mark.parametrize(
    "params, message",
    [
        ({"leaf_encoding": "binary"}, "expected one of: contrast, one_hot"),
        ({"leaf_encoding": "one_hot", "l2": 0.0}, "not identified"),
        ({"leaf_encoding": "woe"}, "binary target"),
        ({"leaf_encoding": "target", "leaf_family": "softmax"}, "0/1 target"),
        ({"leaf_monotone": [0, 1]}, "no order"),
        ({"non_negative": True}, "baseline"),
    ],
)
def test_settings_that_do_not_fit_categorical_columns_raise(params, message):
    x, y = _groups()
    if params.get("leaf_family") == "softmax":
        y = [int(v > 0) + int(v > 1) for v in y]
    with pytest.raises(ValueError, match=message):
        ModelTree(**params).fit(x, y, dtypes=["numeric", "categorical"])


def test_the_parameter_reaches_every_surface():
    x, y = _groups()
    dtypes = ["numeric", "categorical"]
    assert LeafControl().leaf_encoding == "contrast"
    control = ModelTree(max_depth=0, control=LeafControl(leaf_encoding="sum"))
    stump = ModelStump(leaf_encoding="sum").fit(x, y, dtypes=dtypes)
    forest = ModelForest(n_estimators=2, leaf_encoding="sum").fit(x, y, dtypes=dtypes)
    assert control.config()["leaf_encoding"] == "sum"
    assert "Categorical encoding: sum" in stump.summary()
    assert forest.members[0].config()["leaf_encoding"] == "sum"
    tree = ModelTree(max_depth=0).fit(x, y, dtypes=dtypes)
    tree.retrain(x, y, leaf_encoding="sum")
    assert "Categorical encoding: sum" in tree.summary()


def test_levels_past_the_cap_pool_with_a_warning():
    r = random.Random(0)
    x = [[f"level{i % 60:02d}"] for i in range(600)]
    y = [r.gauss(0, 1) for _ in x]
    with pytest.warns(UserWarning, match="more than 50 levels"):
        model = ModelTree(max_depth=0).fit(x, y, dtypes=["categorical"], col_names=["shop"])
    [leaf] = model.leaves()
    assert "shop[other]" in leaf["cols"] and len(leaf["cols"]) == 49
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ModelTree(max_depth=0).fit(x[:40], y[:40], dtypes=["categorical"])


def test_printed_splits_name_the_levels():
    model = ModelTree(max_depth=1, min_rows=1, leaf="mean")
    model.fit([["red"], ["red"], ["blue"], ["blue"]], [1.0, 1.0, 5.0, 5.0], dtypes=["categorical"])
    text = model.summary()
    assert "in {red}" in text or "in {blue}" in text


def test_mars_leaf_names_the_categorical_columns_it_does_not_use(tmp_path):
    rows = [[float(i % 10), ["red", "green", "blue"][i % 3]] for i in range(60)]
    y = [float(i % 10 + i % 3) for i in range(60)]
    model = ModelTree(leaf="mars", max_depth=0)
    with pytest.warns(UserWarning, match="colour are not currently implemented for mars"):
        model.fit(rows, y, dtypes=["numeric", "categorical"], col_names=["size", "colour"])
    assert "colour are not currently implemented for mars" in model.summary()
    assert model.predict([[1.0, "red"]]) == model.predict([[1.0, None]])
    only = ModelTree(leaf="mars", max_depth=0)
    with pytest.warns(UserWarning):
        only.fit([[r[1]] for r in rows], y, dtypes=["categorical"])
    assert only.predict([["red"]])[0] == pytest.approx(sum(y) / len(y))
    model.save(str(tmp_path / "m.bin"))
    assert ModelTree.load(str(tmp_path / "m.bin")).predict(rows) == model.predict(rows)
