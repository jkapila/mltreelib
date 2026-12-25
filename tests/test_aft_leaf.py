"""AFT leaves are censored maximum likelihood fits, as R's survreg."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from mltreelib import LeafFallbackWarning, ModelForest, ModelStump, ModelTree

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "aft_survreg.json").read_text())["cases"]
DISTS = ["weibull", "lognormal", "loglogistic"]


def _model(tree):
    """The AFT model stored in a one-leaf tree."""

    def find(node):
        if isinstance(node, dict):
            if "censored_fit" in node:
                return node
            node = list(node.values())
        if isinstance(node, list):
            return next((m for m in map(find, node) if m is not None), None)
        return None

    model = find(json.loads(tree.to_json()))
    cols, coef = model["cols"], [float(c) for c in model["coef"]]
    return float(model["intercept"]), dict(zip(cols, coef)), float(model["scale"])


def _data(n=300, seed=0, censor=0.3):
    rng = np.random.default_rng(seed)
    x = rng.normal(3, 1, (n, 2))
    time = np.exp(0.5 + 0.4 * x[:, 0] - 0.2 * x[:, 1] + rng.normal(0, 0.4, n))
    event = (rng.random(n) >= censor).astype(float)
    return x, time, event


def _fit(x, time, event, weight=None, **kwargs):
    kwargs.setdefault("l2", 0.0)
    tree = ModelTree(max_depth=0, leaf_family="aft", **kwargs)
    tree.fit(x.tolist(), time.tolist(), event=event.tolist(), sample_weight=weight)
    return tree


def _params(tree):
    intercept, coef, scale = _model(tree)
    return np.array([intercept, *(coef[k] for k in sorted(coef)), scale])


@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("name", ["veteran", "pbc", "gbsg"])
def test_matches_survreg(name, dist):
    case = REFERENCE[name]
    x, time, event = (np.array(case[k]) for k in ("x", "time", "event"))
    tree = _fit(x, time, event, weight=case["weight"], aft_dist=dist)
    want = case["fits"][dist]
    got = _params(tree)
    np.testing.assert_allclose(
        got, [want["intercept"], *want["coef"], want["scale"]], rtol=1e-6
    )


def test_censoring_changes_the_fit():
    x, time, event = _data(censor=0.5)
    assert np.all(_params(_fit(x, time, np.ones(300))) != _params(_fit(x, time, event)))


@pytest.mark.parametrize("dist", DISTS)
def test_units_row_order_and_weights(dist):
    x, time, event = _data(n=150)
    base = _params(_fit(x, time, event, aft_dist=dist))
    order = np.random.default_rng(1).permutation(150)
    shuffled = _fit(x[order], time[order], event[order], aft_dist=dist)
    np.testing.assert_allclose(_params(shuffled), base, rtol=1e-9)
    days = _params(_fit(x, time * 365, event, aft_dist=dist))
    np.testing.assert_allclose(days, base + [np.log(365), 0, 0, 0], rtol=1e-8)
    scaled = _params(_fit(x * [1e6, 1e-5], time, event, aft_dist=dist))
    np.testing.assert_allclose(scaled * [1, 1e6, 1e-5, 1], base, rtol=1e-8)
    weight = 1 + np.arange(150) % 3
    weighted = _fit(x, time, event, weight=weight.tolist(), aft_dist=dist)
    repeated = _fit(
        np.repeat(x, weight, axis=0),
        np.repeat(time, weight),
        np.repeat(event, weight),
        aft_dist=dist,
    )
    np.testing.assert_allclose(_params(weighted), _params(repeated), rtol=1e-8)


def test_response_is_the_models_median():
    x, time, event = _data()
    tree = _fit(x, time, event)
    query = [[2.0, 3.0], [4.0, 1.0]]
    median = tree.predict(query)
    assert median[0] != median[1]
    for row, value in zip(query, median):
        survival = tree.predict([row], kind="survival", times=[value])
        assert np.ravel(survival)[0] == pytest.approx(0.5, rel=1e-12)


def test_missing_training_values_are_not_read_as_zero():
    x, time, event = _data()
    gaps = x.copy()
    gaps[::10, 0] = np.nan
    keep = np.arange(300) % 10 != 0
    np.testing.assert_allclose(
        _params(_fit(gaps, time, event)),
        _params(_fit(x[keep], time[keep], event[keep])),
        rtol=1e-9,
    )


def test_mean_leaf_has_no_predictors_to_miss():
    x, time, event = _data()
    tree = _fit(x, time, event, leaf="mean")
    a, b = tree.predict([[None, None], [1.0, 1.0]], kind="survival", times=[2.0, 5.0])
    assert a == b


@pytest.mark.parametrize(
    "time, event, reason",
    [
        (None, 0.0, "no events"),
        ("exact", 1.0, "scale went to zero"),
    ],
)
def test_a_leaf_without_a_fit_keeps_its_kaplan_meier_curve(time, event, reason):
    x, t, _ = _data(n=50)
    if time == "exact":
        t = np.exp(x[:, 0])
    events = np.full(50, event)
    with pytest.warns(LeafFallbackWarning, match="Kaplan-Meier curve"):
        tree = _fit(x, t, events)
    assert reason in tree.leaves()[0]["constant_reason"]
    km = ModelTree(max_depth=0, leaf_family="survival")
    km.fit(x.tolist(), t.tolist(), event=events.tolist())
    query = dict(kind="survival", times=[2.0, 10.0])
    assert tree.predict(x[:3].tolist(), **query) == km.predict(x[:3].tolist(), **query)


@pytest.mark.parametrize(
    "setting",
    [
        dict(l1=1.0),
        dict(leaf="mars"),
        dict(leaf="knn"),
        dict(leaf_na_policy="indicator"),
        dict(leaf_monotone=[1, 0]),
        dict(shrinkage=1.0),
        dict(groups={"x": [0, 1]}, group_l2=1.0),
        dict(leaf_solver="lbfgs"),
        dict(non_negative=True),
    ],
)
def test_settings_that_cannot_be_honoured_are_refused(setting):
    x, time, event = _data(n=40)
    with pytest.raises(ValueError, match="not currently implemented"):
        _fit(x, time, event, **setting)


@pytest.mark.parametrize("dist", DISTS)
def test_retrain_takes_the_distribution(dist):
    x, time, event = _data()
    tree = ModelTree(max_depth=0, leaf_family="survival")
    tree.fit(x.tolist(), time.tolist(), event=event.tolist())
    tree.retrain(
        x.tolist(),
        (time.tolist(), event.tolist()),
        leaf_family="aft",
        leaf="linear",
        aft_dist=dist,
        l2=0.0,
    )
    np.testing.assert_allclose(
        _params(tree), _params(_fit(x, time, event, aft_dist=dist)), rtol=1e-9
    )
    assert tree.config()["aft_dist"] == dist


def test_retrain_refuses_a_distribution_for_other_leaves():
    x, time, event = _data()
    tree = _fit(x, time, event)
    with pytest.raises(ValueError, match="aft_dist applies only"):
        tree.retrain(x.tolist(), time.tolist(), leaf_family="gaussian", aft_dist="weibull")


def test_stump_uses_the_same_fit_and_forests_refuse_survival():
    x, time, event = _data()
    stump = ModelStump(leaf_family="aft")
    stump.fit(x.tolist(), time.tolist(), event=event.tolist())
    assert np.isfinite(stump.predict(x[:5].tolist())).all()
    forest = ModelForest(leaf_family="aft")
    with pytest.raises(ValueError, match="not supported"):
        forest.fit(x.tolist(), (time.tolist(), event.tolist()))


def test_models_saved_by_0_4_22_predict_as_before():
    saved = json.loads((FIXTURES / "survival_snapshots_0422.json").read_text())
    query, times = saved["query"], saved["times"]
    for case in saved["cases"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ModelTree.from_json(json.dumps(case["snapshot"]))
            assert tree.predict(query) == pytest.approx(case["response"], rel=1e-12)
            assert tree.predict(query, kind="risk") == pytest.approx(
                case["risk"], rel=1e-12
            )
            for kind in ("survival", "hazard"):
                got = tree.predict(query, kind=kind, times=times)
                np.testing.assert_allclose(got, case[kind], rtol=1e-12)
