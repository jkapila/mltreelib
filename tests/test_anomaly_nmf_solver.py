"""NMF solver options pass through the anomaly facade."""

import json

import pytest
from mltreelib import AnomalyModel, ComponentModel


@pytest.mark.parametrize("solver", ["hals", "als", "mu"])
def test_anomaly_nmf_matches_component_and_roundtrips(solver, tmp_path):
    x = [[1.0 + i / 10.0, 0.5 + (i % 5) / 3.0, 2.0 + i / 20.0] for i in range(30)]
    model = AnomalyModel(kind="nmf", n_components=2, seed=17, solver=solver)
    model.fit(x)
    component = ComponentModel(kind="nmf", n_components=2, seed=17, solver=solver).fit(x)
    assert model.score_samples(x) == pytest.approx(component.score_samples(x), abs=1e-10)
    assert model.config()["solver"] == solver
    assert f"solver='{solver}'" in repr(model)
    path = tmp_path / "anomaly.json"
    model.save(path)
    for restored in [AnomalyModel.from_json(model.to_json()), AnomalyModel.from_bytes(model.to_bytes()), AnomalyModel.load(path)]:
        assert restored.config()["solver"] == solver
        assert restored.score_samples(x) == pytest.approx(model.score_samples(x), abs=1e-10)


def test_invalid_solver_matches_component_error_and_wrong_kind_raises():
    x = [[1.0, 2.0], [2.0, 1.0], [3.0, 2.0]]
    with pytest.raises(ValueError) as reference:
        ComponentModel(kind="nmf", solver="wrong").fit(x)
    with pytest.raises(ValueError) as actual:
        AnomalyModel(kind="nmf", solver="wrong").fit(x)
    assert str(actual.value) == str(reference.value)
    with pytest.raises(ValueError, match="solver.*nmf"):
        AnomalyModel(kind="pca", solver="mu")


def test_default_and_old_snapshot():
    x = [[1.0, 2.0], [2.0, 1.0], [3.0, 2.0]]
    model = AnomalyModel(kind="nmf", n_components=1).fit(x)
    assert model.config()["solver"] == "hals"
    old = json.loads(model.to_json())
    old["configuration"].pop("solver")
    restored = AnomalyModel.from_json(json.dumps(old))
    assert restored.config()["solver"] == "hals"
    assert restored.score_samples(x) == model.score_samples(x)


def test_none_solver_uses_component_default_and_is_allowed_for_other_kinds():
    x = [[1.0, 2.0], [2.0, 1.0], [3.0, 2.0]]
    default = AnomalyModel(kind="nmf", n_components=1).fit(x)
    explicit = AnomalyModel(kind="nmf", n_components=1, solver=None).fit(x)
    assert explicit.config()["solver"] == default.config()["solver"]
    assert explicit.score_samples(x) == default.score_samples(x)
    AnomalyModel(kind="pca", solver=None)
