"""Unlimited ModelTree growth and depth persistence."""

import json

import pytest
from mltreelib import GrowthControl, ModelTree


def fixture():
    x = [[float(i)] for i in range(600)]
    y = [float(2 ** (i // 30)) for i in range(600)]
    return x, y


@pytest.mark.parametrize("mode", ["flat", "control"])
def test_explicit_none_grows_past_six(mode):
    options = {"max_depth": None} if mode == "flat" else {
        "growth_control": GrowthControl(max_depth=None)
    }
    model = ModelTree(leaf="mean", min_rows=5, prune="none", **options)
    model.fit(*fixture())
    assert model.config()["max_depth"] is None
    assert max(map(len, model.split_paths())) > 6
    assert all(leaf["n"] >= 5 for leaf in model.leaves())
    assert json.loads(model.to_json())["model"]["params"]["max_depth"] is None
    for restored in [ModelTree.from_json(model.to_json()), ModelTree.from_bytes(model.to_bytes())]:
        assert restored.config()["max_depth"] is None
        assert restored.predict(fixture()[0]) == model.predict(fixture()[0])


def test_depth_defaults_presets_and_old_snapshot():
    assert GrowthControl().config() == {}
    assert GrowthControl(max_depth=None).config() == {"max_depth": None}
    assert ModelTree().config()["max_depth"] == 6
    for preset in ["accurate", "fast", "interpretable"]:
        assert ModelTree(max_depth=None, preset=preset).config()["max_depth"] is None
    model = ModelTree(max_depth=3, leaf="mean", min_rows=5, prune="none")
    model.fit(*fixture())
    old_snapshot = json.loads(model.to_json())
    assert old_snapshot["model"]["params"]["max_depth"] == 3
    restored = ModelTree.from_json(json.dumps(old_snapshot))
    assert restored.config()["max_depth"] == 3
    assert max(map(len, restored.split_paths())) <= 3
    zero = ModelTree(max_depth=0, leaf="mean")
    zero.fit(*fixture())
    assert zero.n_leaves() == 1
