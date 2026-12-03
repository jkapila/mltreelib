import pytest
from mltreelib import ModelTree


@pytest.mark.parametrize("solver", ["irls", "lbfgs", "shade", "cmaes", "nes", "ga"])
@pytest.mark.parametrize("controls", [{"groups": {"x": [0]}}, {"group_l2": 1.0}])
def test_non_ccd_rejects_group_controls(solver, controls):
    with pytest.raises(ValueError, match='solver="ccd"'):
        ModelTree(leaf="linear", leaf_solver=solver, max_depth=0, **controls).fit(
            [[float(i)] for i in range(12)], [float(i) + 0.25 for i in range(12)]
        )


def test_ccd_group_controls_and_unpenalized_irls_remain_supported():
    x = [[float(i)] for i in range(12)]
    y = [2.0 * i + 0.25 for i in range(12)]
    for solver, controls in [
        ("irls", {}),
        ("ccd", {"groups": {"x": [1]}, "group_l2": 0.1}),
    ]:
        model = ModelTree(
            leaf="linear", leaf_solver=solver, max_depth=0, l2=0.0, **controls
        )
        model.fit(x, y)
        predictions = model.predict(x)
        assert predictions == pytest.approx(y, abs=0.1)


@pytest.mark.parametrize("mode", ["internal", "external"])
@pytest.mark.parametrize("controls", [{"groups": {"x": [0]}}, {"group_l2": 1.0}])
def test_retrain_rejects_non_ccd_groups_without_changing_model(mode, controls):
    from mltreelib import LeafControl

    x = [[float(i)] for i in range(12)]
    y = [2.0 * i + 0.25 for i in range(12)]
    tree = ModelTree(leaf="linear", max_depth=0, l2=0.0)
    tree.fit(x, y)
    before = tree.predict(x)
    with pytest.raises(ValueError, match='solver="ccd"'):
        tree.retrain(
            x,
            y,
            mode=mode,
            control=LeafControl(leaf="linear", solver="irls", **controls),
        )
    assert tree.predict(x) == before
