import math

import pytest
from mltreelib import ModelTree


@pytest.mark.parametrize("solver", ["irls", "lbfgs", "shade", "cmaes", "nes", "ga"])
@pytest.mark.parametrize("controls", [{"groups": {"x": [0]}}, {"group_l2": 1.0}])
def test_non_ccd_rejects_group_controls(solver, controls):
    with pytest.raises(ValueError, match='solver="ccd"' if 'groups' in controls else r'group_l2 > 0 requires groups'):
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
    with pytest.raises(ValueError, match='solver="ccd"' if 'groups' in controls else r'group_l2 > 0 requires groups'):
        tree.retrain(
            x,
            y,
            mode=mode,
            control=LeafControl(leaf="linear", solver="irls", **controls),
        )
    assert tree.predict(x) == before


@pytest.mark.parametrize("member", [0, 2, 99])
def test_invalid_group_members_raise_without_mutating_retrain(member):
    from mltreelib import LeafControl
    x = [[float(i)] for i in range(20)]
    y = [2.0 * i + 0.25 for i in range(20)]
    controls = {"groups": {"x": [member]}, "group_l2": 1.0}
    with pytest.raises(ValueError, match="Intercept|out of range"):
        ModelTree(leaf="linear", solver="ccd", max_depth=0, **controls).fit(x, y)
    model = ModelTree(leaf="linear", max_depth=0)
    model.fit(x, y)
    before = model.predict(x)
    with pytest.raises(ValueError, match="Intercept|out of range"):
        model.retrain(x, y, control=LeafControl(leaf="linear", solver="ccd", **controls))
    assert model.predict(x) == before


def test_group_members_must_fit_the_selected_leaf_design():
    from mltreelib import LeafControl

    x = [[float(i), float(i % 3)] for i in range(20)]
    y = [2.0 * i + 0.25 for i in range(20)]
    tree = ModelTree(leaf="linear", max_depth=0)
    tree.fit(x, y)
    with pytest.raises(ValueError, match="out of range"):
        tree.retrain(x, y, control=LeafControl(
            leaf="linear", solver="ccd", leaf_features=[1],
            groups={"x": [1]}, group_l2=1.0,
        ))


def test_groups_follow_columns_in_drop_fallback():
    x = [
        [None if i >= 60 else float(i % 7), float(i % 11), float((i * 7) % 13)]
        for i in range(100)
    ]
    y = [3.0 * row[1] + 2.0 * row[2] for row in x]
    tree = ModelTree(
        leaf="linear", solver="ccd", max_depth=0, min_rows=5, l2=0.0,
        groups={"g": [1, 2]}, group_l2=1e6,
    )
    tree.fit(x, y)
    fallback = tree.leaves()[0]["na_fallback"]
    assert fallback is not None
    assert fallback["cols"] == ["x1", "x2"]
    assert fallback["coef"][0] == 0.0
    rows = [(row[2], target) for row, target in zip(x, y) if row[0] is None]
    mean_x = sum(value for value, _ in rows) / len(rows)
    mean_y = sum(target for _, target in rows) / len(rows)
    slope = sum((value - mean_x) * (target - mean_y) for value, target in rows) / sum(
        (value - mean_x) ** 2 for value, _ in rows
    )
    assert fallback["coef"][1] == pytest.approx(slope, rel=1e-6)
    assert all(math.isfinite(value) for value in tree.predict(x))


def test_groups_follow_columns_when_a_leaf_feature_is_all_missing():
    x = [
        [None if i < 200 else float(i % 7), float(i // 200),
         float(i % 11), float(i % 13)]
        for i in range(400)
    ]
    y = [100.0 * row[1] + 2.0 * row[2] + 3.0 * row[3] for row in x]
    tree = ModelTree(
        leaf="linear", solver="ccd", max_depth=1, min_rows=20, l2=0.0,
        groups={"g": [1, 4]}, group_l2=1e6,
    )
    tree.fit(x, y)
    leaf = next(leaf for leaf in tree.leaves() if leaf["cols"] == ["x1", "x2", "x3"])
    assert abs(leaf["coef"][1]) > 1.0
    assert leaf["coef"][2] == 0.0
    assert all(math.isfinite(value) for value in tree.predict(x))


def test_groups_follow_columns_in_path_leaves():
    x = [[float(i // 20), float(i % 20), float((i * 7) % 13)] for i in range(100)]
    y = [10.0 * row[1] for row in x]
    tree = ModelTree(
        leaf="linear", solver="ccd", leaf_cols="path", max_depth=1,
        min_rows=5, prune="none", l2=0.0, groups={"g": [1, 2]}, group_l2=1e6,
    )
    tree.fit(x, y)
    assert tree.root_split()["col"] == "x1"
    for leaf in tree.leaves():
        assert leaf["cols"] == ["x1"]
        assert leaf["coef"] == [0.0]
    assert all(math.isfinite(value) for value in tree.predict(x))


def test_group_members_accept_column_names_and_resolve_at_fit():
    x = [[float(i), float(i % 3)] for i in range(20)]
    y = [2.0 * row[0] + 0.5 * row[1] + 0.25 for row in x]
    model = ModelTree(
        leaf="linear",
        solver="ccd",
        max_depth=0,
        l2=0.0,
        groups={"signal": ["age", "segment"]},
        group_l2=0.1,
    )
    model.fit(x, y, col_names=["age", "segment"])
    assert model.predict(x) == pytest.approx(y, abs=0.2)


def test_named_group_member_must_exist_in_col_names():
    with pytest.raises(ValueError, match="column 'missing' not found in col_names"):
        ModelTree(
            leaf="linear",
            solver="ccd",
            max_depth=0,
            groups={"signal": ["missing"]},
            group_l2=0.1,
        ).fit([[1.0], [2.0]], [1.0, 2.0], col_names=["age"])


def test_named_groups_follow_column_reordering_like_index_groups():
    rows = [[float(i), float(i % 3)] for i in range(30)]
    target = [1.5 * row[0] - 0.75 * row[1] + 2.0 for row in rows]
    named = ModelTree(
        leaf="linear", solver="ccd", max_depth=0, l2=0.0,
        groups={"signal": ["age", "segment"]}, group_l2=0.2,
    )
    indexed = ModelTree(
        leaf="linear", solver="ccd", max_depth=0, l2=0.0,
        groups={"signal": [1, 2]}, group_l2=0.2,
    )
    named.fit([[row[1], row[0]] for row in rows], target,
              col_names=["segment", "age"])
    indexed.fit([[row[1], row[0]] for row in rows], target,
                 col_names=["segment", "age"])
    assert named.predict([[row[1], row[0]] for row in rows]) == pytest.approx(
        indexed.predict([[row[1], row[0]] for row in rows])
    )


def test_named_and_index_group_overlap_is_rejected():
    with pytest.raises(ValueError, match="Overlapping coefficient groups"):
        ModelTree(
            leaf="linear", solver="ccd", max_depth=0,
            groups={"by_name": ["age"], "by_index": [1]}, group_l2=0.2,
        ).fit([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0],
              col_names=["age", "income"])


def test_named_group_snapshot_roundtrip_preserves_predictions():
    x = [[float(i), float(i % 2)] for i in range(20)]
    y = [2.0 * row[0] + row[1] for row in x]
    model = ModelTree(
        leaf="linear", solver="ccd", max_depth=0, l2=0.0,
        groups={"signal": ["age", "flag"]}, group_l2=0.1,
    )
    model.fit(x, y, col_names=["age", "flag"])
    restored = ModelTree.from_json(model.to_json())
    assert restored.predict(x) == pytest.approx(model.predict(x))
