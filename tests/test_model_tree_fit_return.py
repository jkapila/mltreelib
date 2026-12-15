"""ModelTree.fit returns the fitted model."""

from mltreelib import ModelTree


def test_fit_returns_self_with_standard_and_role_arguments():
    x = [[float(i)] for i in range(40)]
    y = [float(i + 1) for i in range(40)]
    model = ModelTree(max_depth=0)
    assert model.fit(x, y) is model
    survival = ModelTree(max_depth=0, leaf="mean", leaf_family="survival")
    assert survival.fit(x, y, event=[1.0] * len(y)) is survival
    causal = ModelTree(max_depth=0, leaf="mean")
    assert causal.fit(x, y, treatment=[float(i % 2) for i in range(len(y))]) is causal


def test_group_penalty_requires_groups():
    import pytest

    x = [[float(i)] for i in range(20)]
    y = [2.0 * row[0] + 1.0 for row in x]
    for solver in ["auto", "ccd", "irls"]:
        with pytest.raises(ValueError, match="group_l2 > 0 requires groups"):
            ModelTree(leaf="linear", solver=solver, group_l2=1.0).fit(x, y)
