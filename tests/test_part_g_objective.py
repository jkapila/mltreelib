"""Sum-form penalties on the columns supplied by the caller."""

import math

import pytest
from mltreelib import ModelTree


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_irls_raw_l1_uses_given_columns(family):
    x = [[-2.0], [2.0]] * 20
    y = ([-1.0, 7.0] if family == "gaussian" else [1.0, 9.0]) * 20
    tree = ModelTree(max_depth=0, leaf="linear", leaf_family=family,
                     solver="irls", standardize=False, l1=8.0, l2=0.0)
    tree.fit(x, y)
    expected = 1.95 if family == "gaussian" else math.log(8.9 / 1.1) / 4.0
    assert tree.leaves()[0]["coef"][0] == pytest.approx(expected, abs=1e-7)
