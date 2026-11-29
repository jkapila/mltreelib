"""Behavior checks for the real-sales replenishment example."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts/prescriptive_replenishment.py"
_SPEC = importlib.util.spec_from_file_location("replenishment_example", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
feasible_orders = _MODULE.feasible_orders
load_sales = _MODULE.load_sales
prepare_panel = _MODULE.prepare_panel
solve_joint_dual = _MODULE.solve_joint_dual


def test_retail_selection_and_prices_use_training_period_only():
    sales = pd.DataFrame({
        "day": pd.to_datetime(["2011-11-01", "2011-11-02", "2011-11-01", "2011-11-12", "2011-11-12"]),
        "StockCode": ["10000", "10000", "20000", "99999", "10000"],
        "Quantity": [5, 4, 2, 100000, 1],
        "UnitPrice": [2., 4., 1., 999., 999.],
        "Description": ["A", "A", "B", "Future winner", "A"],
    })
    _, skus, _, quantities, prices, _, split = prepare_panel(sales, n_skus=2)
    assert skus == ["10000", "20000"]
    np.testing.assert_array_equal(prices, [3., 1.])
    assert quantities[:split].sum() == 11
    assert quantities[split:].sum() == 1


def test_uniform_repair_respects_both_caps_and_nonnegativity():
    q = feasible_orders([10., -5., 20.], [2., 1., 1.], [1., 1., 3.], 15., 21.)
    assert np.all(q >= 0)
    assert np.dot(q, [2., 1., 1.]) <= 15. + 1e-12
    assert np.dot(q, [1., 1., 3.]) <= 21. + 1e-12
    np.testing.assert_array_equal(feasible_orders([2.], [1.], [1.], 0., 2.), [0.])


def test_discontinuous_quantiles_still_produce_feasible_orders():
    class StepQuantile:
        def quantile(self, x, tau):
            return [100. if tau > .5 else 2.]

    q, lam, mu = solve_joint_dual(
        np.array([8., 5.]), np.array([1., 1.]), np.array([2., 1.]),
        np.array([1., 3.]), 7., 8., [StepQuantile(), StepQuantile()], [[0.]],
    )
    assert lam >= 0 and mu >= 0
    assert np.all(q >= 0)
    assert np.dot(q, [2., 1.]) <= 7. + 1e-12
    assert np.dot(q, [1., 3.]) <= 8. + 1e-12


def test_retail_cache_rejects_changed_archive(tmp_path):
    archive = tmp_path / "retail.zip"
    archive.write_bytes(b"not the pinned dataset")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_sales(archive)
