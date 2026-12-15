"""Tests for Spec 27 Phase 1: Cardinality-Adaptive Binned Splits in Python layer."""

import pytest
from mltreelib import GrowthControl, ModelTree


@pytest.mark.parametrize("max_bins", [0, 1])
def test_max_bins_rejects_values_below_two(max_bins):
    with pytest.raises(ValueError, match="max_bins must be >= 2"):
        GrowthControl(max_bins=max_bins)
    with pytest.raises(ValueError, match="max_bins must be >= 2"):
        ModelTree(max_bins=max_bins)
    with pytest.raises(ValueError, match="max_bins must be >= 2"):
        ModelTree(growth_control={"max_bins": max_bins})


def test_growth_control_accepts_max_bins_and_min_bin_rows():
    gc = GrowthControl(max_bins=64, min_bin_rows=2, split_eval="histogram")
    assert gc.max_bins == 64
    assert gc.min_bin_rows == 2
    assert gc.split_eval == "histogram"

    tree = ModelTree(growth_control=gc, max_depth=2, min_rows=5, leaf="mean")
    assert tree.params["max_bins"] == 64
    assert tree.params["min_bin_rows"] == 2
    assert tree.params["split_eval"] == "histogram"


def test_flat_kwargs_accept_max_bins_and_min_bin_rows():
    tree = ModelTree(max_bins=128, min_bin_rows=5, split_eval="histogram")
    assert tree.params["max_bins"] == 128
    assert tree.params["min_bin_rows"] == 5
    assert tree.params["split_eval"] == "histogram"
    assert tree.params["max_bins"] == 128


@pytest.mark.parametrize(
    "gain", ["sse", "friedman_mse", "sdr", "absolute_error", "huber", "deviance"]
)
@pytest.mark.parametrize("missing", [False, True])
def test_binned_and_fast_equivalence_on_discrete_data(gain, missing):
    X = [[None if missing and i % 7 == 0 else float(i % 5)] for i in range(100)]
    y = [2.0 + 10.0 * (i % 5 >= 2) + (i % 3) * 0.1 for i in range(100)]
    common = {
        "gain": gain, "leaf": "mean", "max_depth": 2, "min_rows": 5,
        "split_precision": None, "max_bins": 8,
    }
    fast = ModelTree(split_eval="fast", **common)
    fast.fit(X, y)
    hist = ModelTree(split_eval="histogram", **common)
    hist.fit(X, y)
    assert fast.n_leaves() > 1
    assert "histogram" in hist.params["scan_paths"]
    fast_splits, hist_splits = fast.splits(), hist.splits()
    assert len(fast_splits) == len(hist_splits)
    for raw, binned in zip(fast_splits, hist_splits):
        for field in ("col", "threshold", "missing_left"):
            assert raw[field] == binned[field]
        assert raw["gain"] == pytest.approx(binned["gain"], rel=1e-12, abs=0.0)
    assert fast.predict(X) == pytest.approx(hist.predict(X), rel=1e-12, abs=0.0)


def test_histogram_keeps_categorical_partition_search():
    X = [["a"], ["a"], ["b"], ["b"], ["c"], ["c"], [None]]
    y = [0.0, 0.0, 10.0, 10.0, 20.0, 20.0, 10.0]
    common = {"gain": "sse", "leaf": "mean", "max_depth": 1, "min_rows": 1}
    fast = ModelTree(split_eval="fast", **common)
    fast.fit(X, y, dtypes=["categorical"])
    hist = ModelTree(split_eval="histogram", **common)
    hist.fit(X, y, dtypes=["categorical"])
    assert fast.splits() == hist.splits()
    assert fast.predict(X) == pytest.approx(hist.predict(X))
    assert hist.params["retained_split_paths"] == ["categorical_partition"]


def test_scan_diagnostics_report_rejected_histogram_candidates_and_realized_bins():
    X = [[float(i)] for i in range(40)]
    y = [float(i % 2) for i in range(40)]
    tree = ModelTree(
        split_eval="histogram",
        max_bins=8,
        min_bin_rows=5,
        min_gain=1e12,
        max_depth=1,
        min_rows=4,
        leaf="mean",
    )
    tree.fit(X, y)
    assert tree.splits() == []
    assert tree.params["retained_split_paths"] == []
    assert tree.params["scan_paths"] == ["histogram"]
    assert tree.params["realized_bin_counts"] == [8]


def test_scan_diagnostics_report_categorical_and_raw_fallbacks():
    X = [["a"], ["b"], ["c"], ["a"], ["b"], ["c"]]
    y = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    categorical = ModelTree(
        split_eval="histogram", min_gain=1e12, max_depth=1, min_rows=1, leaf="mean"
    )
    categorical.fit(X, y, dtypes=["categorical"])
    assert categorical.params["scan_paths"] == ["categorical_partition"]
    assert categorical.params["realized_bin_counts"] == [0]

    raw = ModelTree(
        split_eval="histogram", gain="energy_distance", min_gain=1e12, max_depth=1, min_rows=1
    )
    raw.fit([[float(i)] for i in range(6)], y)
    assert raw.params["scan_paths"] == ["raw"]
    assert raw.params["realized_bin_counts"] == [0]
