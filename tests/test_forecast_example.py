"""Check that the forecasting example uses only prior-day outcomes."""

import importlib.util
from pathlib import Path
from runpy import run_path

past_sales_mean = run_path(str(Path(__file__).parents[1] / "examples/guides/timeseries_forecasting.py"))["past_sales_mean"]

_benchmark_spec = importlib.util.spec_from_file_location(
    "timeseries_additive_forecasting",
    Path(__file__).parents[1] / "benchmarks/suites/timeseries_additive_forecasting.py",
)
_benchmark = importlib.util.module_from_spec(_benchmark_spec)
_benchmark_spec.loader.exec_module(_benchmark)


def test_forecast_window_excludes_current_day():
    keys = ["store"] * 3
    dates = ["2025-01-01", "2025-01-02", "2025-01-03"]

    assert past_sales_mean(keys, dates, [1.0, 2.0, 3.0]) == [None, 1.0, 1.5]
    assert past_sales_mean(keys, dates, [1.0, 2.0, 3.0]) == past_sales_mean(
        keys, dates, [1.0, 2.0, 300.0]
    )


def test_benchmark_features_use_only_prior_outcomes():
    keys = ["store"] * 5
    dates = [f"2025-01-0{i}" for i in range(1, 6)]
    sales = [1.0, 2.0, 3.0, 4.0, 5.0]

    clean = _benchmark.build_forecast_features(keys, dates, sales)[-1]
    changed_current = _benchmark.build_forecast_features(
        keys, dates, [1.0, 2.0, 300.0, 4.0, 5.0]
    )[-1]
    changed_future = _benchmark.build_forecast_features(
        keys, dates, [1.0, 2.0, 3.0, 400.0, 500.0]
    )[-1]

    assert clean[:3] == changed_current[:3] == changed_future[:3]
    assert clean[3] != changed_current[3]
    assert clean[3] == changed_future[3]
    assert clean[4] != changed_future[4]
