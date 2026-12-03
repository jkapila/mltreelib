"""Survival API validation and runnable Brier-table example behavior."""

import csv
import runpy
from pathlib import Path

import pytest
from mltreelib import ModelTree


def test_survival_deviance_raises_value_error_not_panic():
    x = [[float(i)] for i in range(1, 13)]
    durations = [float(i) for i in range(1, 13)]
    with pytest.raises(ValueError, match="deviance.*survival"):
        ModelTree(
            leaf_family="survival", gain="deviance", min_rows=2, max_depth=2, prune="none"
        ).fit(x, (durations, [1.0] * 12))


def test_flchain_example_reads_brier_table_rows(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    import mltreelib

    data = tmp_path / "flchain.csv"
    with data.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["age", "sex", "kappa", "lambda", "creatinine", "futime", "death"])
        for i in range(5512):
            writer.writerow([
                35 + i % 5, "M" if i % 2 else "F", 1 + i % 3, 1.5 + i % 2,
                "" if i % 13 == 0 else 1.0, 300 + (i % 6) * 400, int(i % 3 != 0),
            ])
    monkeypatch.setattr(mltreelib, "dataset_path", lambda name: data)
    script = Path(__file__).resolve().parents[1] / "examples/guides/survival_flchain_mortality.py"
    monkeypatch.chdir(tmp_path)
    namespace = runpy.run_path(str(script))
    namespace["run_flchain_survival"]()
    output = capsys.readouterr().out
    for day in [365, 1095, 1825]:
        assert f"Day {day:4d}" in output
    assert (tmp_path / "docs/assets/guides/real-survival.svg").is_file()
