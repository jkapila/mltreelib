"""Smoke tests for the runnable inspection examples."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_inspection_examples_run_with_native_dataset_inputs():
    bootstrap = """
from mltreelib.data import Dataset
from mltreelib.data.dataset import Dataset as DatasetClass
n = 200
columns = {
    "carat": [0.3 + i / n for i in range(n)], "cut": [["Good", "Ideal", None][i % 3] for i in range(n)],
    "color": [["E", "G", "H"][i % 3] for i in range(n)], "clarity": [["SI1", "VS1"][i % 2] for i in range(n)],
    "depth": [60.0 + (i % 10) for i in range(n)], "table": [55.0 + (i % 5) for i in range(n)],
    "x": [4.0 + i / 100 for i in range(n)], "y": [4.0 + i / 100 for i in range(n)],
    "z": [2.5 + i / 200 for i in range(n)], "price": [1000.0 + 20.0 * i for i in range(n)],
}
columns["depth"][7] = float("nan")
fixture = Dataset(columns, target="price")
DatasetClass.load = classmethod(lambda cls, *args, **kwargs: fixture)
import runpy
runpy.run_path(SCRIPT_PATH, run_name="__main__")
"""
    for name, marker in (
        ("inspection.py", "break_down of one row"),
        ("model_building.py", "predictions with missing carat"),
    ):
        code = bootstrap.replace("SCRIPT_PATH", repr(str(ROOT / "examples" / "guides" / name)))
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env={**os.environ, "RAYON_NUM_THREADS": "1"},
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert marker in result.stdout
