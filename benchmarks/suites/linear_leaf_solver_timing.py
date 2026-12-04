"""Part G3: per-leaf fit time per solver (depth-0 linear-leaf ModelTree, standardize=True).

    uv run python benchmarks/suites/linear_leaf_solver_timing.py

Median of 5 repeats (after one warm-up), seeded data. Solvers that raise for a
cell are recorded as RAISES. Penalties are sum-form: ridge l2=0.05n, lasso l1=0.03n.
"""

import csv
import statistics
import time
from itertools import product
from pathlib import Path

import numpy as np

from mltreelib import ModelTree

OUT = Path(__file__).resolve().parents[2] / "benchmarks/results/part-g-solver-timing-v0.4.21.csv"
SOLVERS = ["irls", "lbfgs", "ccd", "cmaes"]
REPEATS = 5


def data(family, n, p, seed=7):
    rng = np.random.default_rng(seed + n + p)
    X = rng.normal(size=(n, p))
    b = np.zeros(p)
    b[: min(5, p)] = [0.8, -0.6, 0.4, 0.3, -0.3][: min(5, p)]
    eta = X @ b
    if family == "gaussian":
        y = 1 + eta + rng.normal(size=n)
    elif family == "binomial":
        y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    else:
        y = rng.poisson(np.exp(0.3 + 0.5 * eta)).astype(float)
    return X, y


def main():
    rows = []
    for fam, n, p, pen, solver in product(["gaussian", "binomial", "poisson"], [15, 50, 200, 1000, 5000],
                                          [2, 10, 50], ["none", "ridge", "lasso"], SOLVERS):
        X, y = data(fam, n, p)
        l1, l2 = {"none": (0, 0), "ridge": (0, 0.05 * n), "lasso": (0.03 * n, 0)}[pen]
        times, status = [], "ok"
        try:
            for r in range(REPEATS + 1):
                m = ModelTree(leaf="linear", max_depth=0, min_rows=2, leaf_family=fam, solver=solver,
                              l1=float(l1), l2=float(l2))
                t0 = time.perf_counter()
                m.fit(X, y)
                if r:
                    times.append(time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001
            status = f"RAISES: {str(e)[:80]}"
        rows.append(dict(family=fam, n=n, p=p, penalty=pen, solver=solver, status=status,
                         median_ms=f"{1000 * statistics.median(times):.3f}" if times else ""))
        print(rows[-1], flush=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
