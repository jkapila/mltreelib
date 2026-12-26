import math
import random

import pytest
from mltreelib import ModelTree


def test_auto_matches_irls_on_a_wide_encoded_binomial_leaf():
    rng = random.Random(0)
    effect = [rng.gauss(0, 1) for _ in range(30)]
    X = [[rng.gauss(0, 1), str(rng.randrange(30))] for _ in range(600)]
    y = [float(rng.random() < 1 / (1 + math.exp(-(r[0] + effect[int(r[1])])))) for r in X]
    predictions = {}
    for solver in ("auto", "irls"):
        model = ModelTree(max_depth=0, leaf="linear", leaf_family="binomial", leaf_solver=solver)
        model.fit(X, y, dtypes=["numeric", "categorical"])
        predictions[solver] = model.predict(X)
    assert predictions["auto"] == pytest.approx(predictions["irls"], rel=1e-12)
