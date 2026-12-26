"""Fixed categorical fits. `python tests/cat_cases.py` rewrites the fixture.

The fixture was generated at e1f7f4a, before min_level_rows and cat_smooth
existed. The squared-error cases were rewritten when their gain began to count
the missing rows in the parent; test_split_gain_reference.py checks those gains
against the raw rows. The other cases are still those of e1f7f4a.
"""

import json
import random
import warnings
from pathlib import Path

from mltreelib import ModelTree

FIXTURE = Path(__file__).parent / "fixtures" / "cat_defaults.json"


def _data(seed=7, n=400):
    rng = random.Random(seed)
    levels = [f"c{i:02d}" for i in range(14)]
    weights = [30, 22, 18, 14, 10, 8, 6, 5, 4, 3, 2, 2, 1, 1]
    effect = [rng.randint(-8, 8) for _ in levels]
    x, y, w = [], [], []
    for _ in range(n):
        i = rng.choices(range(len(levels)), weights)[0]
        cat = None if rng.random() < 0.08 else levels[i]
        num = rng.randint(0, 9)
        x.append([cat, num, rng.randint(0, 1)])
        y.append(effect[i] + num // 3 + rng.randint(-3, 3))
        w.append(rng.choice([0.5, 1.0, 2.0]))
    return x, y, w


def cases():
    x, y, w = _data()
    binary = [int(v > 0) for v in y]
    three = [0 if v < -2 else 1 if v < 3 else 2 for v in y]
    count = [max(v, 0) for v in y]
    time = [float(20 - v) for v in y]
    events = [int(i % 4 != 0) for i in range(len(y))]
    treat = [float(row[2]) for row in x]
    uplift = [v if t else 0.0 for v, t in zip(y, treat)]
    base = dict(max_depth=3, min_rows=10, leaf="mean", prune="none")
    out = {}
    for search in ("cumulative", "single_vs_rest", "both"):
        kw = dict(base, cat_search=search)
        out[f"plain/{search}"] = (kw, y, {})
        out[f"protected/{search}"] = (dict(kw, fairness_penalty=0.1, protected_col=2), binary, {})
        out[f"classes/{search}"] = (dict(kw, task="classification", gain="entropy"), three, {})
        out[f"generic/{search}"] = (dict(kw, gain="tweedie"), count, {})
        out[f"causal/{search}"] = (dict(kw, gain="causal", treatments=treat), uplift, {})
        out[f"survival/{search}"] = (dict(kw, gain="logrank", events=events), time, {})
        out[f"family/{search}"] = (
            dict(kw, leaf="linear", leaf_family="poisson", gain="deviance", split_eval="exhaustive", max_depth=2),
            count,
            {},
        )
        out[f"target_mean/{search}"] = (dict(kw, cat_order="target_mean"), y, {"old_target_mean": True})
        out[f"target_mean_binary/{search}"] = (
            dict(kw, cat_order="target_mean", task="classification"),
            binary,
            {"old_target_mean": True},
        )
    return x, w, out


def run(extra_for_target_mean=None):
    x, w, specs = cases()
    result = {}
    for name, (kw, y, flags) in specs.items():
        if flags and extra_for_target_mean:
            kw = dict(kw, **extra_for_target_mean)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ModelTree(**kw)
            model.fit(x, y, w, dtypes=["categorical", "float", "float"])
            pred = model.predict(x)
        result[name] = {
            "tree": repr(model),
            "splits": [
                [s["col"], s["missing_left"], round(s["gain"], 9)] for s in model.splits()
            ],
            "pred": [round(float(p), 9) for p in pred],
        }
    return result


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(run({"min_level_rows": 0, "cat_smooth": 0.0}), separators=(",", ":")) + "\n")
