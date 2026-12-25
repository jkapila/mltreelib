"""Every split is scored again from the raw rows, without the library's formulas.

A stored tree cannot catch a wrong gain, because it repeats the mistake.
"""

import json
import math
import random

import pytest
from mltreelib import ModelTree

MIN_ROWS = 8


def sse(rows):
    w = sum(r[2] for r in rows)
    mean = sum(r[1] * r[2] for r in rows) / w
    return sum(r[2] * (r[1] - mean) ** 2 for r in rows)


def sd(rows):
    return math.sqrt(sse(rows) / sum(r[2] for r in rows))


def drop(gain, left, right):
    both = left + right
    if gain != "sdr":  # friedman_mse is the same quantity, written another way
        return sse(both) - sse(left) - sse(right)
    w = sum(r[2] for r in both)
    return sd(both) - sum(sum(r[2] for r in side) / w * sd(side) for side in (left, right))


def divide(rows, col, is_left, missing_left):
    sides = [], []
    for r in rows:
        v = r[0][col]
        sides[0 if (missing_left if v is None else is_left(v)) else 1].append(r)
    return sides


def left_groups(rows, col):
    """The value sets a split may send left, as cat_search="both" lists them."""
    weight = {}
    for r in rows:
        if r[0][col] is not None:
            weight[r[0][col]] = weight.get(r[0][col], 0) + r[2]
    if col != 2:
        values = sorted(weight)
        return [values[:k] for k in range(1, len(values))]
    levels = sorted(weight, key=lambda v: (-weight[v], v))
    return [levels[:k] for k in range(1, len(levels))] + [[v] for v in levels]


def best_drop(gain, rows):
    best = 0.0
    for col in range(3):
        known = [r for r in rows if r[0][col] is not None]
        for group in left_groups(rows, col):
            # Category splits need MIN_ROWS on each side before the missing rows
            # are added; number splits need them after.
            if col == 2 and min(map(len, divide(known, col, lambda v, g=group: v in g, True))) < MIN_ROWS:
                continue
            for missing_left in (True, False):
                left, right = divide(rows, col, lambda v, g=group: v in g, missing_left)
                if min(len(left), len(right)) >= MIN_ROWS:
                    best = max(best, drop(gain, left, right))
    return best


def split_test(split, model):
    if split["cat"] is None:
        return lambda v: v <= split["threshold"]
    codes, part = model["category_levels"][2], model["cat_parts"][split["cat"]]
    return lambda v: codes[v] in part


def data(seed, gaps, shift):
    rng = random.Random(seed)
    x, y, w = [], [], []
    for _ in range(240):
        row = [rng.randint(0, 9), rng.randint(0, 5), rng.choice("abcd")]
        target = row[0] + 3 * (row[2] == "b") + rng.gauss(0, 2)
        for col in range(3):
            if rng.random() < gaps:
                row[col] = None
                target += shift
        x.append(row)
        y.append(target)
        w.append(rng.choice([0.5, 1.0, 2.0]))
    return x, y, w


@pytest.mark.parametrize("split_eval", ["fast", "histogram"])
@pytest.mark.parametrize("gain", ["sse", "friedman_mse", "sdr"])
@pytest.mark.parametrize("gaps, shift", [(0, 0), (0.2, 0), (0.2, 5), (0.2, -40)])
def test_every_split_is_the_best_one_and_reports_its_true_gain(split_eval, gain, gaps, shift):
    for seed in range(5):
        x, y, w = data(seed, gaps, shift)
        tree = ModelTree(max_depth=3, min_rows=MIN_ROWS, leaf="mean", prune="none", gain=gain,
                         split_eval=split_eval, cat_search="both")
        tree.fit(x, y, w, dtypes=["float", "float", "categorical"])
        model = json.loads(tree.to_json())["model"]
        todo, checked = [(model["root"], list(zip(x, y, w)))], 0
        while todo:
            index, rows = todo.pop()
            node = model["nodes"][index]
            split = node["split"]
            if split is None:
                continue
            go_left = split_test(split, model)
            left, right = divide(rows, split["col"], go_left, split["missing_left"])
            assert split["gain"] == pytest.approx(drop(gain, left, right), rel=1e-9)
            assert split["gain"] == pytest.approx(best_drop(gain, rows), rel=1e-9)
            todo += [(node["left"], left), (node["right"], right)]
            checked += 1
        assert checked >= 3


def test_missing_rows_far_from_the_rest_do_not_block_a_split():
    # Squared error of all six rows: 2800; after the split on income: 1600.
    income, age = [1, 1, 2, 2, None, None], [1, 2, 1, 2, 2, 2]
    y = [10, 10, 20, 20, 60, 60]
    for x in ([[a] for a in income], [list(r) for r in zip(income, age)]):
        [split] = ModelTree(max_depth=1, min_rows=1, leaf="mean").fit(x, y).splits()
        assert (split["col"], split["missing_left"]) == ("x0", False)
        assert split["gain"] == pytest.approx(1200)
