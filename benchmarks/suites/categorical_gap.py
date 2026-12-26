"""How far one linear tree is from boosting on data with categories, and what closes the gap.

For each dataset: the default ModelTree with contrast leaves at depth 3 and 6, the same
tree with a target-encoded copy of every category added as an extra column ("+enc", out
of fold on the training rows), LightGBM and CatBoost with native categories. All rows,
random 70/30 splits. Regression reports RMSE, classification log loss.

Run (the boosting libraries are reference tools only, never dependencies):

    uv run --with lightgbm --with catboost --with pyarrow --with numpy python benchmarks/suites/categorical_gap.py
    uv run --with lightgbm --with catboost --with pyarrow --with numpy python benchmarks/suites/categorical_gap.py churn credit-g --splits 5
"""

import argparse
import csv
import math
import random
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from mltreelib import ModelTree, load_dataset

OUT = Path(__file__).resolve().parents[2] / "benchmarks/results/categorical-gap.csv"
# dataset -> (target column, is it a two-class problem)
DATASETS = {
    "healthcare_insurance_expenses": ("charges", False),
    "Another-Dataset-on-used-Fiat-500": ("price", False),
    "diamonds": ("price", False),
    "Food_Delivery_Time": ("Time_taken(min)", False),
    "credit-g": ("good_or_bad_customer", True),
    "Marketing_Campaign": ("Response", True),
    "churn": ("CustomerChurned", True),
    "E-CommereShippingData": ("ArrivedLate", True),
    "online_shoppers_intention": ("Revenue", True),
    "in_vehicle_coupon_recommendation": ("AcceptCoupon", True),
    "HR_Analytics_Job_Change_of_Data_Scientists": ("LookingForJobChange", True),
    "Amazon_employee_access": ("ResourceApproved", True),
    "bank-marketing": ("SubscribeTermDeposit", True),
}


def target_encode(column, y, train, test, seed, smoothing=10, folds=5):
    """Smoothed target mean per level: out of fold on training rows, all training rows for test rows."""
    prior = sum(y[i] for i in train) / len(train)
    rng = random.Random(seed)
    fold = {i: rng.randrange(folds) for i in train}
    whole, part = {}, {}
    for i in train:
        for table, key in ((whole, column[i]), (part, (column[i], fold[i]))):
            total = table.setdefault(key, [0.0, 0])
            total[0] += y[i]
            total[1] += 1

    def value(total, count):
        return (total + smoothing * prior) / (count + smoothing)

    out = {}
    for i in train:
        (total, count), (own, own_count) = whole[column[i]], part[column[i], fold[i]]
        out[i] = value(total - own, count - own_count)
    out.update({i: value(*whole.get(column[i], (0.0, 0))) for i in test})
    return out


def compare(name, target, binary, splits):
    data = load_dataset(name)
    columns = dict(data["columns"])
    raw = columns.pop(target)
    names = list(columns)
    kinds = [data["dtypes"][c] for c in names]
    categories = [c for c, kind in zip(names, kinds) if kind == "categorical"]
    positive = min(set(raw), key=raw.count) if binary else None
    y = [int(v == positive) for v in raw] if binary else [float(v) for v in raw]
    n = len(y)
    codes = {c: {v: k for k, v in enumerate(sorted({v for v in columns[c] if v is not None}, key=str))} for c in categories}
    at = [names.index(c) for c in categories]
    matrix = np.array(
        [[math.nan if columns[c][i] is None else codes[c][columns[c][i]] if c in codes else columns[c][i] for c in names] for i in range(n)],
        dtype=float,
    )
    # CatBoost takes a missing category as text.
    cat_rows = [["missing" if columns[c][i] is None and c in codes else math.nan if columns[c][i] is None else columns[c][i] for c in names] for i in range(n)]

    def score(predicted, rows):
        if binary:
            return -sum(math.log(min(1, max(1e-15, p if y[i] else 1 - p))) for p, i in zip(predicted, rows)) / len(rows)
        return math.sqrt(sum((p - y[i]) ** 2 for p, i in zip(predicted, rows)) / len(rows))

    results = {}
    for seed in range(splits):
        order = list(range(n))
        random.Random(seed).shuffle(order)
        train, test = order[: int(0.7 * n)], order[int(0.7 * n) :]
        y_train = [y[i] for i in train]
        encoded = [target_encode(columns[c], y, train, test, seed) for c in categories]
        for depth in (3, 6):
            for label, extra in ((f"tree d{depth}", []), (f"tree d{depth} +enc", encoded)):

                def rows(ids, extra=extra):
                    return [[columns[c][i] for c in names] + [e[i] for e in extra] for i in ids]

                model = ModelTree(max_depth=depth, **({"leaf_family": "binomial"} if binary else {}))
                model.fit(rows(train), y_train, dtypes=kinds + ["numeric"] * len(extra))
                predicted = model.predict_proba(rows(test)) if binary else model.predict(rows(test))
                predicted = [p[1] if isinstance(p, (list, tuple)) else p for p in predicted]
                results.setdefault(label, []).append(score(predicted, test))
        booster = lgb.train(
            {"objective": "binary" if binary else "regression", "verbose": -1, "seed": seed, "num_threads": 4},
            lgb.Dataset(matrix[train], y_train, categorical_feature=at),
            200,
        )
        results.setdefault("lightgbm", []).append(score(booster.predict(matrix[test]), test))
        cat = (CatBoostClassifier if binary else CatBoostRegressor)(
            iterations=300, verbose=0, random_seed=seed, cat_features=at, allow_writing_files=False, thread_count=4
        )
        cat.fit([cat_rows[i] for i in train], y_train)
        held_out = [cat_rows[i] for i in test]
        results.setdefault("catboost", []).append(score(cat.predict_proba(held_out)[:, 1] if binary else cat.predict(held_out), test))
    return n, len(categories), max((len(codes[c]) for c in categories), default=0), {k: sum(v) / len(v) for k, v in results.items()}


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(DATASETS)}")
    parser.add_argument("--splits", type=int, default=3)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    rows = []
    for name in args.datasets or DATASETS:
        start = time.time()
        n, categories, levels, scores = compare(name, *DATASETS[name], args.splits)
        best = min(scores["lightgbm"], scores["catboost"])
        plain = min(scores["tree d3"], scores["tree d6"])
        added = min(scores["tree d3 +enc"], scores["tree d6 +enc"])
        gaps = {"gap %": round(100 * (plain / best - 1), 1), "gap +enc %": round(100 * (added / best - 1), 1)}
        rows.append({"dataset": name, "rows": n, "categorical": categories, "most levels": levels,
                     **{k: float(f"{v:.5g}") for k, v in scores.items()}, **gaps})
        print(" ".join(f"{k}={v}" for k, v in rows[-1].items()), f"({time.time() - start:.0f} s)", flush=True)
    if not args.datasets:
        with OUT.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("written", OUT)


if __name__ == "__main__":
    main()
