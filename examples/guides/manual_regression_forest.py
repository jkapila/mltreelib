"""Compare one ModelTree with manual bootstrap averaging.

uv run python examples/guides/manual_regression_forest.py --rows 1000 5000 10000
uv run python examples/guides/manual_regression_forest.py --dataset concrete_compressive_strength --repeats 3 --prune none
uv run python examples/guides/manual_regression_forest.py --task classification --rows 1000
"""

import argparse
from math import exp, isfinite, log, sin, sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev

from mltreelib import ModelTree


def make_fixture(n_rows, signal_features, extra_features, repeat=0, noise_scale=0.35):
    noise = Random(20261212 + repeat)
    signal_rng = [Random(12001 + feature_id) for feature_id in range(signal_features)]
    signals = [[rng.uniform(-3.0, 3.0) for _ in range(n_rows)] for rng in signal_rng]
    x, y = [], []
    for i in range(n_rows):
        value = -3.0 + 6.0 * i / (n_rows - 1)
        group = "left" if i % 3 else "right"
        x.append([value, group] + [values[i] for values in signals])
        offset = 1.0 if group == "right" else -0.5
        signal_effect = sum(
            coefficient * signals[feature_id][i]
            for feature_id, coefficient in enumerate((1.5, -1.0)[:signal_features])
        )
        y.append(
            1.2 * value
            + 2.5 * sin(value)
            + offset
            + signal_effect
            + noise.gauss(0, noise_scale)
        )
    for feature_id in range(extra_features):
        feature_noise = Random(9001 + feature_id)
        for row in x:
            row.append(feature_noise.gauss(0.0, 1.0))
    return x, y


def rmse(actual, predicted):
    return sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual))


def row_count(value):
    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--rows values must be integers") from error
    if count < 10:
        raise argparse.ArgumentTypeError("--rows values must be at least 10")
    return count


def feature_count(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("feature counts must be zero or greater")
    return count


def minimum_rows(value):
    count = int(value)
    if count < 2:
        raise argparse.ArgumentTypeError("--min-rows must be at least 2")
    return count


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def dataset_data(name, rows, repeat):
    from mltreelib import load_dataset

    manifest = Path(__file__).resolve().parents[2] / "datasets" / "MANIFEST.md"
    entries = [
        line.split("|")
        for line in manifest.read_text().splitlines()
        if line.startswith("|")
    ]
    entry = next((parts for parts in entries if parts[1].strip() == name), None)
    if entry is None:
        raise ValueError(
            f"No target and task metadata in datasets/MANIFEST.md for {name!r}"
        )
    task = entry[3].strip().split()[0]
    if task not in ("regression", "classification"):
        raise ValueError(f"Unsupported task {task!r} for {name}")
    target = entry[4].strip().strip("`")
    data = load_dataset(name, auto_download=False)
    columns = data["columns"]
    names = [name for name in columns if name != target]
    ids = list(range(data["n_rows"]))
    if rows is not None and rows < len(ids):
        ids = sorted(Random(818 + repeat).sample(ids, rows))
    y = [columns[target][i] for i in ids]
    if any(value is None for value in y):
        raise ValueError(f"{name} has missing targets; this example does not drop rows")
    x = [[columns[col][i] for col in names] for i in ids]
    return x, y, names, [data["dtypes"][name] for name in names], task


def scores(actual, predictions, task):
    if task == "regression":
        return rmse(actual, predictions), None
    clipped = [min(1 - 1e-15, max(1e-15, p)) for p in predictions]
    loss = -mean(y * log(p) + (1 - y) * log(1 - p) for y, p in zip(actual, clipped))
    accuracy = mean((p >= 0.5) == y for y, p in zip(actual, predictions))
    return loss, accuracy


def missing(value):
    return value is None or isinstance(value, float) and not isfinite(value)


def comparison_scores(
    models,
    x_train,
    y_train,
    x_test,
    y_test,
    dtypes,
    task,
    trees,
    min_rows,
    repeat,
    boost_rounds,
):
    import numpy as np

    categorical = [i for i, dtype in enumerate(dtypes) if dtype == "categorical"]
    result = {}
    if any(name.startswith("lightgbm-") for name in models):
        import lightgbm as lgb

        maps = {
            j: {
                value: i
                for i, value in enumerate(
                    sorted({row[j] for row in x_train if not missing(row[j])}, key=str)
                )
            }
            for j in categorical
        }

        def encode(rows):
            return np.array(
                [
                    [
                        float("nan")
                        if missing(value)
                        else maps[j].get(value, -1)
                        if j in maps
                        else value
                        for j, value in enumerate(row)
                    ]
                    for row in rows
                ],
                dtype=float,
            )

        train_data, test_data = encode(x_train), encode(x_test)
        for name in models:
            if not name.startswith("lightgbm-"):
                continue
            params = {
                "objective": "binary" if task == "classification" else "regression",
                "seed": 771 + repeat,
                "verbosity": -1,
                "num_threads": 1,
            }
            if name == "lightgbm-rf":
                params.update(
                    boosting="rf",
                    bagging_fraction=0.8,
                    bagging_freq=1,
                    feature_fraction=0.8,
                    min_data_in_leaf=min_rows,
                )
            rounds = max(trees) if name == "lightgbm-rf" else boost_rounds
            data = lgb.Dataset(
                train_data, label=y_train, categorical_feature=categorical
            )
            model = lgb.train(params, data, num_boost_round=rounds)
            result[name] = {
                n: scores(
                    y_test,
                    model.predict(
                        test_data,
                        num_iteration=n if name == "lightgbm-rf" else rounds,
                        num_threads=1,
                    ).tolist(),
                    task,
                )[0]
                for n in trees
            }
    if "catboost" in models:
        from catboost import CatBoost

        def encode_cat(rows):
            return np.array(
                [
                    [
                        ("missing:" if missing(value) else "value:" + str(value))
                        if j in categorical
                        else float("nan")
                        if missing(value)
                        else value
                        for j, value in enumerate(row)
                    ]
                    for row in rows
                ],
                dtype=object,
            )

        model = CatBoost(
            {
                "loss_function": "Logloss" if task == "classification" else "RMSE",
                "iterations": boost_rounds,
                "random_seed": 771 + repeat,
                "thread_count": 1,
                "verbose": False,
                "allow_writing_files": False,
            }
        )
        model.fit(encode_cat(x_train), y_train, cat_features=categorical)
        predictions = model.predict(
            encode_cat(x_test),
            prediction_type="Probability"
            if task == "classification"
            else "RawFormulaVal",
            thread_count=1,
        )
        if task == "classification":
            predictions = predictions[:, 1]
        score = scores(y_test, predictions.tolist(), task)[0]
        result["catboost"] = dict.fromkeys(trees, score)
    return result


def experiment(
    x,
    y,
    names,
    dtypes,
    task,
    leaf,
    min_rows,
    max_depth,
    trees,
    repeat,
    fraction,
    prune,
    compare,
    gain="default",
    boost_rounds=500,
):
    order = list(range(len(x)))
    Random(31415 + repeat).shuffle(order)
    split = int(0.7 * len(x))
    train, test = order[:split], order[split:]
    x_train, y_train = [x[i] for i in train], [y[i] for i in train]
    x_test, y_test = [x[i] for i in test], [y[i] for i in test]
    config = {
        "leaf": leaf,
        "max_depth": max_depth or len(train),
        "min_rows": min_rows,
        "split_eval": "histogram",
    }
    if gain == "mob":
        config["gain"] = "mob"
    if task == "classification":
        config.update({"task": "classification", "leaf": "prob"})
        if leaf == "linear":
            config.update(
                {"leaf": "linear", "leaf_family": "binomial", "gain": "deviance"}
            )
    if prune == "none":
        config["prune"] = "none"
    predict = "predict_proba" if task == "classification" else "predict"
    single = ModelTree(**config)
    single.fit(x_train, y_train, dtypes=dtypes, col_names=names)
    single_score, single_accuracy = scores(
        y_test, getattr(single, predict)(x_test), task
    )
    draws = Random(771 + repeat)
    feature_rng = Random(1771 + repeat)
    totals = [0.0] * len(test)
    oob_totals = [0.0] * len(train)
    oob_counts = [0] * len(train)
    out = {}
    leaves, depths = [], []
    for count in range(1, max(trees) + 1):
        sample = [draws.randrange(len(train)) for _ in train]
        used = set(sample)
        member_config = dict(config)
        if fraction < 1:
            n_features = max(1, int(len(names) * fraction))
            member_config["split_cols"] = sorted(
                feature_rng.sample(range(len(names)), n_features)
            )
        model = ModelTree(**member_config)
        model.fit(
            [x_train[i] for i in sample],
            [y_train[i] for i in sample],
            dtypes=dtypes,
            col_names=names,
        )
        leaves.append(model.n_leaves())
        depths.append(max((len(path) for path in model.split_paths()), default=0))
        for i, value in enumerate(getattr(model, predict)(x_test)):
            totals[i] += value
        oob_ids = [i for i in range(len(train)) if i not in used]
        if oob_ids:
            for i, value in zip(
                oob_ids, getattr(model, predict)([x_train[i] for i in oob_ids])
            ):
                oob_totals[i] += value
                oob_counts[i] += 1
        if count in trees:
            ensemble_score, accuracy = scores(
                y_test, [value / count for value in totals], task
            )
            ids = [i for i, n in enumerate(oob_counts) if n]
            oob = (
                scores(
                    [y_train[i] for i in ids],
                    [oob_totals[i] / oob_counts[i] for i in ids],
                    task,
                )[0]
                if ids
                else float("nan")
            )
            out[count] = {
                "single": single_score,
                "ensemble": ensemble_score,
                "oob": oob,
                "single_accuracy": single_accuracy,
                "accuracy": accuracy,
                "single_leaves": single.n_leaves(),
                "min_leaves": min(leaves),
                "max_leaves": max(leaves),
                "single_depth": max(
                    (len(path) for path in single.split_paths()), default=0
                ),
                "min_depth": min(depths),
                "max_depth": max(depths),
                "oob_rows": len(ids),
                "scan_paths": model.config()["scan_paths"],
                "bins": list(zip(names, model.config()["realized_bin_counts"])),
            }
    comparison = (
        comparison_scores(
            compare,
            x_train,
            y_train,
            x_test,
            y_test,
            dtypes,
            task,
            trees,
            min_rows,
            repeat,
            boost_rounds,
        )
        if compare
        else {}
    )
    return out, comparison


def display(values, decimals=6):
    avg = f"{mean(values):.{decimals}f}"
    return f"{avg} ± {stdev(values):.{decimals}f}" if len(values) > 1 else avg


def main():
    parser = argparse.ArgumentParser(
        description="Compare a tree and a manual bagged ensemble."
    )
    parser.add_argument(
        "--rows",
        type=row_count,
        nargs="+",
        help="Fixture sizes or dataset subsample caps (default: 5000 for fixture).",
    )
    parser.add_argument(
        "--signal-features",
        type=feature_count,
        default=2,
        help="Number of fixture signal features (up to 2).",
    )
    parser.add_argument(
        "--extra-features",
        type=feature_count,
        default=3,
        help="Number of fixture noise features.",
    )
    parser.add_argument(
        "--leaf",
        choices=("mean", "linear"),
        nargs="+",
        default=["linear"],
        help="Leaf models to compare.",
    )
    parser.add_argument(
        "--min-rows",
        type=minimum_rows,
        nargs="+",
        default=[50],
        help="Minimum leaf row settings; comparison boosters use their defaults.",
    )
    parser.add_argument(
        "--max-depth",
        type=positive,
        help="Maximum depth; default uses the training row count.",
    )
    parser.add_argument(
        "--trees",
        type=positive,
        nargs="+",
        default=[25],
        help="Forest sizes; smaller sizes reuse earlier members.",
    )
    parser.add_argument(
        "--repeats",
        type=positive,
        default=1,
        help="Number of seeded data splits and bootstrap runs.",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["fixture"],
        help="Dataset names from the manifest, or fixture.",
    )
    parser.add_argument(
        "--task",
        choices=("regression", "classification"),
        default="regression",
        help="Fixture task; datasets use manifest metadata.",
    )
    parser.add_argument(
        "--tree-features",
        type=float,
        default=1.0,
        help="Random subspace fraction per member; not a random forest, which samples features at every split.",
    )
    parser.add_argument(
        "--prune",
        choices=("none", "default"),
        default="default",
        help="Pruning applied to every tree.",
    )
    parser.add_argument(
        "--gain",
        choices=("default", "mob"),
        nargs="+",
        default=["default"],
        help="Split rules; default leaves gain unset. MOB uses a separate raw scan.",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        default=[],
        choices=("lightgbm-rf", "lightgbm-boost", "catboost"),
        help="Comparison models. LightGBM RF has constant leaves and samples features per split. CatBoost has no random-forest mode.",
    )
    parser.add_argument(
        "--boost-rounds",
        type=positive,
        default=500,
        help="Boosting rounds for LightGBM and CatBoost (default: 500).",
    )
    args = parser.parse_args()
    if not 0 < args.tree_features <= 1:
        parser.error("--tree-features must be greater than 0 and at most 1")
    if args.signal_features > 2:
        parser.error("--signal-features must be at most 2")
    args.compare = list(dict.fromkeys(args.compare))
    for model in args.compare:
        try:
            __import__("catboost" if model == "catboost" else "lightgbm")
        except ImportError as error:
            raise ValueError(
                f"{model} is missing. Use: uv run --no-sync --with lightgbm --with catboost "
                "python examples/guides/manual_regression_forest.py ..."
            ) from error
    results = []
    for dataset in args.dataset:
        for requested_rows in args.rows or ([5000] if dataset == "fixture" else [None]):
            groups = {}
            for repeat in range(args.repeats):
                if dataset == "fixture":
                    x, y = make_fixture(
                        requested_rows,
                        args.signal_features,
                        args.extra_features,
                        repeat,
                        0 if args.task == "classification" else 0.35,
                    )
                    names = (
                        ["value", "group"]
                        + [f"signal_{i}" for i in range(args.signal_features)]
                        + [f"noise_{i}" for i in range(args.extra_features)]
                    )
                    dtypes = ["numeric", "categorical"] + ["numeric"] * (len(names) - 2)
                    task = args.task
                    if task == "classification":
                        rng = Random(20261212 + repeat)
                        y = [int(rng.random() < 1 / (1 + exp(-v))) for v in y]
                else:
                    x, y, names, dtypes, task = dataset_data(
                        dataset, requested_rows, repeat
                    )
                if task == "classification":
                    labels = sorted(set(y))
                    if len(labels) != 2:
                        parser.error(
                            f"{dataset}: binary classification only; found {len(labels)} classes"
                        )
                    y = [int(value == labels[1]) for value in y]
                for leaf in args.leaf:
                    for minimum in args.min_rows:
                        for gain in args.gain:
                            key = (
                                dataset,
                                len(x),
                                len(names),
                                task,
                                leaf,
                                minimum,
                                gain,
                            )
                            if gain == "mob" and (
                                task != "regression"
                                or any(
                                    v is None
                                    or isinstance(v, float)
                                    and not isfinite(v)
                                    for row in x
                                    for v in row
                                )
                            ):
                                groups[key] = (
                                    "MOB requires regression without missing values"
                                )
                                continue
                            fitted, comparison = experiment(
                                x,
                                y,
                                names,
                                dtypes,
                                task,
                                leaf,
                                minimum,
                                args.max_depth,
                                args.trees,
                                repeat,
                                args.tree_features,
                                args.prune,
                                args.compare,
                                gain,
                                args.boost_rounds,
                            )
                            for n in args.trees:
                                row = fitted[n]
                                row["comparison"] = {
                                    name: values[n]
                                    for name, values in comparison.items()
                                }
                                groups.setdefault((*key, n), []).append(row)
            results.extend(groups.items())
    if any(key[3] != results[0][0][3] for key, _ in results):
        parser.error("Run regression and classification datasets separately")
    task = results[0][0][3]
    metric = "log loss" if task == "classification" else "RMSE"
    extras = []
    if args.gain != ["default"]:
        extras.append("gain")
    if args.trees != [25]:
        extras.append("trees")
    if args.dataset != ["fixture"]:
        extras.append("dataset")
    if args.repeats > 1:
        extras.append("wins")
    if task == "classification":
        extras += ["single accuracy", "ensemble accuracy"]
    labels = {
        "lightgbm-rf": "LightGBM RF",
        "lightgbm-boost": "LightGBM boost",
        "catboost": "CatBoost boost",
    }
    extras.extend(f"{labels[name]} {metric}" for name in args.compare)
    headers = [
        "total rows",
        "features",
        "held-out rows",
        "leaf",
        "min rows",
        "max depth",
        f"single {metric}",
        f"ensemble {metric}",
        "reduction",
        f"OOB {metric}",
        "single leaves",
        "forest leaves min/max",
    ] + extras
    print("| " + " | ".join(headers) + " |")
    print(
        "|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:"
        + "|---:" * len(extras)
        + "|"
    )
    for key, values in results:
        if isinstance(values, str):
            dataset, rows, features, task, leaf, minimum, gain = key
            for n in args.trees:
                cells = (
                    [
                        str(rows),
                        str(features),
                        str(rows - int(0.7 * rows)),
                        leaf,
                        str(minimum),
                        str(args.max_depth or int(0.7 * rows)),
                    ]
                    + [values] * 4
                    + ["-", "-"]
                )
                cells += [
                    gain
                    if e == "gain"
                    else str(n)
                    if e == "trees"
                    else dataset
                    if e == "dataset"
                    else "-"
                    for e in extras
                ]
                print("| " + " | ".join(cells) + " |")
            continue
        dataset, rows, features, task, leaf, minimum, gain, n = key
        vals = values
        reductions = [
            0 if v["single"] == 0 else 100 * (v["single"] - v["ensemble"]) / v["single"]
            for v in vals
        ]
        single_leaves = mean(v["single_leaves"] for v in vals)
        cells = [
            str(rows),
            str(features),
            str(rows - int(0.7 * rows)),
            leaf,
            str(minimum),
            str(args.max_depth or int(0.7 * rows)),
            display([v["single"] for v in vals]),
            display([v["ensemble"] for v in vals]),
            display(reductions, 2) + "%",
            display([v["oob"] for v in vals]),
            f"{single_leaves:g}",
            f"{min(v['min_leaves'] for v in vals)}/{max(v['max_leaves'] for v in vals)}",
        ]
        if "gain" in extras:
            cells.append(gain)
        if "trees" in extras:
            cells.append(str(n))
        if "dataset" in extras:
            cells.append(dataset)
        if "wins" in extras:
            cells.append(
                f"{sum(v['ensemble'] < v['single'] for v in vals)}/{len(vals)}"
            )
        if task == "classification":
            cells += [
                display([v["single_accuracy"] for v in vals]),
                display([v["accuracy"] for v in vals]),
            ]
        for name in args.compare:
            cells.append(display([v["comparison"][name] for v in vals]))
        print("| " + " | ".join(cells) + " |")
    if any(name in args.compare for name in ("lightgbm-boost", "catboost")):
        print(f"Boosting rounds: {args.boost_rounds}; nothing was tuned.")
    print("\nDiagnostics:")
    for key, vals in results:
        if isinstance(vals, str):
            continue
        dataset, rows, features, task, leaf, minimum, gain, n = key
        v = vals[-1]
        label = ""
        if "dataset" in extras:
            label += f"dataset={dataset}, "
        if "gain" in extras:
            label += f"gain={gain}, "
        if "trees" in extras:
            label += f"trees={n}, "
        print(
            f"- {label}{rows} rows, {features} features, leaf={leaf}, min_rows={minimum}, max_depth_cap={args.max_depth or int(0.7 * rows)}: train={int(0.7 * rows)}, oob_rows={v['oob_rows']}, actual_depth={v['single_depth']}/{v['min_depth']}-{v['max_depth']}, scan_paths={v['scan_paths']}, feature_bin_counts={v['bins']}"
        )
    if args.dataset == ["fixture"] and (
        args.repeats > 1
        or args.gain != ["default"]
        or args.trees != [25]
        or args.task != "regression"
        or args.tree_features != 1
        or args.prune != "default"
        or args.compare
    ):
        print(
            "Fixture regression noise RMSE: 0.35 (irreducible noise level)."
            if task == "regression"
            else "Fixture classification uses logistic labels."
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError) as error:
        raise SystemExit(str(error)) from error
