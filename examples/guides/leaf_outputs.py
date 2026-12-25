"""Leaf outputs: read the fitted model of every leaf and see where it misses, on any dataset.

Fits a linear tree on 70% of the rows, draws it, then prints for each leaf its rule, its
coefficients (one per category level, against a baseline level), and its error on the
held-out 30%. "effect" is the coefficient times the spread of its column in the leaf, so
terms with different units compare. It ends with the category levels that lose the most.

With LightGBM and CatBoost installed it also fits both, twice each (200 and 300 trees), and
compares error, size, settings and most used columns:
- "LightGBM" and "CatBoost" keep their own defaults. LightGBM then grows leaf by leaf with no
  depth limit and 20 rows per leaf; CatBoost has no row limit.
- "LightGBM depth" and "CatBoost depth" grow to depth 6 and take the row limit of our tree
  (--min-rows, default 15). CatBoost silently ignores that limit in its default symmetric
  trees, so this one uses grow_policy="Depthwise".

Usage:
    uv run --with pyarrow --with numpy --with lightgbm --with catboost python examples/guides/leaf_outputs.py
    uv run --with pyarrow python examples/guides/leaf_outputs.py
    uv run --with pyarrow python examples/guides/leaf_outputs.py diamonds --depth 2 --terms 10
    uv run --with pyarrow python examples/guides/leaf_outputs.py healthcare_insurance_expenses --encoding target

The target comes from TARGETS below, else the last column; --target names another one. A target with two
values is fitted with a logistic model, any other numeric target with least squares.
"""

import argparse
import math
import random
import re
import statistics
import warnings

from mltreelib import ModelTree, load_dataset

# The target is the last column of the other datasets in datasets/MANIFEST.md.
TARGETS = {
    "Amazon_employee_access": "ResourceApproved",
    "APSFailure": "AirPressureSystemFailure",
    "Bioresponse": "MoleculeElicitsResponse",
    "customer_satisfaction_in_airline": "satisfaction",
    "diamonds": "price",
    "GiveMeSomeCredit": "FinancialDistressNextTwoYears",
    "heloc": "RiskPerformance",
    "miami_housing": "SALE_PRC",
    "physiochemical_protein": "ResidualSize",
    "SDSS17": "ObjectType",
    "taiwanese_bankruptcy_prediction": "Bankrupt",
    "wine_quality": "median_wine_quality",
}


def tree_nodes(tree):
    """Nodes in printed order: number, condition, rows, and the leaf id (None inside the tree)."""
    line = r"^ *(\d+)\) (.*?) (\d+) [-+.\de]+ [-+.\de]+ *(\*?) *$"
    nodes, leaf = [], 0
    for number, text, rows, star in re.findall(line, str(tree), re.MULTILINE):
        nodes.append((int(number), text, int(rows), leaf if star else None))
        leaf += bool(star)
    leaves = tree.leaves()
    if [n for *_, n, at in nodes if at is not None] != [leaf["n"] for leaf in leaves]:
        raise RuntimeError("the printed tree does not match the leaves")
    return nodes


def booster_fits(rows, y, train, dtypes, binary, seed, min_rows):
    """Fit LightGBM and CatBoost where installed: name, predictor, size, settings, column importance."""
    fits = []
    floor = min_rows or 15  # 15 is the ModelTree default
    categorical = [j for j, kind in enumerate(dtypes) if kind == "categorical"]
    try:
        import lightgbm
        import numpy as np
    except ImportError:
        print("LightGBM not compared: add --with lightgbm --with numpy")
    else:
        codes = {j: {} for j in categorical}
        for row in rows:
            for j, seen in codes.items():
                if row[j] is not None:
                    seen.setdefault(row[j], len(seen))
        table = np.array(
            [[math.nan if v is None else codes[j][v] if j in codes else v for j, v in enumerate(r)] for r in rows], float
        )
        def fit_lightgbm(name, **limits):
            params = {"objective": "binary" if binary else "regression", "verbose": -1, "seed": seed, "num_threads": 4}
            data = lightgbm.Dataset(table[train], [y[i] for i in train], categorical_feature=categorical)
            booster = lightgbm.train(params | limits, data, 200)
            used = dict(re.findall(r"\[(\w+): (.*)\]", booster.model_to_string()))
            keys = ("max_depth", "min_data_in_leaf", "num_leaves", "learning_rate", "lambda_l2", "cat_smooth", "cat_l2")
            leaves = sum(tree["num_leaves"] for tree in booster.dump_model()["tree_info"])
            size = f"{booster.num_trees()} trees, {leaves} leaves"
            gain = list(booster.feature_importance("gain"))
            fits.append((name, lambda ids: booster.predict(table[ids]), size, {k: used.get(k) for k in keys}, gain))

        fit_lightgbm("LightGBM")
        fit_lightgbm("LightGBM depth", max_depth=6, num_leaves=64, min_data_in_leaf=floor)
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
    except ImportError:
        print("CatBoost not compared: add --with catboost")
    else:
        cells = [
            ["missing" if v is None and j in categorical else math.nan if v is None else v for j, v in enumerate(r)] for r in rows
        ]
        def fit_catboost(name, note, **limits):
            cat = (CatBoostClassifier if binary else CatBoostRegressor)(
                iterations=300,
                verbose=0,
                random_seed=seed,
                cat_features=categorical,
                allow_writing_files=False,
                thread_count=4,
                **limits,
            )
            cat.fit([cells[i] for i in train], [y[i] for i in train])
            used = cat.get_all_params()

            def predict(ids):
                x = [cells[i] for i in ids]
                return cat.predict_proba(x)[:, 1] if binary else cat.predict(x)

            settings = {"grow_policy": used["grow_policy"], "min_data_in_leaf": note}
            settings |= {k: used.get(k) for k in ("learning_rate", "depth", "l2_leaf_reg", "max_ctr_complexity", "one_hot_max_size")}
            size = f"{cat.tree_count_} trees, {sum(cat.get_tree_leaf_counts())} leaves"
            fits.append((name, predict, size, settings, list(cat.get_feature_importance())))

        fit_catboost("CatBoost", "no limit")
        fit_catboost("CatBoost depth", floor, grow_policy="Depthwise", min_data_in_leaf=floor)
    return fits


def shorten_number(value):
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def leaf_rules(nodes):
    """The conditions that lead to each leaf, by leaf id."""
    path = {1: []}
    for number, text, *_ in nodes[1:]:
        path[number] = [*path[number // 2], text]
    return {leaf: " and ".join(path[number]) or "all rows" for number, _, _, leaf in nodes if leaf is not None}


def shorten(text, keep=4):
    """Cut a long set of levels: {a,b,c,d,+16 more}."""

    def cut(match):
        levels = match[1].split(",")
        return "{" + ",".join(levels[:keep]) + (f",+{len(levels) - keep} more" if len(levels) > keep else "") + "}"

    return re.sub(r"\{(.*)\}", cut, text)


def draw_tree(nodes, about_leaf, width=72):
    """Print the tree with box-drawing characters and one note per leaf."""
    print(f"{'Tree':<{width}}{'rows':>7}  leaf")
    indent = {1: ""}
    for number, text, rows, leaf in nodes:
        lead = ""
        if number > 1:
            last = number % 2 == 1  # the second child of a node has the odd number
            lead = indent[number // 2] + ("└─ " if last else "├─ ")
            indent[number] = indent[number // 2] + ("   " if last else "│  ")
        label = lead + (shorten(text) if number > 1 else "all training rows")
        if len(label) > width - 1:
            label = label[: width - 2] + "…"
        print(f"{label:<{width}}{rows:>7}" + ("" if leaf is None else f"  {about_leaf(leaf)}"))
    print()


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("dataset", nargs="?", default="churn")
    parser.add_argument("--target", help="target column (default: see above)")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--min-rows", type=int, help="fewest rows in a leaf (default 15), not applied to the models with their own defaults")
    parser.add_argument("--encoding", default="contrast", help="leaf_encoding: contrast, one_hot, sum, target, ...")
    parser.add_argument("--terms", type=int, default=12, help="coefficients to print per leaf, strongest first")
    parser.add_argument("--leaves", type=int, default=8, help="leaves to describe, largest share of the error first")
    parser.add_argument("--worst", type=int, default=10, help="category levels to list at the end")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = load_dataset(args.dataset)
    columns = data["columns"]
    target = args.target or TARGETS.get(args.dataset, list(columns)[-1])
    names = [c for c in columns if c != target]
    dtypes = [data["dtypes"][c] for c in names]
    raw = columns[target]
    values = sorted(set(raw), key=str)
    binary = len(values) == 2
    if binary:
        positive = min(values, key=raw.count)
        y = [int(v == positive) for v in raw]
        about = f"P({target} = {positive}), log loss"
    else:
        y = [float(v) for v in raw]
        about = f"{target}, RMSE"

    rows = [list(r) for r in zip(*(columns[c] for c in names))]
    order = list(range(len(y)))
    random.Random(args.seed).shuffle(order)
    cut = int(0.7 * len(y))
    train, test = order[:cut], order[cut:]

    def fit(leaf):
        family = {"leaf_family": "binomial"} if binary else {}
        if args.min_rows:
            family["min_rows"] = args.min_rows
        model = ModelTree(max_depth=args.depth, leaf=leaf, leaf_encoding=args.encoding, **family)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit([rows[i] for i in train], [y[i] for i in train], dtypes=dtypes, col_names=names)
            x = [rows[i] for i in test]
            predicted = model.predict_proba(x) if binary else model.predict(x)
        predicted = [p[1] if isinstance(p, (list, tuple)) else p for p in predicted]
        return model, dict(zip(test, predicted)), sorted({str(w.message) for w in caught})

    def loss(i, p):
        if binary:
            return -math.log(max(p if y[i] else 1 - p, 1e-15))
        return (y[i] - p) ** 2

    def score(ids, predicted):
        mean = sum(loss(i, predicted[i]) for i in ids) / len(ids)
        return mean if binary else math.sqrt(mean)

    tree, predicted, messages = fit("linear")
    print(f"{args.dataset}: {len(y)} rows, {len(names)} columns ({dtypes.count('categorical')} categorical)")
    print(f"Predicting {about} on {len(test)} held-out rows")
    average, by_average, _ = fit("mean")
    config = tree.config()
    keys = ("max_depth", "leaf", "leaf_family", "leaf_encoding", "l1", "l2", "min_rows", "minprob", "min_gain", "prune", "cp_alpha", "split_eval")
    models = []
    for name, model, keep in (("linear leaves", tree, keys), ("average leaves", average, ())):
        numbers = sum(len(leaf["cols"] or []) + 1 for leaf in model.leaves())
        fitted_size = f"1 tree, {model.n_leaves()} leaves ({min(leaf['n'] for leaf in model.leaves())}+ rows), {numbers} fitted numbers"
        by_column = dict(model.feature_importance())
        gain = [by_column.get(column, 0.0) for column in names]
        models.append((name, None, fitted_size, {k: config[k] for k in keep}, gain))
        in_sample = model.predict_proba([rows[i] for i in train]) if binary else model.predict([rows[i] for i in train])
        in_sample = {i: p[1] if isinstance(p, (list, tuple)) else p for i, p in zip(train, in_sample)}
        held_out = predicted if model is tree else by_average
        models[-1] = (name, lambda ids, a=in_sample, b=held_out: [a[i] if i in a else b[i] for i in ids], *models[-1][2:])
    models += booster_fits(rows, y, train, dtypes, binary, args.seed, args.min_rows)
    print(f"\n  {'model':<16}{'held-out':>10}{'training':>10}  what was fitted")
    for name, predict, size, *_ in models:
        errors = [score(ids, dict(zip(ids, predict(ids)))) for ids in (test, train)]
        print(f"  {name:<16}{errors[0]:>10.4g}{errors[1]:>10.4g}  {size}")
    print("\n  settings")
    for name, *_, settings, _ in models:
        if settings:
            print(f"  {name:<16}" + ", ".join(f"{k}={shorten_number(v)}" for k, v in settings.items() if v is not None))
    print("\n  most used columns (ours: splits only, not the lines in the leaves)")
    for name, *_, gain in models:
        if sum(gain) > 0:
            top = sorted(zip(gain, names), reverse=True)[:5]
            print(f"  {name:<16}" + ", ".join(f"{column} {value / sum(gain):.0%}" for value, column in top))
    print()
    for message in messages:
        print("warning:", message[:300])

    where = dict(zip(test, tree.apply([rows[i] for i in test])))
    leaves = {leaf["id"]: leaf for leaf in tree.leaves()}
    groups = {}
    for i in test:
        groups.setdefault(where[i], []).append(i)
    fitted = {}
    for i, number in zip(train, tree.apply([rows[i] for i in train])):
        fitted.setdefault(number, []).append(i)

    def spread(term, ids):
        """Standard deviation of a term in a leaf, and the rows holding the level of a category term."""
        if term in names:
            cells = [rows[i][names.index(term)] for i in ids]
            return statistics.pstdev(float(v) for v in cells if v is not None), ""
        column, _, level = term.removesuffix("]").partition("[")
        if not level or level in ("other", "missing"):
            return math.nan, ""
        held = sum(str(rows[i][names.index(column)]) == level for i in ids)
        return math.sqrt(held / len(ids) * (1 - held / len(ids))), held
    nodes = tree_nodes(tree)
    rules = leaf_rules(nodes)
    total = sum(loss(i, predicted[i]) for i in test)

    share = {number: sum(loss(i, predicted[i]) for i in groups.get(number, [])) / total for number in leaves}

    def about_leaf(number):
        held_out = groups.get(number, [])
        error = f"error {score(held_out, predicted):.4g}, {share[number]:.0%} of all" if held_out else "no held-out rows"
        return f"{number}: {error}" + ("" if leaves[number]["cols"] else ", constant")

    draw_tree(nodes, about_leaf)
    shown = sorted(leaves, key=lambda number: -share[number])[: args.leaves]
    if len(shown) < len(leaves):
        print(f"The {len(shown)} of {len(leaves)} leaves with the most error (--leaves {len(leaves)} shows all):\n")
    for number in shown:
        leaf = leaves[number]
        held_out = groups.get(number, [])
        print("-" * 78)
        print(f"Leaf {number}: {rules[number]}")
        if held_out:
            print(
                f"  {len(fitted[number])} training rows, {len(held_out)} held-out rows; error "
                f"{score(held_out, predicted):.4g} (average leaf {score(held_out, by_average):.4g}), "
                f"{share[number]:.0%} of the total error"
            )
        if not leaf["cols"]:
            why = "every training row has the same value" if leaf["std"] == 0 else "no line was fitted, usually too few rows"
            print(f"  constant prediction {leaf['response_constant']:.4g}: {why}\n")
            continue
        summary = leaf.get("fit_summary") or {}
        errors, t_values = summary.get("std_err") or [], summary.get("t_value") or []
        table = list(zip(["(Intercept)", *leaf["cols"]], [leaf["intercept"], *leaf["coef"]]))
        if len(errors) == len(table):
            table = [(*pair, se, t) for pair, se, t in zip(table, errors, t_values)]
        else:
            table = [(*pair, math.nan, math.nan) for pair in table]
        if leaf.get("baselines"):
            print("  baselines:", ", ".join(leaf["baselines"]))
        tested = not any(math.isnan(t) for *_, t in table)
        table = [(name, coef, *spread(name, fitted[number]), t) for name, coef, _, t in table[1:]]
        if any(name.partition("[")[0] not in names for name, *_ in table):
            table.sort(key=lambda r: -abs(r[1]))  # an encoded value, such as colour~target
        else:
            table.sort(key=lambda r: -abs(r[1] * r[2]) if r[2] == r[2] else 0)
        print(f"  {'term':<44}{'coefficient':>12}{'effect':>10}{'rows':>7}" + (f"{'t':>8}" if tested else ""))
        print(f"  {'(Intercept)':<44}{leaf['intercept']:>12.4g}")
        for name, coef, sd, held, t in table[: args.terms]:
            effect = f"{coef * sd:>10.3g}"
            print(f"  {name[:43]:<44}{coef:>12.4g}{effect}{held:>7}" + (f"{t:>8.1f}" if tested else ""))
        rare = sum(held != "" and held < 10 for *_, held, _ in table)
        note = f", {sum(abs(r[4]) < 2 for r in table)} with |t| below 2" if tested else ""
        print(f"  {len(table)} terms, {rare} of them for a level with fewer than 10 rows{note}\n")

    print("=" * 78)
    print(f"Category levels with the most held-out error (at least 20 rows), {about}")
    print(f"  {'level':<44}{'rows':>6}{'error':>10}{'actual':>10}{'predicted':>10}")
    found = []
    for j, name in enumerate(names):
        if dtypes[j] != "categorical":
            continue
        levels = {}
        for i in test:
            levels.setdefault(rows[i][j], []).append(i)
        found += [(score(ids, predicted), f"{name}={level}", ids) for level, ids in levels.items() if len(ids) >= 20]
    for error, label, ids in sorted(found, key=lambda r: -r[0])[: args.worst]:
        actual = sum(y[i] for i in ids) / len(ids)
        mean = sum(predicted[i] for i in ids) / len(ids)
        print(f"  {label[:43]:<44}{len(ids):>6}{error:>10.4g}{actual:>10.4g}{mean:>10.4g}")


if __name__ == "__main__":
    main()
