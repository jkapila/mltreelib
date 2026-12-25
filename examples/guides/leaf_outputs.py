"""Leaf outputs: read the fitted model of every leaf and see where it misses, on any dataset.

Fits a linear tree on part of the rows (70%, see --test-share), draws it, then prints for each
leaf its rule, its coefficients (one per category level, against a baseline level), and its
error on the held-out rows. "effect" is the coefficient times the spread of its column in the leaf, so
terms with different units compare. It ends with the category levels that lose the most.

First it compares models on the same rows. Each comes twice: "own" keeps the library's
defaults, "same" uses one depth (--depth) and one minimum of rows per leaf (--min-rows) for
all of them. Without --depth, the row minimum alone stops the "same" trees.
- ours: ModelStump (one linear model), ModelTree with linear and with average leaves, and
  ModelForest (bagging, linear leaves);
- LightGBM and CatBoost, if installed. CatBoost silently ignores a row minimum in its default
  symmetric trees, so "same" uses grow_policy="Depthwise"; its depth cannot pass 16.
Everything after the comparison describes the linear ModelTree with the "same" limits.

--type binary or --type regression runs the comparison on every dataset of that kind, with the
same options, and prints one line per dataset. It skips datasets above --max-rows or
--max-columns and names them; it never cuts a dataset down.

For a two-value target it also reports one-outcome leaves: leaves whose training rows all have
the same outcome. They predict a probability of exactly 0 or 1, so one surprise costs a lot
(log loss is cut at 1e-15, a cost of 34.5). "half row" shows the error if those leaves alone
predicted (k + 0.5) / (n + 1), with k of n rows in the positive class. It is a what-if in this
script, not something ModelTree does.

Usage:
    uv run --with pyarrow --with numpy --with lightgbm --with catboost python examples/guides/leaf_outputs.py
    uv run --with pyarrow python examples/guides/leaf_outputs.py
    uv run --with pyarrow python examples/guides/leaf_outputs.py diamonds --depth 2 --terms 10
    uv run --with pyarrow python examples/guides/leaf_outputs.py healthcare_insurance_expenses --encoding target
    uv run --with pyarrow python examples/guides/leaf_outputs.py --type binary --depth 3 --max-rows 5000

The target comes from TARGETS below, else the last column; --target names another one. A target with two
values is fitted with a logistic model, any other numeric target with least squares.
"""

import argparse
import importlib.util
import itertools
import math
import random
import re
import statistics
import time
import warnings

from mltreelib import ModelForest, ModelStump, ModelTree, load_dataset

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

# Datasets for --type, smallest first. Targets with three or more classes are not covered here.
KINDS = {
    "binary": ["blood-transfusion-service-center", "diabetes", "credit-g", "qsar-biodeg", "Fitness_Club", "Is-this-a-good-customer", "Marketing_Campaign", "hazelnut-spread-contaminant-detection", "seismic-bumps", "Bioresponse", "churn", "polish_companies_bankruptcy", "taiwanese_bankruptcy_prediction", "NATICUSdroid", "coil2000_insurance_policies", "Bank_Customer_Churn", "heloc", "jm1", "E-CommereShippingData", "online_shoppers_intention", "in_vehicle_coupon_recommendation", "HR_Analytics_Job_Change_of_Data_Scientists", "credit_card_clients_default", "Amazon_employee_access", "bank-marketing", "kddcup09_appetency", "Diabetes130US", "APSFailure", "customer_satisfaction_in_airline", "GiveMeSomeCredit"],
    "regression": ["QSAR_fish_toxicity", "concrete_compressive_strength", "healthcare_insurance_expenses", "airfoil_self_noise", "Another-Dataset-on-used-Fiat-500", "QSAR-TID-11", "wine_quality", "miami_housing", "houses", "superconductivity", "Food_Delivery_Time", "physiochemical_protein", "diamonds"],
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


def between(counts):
    low, high = min(counts), max(counts)
    return f"{low}" if low == high else f"{low} to {high}"


def our_fits(x, y, dtypes, names, binary, args):
    """Fit our models: name, limits, model, predictor, size, settings, column importance, warnings."""
    family = {"leaf_family": "binomial"} if binary else {}
    same = {"max_depth": args.depth, "min_rows": args.min_rows}
    forest = {"kind": "bagging", "n_estimators": args.trees}
    plan = [("ModelStump", "own", ModelStump, {}, {})]
    for limits, kind in (({}, "own"), (same, "same")):
        plan += [
            ("linear tree", kind, ModelTree, {"leaf_encoding": args.encoding}, limits),
            ("average tree", kind, ModelTree, {"leaf": "mean"}, limits),
            ("linear forest", kind, ModelForest, forest | {"leaf_encoding": args.encoding}, limits),
        ]
    for name, kind, make, options, limits in plan:
        model = make(**options, **limits, **family)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            model.fit(x, y, dtypes=dtypes, col_names=names)
            seconds = time.perf_counter() - start
        members = model.members if make is ModelForest else [model]
        config = members[0].config()
        keys = ["max_depth", "min_rows", "minprob", "leaf", "leaf_encoding", "l2", "prune", "cp_alpha"]
        if make is ModelStump:
            keys = ["leaf", "leaf_encoding", "l2"]
        leaves = [member.leaves() for member in members]
        numbers = sum(len(leaf["cols"] or []) + 1 for tree in leaves for leaf in tree)
        size = f"{between([len(tree) for tree in leaves])} leaves, {numbers} fitted numbers"
        gain = {}  # a stump has no splits
        if make is ModelForest:
            gain = dict(model.feature_importances())
        elif make is ModelTree:
            gain = dict(model.feature_importance())

        def predict(ids_x, model=model):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = model.predict_proba(ids_x) if binary else model.predict(ids_x)
            return [p[1] if isinstance(p, (list, tuple)) else p for p in out]

        settings = (options if make is ModelForest else {}) | {k: config[k] for k in keys}
        yield {
            "name": name, "limits": kind, "model": model, "predict": predict, "seconds": seconds,
            "trees": len(members), "size": size, "settings": settings,
            "gain": [gain.get(column, 0.0) for column in names],
            "warnings": sorted({str(w.message) for w in caught}),
        }  # fmt: skip


def booster_fits(rows, x, y, dtypes, binary, args):
    """The same for LightGBM and CatBoost, where installed. `rows` is the whole table, for its levels."""
    categorical = [j for j, kind in enumerate(dtypes) if kind == "categorical"]
    try:
        import lightgbm
        import numpy as np
    except ImportError:
        pass  # main() says so
    else:
        codes = {j: {v: k for k, v in enumerate(sorted({r[j] for r in rows if r[j] is not None}, key=str))} for j in categorical}

        def table(cells):
            return np.array(
                [[math.nan if v is None else codes[j][v] if j in codes else v for j, v in enumerate(r)] for r in cells], float
            )

        # LightGBM also limits the number of leaves (31), so "same" lifts that to what depth and rows allow.
        most = max(2, len(y) // args.min_rows)
        depth = -1 if args.depth is None else max(1, args.depth)
        most = min(most, 131072, 2**depth if depth > 0 else most)
        same = {"max_depth": depth, "min_data_in_leaf": args.min_rows, "num_leaves": most}
        for kind, limits in (("own", {}), ("same", same)):
            params = {"objective": "binary" if binary else "regression", "verbose": -1, "seed": args.seed, "num_threads": 4}
            start = time.perf_counter()
            booster = lightgbm.train(params | limits, lightgbm.Dataset(table(x), y, categorical_feature=categorical), 200)
            seconds = time.perf_counter() - start
            used = dict(re.findall(r"\[(\w+): (.*)\]", booster.model_to_string()))
            keys = ("max_depth", "min_data_in_leaf", "num_leaves", "learning_rate", "lambda_l2", "cat_smooth", "cat_l2")
            yield {
                "name": "LightGBM", "limits": kind, "predict": lambda cells, b=booster: b.predict(table(cells)),
                "seconds": seconds, "trees": booster.num_trees(),
                "size": f"{between([tree['num_leaves'] for tree in booster.dump_model()['tree_info']])} leaves",
                "settings": {k: used.get(k) for k in keys}, "gain": list(booster.feature_importance("gain")),
            }  # fmt: skip
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
    except ImportError:
        pass
    else:

        def text(cells):
            return [["missing" if v is None and j in categorical else math.nan if v is None else v for j, v in enumerate(r)] for r in cells]

        depth = 16 if args.depth is None else min(16, max(1, args.depth))
        same = {"depth": depth, "grow_policy": "Depthwise", "min_data_in_leaf": args.min_rows}
        for kind, limits in (("own", {}), ("same", same)):
            cat = (CatBoostClassifier if binary else CatBoostRegressor)(
                iterations=300, verbose=0, random_seed=args.seed, cat_features=categorical,
                allow_writing_files=False, thread_count=4, **limits,
            )  # fmt: skip
            start = time.perf_counter()
            cat.fit(text(x), y)
            seconds = time.perf_counter() - start
            used = cat.get_all_params()
            settings = {"depth": used["depth"], "min_data_in_leaf": args.min_rows if limits else "ignored"}
            settings |= {k: used.get(k) for k in ("grow_policy", "learning_rate", "l2_leaf_reg", "max_ctr_complexity")}
            yield {
                "name": "CatBoost", "limits": kind, "seconds": seconds, "trees": cat.tree_count_,
                "predict": lambda cells, m=cat: m.predict_proba(text(cells))[:, 1] if binary else m.predict(text(cells)),
                "size": f"{between(cat.get_tree_leaf_counts())} leaves",
                "settings": settings, "gain": list(cat.get_feature_importance()),
            }  # fmt: skip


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


def half_row(tree, predicted, x_train, y_train, x_test, test):
    """Predictions where one-outcome leaves say (k + 0.5) / (n + 1), and those leaves as (rows, held-out rows)."""
    outcomes = {}
    for leaf, value in zip(tree.apply(x_train), y_train):
        outcomes.setdefault(leaf, []).append(value)
    pure = {leaf: v for leaf, v in outcomes.items() if len(set(v)) == 1}
    where = dict(zip(test, tree.apply(x_test)))
    changed = dict(predicted)
    for i in test:
        if where[i] in pure:
            values = pure[where[i]]
            changed[i] = (sum(values) + 0.5) / (len(values) + 1)
    return changed, [(len(v), sum(at == leaf for at in where.values())) for leaf, v in pure.items()]


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("dataset", nargs="?", default="churn")
    parser.add_argument("--type", choices=KINDS, help="compare on every dataset of this kind instead of one")
    parser.add_argument("--max-rows", type=int, default=15000, help="with --type: skip larger datasets")
    parser.add_argument("--max-columns", type=int, default=100, help="with --type: skip wider datasets")
    parser.add_argument("--target", help="target column (default: see above)")
    parser.add_argument("--depth", type=int, help="depth of the 'same' trees (default: no limit)")
    parser.add_argument("--min-rows", type=int, default=15, help="fewest rows in a leaf of the 'same' trees")
    parser.add_argument("--trees", type=int, default=50, help="trees in the forests (the library default is 200)")
    parser.add_argument("--encoding", default="contrast", help="leaf_encoding: contrast, one_hot, sum, target, ...")
    parser.add_argument("--terms", type=int, default=12, help="coefficients to print per leaf, strongest first")
    parser.add_argument("--leaves", type=int, default=8, help="leaves to describe, largest share of the error first")
    parser.add_argument("--worst", type=int, default=10, help="category levels to list at the end")
    parser.add_argument("--test-share", type=float, default=0.3, help="share of the rows held out for testing, such as 0.5")
    parser.add_argument("--seed", type=int, default=0, help="changes which rows are held out")
    args = parser.parse_args()
    if not 0 < args.test_share < 1:
        parser.error("--test-share must be between 0 and 1, such as 0.3")
    missing = [name for name in ("lightgbm", "catboost", "numpy") if importlib.util.find_spec(name) is None]
    if missing:
        print("Not every model is compared, add: " + " ".join(f"--with {name}" for name in missing))
    if args.type:
        compare_all(args)
    else:
        run(args)


def compare_all(args):
    """One line per dataset: the held-out error of every model, then the one-outcome leaves."""
    depth = "no depth limit" if args.depth is None else f"depth {args.depth}"
    measure = "log loss" if args.type == "binary" else "RMSE"
    print(f"Held-out {measure}, lower is better. 'same' limits: {depth}, at least {args.min_rows} rows in a leaf, {args.test_share:.0%} of rows held out")
    results, skipped = {}, []
    for name in KINDS[args.type]:
        data = load_dataset(name)
        size = len(next(iter(data["columns"].values()))), len(data["columns"]) - 1
        if size[0] > args.max_rows or size[1] > args.max_columns:
            skipped.append(f"{name} ({size[0]} x {size[1]})")
            continue
        try:
            errors, pure = run(argparse.Namespace(**vars(args) | {"dataset": name, "target": None}), data)
        except Exception as problem:  # noqa: BLE001 - one dataset must not stop the others
            print(f"  {name[:29]:<30}failed: {type(problem).__name__}: {str(problem)[:120]}", flush=True)
            continue
        if not results:
            print(f"\n  {'':<30}" + "".join(f"{model.replace('linear ', 'lin ').replace('average ', 'avg '):>12}" for model, _ in errors))
            print(f"  {'dataset':<30}" + "".join(f"{limits:>12}" for _, limits in errors))
        best = min(errors.values())
        print(f"  {name[:29]:<30}" + "".join(f"{f'{e:.4g}' + ('*' if e == best else ' '):>12}" for e in errors.values()), flush=True)
        results[name] = errors, pure
    print("  * best on that dataset")
    if skipped:
        print("\n  skipped for size (--max-rows, --max-columns): " + ", ".join(skipped))
    if args.type == "binary" and results:
        print("\n  One-outcome leaves: error now, and if only those leaves used the half-row rule")
        print(f"  {'dataset':<30}{'tree':<20}{'leaves':>7}{'new rows':>9}{'now':>9}{'half row':>9}")
        for name, (_, pure) in results.items():
            for tree, leaves, now, then in pure:
                if leaves:
                    print(f"  {name[:29]:<30}{tree:<20}{len(leaves):>7}{sum(n for _, n in leaves):>9}{now:>9.4f}{then:>9.4f}")


def run(args, data=None):
    """Compare the models on one dataset; describe the leaves too, unless --type is set."""
    say = (lambda *_, **__: None) if args.type else print
    data = data or load_dataset(args.dataset)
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
    cut = len(y) - round(args.test_share * len(y))
    if not 0 < cut < len(y):
        raise ValueError(f"--test-share {args.test_share} leaves no rows to train or test on")
    train, test = order[:cut], order[cut:]

    def loss(i, p):
        if binary:
            return -math.log(max(p if y[i] else 1 - p, 1e-15))
        return (y[i] - p) ** 2

    def score(ids, predicted):
        mean = sum(loss(i, predicted[i]) for i in ids) / len(ids)
        return mean if binary else math.sqrt(mean)

    say(f"{args.dataset}: {len(y)} rows, {len(names)} columns ({dtypes.count('categorical')} categorical)")
    say(f"Predicting {about}: trained on {len(train)} rows, tested on {len(test)} held-out rows")
    depth = "no depth limit" if args.depth is None else f"depth {args.depth}"
    say(f"'same' limits: {depth}, at least {args.min_rows} rows in a leaf\n")
    x_train, y_train, x_test = [rows[i] for i in train], [y[i] for i in train], [rows[i] for i in test]
    say(f"  {'model':<14}{'limits':<7}{'held-out':>9}{'training':>10}{'fit s':>7}{'trees':>7}  each tree has", flush=True)
    fits = []
    for fit in itertools.chain(
        our_fits(x_train, y_train, dtypes, names, binary, args), booster_fits(rows, x_train, y_train, dtypes, binary, args)
    ):
        fit["held_out"] = dict(zip(test, fit["predict"](x_test)))
        errors = score(test, fit["held_out"]), score(train, dict(zip(train, fit["predict"](x_train))))
        row = f"  {fit['name']:<14}{fit['limits']:<7}{errors[0]:>9.4g}{errors[1]:>10.4g}{fit['seconds']:>7.1f}{fit['trees']:>7}  {fit['size']}"
        say(row, flush=True)
        fits.append(fit)
    held = {(fit["name"], fit["limits"]): score(test, fit["held_out"]) for fit in fits}
    pure = []
    for fit in fits:
        if binary and fit["name"] in ("linear tree", "average tree"):
            changed, leaves = half_row(fit["model"], fit["held_out"], x_train, y_train, x_test, test)
            pure.append((f"{fit['name']}, {fit['limits']}", leaves, score(test, fit["held_out"]), score(test, changed)))
    if args.type:
        return held, pure
    if any(leaves for _, leaves, *_ in pure):
        print("\n  one-outcome leaves predict exactly 0 or 1; 'half row' is (k + 0.5) / (n + 1) in those leaves only")
        for name, leaves, now, then in pure:
            sizes = ", ".join(str(n) for n, _ in sorted(leaves, reverse=True)[:8])
            if leaves:
                print(f"  {name:<21}{len(leaves)} leaves, training rows {sizes}: error {now:.4g}, with the half row {then:.4g}")
    print("\n  settings")
    for fit in fits:
        shown = ", ".join(f"{k}={shorten_number(v)}" for k, v in fit["settings"].items())
        print(f"  {fit['name']:<14}{fit['limits']:<7}{shown}")
    print("\n  most used columns (ours: splits only, not the lines in the leaves)")
    for fit in fits:
        if sum(fit["gain"]) > 0:
            top = sorted(zip(fit["gain"], names), reverse=True)[:5]
            shown = ", ".join(f"{column} {value / sum(fit['gain']):.0%}" for value, column in top)
            print(f"  {fit['name']:<14}{fit['limits']:<7}{shown}")
    chosen = next(fit for fit in fits if (fit["name"], fit["limits"]) == ("linear tree", "same"))
    by_average = next(fit["held_out"] for fit in fits if (fit["name"], fit["limits"]) == ("average tree", "same"))
    tree, predicted = chosen["model"], chosen["held_out"]
    print("\nFrom here on: the linear tree with the 'same' limits\n")
    for message in chosen["warnings"]:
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
