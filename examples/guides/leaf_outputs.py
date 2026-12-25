"""Leaf outputs: read the fitted model of every leaf and see where it misses, on any dataset.

Fits a linear tree on 70% of the rows, then prints for each leaf its rule, its
coefficients (one per category level, against a baseline level), and its error on the
held-out 30%. "effect" is the coefficient times the spread of its column in the leaf, so
terms with different units compare. It ends with the category levels that lose the most.

Usage:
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


def leaf_rules(tree):
    """The conditions that lead to each leaf, by leaf id, read from the printed tree."""
    conditions, ends = {1: ""}, []
    for number, text, leaf in re.findall(r"^ *(\d+)\) (.*?) \d+ [-+.\de]+ [-+.\de]+ *(\*?) *$", str(tree), re.MULTILINE):
        number = int(number)
        if number > 1:
            before = conditions[number // 2]
            conditions[number] = f"{before} and {text}" if before else text
        if leaf:
            ends.append(conditions[number] or "all rows")
    leaves = tree.leaves()
    if len(ends) != len(leaves):
        raise RuntimeError("the printed tree does not list every leaf")
    return {leaf["id"]: rule for leaf, rule in zip(leaves, ends)}


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("dataset", nargs="?", default="churn")
    parser.add_argument("--target", help="target column (default: see above)")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--encoding", default="contrast", help="leaf_encoding: contrast, one_hot, sum, target, ...")
    parser.add_argument("--terms", type=int, default=12, help="coefficients to print per leaf, strongest first")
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
    _, by_average, _ = fit("mean")
    print(f"{args.dataset}: {len(y)} rows, {len(names)} columns ({dtypes.count('categorical')} categorical)")
    print(f"Predicting {about} on {len(test)} held-out rows")
    print(f"  linear leaves {score(test, predicted):.4g}   average leaves {score(test, by_average):.4g}\n")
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
    rules = leaf_rules(tree)
    total = sum(loss(i, predicted[i]) for i in test)

    for number, leaf in leaves.items():
        held_out = groups.get(number, [])
        print("-" * 78)
        print(f"Leaf {leaf['id']}: {rules[number]}")
        if held_out:
            share = sum(loss(i, predicted[i]) for i in held_out) / total
            print(
                f"  {len(fitted[number])} training rows, {len(held_out)} held-out rows; error "
                f"{score(held_out, predicted):.4g} (average leaf {score(held_out, by_average):.4g}), "
                f"{share:.0%} of the total error"
            )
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
