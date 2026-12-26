"""Two stages on two tables: a churn classification tree on customers, then survival leaves on all their purchases.

Usage:
    uv run --with openpyxl --with matplotlib python examples/guides/two_stage_full_data.py
(matplotlib only draws the figure; without it the script skips the figure.)

Stage 1, one row per customer: features from the 12 months before the snapshot, target
"churned within 90 days". A shallow classification ModelTree gives the segments.
Stage 2, one row per purchase day: days until that customer's next purchase day, censored at the
end of the data when there is none. Every row carries its customer's stage-1 features, so all
rows of a customer go to the same leaf, and retrain() fits each leaf's curve on those rows only.
No survival tree is grown.

Customers are split before stage 1, so held-out customers appear in neither stage. A frequent
buyer has more purchase rows and so more weight in a leaf's curve.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import retail_snapshot as R
from mltreelib import ModelTree
from mltreelib.datasets import load_online_retail_ii

DEPTH, MIN_ROWS, SEED = 3, 100, 0
DAYS = (30, 60, 90, 180)


def purchase_rows(ids, x, prep):
    """Full data: (customer features, days to the next purchase day, 1 = purchased again / 0 = censored)."""
    rows, time, event = [], [], []
    for cid, features in zip(ids, x):
        days = sorted({line[0] for line in prep["buy"][cid]})
        for day, following in zip(days, days[1:] + [None]):
            rows.append(features)
            time.append(float((following or prep["data_end"]) - day))
            event.append(0.0 if following is None else 1.0)
    return rows, time, event


def two_stage(ids, x, churned, prep):
    tree = ModelTree(max_depth=DEPTH, min_rows=MIN_ROWS, prune="none", leaf="mean", leaf_family="binomial", gain="deviance")
    tree.fit(x, churned, col_names=R.FEATURES)
    risk = dict(zip(tree.apply(x), (p[-1] if isinstance(p, (list, tuple)) else p for p in tree.predict_proba(x))))
    rows, time, event = purchase_rows(ids, x, prep)
    tree.retrain(rows, (time, event), leaf_family="survival")
    return tree, risk


def main():
    prep = R.prepare(load_online_retail_ii())
    d = R.build_snapshot(prep)
    churned = R.churned_by(d["t"], d["e"], 90)
    train, test = R.split(len(d["ids"]), SEED)
    ids, x = R.take(d["ids"], train), R.take(d["x"], train)
    tree, risk = two_stage(ids, x, R.take(churned, train), prep)

    n_rows = len(purchase_rows(ids, x, prep)[0])
    print(f"Stage 1: {len(ids):,} training customers, one row each, {R.mean(R.take(churned, train)):.1%} churned within 90 days")
    print(f"Stage 2: {n_rows:,} purchase days of the same customers\n")

    test_ids, test_x = R.take(d["ids"], test), R.take(d["x"], test)
    test_churned = R.take(churned, test)
    rules = {r.leaf_id: R.rule_text(r.conditions) for r in tree.extract_rules().rules}
    customers, held_out = tree.apply(x), tree.apply(test_x)
    print("Share of purchases NOT yet followed by another one after h days: leaf curve / held-out customers")
    print("| Leaf | Rule | Churn risk | Customers | Purchase rows | " + " | ".join(f"{h} days" for h in DAYS) + " |")
    print("| ---: | :--- | ---: | ---: | ---: |" + " ---: |" * len(DAYS))
    curves = {}
    for leaf in sorted(risk, key=risk.get):
        members = [i for i, l in enumerate(customers) if l == leaf]
        n = len(purchase_rows(R.take(ids, members), R.take(x, members), prep)[0])
        row = [x[members[0]]]
        curves[leaf] = tree.predict(row, kind="survival", times=list(range(181)))[0]
        out = [i for i, l in enumerate(held_out) if l == leaf]
        rows, time, event = purchase_rows(R.take(test_ids, out), R.take(test_x, out), prep)
        seen = ModelTree(max_depth=0, leaf_family="survival").fit(rows, (time, event)).predict(rows[:1], kind="survival", times=list(DAYS))[0]
        cells = " | ".join(f"{curves[leaf][h]:.2f} / {s:.2f}" for h, s in zip(DAYS, seen))
        print(f"| {leaf} | {rules[leaf]} | {risk[leaf]:.0%} | {len(members):,} | {n:,} | {cells} |")
    print(f"\nHeld-out customers: {len(test_ids):,}, {R.mean(test_churned):.1%} churned within 90 days")
    draw(curves, rules, risk)


def draw(curves, rules, risk, path="docs/assets/two_stage_full_data.svg"):
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed: figure skipped")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6.5))
    colours = plt.get_cmap("viridis")
    for k, (leaf, curve) in enumerate(curves.items()):
        ax.step(range(len(curve)), curve, where="post", color=colours(k / max(len(curves) - 1, 1)), label=f"{risk[leaf]:.0%} risk: {rules[leaf]}")
    ax.set(xlabel="Days since a purchase", ylabel="Share with no further purchase yet", ylim=(0, 1), title="Stage 1 finds the segments, stage 2 fits a curve on every purchase in them")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), title="Stage-1 churn risk and rule")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".svg", ".png"), dpi=110, bbox_inches="tight")
    print(f"Saved {path} and .png")


if __name__ == "__main__":
    main()
