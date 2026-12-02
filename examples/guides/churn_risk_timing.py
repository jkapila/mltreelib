"""When will a customer churn? Supervised stage one on churn risk, then a survival curve per leaf.

Usage:
    uv run --with openpyxl --with matplotlib python examples/guides/churn_risk_timing.py
(matplotlib only draws the figure; without it the script skips the figure.)

Data and snapshot: UCI Online Retail II, one snapshot day, every customer with a purchase in
the 12 months before it, features from the look-back only, churn = 90 consecutive days without
a purchase. The cleaning, the duration and the censoring rule are written out in
retail_snapshot.py (shared with two_stage_survival.py).

Stage one is a shallow ModelTree supervised on churn risk, in three ways
- B, binary: "churned within 90 days" (mean leaf, binomial family).
- A, multiclass: the day the customer's life ended, in four classes 0-30, 31-60, 61-90
  and more than 90 days (softmax leaf).
- A-ordinal: regression on the duration capped at 180 days, which keeps the order of the
  classes that the multiclass tree ignores.
Stage two: tree.retrain(..., leaf_family="survival") gives every leaf its own survival curve,
so one model answers "how likely by 30, 60, 90 days" and also "what happens after day 90".

Honesty, three ways, to see whether choosing the splits and estimating the curves on the same
customers matters
- none: the tree is fitted and retrained on all training customers.
- flag: ModelTree(honesty=True, honesty_fraction=0.5) at stage one (splits chosen on half of the
  rows), then retrain on all training customers.
- split: the tree is fitted on one random half of the training customers and the leaf survival
  curves are estimated on the other half, which the splits never saw.

Baselines: three separate 30/60/90-day classifiers (the status quo), a single-stage survival
tree (ModelTree(leaf_family="survival", gain="logrank")), and one Kaplan-Meier curve.
Judged on held-out customers over 20 seeds. Associations in past data, not causes. Only
mltreelib and the standard library are used for the modelling.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import retail_snapshot as R
from mltreelib import Metrics, ModelTree
from mltreelib.datasets import load_online_retail_ii

DEPTH, MIN_ROWS = 3, 100
SEEDS = range(20)
HORIZONS = (30, 60, 90)
KINDS = {"B": "B  binary churn <= 90 days", "A": "A  multiclass 0-30/31-60/61-90/>90",
         "O": "A-ordinal  capped duration (regression)"}
HONESTY = ("none", "flag", "split")
SHOWN = (30, 60, 90, 120, 180)


def pct(v):
    return f"{v:.1%}"


def stage1_target(kind, t, e):
    if kind == "B":
        return R.churned_by(t, e, 90)
    if kind == "A":
        return [0 if (ev == 1 and tt <= 30) else 1 if (ev == 1 and tt <= 60) else 2 if (ev == 1 and tt <= 90) else 3
                for tt, ev in zip(t, e)]
    return [min(tt, 180.0) for tt in t]


def make_tree(kind, honesty, seed):
    kw = dict(max_depth=DEPTH, min_rows=MIN_ROWS, prune="none", leaf="mean")  # mean leaf: one estimate per leaf
    if kind == "B":
        kw.update(leaf_family="binomial", gain="deviance")
    elif kind == "A":
        kw.update(leaf_family="softmax")
    if honesty == "flag":
        kw.update(honesty=True, honesty_fraction=0.5, seed=seed)
    return ModelTree(**kw)


def two_stage(kind, honesty, d, idx, seed):
    """Stage one on churn risk, stage two survival per leaf. Returns the retrained tree and its leaf rules."""
    x, t, e = R.take(d["x"], idx), R.take(d["t"], idx), R.take(d["e"], idx)
    tree = make_tree(kind, honesty, seed)
    if honesty == "split":
        s, r = R.split(len(idx), seed, test_size=0.5)
        tree.fit(R.take(x, s), stage1_target(kind, R.take(t, s), R.take(e, s)), col_names=R.FEATURES)
        risk = leaf_risk(tree, kind, x)
        tree.retrain(R.take(x, r), (R.take(t, r), R.take(e, r)), leaf_family="survival")
    else:
        tree.fit(x, stage1_target(kind, t, e), col_names=R.FEATURES)
        risk = leaf_risk(tree, kind, x)
        tree.retrain(x, (t, e), leaf_family="survival")
    return tree, risk


def leaf_risk(tree, kind, x):
    """Stage-one leaf estimate (before retraining): churn probability, class probabilities or mean capped duration."""
    leaves = tree.apply(x)
    if kind == "O":
        pred = tree.predict(x)
    else:
        pred = tree.predict_proba(x)
    return {l: pred[leaves.index(l)] for l in set(leaves)}


def surv_fn(tree):
    return lambda rows: tree.predict(rows, kind="survival", times=R.GRID)


def fit_baselines(d, idx):
    x, t, e = R.take(d["x"], idx), R.take(d["t"], idx), R.take(d["e"], idx)
    clfs = {}
    for h in HORIZONS:
        c = ModelTree(leaf="mean", leaf_family="binomial", gain="deviance", max_depth=DEPTH, min_rows=MIN_ROWS, prune="none")
        c.fit(x, R.churned_by(t, e, h), col_names=R.FEATURES)
        clfs[h] = c
    single = ModelTree(max_depth=DEPTH, min_rows=MIN_ROWS, leaf_family="survival", gain="logrank")
    single.fit(x, (t, e), col_names=R.FEATURES)
    km = ModelTree(max_depth=0, leaf_family="survival")
    km.fit(x, (t, e), col_names=R.FEATURES)
    return clfs, single, km


def class_probs(clf, x):
    return [r[-1] if isinstance(r, (list, tuple)) else r for r in clf.predict_proba(x)]


def evaluate_classifiers(m, clfs, x, t, e):
    p = {h: class_probs(clfs[h], x) for h in HORIZONS}
    res = m.survival(t, e, p[90])
    out = {"c": res["harrell_c"], "ibs": None}
    for h in R.CAL_HORIZONS:
        out[f"cal{h}"] = R.calibration_error(p[h], R.churned_by(t, e, h)) if h in HORIZONS else None
    out["incoherent"] = R.mean([0.0 if (a <= b + 1e-12 and b <= c + 1e-12) else 1.0 for a, b, c in zip(p[30], p[60], p[90])])
    return out


def rule_of(tree):
    return {r.leaf_id: R.rule_text(r.conditions) for r in tree.extract_rules().rules}


def fmt_risk(kind, v):
    if kind == "B":
        v = v[-1] if isinstance(v, (list, tuple)) else v
        return f"P(churn<=90d) {v:.3f}"
    if kind == "A":
        return "classes " + "/".join(f"{p:.2f}" for p in v)
    return f"mean capped duration {v:.1f}"


def main():
    print("=" * 78)
    print("mltreelib: churn risk, then churn timing, on UCI Online Retail II")
    print("=" * 78)
    prep = R.prepare(load_online_retail_ii())
    d = R.build_snapshot(prep, R.MAIN_SNAPSHOT)
    n = len(d["ids"])
    ne = int(sum(d["e"]))
    print(f"Snapshot {R.MAIN_SNAPSHOT}: {n:,} customers with a purchase in the 12 months before; "
          f"churned {ne:,} ({ne / n:.1%}), censored {n - ne:,} ({1 - ne / n:.1%}) at {max(d['t']):.0f} days")
    for h in (30, 60, 90, 120, 180):
        print(f"  share whose life ended within {h:>3} days: {pct(R.mean(R.churned_by(d['t'], d['e'], h)))}")
    cls = stage1_target("A", d["t"], d["e"])
    print("  four classes 0-30 / 31-60 / 61-90 / >90: " + " / ".join(pct(cls.count(k) / n) for k in range(4)))

    m = Metrics()
    # ---- seed 0 in detail -----------------------------------------------------------------
    tr, te = R.split(n, 0)
    x_te, t_te, e_te = R.take(d["x"], te), R.take(d["t"], te), R.take(d["e"], te)
    print(f"\nSeed 0: train {len(tr):,}, held-out {len(te):,} customers")
    trees = {}
    for kind in KINDS:
        for hon in HONESTY:
            trees[kind, hon] = two_stage(kind, hon, d, tr, 0)
    for kind in KINDS:
        for hon in ("none", "split"):
            tree, risk = trees[kind, hon]
            rules = rule_of(tree)
            lab, surv = tree.apply(x_te), surv_fn(tree)(x_te)
            print(f"\n--- Stage 1 {KINDS[kind]}, honesty {hon}: leaves (held-out customers; curves from survival retrain) ---")
            print("| Leaf | Rule | Stage-1 estimate | n test | " + " | ".join(f"S({h}) pred" for h in SHOWN)
                  + " | obs churned <=90 | obs churned <=120 | obs churned <=180 |")
            print("| ---: | :--- | :--- | ---: | " + " | ".join("---:" for _ in SHOWN) + " | ---: | ---: | ---: |")
            for l in sorted(set(lab), key=lambda l: surv[lab.index(l)][89], reverse=True):
                idx = [i for i, v in enumerate(lab) if v == l]
                c = surv[idx[0]]
                ob = [R.mean(R.churned_by(R.take(t_te, idx), R.take(e_te, idx), h)) for h in (90, 120, 180)]
                print(f"| {l} | {rules.get(l, '?')} | {fmt_risk(kind, risk[l]) if l in risk else 'n/a'} | {len(idx)} | "
                      + " | ".join(f"{c[h - 1]:.3f}" for h in SHOWN) + " | " + " | ".join(f"{v:.3f}" for v in ob) + " |")
            if kind == "B":
                low = sorted(set(lab), key=lambda l: surv[lab.index(l)][89], reverse=True)[:2]
                for l in low:
                    c = surv[lab.index(l)]
                    print(f"  long tail, leaf {l}: S(90) {c[89]:.3f}; of customers still active at 90 days, "
                          f"{c[119] / c[89]:.1%} are still active at 120 and {c[179] / c[89]:.1%} at 180")

    # ---- 20 seeds ---------------------------------------------------------------------------
    names = [f"{KINDS[k]}, honesty {h}" for k in KINDS for h in HONESTY]
    score = {nm: [] for nm in names}
    for extra in ("Three classifiers (30/60/90)", "Single-stage survival tree (logrank)", "One Kaplan-Meier curve"):
        score[extra] = []
    leaves = {nm: [] for nm in names}
    for seed in SEEDS:
        a, b = R.split(n, seed)
        xb, tb, eb = R.take(d["x"], b), R.take(d["t"], b), R.take(d["e"], b)
        for kind in KINDS:
            for hon in HONESTY:
                tree, _ = two_stage(kind, hon, d, a, seed)
                nm = f"{KINDS[kind]}, honesty {hon}"
                score[nm].append(R.evaluate_curves(m, tb, eb, surv_fn(tree)(xb)))
                leaves[nm].append(len(set(tree.apply(xb))))
        clfs, single, km = fit_baselines(d, a)
        score["Three classifiers (30/60/90)"].append(evaluate_classifiers(m, clfs, xb, tb, eb))
        score["Single-stage survival tree (logrank)"].append(R.evaluate_curves(m, tb, eb, surv_fn(single)(xb)))
        score["One Kaplan-Meier curve"].append(R.evaluate_curves(m, tb, eb, surv_fn(km)(xb)))

    print(f"\nHeld-out results, mean +/- sd over {len(SEEDS)} seeds (main snapshot)")
    print("| Method | leaves | C-index | IBS (days 1-180) | cal err 30d | cal err 60d | cal err 90d | cal err 180d |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for nm, rows in score.items():
        cells = []
        for k in ("c", "ibs", "cal30", "cal60", "cal90", "cal180"):
            vals = [r[k] for r in rows if r[k] is not None]
            cells.append("n/a" if not vals else "{:.4f} +/- {:.4f}".format(*R.mean_sd(vals)))
        nl = f"{R.mean(leaves[nm]):.1f}" if nm in leaves else ("3 x 8" if "classifiers" in nm else "-")
        print(f"| {nm} | {nl} | " + " | ".join(cells) + " |")
    print("(cal err = share-weighted mean |mean predicted - observed| over groups of equal prediction, or deciles of "
          "predicted risk when more than 20 distinct predictions; lower is better. The classifiers have no curve: "
          "C-index uses the 90-day probability as risk, no IBS, no 180-day value. Leaves counted on held-out routing.)")
    print("\nHonesty, paired by seed (variant minus no honesty; IBS and 90-day calibration error lower is better)")
    for kind in KINDS:
        base = score[f"{KINDS[kind]}, honesty none"]
        for hon in ("flag", "split"):
            other = score[f"{KINDS[kind]}, honesty {hon}"]
            di = [o["ibs"] - b["ibs"] for o, b in zip(other, base)]
            dc = [o["cal90"] - b["cal90"] for o, b in zip(other, base)]
            dk = [o["c"] - b["c"] for o, b in zip(other, base)]
            print(f"  {KINDS[kind]}, {hon}: IBS {R.mean(di):+.4f} (better in {sum(v < 0 for v in di)}/{len(di)} seeds), "
                  f"cal err 90d {R.mean(dc):+.4f} (better in {sum(v < 0 for v in dc)}/{len(dc)}), C-index {R.mean(dk):+.4f}")

    inc = [r["incoherent"] for r in score["Three classifiers (30/60/90)"]]
    mu, sd = R.mean_sd(inc)
    print(f"\nThree classifiers: customers whose 30/60/90-day probabilities do not rise with the horizon: "
          f"{pct(mu)} +/- {pct(sd)} (mean +/- sd over {len(SEEDS)} seeds). Survival curves cannot do this by construction.")

    try:
        draw(trees, d, te)
    except ImportError:
        print("\nmatplotlib is not installed: figure skipped (use --with matplotlib).")


def draw(trees, d, te, out_dir="docs/assets"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    x_te = R.take(d["x"], te)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    tree, _ = trees["B", "none"]
    lab, curves = tree.apply(x_te), surv_fn(tree)(x_te)
    for l in sorted(set(lab), key=lambda l: curves[lab.index(l)][89], reverse=True):
        idx = [i for i, v in enumerate(lab) if v == l]
        ax.step(R.GRID, curves[idx[0]], where="post", label=f"Leaf {l} (n={len(idx)})")
    for h in (30, 60, 90):
        ax.axvline(h, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("Days after the snapshot")
    ax.set_ylabel("Share of customers not yet churned")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out_dir, f"churn_risk_timing_leaves.{ext}"))
    plt.close(fig)
    print(f"\nSaved {out_dir}/churn_risk_timing_leaves.png and .svg")


if __name__ == "__main__":
    main()
