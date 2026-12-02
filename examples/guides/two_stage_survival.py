"""Customer segments, then a churn curve per segment: unsupervised or supervised segmentation?

Usage:
    uv run --with openpyxl --with matplotlib python examples/guides/two_stage_survival.py
(matplotlib only draws the figure; without it the script skips the figure.)

Data: UCI Online Retail II (id 502, CC BY 4.0), about 1.07 million invoice lines of a UK
online gift retailer, 2009-12 to 2011-12. openpyxl reads the xlsx file; it is not a package
dependency. The loader returns every row unchanged. The cleaning, the snapshot day, the
features and the churn definition (90 consecutive days without a purchase, duration, censoring)
are written out in retail_snapshot.py, which this script and churn_risk_timing.py share.

Two ways to make segments, then the same second step for both
- Seg-U (unsupervised): ClusterModel(kind="pct") on recency, frequency and monetary value
  only (log scale for the last two, then standardised, because the clustering tree splits
  on variance). It never sees churn or spend. Rules read in natural units.
- Seg-S (supervised): a shallow ModelTree on the customer aggregates whose target is the
  customer's spend in the following 180 days (log scale, because spend has a very long
  tail). Why spend and not churn: the segments are then "value tiers" that stand on their own
  and the churn model of step two is not fitted twice to the same outcome. A second version
  uses only the three RFM features, so that the feature set is not what separates Seg-U from Seg-S.
- Step two, same for both: a churn survival curve per segment, fitted on the training
  customers of that segment (Seg-S: tree.retrain(..., leaf_family="survival"); Seg-U: one
  ModelTree(max_depth=0, leaf_family="survival") per cluster, that is a Kaplan-Meier curve).

Everything is judged on held-out customers (customer-level split, 30 percent test), repeated
over 20 seeds. Reads are associations in past data, not causes. Only mltreelib and the
standard library are used for the modelling.
"""

import math
import os
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import retail_snapshot as R
from mltreelib import ClusterModel, Metrics, ModelTree
from mltreelib.datasets import load_online_retail_ii

DEPTH, MIN_ROWS = 3, 100
RFM = ("recency_days", "frequency", "monetary")
RFM_IDX = [R.FEATURES.index(k) for k in RFM]
SEEDS = range(20)
SHOWN = (30, 60, 90, 120, 180)


class Rfm:
    """log1p of frequency and monetary, then z-scores fitted on the training rows; ``back`` undoes it for the rules."""

    def __init__(self, x_train):
        cols = [self._raw(x_train, k) for k in range(3)]
        self.mu = [R.mean(c) for c in cols]
        self.sd = [R.mean_sd(c)[1] for c in cols]
        self.back = {
            RFM[0]: lambda z: z * self.sd[0] + self.mu[0],
            RFM[1]: lambda z: math.expm1(z * self.sd[1] + self.mu[1]),
            RFM[2]: lambda z: math.expm1(z * self.sd[2] + self.mu[2]),
        }

    @staticmethod
    def _raw(x, k):
        f = (lambda v: v, math.log1p, math.log1p)[k]
        return [f(r[RFM_IDX[k]]) for r in x]

    def __call__(self, x):
        cols = [[(v - self.mu[k]) / self.sd[k] for v in self._raw(x, k)] for k in range(3)]
        return [list(r) for r in zip(*cols)]


def curve_of(model, row):
    return model.predict([row], kind="survival", times=R.GRID)[0]


def fit_seg_u(x, t, e):
    """Cluster on RFM (no outcome), then a Kaplan-Meier curve per cluster. Returns (labels, surv, rules)."""
    tf = Rfm(x)
    cm = ClusterModel(kind="pct", max_depth=DEPTH, min_rows=MIN_ROWS).fit(tf(x), col_names=list(RFM))
    lab = [l for l in cm.labels_]
    curves = {}
    for c in sorted(set(lab)):
        idx = [i for i, l in enumerate(lab) if l == c]
        km = ModelTree(max_depth=0, leaf_family="survival")
        km.fit(R.take(x, idx), (R.take(t, idx), R.take(e, idx)))
        curves[c] = curve_of(km, x[idx[0]])
    all_km = ModelTree(max_depth=0, leaf_family="survival")
    all_km.fit(x, (t, e))
    fallback = curve_of(all_km, x[0])

    def labels(xs):
        return cm.predict(tf(xs))

    def surv(xs):
        return [curves.get(l, fallback) for l in labels(xs)]

    rules = {r["cluster_id"]: R.rule_text(r["rule"].split(" AND "), tf.back) for r in cm.rules()}
    return labels, surv, rules


def fit_seg_s(x, t, e, spend, cols=None):
    """Shallow ModelTree on log spend, then tree.retrain(..., leaf_family='survival'). Returns (labels, surv, rules)."""
    cols = cols or list(range(len(R.FEATURES)))
    xs = [[r[j] for j in cols] for r in x]
    names = [R.FEATURES[j] for j in cols]
    tree = ModelTree(max_depth=DEPTH, min_rows=MIN_ROWS, prune="none")
    tree.fit(xs, [math.log1p(v) for v in spend], col_names=names)
    tree.retrain(xs, (t, e), leaf_family="survival")

    def pick(rows):
        return [[r[j] for j in cols] for r in rows]

    rules = {r.leaf_id: R.rule_text(r.conditions) for r in tree.extract_rules().rules}
    return (lambda rows: tree.apply(pick(rows)),
            lambda rows: tree.predict(pick(rows), kind="survival", times=R.GRID), rules)


def fit_flat(x, t, e):
    """No segments: one Kaplan-Meier curve for everybody."""
    km = ModelTree(max_depth=0, leaf_family="survival")
    km.fit(x, (t, e))
    curve = curve_of(km, x[0])
    return (lambda rows: [0] * len(rows)), (lambda rows: [curve for _ in rows]), {0: "all customers"}


def fit_tree(x, t, e):
    """Reference: single-stage survival tree (log-rank gain), it sees churn when it splits."""
    tr = ModelTree(max_depth=DEPTH, min_rows=MIN_ROWS, leaf_family="survival", gain="logrank")
    tr.fit(x, (t, e), col_names=R.FEATURES)
    rules = {r.leaf_id: R.rule_text(r.conditions) for r in tr.extract_rules().rules}
    return (lambda rows: tr.apply(rows),
            lambda rows: tr.predict(rows, kind="survival", times=R.GRID), rules)


def methods(d):
    return {
        "Seg-U  ClusterModel pct on RFM": lambda i: fit_seg_u([d["x"][k] for k in i], [d["t"][k] for k in i], [d["e"][k] for k in i]),
        "Seg-S  ModelTree on 6-month spend, all features": lambda i: fit_seg_s(
            R.take(d["x"], i), R.take(d["t"], i), R.take(d["e"], i), R.take(d["spend"], i)),
        "Seg-S  ModelTree on 6-month spend, RFM only": lambda i: fit_seg_s(
            R.take(d["x"], i), R.take(d["t"], i), R.take(d["e"], i), R.take(d["spend"], i), cols=RFM_IDX),
        "Reference: survival tree (log-rank), single stage": lambda i: fit_tree(
            R.take(d["x"], i), R.take(d["t"], i), R.take(d["e"], i)),
        "Reference: one Kaplan-Meier curve": lambda i: fit_flat(
            R.take(d["x"], i), R.take(d["t"], i), R.take(d["e"], i)),
    }


def shape(labels_train, rules):
    """Number of segments, effective number (1 / sum of squared shares), smallest share, mean conditions per rule."""
    n = len(labels_train)
    share = [labels_train.count(l) / n for l in sorted(set(labels_train))]
    lens = [text.count(" AND ") + 1 if text != "all customers" else 0 for l, text in rules.items() if l in set(labels_train)]
    return {"n_seg": len(share), "eff": 1 / sum(s * s for s in share), "min_share": min(share), "rule_len": R.mean(lens)}


def pct(v):
    return f"{v:.1%}"


def main():
    print("=" * 78)
    print("mltreelib: segmentation + churn on UCI Online Retail II")
    print("=" * 78)
    prep = R.prepare(load_online_retail_ii())
    print(f"Raw lines: {prep['n_lines']:,}; lines without customer ID (not used): {prep['n_no_id']:,}; "
          f"last data day: {date_of(prep['data_end'])}")
    snaps = {s: R.build_snapshot(prep, s) for s in R.ROLLING_SNAPSHOTS}
    d = snaps[R.MAIN_SNAPSHOT]
    n = len(d["ids"])
    print(f"\nMain snapshot {R.MAIN_SNAPSHOT}: {n:,} customers with a purchase in the 12 months before")
    print(f"Churned (90-day gap observed): {int(sum(d['e'])):,} ({sum(d['e']) / n:.1%}); "
          f"censored: {n - int(sum(d['e'])):,} ({1 - sum(d['e']) / n:.1%})")
    zero = sum(1 for v in d["t"] if v == 0)
    print(f"Duration 0 (no purchase in the 90 days after the snapshot): {zero:,} ({zero / n:.1%}); "
          f"median duration {sorted(d['t'])[n // 2]:.0f}; censored at {max(d['t']):.0f} days")
    print("Snapshots for the stability check: " + ", ".join(
        f"{s}: {len(v['ids']):,} customers, churn {sum(v['e']) / len(v['e']):.1%}" for s, v in snaps.items()))

    m = Metrics()
    fits = methods(d)
    obs = {h: R.churned_by(d["t"], d["e"], h) for h in R.CAL_HORIZONS}

    # ---- seed 0 in detail -------------------------------------------------------------
    tr, te = R.split(n, 0)
    print(f"\nSeed 0: train {len(tr):,}, held-out {len(te):,} customers")
    x_te, t_te, e_te = R.take(d["x"], te), R.take(d["t"], te), R.take(d["e"], te)
    detail = {}
    for name, fit in fits.items():
        labels, surv, rules = fit(tr)
        detail[name] = (labels, surv, rules)
    for name in list(fits)[:3]:
        labels, surv, rules = detail[name]
        lab_all = labels(d["x"])
        print(f"\n--- {name}: segments (all {n:,} customers routed; curves fitted on training customers) ---")
        print("| Seg | Rule | n | share | median recency | median frequency | median monetary | mean 6-month spend | "
              "S(30) | S(60) | S(90) | S(120) | S(180) |")
        print("| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        curves = surv(d["x"])
        for l in sorted(set(lab_all)):
            idx = [i for i, v in enumerate(lab_all) if v == l]
            col = lambda k: sorted(d["x"][i][R.FEATURES.index(k)] for i in idx)
            c = curves[idx[0]]
            print(f"| {l} | {rules.get(l, '?')} | {len(idx):,} | {pct(len(idx) / n)} | {col('recency_days')[len(idx) // 2]:.0f} | "
                  f"{col('frequency')[len(idx) // 2]:.0f} | {col('monetary')[len(idx) // 2]:,.0f} | "
                  f"{R.mean([d['spend'][i] for i in idx]):,.0f} | " + " | ".join(f"{c[h - 1]:.3f}" for h in SHOWN) + " |")
        print(f"\nHeld-out calibration per segment (predicted vs observed share churned by day h), {name}")
        lab_te = labels(x_te)
        s_te = surv(x_te)
        print("| Seg | n test | " + " | ".join(f"{h}d pred | {h}d obs" for h in R.CAL_HORIZONS) + " |")
        print("| ---: | ---: | " + " | ".join("---: | ---:" for _ in R.CAL_HORIZONS) + " |")
        for l in sorted(set(lab_te)):
            idx = [i for i, v in enumerate(lab_te) if v == l]
            cells = []
            for h in R.CAL_HORIZONS:
                cells.append(f"{1 - s_te[idx[0]][h - 1]:.3f} | "
                             f"{R.mean(R.churned_by(R.take(t_te, idx), R.take(e_te, idx), h)):.3f}")
            print(f"| {l} | {len(idx)} | " + " | ".join(cells) + " |")

    # ---- 20 seeds -------------------------------------------------------------------------
    score = {k: [] for k in fits}
    shapes = {k: [] for k in fits}
    labelings = {k: [] for k in fits}
    for seed in SEEDS:
        a, b = R.split(n, seed)
        xb, tb, eb = R.take(d["x"], b), R.take(d["t"], b), R.take(d["e"], b)
        for name, fit in fits.items():
            labels, surv, rules = fit(a)
            score[name].append(R.evaluate_curves(m, tb, eb, surv(xb)))
            shapes[name].append(shape(labels(R.take(d["x"], a)), rules))
            labelings[name].append(labels(d["x"]))

    # snapshot stability: seed-0 split in each snapshot, labels compared on the customers present in both
    snap_ari = {}
    for name in list(fits)[:4]:
        per = {}
        for s, v in snaps.items():
            tr_s, _ = R.split(len(v["ids"]), 0)
            labels, _, _ = methods(v)[name](tr_s)
            per[s] = dict(zip(v["ids"], labels(v["x"])))
        vals = []
        for s1, s2 in combinations(per, 2):
            common = sorted(set(per[s1]) & set(per[s2]))
            vals.append(R.ari([per[s1][c] for c in common], [per[s2][c] for c in common]))
        snap_ari[name] = vals

    print(f"\nHeld-out results, mean +/- sd over {len(SEEDS)} seeds (main snapshot)")
    print("| Method | C-index | IBS (days 1-180) | cal err 30d | cal err 60d | cal err 90d | cal err 180d |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, rows in score.items():
        cells = [f"{R.mean_sd([r[k] for r in rows])[0]:.4f} +/- {R.mean_sd([r[k] for r in rows])[1]:.4f}"
                 for k in ("c", "ibs", "cal30", "cal60", "cal90", "cal180")]
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("(cal err = share-weighted mean |mean predicted - observed| over segments, or over deciles of predicted risk "
          "when there are more than 20 distinct predictions; lower is better. One curve for everybody is one group, so its "
          "error is only calibration in the large and cannot be compared with methods that have many groups)")

    ref = score[list(fits)[0]]
    for name in list(fits)[1:3]:
        dc = [a["c"] - b["c"] for a, b in zip(ref, score[name])]
        di = [a["ibs"] - b["ibs"] for a, b in zip(ref, score[name])]
        print(f"Paired by seed, Seg-U minus [{name.strip()}]: C-index {R.mean_sd(dc)[0]:+.4f} (Seg-U higher in "
              f"{sum(v > 0 for v in dc)}/{len(dc)} seeds); IBS {R.mean_sd(di)[0]:+.4f} (Seg-U lower in {sum(v < 0 for v in di)}/{len(di)} seeds)")

    print(f"\nSegment shape and stability, mean over {len(SEEDS)} seeds (training customers)")
    print("| Method | segments | effective segments | smallest share | conditions per rule | ARI across seeds | ARI across snapshots |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in fits:
        sh = shapes[name]
        pairs = [R.ari(x, y) for x, y in combinations(labelings[name], 2)] if len(set(labelings[name][0])) > 1 else [1.0]
        cross = snap_ari.get(name)
        print(f"| {name} | {R.mean([s['n_seg'] for s in sh]):.1f} | {R.mean([s['eff'] for s in sh]):.2f} | "
              f"{pct(R.mean([s['min_share'] for s in sh]))} | {R.mean([s['rule_len'] for s in sh]):.1f} | "
              f"{R.mean_sd(pairs)[0]:.3f} +/- {R.mean_sd(pairs)[1]:.3f} | "
              f"{(f'{R.mean(cross):.3f}' if cross else 'n/a')} |")
    print("(ARI: adjusted Rand index, 1 = identical segments, 0 = no better than chance; across seeds = all 190 pairs of "
          "training splits, labels applied to all customers; across snapshots = the 6 pairs of the four snapshot dates, "
          "customers present in both)")

    try:
        draw(detail, list(fits)[:2], d, te)
    except ImportError:
        print("\nmatplotlib is not installed: figure skipped (use --with matplotlib).")


def date_of(ordinal):
    from datetime import date
    return date.fromordinal(ordinal).isoformat()


def draw(detail, names, d, te, out_dir="docs/assets"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    x_te = R.take(d["x"], te)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200, sharey=True)
    for ax, name in zip(axes, names):
        labels, surv, _ = detail[name]
        lab, curves = labels(x_te), surv(x_te)
        for l in sorted(set(lab)):
            idx = [i for i, v in enumerate(lab) if v == l]
            ax.step(R.GRID, curves[idx[0]], where="post", label=f"Segment {l} (n={len(idx)})")
        ax.set_title(name.split("  ")[0] + ": " + name.split("  ")[1])
        ax.set_xlabel("Days after the snapshot")
        for h in (30, 60, 90):
            ax.axvline(h, color="grey", lw=0.6, ls=":")
        ax.legend(frameon=False, fontsize=7)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Share of customers not yet churned")
    axes[0].set_ylim(0, 1.02)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out_dir, f"two_stage_survival_cohorts.{ext}"))
    plt.close(fig)
    print(f"\nSaved {out_dir}/two_stage_survival_cohorts.png and .svg")


if __name__ == "__main__":
    main()
