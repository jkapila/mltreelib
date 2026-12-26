"""Choose the rule for the leaf data checks (spec 41) by measurement.

A linear ModelTree is fitted, then candidate rules score each numeric cell as
``|value - leaf median| / scale`` from the leaf's training rows; a cell is
flagged when the score is above k. The first rules differ only in the scale used
when the leaf's quartiles are equal. ``floor`` also raises tiny scales to a tenth
of the training IQR; ``wide4`` and ``wide2`` further raise the scale to the leaf's
1%-99% width over 4 or 2, for long-tailed columns; ``wide4_table`` adds the same
test against the whole training table. ``decile`` is ``ancestor_rsd`` with the
scale never below half the leaf's 10%-90% width, which up to a tenth of bad
values stretch less than they do the 1%-99% width (about a tenth of a leaf or
more and it widens too); ``decile_floor`` also applies the floor. Nothing in the library changes and no
value is repaired.

    uv run --no-sync python benchmarks/suites/leaf_data_checks.py
    uv run --no-sync python benchmarks/suites/leaf_data_checks.py --datasets diamonds --depths 6 --k 10 15

Sections: flags per dataset (one line each), rows known to be bad (diamonds,
Food_Delivery_Time), planted errors, cells in leaves with equal quartiles, and a
table of every rule and k. The full run takes about ten minutes. Flags on real data are not proven
false alarms.
"""

import argparse
import json
import os
import warnings
from collections import Counter, defaultdict

for _v in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import numpy as np  # noqa: E402

from mltreelib import ModelTree  # noqa: E402
from mltreelib.datasets import load_dataset  # noqa: E402

TARGETS = {
    "diamonds": "price",
    "Food_Delivery_Time": "Time_taken(min)",
    "healthcare_insurance_expenses": "charges",
    "churn": "CustomerChurned",
    "credit-g": "good_or_bad_customer",
    "wine_quality": "median_wine_quality",
    "miami_housing": "SALE_PRC",
    "online_shoppers_intention": "Revenue",
    "Bank_Customer_Churn": "churn",
    "taiwanese_bankruptcy_prediction": "Bankrupt",
    "seismic-bumps": "HighEnergySeismicBump",
    "GiveMeSomeCredit": "FinancialDistressNextTwoYears",
    "houses": "LnMedianHouseValue",
    "bank-marketing": "SubscribeTermDeposit",
}
# Not used while the rules were designed; run with --datasets to check a choice.
HELD_BACK = {
    "heloc": "RiskPerformance",
    "physiochemical_protein": "ResidualSize",
    "credit_card_clients_default": "DefaultOnPaymentNextMonth",
    "superconductivity": "critical_temp",
}
# name@time: train on the earliest rows, test on the latest.
TIME_COL = {"miami_housing": "month_sold", "online_shoppers_intention": "Month"}
# Rows that are wrong on their face: (columns at fault, row mask). Other flagged rows are
# counted separately, so these finds do not look like false alarms.
def known_bad(data):
    col = lambda n: data.Z[:, data.num.index(data.names.index(n))]
    if data.name == "diamonds":
        x, y, z = col("x"), col("y"), col("z")
        bad = (np.minimum(np.minimum(x, y), z) <= 0) | (np.maximum(y, z) > 20)
        assert bad.sum() == 23, bad.sum()
        return ["x", "y", "z"], bad
    if data.name == "Food_Delivery_Time":  # deliveries in India: 0 or negative coordinates
        names = [f"{a}_{b}" for a in ("Restaurant", "Delivery_location") for b in ("latitude", "longitude")]
        return names, np.any([(np.abs(col(n)) < 1) | (col(n) < 0) for n in names], axis=0)
    return None


MONTHS = "Jan Feb Mar Apr May June Jul Aug Sep Oct Nov Dec".split()
PLANT_SETS = ("miami_housing", "wine_quality", "churn")
PLANTS = {"x10": lambda v: v * 10, "x100": lambda v: v * 100, "zero": lambda v: v * 0}
RULES = ("silent", "sd", "p1_99", "root", "ancestor", "ancestor_rsd", "floor", "any", "wide4", "wide2", "wide4_table", "decile", "decile_floor")
SCOPES = ("used", "all")


class Data:
    def __init__(self, name):
        base = name.split("@")[0]
        d = load_dataset(base)
        cols = dict(d["columns"])
        target = {**TARGETS, **HELD_BACK}[base]
        y = cols.pop(target)
        if d["dtypes"][target] == "categorical":
            rare = min(Counter(y).items(), key=lambda kv: (kv[1], kv[0]))[0]
            y = [float(v == rare) for v in y]
        self.name, self.y = name, np.array(y, float)
        self.names = list(cols)
        self.dtypes = [d["dtypes"][c] for c in self.names]
        self.rows = [list(r) for r in zip(*cols.values())]
        self.num = [j for j, t in enumerate(self.dtypes) if t == "numeric"]
        self.Z = np.array(
            [[np.nan if v is None else float(v) for v in cols[self.names[j]]] for j in self.num]
        ).T
        self.order = None
        if "@" in name:
            t = cols[TIME_COL[base]]
            key = [MONTHS.index(v) if isinstance(v, str) else v for v in t]
            self.order = np.argsort(key, kind="stable")

    def split(self, seed):
        n = len(self.y)
        p = self.order if self.order is not None else np.random.default_rng(seed).permutation(n)
        return p[: int(0.7 * n)], p[int(0.7 * n) :]


class Fitted:
    """A linear tree plus, per leaf, the median and the scale of every rule."""

    def __init__(self, data, rows, y, Z, depth):
        self.data = data
        self.model = ModelTree(max_depth=depth, leaf="linear")
        self.model.fit(rows, y.tolist(), dtypes=data.dtypes, col_names=data.names)
        tree = json.loads(self.model.to_json())["model"]
        nodes = tree["nodes"]
        leaf_of = np.array(self.model.apply(rows))
        col_at = {j: i for i, j in enumerate(data.num)}
        lines = {}
        for leaf in self.model.leaves():
            fb = leaf["na_fallback"]
            cols = set(leaf["cols"]) | set(fb["cols"] if fb else ())
            lines[leaf["id"]] = {i for i, j in enumerate(data.num) if data.names[j] in cols}
        n_leaves, p = len(lines), len(data.num)
        self.med = np.full((n_leaves, p), np.nan)
        self.used = np.zeros((n_leaves, p), bool)
        self.iqr = np.zeros((n_leaves, p))
        self.scale = {r: np.zeros((n_leaves, p)) for r in RULES}

        root_stats = _stats(Z)
        self.root_iqr = root_stats["iqr"]
        self.root_med = root_stats["med"]
        wide = np.maximum(root_stats["iqr"], root_stats["range"] / 4)
        wide = np.where(wide > 0, wide, root_stats["sd"])
        self.root_wide = np.where(wide > 0, wide, np.nan)

        def walk(i, path, anc):
            node = nodes[i]
            if node["split"] is None or node["left"] is None:
                lid = node["leaf_id"]
                return [(lid, path, anc)], np.flatnonzero(leaf_of == lid)
            col = node["split"]["col"]
            path = path | ({col_at[col]} if col in col_at else set())
            here = []  # this node's IQR, filled once its rows are known
            left, lrows = walk(node["left"], path, anc + [here])
            right, rrows = walk(node["right"], path, anc + [here])
            members = np.concatenate([lrows, rrows])
            here.append(_stats(Z[members])["iqr"])
            return left + right, members

        leaves, _ = walk(tree["root"], set(), [])
        for lid, path, anc in leaves:
            s = _stats(Z[leaf_of == lid])
            iqr = s["iqr"]
            self.med[lid], self.iqr[lid] = s["med"], iqr
            self.used[lid, sorted(path | lines[lid])] = True
            up = iqr
            for a in reversed(anc):
                up = np.where(up > 0, up, a[0])
            floor = np.maximum(iqr, self.root_iqr / 10)
            flat = ~(iqr > 0)
            for rule, scale in (
                ("silent", iqr),
                ("sd", np.where(flat, s["sd"], iqr)),
                ("p1_99", np.where(flat, s["range"], iqr)),
                ("root", np.where(flat, self.root_iqr, iqr)),
                ("ancestor", up),
                ("ancestor_rsd", np.where(up > 0, up, root_stats["sd"])),
                ("floor", np.where(floor > 0, floor, root_stats["sd"])),
                ("any", np.where(flat, 1e-300, iqr)),
                ("decile", np.maximum(np.where(up > 0, up, root_stats["sd"]), s["decile"] / 2)),
                (
                    "decile_floor",
                    np.maximum(
                        np.where(up > 0, up, root_stats["sd"]),
                        np.maximum(s["decile"] / 2, self.root_iqr / 10),
                    ),
                ),
                *(
                    (name, np.where((w := np.maximum(floor, s["range"] / c)) > 0, w, root_stats["sd"]))
                    for name, c in (("wide4", 4), ("wide2", 2), ("wide4_table", 4))
                ),
            ):
                self.scale[rule][lid] = np.where(scale > 0, scale, np.nan)

    def scores(self, rows, Z, rule):
        leaf = np.array(self.model.apply(rows))
        with np.errstate(invalid="ignore", over="ignore"):
            s = np.abs(Z - self.med[leaf]) / self.scale[rule][leaf]
            if rule == "wide4_table":
                s = np.fmax(s, np.abs(Z - self.root_med) / self.root_wide)
        return np.nan_to_num(s, nan=0.0, posinf=np.inf), self.used[leaf], leaf


def _stats(Z):
    """Per column median, IQR, SD, 10%-90% and 1%-99% widths (linear quantiles, missing skipped)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanpercentile(Z, [1, 10, 25, 50, 75, 90, 99], axis=0)
        sd = np.nanstd(Z, axis=0)
    return {"med": q[3], "iqr": q[4] - q[2], "sd": sd, "range": q[6] - q[0], "decile": q[5] - q[1]}


def run_splits(data, depth, args, totals):
    """Flag counts for the training and held-out rows, added into ``totals``."""
    reg = []
    known = known_bad(data)
    for seed in range(1 if data.order is not None else args.splits):
        tr, te = data.split(seed)
        fit = Fitted(data, [data.rows[i] for i in tr], data.y[tr], data.Z[tr], depth)
        for phase, ix in (("fit", tr), ("pred", te)):
            rows = [data.rows[i] for i in ix]
            for rule in RULES:
                S, used, leaf = fit.scores(rows, data.Z[ix], rule)
                for scope in SCOPES:
                    M = np.where(used, S, 0.0) if scope == "used" else S
                    worst = M.max(axis=1)
                    for k in args.k:
                        t = totals[data.name, depth, phase, rule, k, scope]
                        hit = worst > k
                        t["rows"] += len(ix)
                        t["flagged"] += int(hit.sum())
                        flags = M > k
                        t["cells"] += int(flags.sum())
                        t["ncells"] += M.size
                        t["flat_flags"] += int((flags & (fit.iqr[leaf] <= 0)).sum())
                        t["tiny_flags"] += int(
                            (flags & (fit.iqr[leaf] > 0) & (fit.iqr[leaf] < fit.root_iqr / 10)).sum()
                        )
                        for j in np.flatnonzero(flags.any(axis=0)):
                            t["col:" + data.names[data.num[j]]] += int(flags[:, j].sum())
                        if known:
                            b = known[1][ix]
                            at = [i for i, j in enumerate(data.num) if data.names[j] in known[0]]
                            t["bad"] += int(b.sum())
                            t["bad_found"] += int((hit & b).sum())
                            t["bad_col"] += int((flags[:, at].any(axis=1) & b).sum())
                            t["good"] += int((~b).sum())
                            t["good_flagged"] += int((hit & ~b).sum())
        totals["leaves", data.name, depth]["n"] = len(fit.med)
        flat_cells(fit, data, te, depth, args, totals)
        if data.name.startswith("Food_Delivery"):
            pred = np.array(fit.model.predict([data.rows[i] for i in te]))
            err2 = (pred - data.y[te]) ** 2
            S, used, _ = fit.scores([data.rows[i] for i in te], data.Z[te], args.rule)
            hit = np.where(used, S, 0.0).max(axis=1) > args.default_k
            top = np.argsort(-err2)[:20]
            reg.append(
                (
                    np.sqrt(err2.mean()),
                    np.sqrt(err2[~hit].mean()),
                    int(hit.sum()),
                    int(hit[top].sum()),
                    err2[hit].sum() / err2.sum(),
                    np.abs(pred - data.y[te]).max(),
                )
            )
    if reg:
        print(
            f"  {data.name} d{depth}: per split (rmse, rmse without flagged, flagged rows, "
            "flagged among 20 worst, share of squared error flagged, worst miss)"
        )
        for r in reg:
            print("    %.2f  %.2f  %d  %d  %.2f  %.0f" % r)


def flat_cells(fit, data, te, depth, args, totals):
    """Held-out cells whose leaf has equal quartiles: flagged as they are (noise), and
    flagged once replaced by the column's training maximum (silence)."""
    leaf = np.array(fit.model.apply([data.rows[i] for i in te]))
    Z = data.Z[te]
    flat = (fit.iqr[leaf] <= 0) & np.isfinite(Z)
    top = np.nanmax(data.Z[data.split(0)[0]], axis=0)
    med = fit.med[leaf]
    odd = flat & (top != med)  # the maximum must differ from what the leaf sees
    for rule in RULES:
        scale = fit.scale[rule][leaf]
        t = totals["flat", depth, rule]
        with np.errstate(invalid="ignore", over="ignore"):
            t["cells"] += int(flat.sum())
            t["flagged"] += int((flat & (np.abs(Z - med) / scale > args.default_k)).sum())
            t["odd"] += int(odd.sum())
            t["found"] += int((odd & (np.abs(top - med) / scale > args.default_k)).sum())


def plant(data, args):
    """One wrong numeric cell per held-out row (at prediction), or in 1% of rows (at fit)."""
    print(f"\n== planted errors: share of planted cells flagged (rule={args.rule}, k={args.default_k})")
    for depth in args.depths:
        for kind, change in PLANTS.items():
            found = defaultdict(int)
            for seed in range(args.splits):
                rng = np.random.default_rng(1000 + seed)
                tr, te = data.split(seed)
                clean = Fitted(data, [data.rows[i] for i in tr], data.y[tr], data.Z[tr], depth)
                for phase, ix, share in (("pred", te, 1.0), ("fit", tr, 0.01)):
                    rows = [list(data.rows[i]) for i in ix]
                    Z = data.Z[ix].copy()
                    cells = []
                    for r in rng.choice(len(ix), int(share * len(ix)), replace=False):
                        c = rng.integers(len(data.num))
                        new = change(Z[r, c])
                        if np.isfinite(Z[r, c]) and new != Z[r, c]:
                            Z[r, c] = rows[r][data.num[c]] = float(new)
                            cells.append((r, c))
                    fit = clean if phase == "pred" else Fitted(data, rows, data.y[ix], Z, depth)
                    S, used, _ = fit.scores(rows, Z, args.rule)
                    r, c = map(list, zip(*cells))
                    hit = S[r, c] > args.default_k
                    found[phase, "n"] += len(cells)
                    found[phase, "all"] += int(hit.sum())
                    found[phase, "used"] += int((hit & used[r, c]).sum())
            line = "  ".join(
                f"{ph}: {found[ph, 'all'] / found[ph, 'n']:.3f} all, "
                f"{found[ph, 'used'] / found[ph, 'n']:.3f} used (n={found[ph, 'n']})"
                for ph in ("pred", "fit")
            )
            print(f"  {data.name:16} d{depth} {kind:5} {line}")


def repeated(data, args):
    """One column set to 0 in a growing share of rows before fit (the repeated-value weakness)."""
    print(f"\n== repeated zeros planted before fit in one column: share flagged at fit ({data.name})")
    for depth in args.depths:
        for col in range(min(args.repeat_cols, len(data.num))):
            out = []
            for share in (0.01, 0.05, 0.1, 0.3):
                rng = np.random.default_rng(7)
                Z = data.Z.copy()
                pick = rng.choice(len(Z), int(share * len(Z)), replace=False)
                pick = pick[np.nan_to_num(Z[pick, col]) != 0]
                rows = [list(r) for r in data.rows]
                for r in pick:
                    rows[r][data.num[col]] = 0.0
                Z[pick, col] = 0.0
                fit = Fitted(data, rows, data.y, Z, depth)
                S, _, _ = fit.scores(rows, Z, args.rule)
                out.append(f"{share:.0%}: {(S[pick, col] > args.default_k).mean():.3f}")
            print(f"  d{depth} {data.names[data.num[col]]:20} " + "  ".join(out))


def patterns(data, n_min=20, rep_share=0.001, far_share=0.05, k=10):
    """The column check: whole-column median and IQR (SD if the IQR is 0); report one
    value repeated among the far ones, else a large far share."""
    st = _stats(data.Z)
    scale = np.where(st["iqr"] > 0, st["iqr"], st["sd"])
    out = []
    for j, col in enumerate(data.num):
        v = data.Z[:, j][np.isfinite(data.Z[:, j])]
        if not scale[j] > 0:
            continue
        far = v[np.abs(v - st["med"][j]) > k * scale[j]]
        if not len(far):
            continue
        values, counts = np.unique(far, return_counts=True)
        i = counts.argmax()
        if counts[i] >= n_min and counts[i] >= rep_share * len(v):
            out.append((counts[i] / len(v), f"{data.names[col]}: {values[i]:g} x {counts[i]}"))
        elif len(far) >= far_share * len(v):
            out.append((len(far) / len(v), f"{data.names[col]}: {len(far) / len(v):.1%} far"))
    return [text for _, text in sorted(out, reverse=True)]


def column_patterns(args):
    print("\n== column check: columns reported (design sets, then held-back, then planted)")
    for name in [n for n in args.datasets if "@" not in n] + list(HELD_BACK):
        data = Data(name)
        found = patterns(data)
        print(f"  {name:34} {len(found)} of {len(data.num)}  {'; '.join(found[:5])}")
    for col in ("LATITUDE", "LONGITUDE", "LND_SQFOOT", "TOT_LVG_AREA"):
        data = Data("miami_housing")
        j = data.num.index(data.names.index(col))
        data.Z[np.random.default_rng(7).choice(len(data.Z), len(data.Z) // 10, replace=False), j] = 0
        print(f"  miami, 10% zeros in {col:14} {patterns(data) or 'not reported'}")


def per_10k(t, num="flagged", den="rows"):
    return 1e4 * t[num] / t[den] if t[den] else float("nan")


def built(args):
    """The check as built (ModelTree.data_checks), to compare with the rules above."""
    print("\n== built check: held-out rows flagged per 10,000, known bad found, columns reported")
    for name in [n for n in args.datasets if "@" not in n] + list(HELD_BACK):
        data = Data(name)
        known = known_bad(data)
        for depth in args.depths:
            flagged = unseen = total = found = bad = 0
            for seed in range(args.splits):
                train, test = data.split(seed)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ModelTree(max_depth=depth).fit(
                        [data.rows[i] for i in train], data.y[train].tolist(),
                        dtypes=data.dtypes, col_names=data.names,
                    )
                records = model.data_checks([data.rows[i] for i in test])["rows"]
                far = {r["row"] for r in records if r["kind"] == "far"}
                flagged += len(far)
                unseen += len({r["row"] for r in records if r["kind"] == "unseen_level"})
                total += len(test)
                if known:
                    hit = {r["row"] for r in records if r["kind"] == "far" and r["column"] in known[0]}
                    truth = set(np.flatnonzero(known[1][test]).tolist())
                    found, bad = found + len(hit & truth), bad + len(truth)
            columns = [c["column"] for c in model.data_checks()["columns"]]
            line = f"  {name:34} d{depth}  far {flagged * 1e4 / total:7.1f}  unseen {unseen * 1e4 / total:7.1f}"
            line += f"  known {found}/{bad}" if known else ""
            print(line + f"  columns {len(columns)}: {', '.join(columns[:5])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=[*TARGETS, *(f"{n}@time" for n in TIME_COL)])
    ap.add_argument("--depths", nargs="+", type=int, default=[3, 6])
    ap.add_argument("--k", nargs="+", type=float, default=[5, 7, 10, 15, 20])
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--rule", choices=RULES, default="decile_floor", help="rule of the per-dataset lines")
    ap.add_argument("--default-k", type=float, default=10)
    ap.add_argument("--repeat-cols", type=int, default=4)
    ap.add_argument("--no-plant", action="store_true")
    ap.add_argument("--patterns", action="store_true", help="only the column check, then stop")
    ap.add_argument("--built", action="store_true", help="only the built check, then stop")
    ap.add_argument("--out", help="write every count to this JSON file")
    args = ap.parse_args()
    if args.default_k not in args.k:
        args.k.append(args.default_k)

    if args.built:
        built(args)
        return
    if args.patterns:
        column_patterns(args)
        return
    totals = defaultdict(lambda: defaultdict(int))
    print(f"== flags per 10,000 (rule={args.rule}, k={args.default_k}, columns of the leaf line or path)")
    for name in args.datasets:
        data = Data(name)
        for depth in args.depths:
            run_splits(data, depth, args, totals)
            f, p = (totals[name, depth, ph, args.rule, args.default_k, "used"] for ph in ("fit", "pred"))
            a = totals[name, depth, "pred", args.rule, args.default_k, "all"]
            top = sorted((k for k in p if k.startswith("col:")), key=lambda k: -p[k])[:3]
            print(
                f"{name:40} d{depth} rows={len(data.y):6} leaves={totals['leaves', name, depth]['n']:3} fit={per_10k(f):7.1f} pred={per_10k(p):7.1f} "
                f"pred_allcols={per_10k(a):7.1f} cells={per_10k(p, 'cells', 'ncells'):6.2f} "
                f"flat={p['flat_flags']} tiny={p['tiny_flags']} of {p['cells']} "
                f"top={', '.join(f'{k[4:]}:{p[k]}' for k in top)}",
                flush=True,
            )
            if p["bad"]:
                for ph, t in (("fit", f), ("pred", p)):
                    print(
                        f"  known bad at {ph}: row flagged {t['bad_found']}/{t['bad']}, in the wrong "
                        f"column {t['bad_col']}; other rows per 10,000: {per_10k(t, 'good_flagged', 'good'):.1f}"
                    )
        if not args.no_plant and name in PLANT_SETS:
            plant(data, args)
            repeated(data, args)

    print(f"\n== cells whose leaf has equal quartiles, all datasets, held out, k={args.default_k}")
    for depth in args.depths:
        for rule in RULES:
            t = totals["flat", depth, rule]
            if t["cells"]:
                print(
                    f"  d{depth} {rule:12} cells={t['cells']} flagged per 10,000: {per_10k(t, 'flagged', 'cells'):6.1f}  "
                    f"column maximum found: {t['found'] / t['odd']:.3f} of {t['odd']}"
                )

    names = [n for n in args.datasets if n != "diamonds"]
    print("\n== every rule and k (columns: used | all)")
    print("diamonds bad rows found/total at fit and prediction; flags per 10,000 rows at")
    print("prediction on the other datasets (known bad rows not counted): median and worst")
    for scope in SCOPES:
        for rule in RULES:
            for k in sorted(args.k):
                out = f"  {scope:4} {rule:12} k={k:<4g}"
                for depth in args.depths:
                    if "diamonds" in args.datasets:
                        for ph in ("fit", "pred"):
                            t = totals["diamonds", depth, ph, rule, k, scope]
                            out += f" d{depth} {ph} {t['bad_found']}/{t['bad']} (xyz {t['bad_col']})"
                        t = totals["diamonds", depth, "pred", rule, k, scope]
                        out += f" good {per_10k(t, 'good_flagged', 'good'):.1f};"
                    if names:
                        rates = {}
                        for n in names:
                            t = totals[n, depth, "pred", rule, k, scope]
                            key = ("good_flagged", "good") if t["bad"] else ("flagged", "rows")
                            rates[n] = per_10k(t, *key)
                        worst = max(rates, key=rates.get)
                        out += (
                            f" d{depth} med {np.median(list(rates.values())):.0f} "
                            f"worst {rates[worst]:.0f} ({worst[:14]});"
                        )
                print(out)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump([{"key": k, **v} for k, v in totals.items()], fh)


if __name__ == "__main__":
    main()
