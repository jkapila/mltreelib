"""Shared snapshot pipeline for the Online Retail II churn examples.

Imported by two_stage_survival.py (segmentation + churn) and churn_risk_timing.py
(pure churn). The loader returns every row unchanged; the cleaning below is this
example's choice and nothing is imputed.

Plain-word rules
- Cleaning: drop cancellations (invoice numbers starting with "C"), rows with a
  non-positive quantity or unit price, and rows without a customer ID. Cancellations
  of customers with an ID are kept aside only to compute the return-share feature.
- Snapshot day S: the model is used at the end of day S. Everything a feature uses
  happened on or before S, inside the look-back of the 12 months (365 days) up to S
  (tenure uses the first purchase ever seen up to S).
- Population: every customer with at least one purchase in the look-back.
- Churn: 90 consecutive days with no purchase.
  The clock starts at S for everybody, whatever they bought before: the walk is
  S, then the purchases after S. Duration = days from S to the start of the first
  90-day gap, that is, to the last purchase before that gap (0 if there is no
  purchase in the 90 days after S, which includes no purchase at all after S).
  Gaps are counted in empty days: two consecutive points on the walk more than 90
  days apart, or a last purchase at least 90 days before the end of the data.
  Starting the clock at S, not at the last purchase before S, keeps the question
  open for every customer; otherwise anyone quiet for 90 days at S would already
  have "churned" and recency alone would give the answer.
  Censored when no 90-day gap is observed before the data ends. Time at risk then
  ends at (last data day - 90), so duration = last data day - 90 - S.
"""

from datetime import date

from mltreelib.data import train_test_split

GAP = 90
LOOKBACK = 365
FEATURES = [
    "recency_days", "frequency", "active_days", "monetary", "avg_basket_value",
    "avg_basket_items", "distinct_products", "return_share", "avg_gap_days",
    "tenure_days", "frequency_last_90d", "uk",
]
MAIN_SNAPSHOT = date(2011, 3, 1)
ROLLING_SNAPSHOTS = (date(2010, 12, 1), date(2011, 1, 10), date(2011, 2, 5), date(2011, 3, 1))
SPEND_HORIZON = 180  # days of future spend, used only as a segmentation target, never as a feature


def prepare(cols):
    """Clean the raw columns into per-customer purchase lines and cancellation values."""
    buy, cancel = {}, {}
    day = [d.toordinal() for d in cols["invoice_date"]]
    for i, cid in enumerate(cols["customer_id"]):
        if cid is None:
            continue
        inv, q, p = str(cols["invoice"][i]), cols["quantity"][i], cols["unit_price"][i]
        if inv.startswith("C"):
            cancel.setdefault(int(cid), []).append((day[i], abs(q * p)))
        elif q > 0 and p > 0:
            buy.setdefault(int(cid), []).append(
                (day[i], inv, q, p, cols["stock_code"][i], cols["country"][i]))
    for lines in buy.values():
        lines.sort(key=lambda r: r[0])
    return {"buy": buy, "cancel": cancel, "data_end": max(day), "n_lines": len(day),
            "n_no_id": sum(c is None for c in cols["customer_id"])}


def churn_outcome(purchase_days, snapshot, data_end, gap=GAP):
    """Return (duration, event) for one customer under the 90-day no-purchase rule.

    ``purchase_days`` are the customer's purchase day numbers; only those after
    ``snapshot`` matter. The walk is the snapshot day, then those purchases.
    """
    path = [snapshot] + sorted({d for d in purchase_days if d > snapshot})
    for a, b in zip(path, path[1:]):
        if b - a > gap:
            return float(max(a - snapshot, 0)), 1.0
    if data_end - path[-1] >= gap:
        return float(max(path[-1] - snapshot, 0)), 1.0
    return float(data_end - gap - snapshot), 0.0


def customer_features(lines, cancels, snapshot):
    """Features from the look-back only. ``lines`` and ``cancels`` may hold later days: they are ignored."""
    lo = snapshot - LOOKBACK
    ls = [l for l in lines if lo < l[0] <= snapshot]
    first_ever = min(l[0] for l in lines if l[0] <= snapshot)
    invoices = {l[1] for l in ls}
    active = sorted({l[0] for l in ls})
    money = sum(l[2] * l[3] for l in ls)
    returned = sum(v for d, v in cancels if lo < d <= snapshot)
    return [
        float(snapshot - active[-1]),
        float(len(invoices)),
        float(len(active)),
        money,
        money / len(invoices),
        sum(l[2] for l in ls) / len(invoices),
        float(len({l[4] for l in ls})),
        returned / money,
        (active[-1] - active[0]) / (len(active) - 1) if len(active) > 1 else None,
        float(snapshot - first_ever),
        float(len({l[1] for l in ls if l[0] > snapshot - 90})),
        1.0 if ls[-1][5] == "United Kingdom" else 0.0,
    ]


def build_snapshot(prep, snapshot=MAIN_SNAPSHOT):
    """One row per customer active in the look-back: features, duration, event, 6-month spend.

    Returns a dict with ``ids, x, t, e, spend`` (spend = money spent in the 180 days after
    the snapshot, a segmentation target) and ``names``.
    """
    s, end = snapshot.toordinal(), prep["data_end"]
    if end - GAP < s + 180:
        raise ValueError("snapshot leaves less than 180 days at risk before the data ends minus 90")
    out = {"ids": [], "x": [], "t": [], "e": [], "spend": [], "names": FEATURES, "snapshot": snapshot}
    for cid in sorted(prep["buy"]):
        lines = prep["buy"][cid]
        if not any(s - LOOKBACK < l[0] <= s for l in lines):
            continue
        out["ids"].append(cid)
        out["x"].append(customer_features(lines, prep["cancel"].get(cid, []), s))
        t, e = churn_outcome([l[0] for l in lines], s, end)
        out["t"].append(t)
        out["e"].append(e)
        out["spend"].append(sum(l[2] * l[3] for l in lines if s < l[0] <= s + SPEND_HORIZON))
    return out


def take(seq, idx):
    return [seq[i] for i in idx]


def split(n, seed, test_size=0.3):
    """Customer-level split: every customer is one row, so no customer is in both parts."""
    return train_test_split(n, test_size=test_size, seed=seed)


# ---- evaluation helpers shared by both scripts ------------------------------------------

GRID = [float(d) for d in range(1, 181)]
CAL_HORIZONS = (30, 60, 90, 180)


def mean(v):
    return sum(v) / len(v)


def mean_sd(v):
    mu = mean(v)
    return mu, ((sum((a - mu) ** 2 for a in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0)


def churned_by(t, e, h):
    """1 if the customer's life ended within h days. Exact for h up to the censoring time (193 days at the main snapshot)."""
    return [1.0 if (ev == 1.0 and tt <= h) else 0.0 for tt, ev in zip(t, e)]


def calibration_error(pred, obs, max_groups=20):
    """Share-weighted mean |mean predicted - observed| over groups of equal prediction (deciles if more than 20 distinct values)."""
    order = sorted(range(len(pred)), key=lambda i: pred[i])
    if len({round(p, 6) for p in pred}) <= max_groups:
        groups = {}
        for i in order:
            groups.setdefault(round(pred[i], 6), []).append(i)
        groups = list(groups.values())
    else:
        size = len(order) / 10
        groups = [order[int(k * size):int((k + 1) * size)] for k in range(10)]
    n = len(pred)
    return sum(len(g) / n * abs(mean([pred[i] for i in g]) - mean([obs[i] for i in g])) for g in groups)


def evaluate_curves(m, t, e, surv):
    """C-index, IBS and calibration error at 30/60/90/180 for predicted survival rows on GRID.

    Risk is minus the restricted mean lifetime over the grid (sum of the curve), so every
    curve model is ranked the same way.
    """
    risk = [-sum(row) for row in surv]
    res = m.survival(t, e, risk, surv_curves=surv, times=GRID)
    out = {"c": res["harrell_c"], "ibs": res["ibs"]}
    for h in CAL_HORIZONS:
        out[f"cal{h}"] = calibration_error([1.0 - row[h - 1] for row in surv], churned_by(t, e, h))
    return out


def ari(a, b):
    """Adjusted Rand index between two labelings of the same customers."""
    n = len(a)
    pair, ca, cb = {}, {}, {}
    for x, y in zip(a, b):
        pair[(x, y)] = pair.get((x, y), 0) + 1
        ca[x] = ca.get(x, 0) + 1
        cb[y] = cb.get(y, 0) + 1

    def c2(k):
        return k * (k - 1) / 2

    s_pair, s_a, s_b = (sum(c2(v) for v in d.values()) for d in (pair, ca, cb))
    expected = s_a * s_b / c2(n)
    top = (s_a + s_b) / 2 - expected
    return 1.0 if top == 0 else (s_pair - expected) / top


def rule_text(conditions, back=None):
    """Readable rule: tightest bound per feature, thresholds mapped back to natural units by ``back[name]``."""
    lo, hi = {}, {}
    for cond in conditions:
        parts = cond.split()
        if len(parts) != 3 or parts[1] not in ("<=", ">"):
            return " AND ".join(conditions)  # not a plain threshold rule: show it unchanged
        name, op, val = parts
        v = float(val)
        if op == "<=":
            hi[name] = min(hi.get(name, v), v)
        else:
            lo[name] = max(lo.get(name, v), v)
    back = back or {}

    def fmt(name, v):
        v = back.get(name, lambda z: z)(v)
        return f"{v:.0f}" if abs(v) >= 100 else f"{v:.2f}".rstrip("0").rstrip(".")

    out = []
    for name in dict.fromkeys(list(lo) + list(hi)):
        if name in lo and name in hi:
            out.append(f"{fmt(name, lo[name])} < {name} <= {fmt(name, hi[name])}")
        elif name in lo:
            out.append(f"{name} > {fmt(name, lo[name])}")
        else:
            out.append(f"{name} <= {fmt(name, hi[name])}")
    return " AND ".join(out) or "all customers"
