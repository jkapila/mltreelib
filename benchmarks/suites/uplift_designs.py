"""Which uplift design finds real segments without inventing false ones (Spec 43, phase A).

Simulated trials with a known effect. The split tests are prototyped here in numpy (``scan`` and
``grow``); ``check`` compares the prototype with the library. Nothing here is a library feature.

    uv run --no-sync python benchmarks/suites/uplift_designs.py SECTION [--trials N]

Sections: now (the spec's first table, old against new defaults), built (acceptance of the library), below (its real-split part), check, tests (Q1, Q2), trees (Q2 error,
Q3), final (the recommended design), se (Q4), honesty (Q4), arms and minarm (Q5), corrected (Q6), warn (Q7), hillstrom (Q8). Every section is seeded.
"""

import argparse
import json
import math
import os
import random
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import mltreelib as m
import numpy as np

warnings.simplefilter("ignore")
WORKERS = 6
Z95 = 1.959964


def rng_for(*key):
    return np.random.default_rng(zlib.crc32(repr(key).encode()))


def pmap(f, jobs):
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(f, jobs, chunksize=max(1, len(jobs) // (WORKERS * 4))))


# ---------------------------------------------------------------- data

GAPS = {"binary": (0.0, 0.03, 0.06, 0.1)}


def effect(kind, X, gap):
    if kind == "smooth":
        return 1.0 + gap * (X[:, 0] - 0.5)
    base = 0.05 if kind == "binary" else 1.0
    return base + gap * (X[:, 0] > 0.5)


def propensity(kind, X):
    x = X[:, 1]
    if kind == "conf":
        return 0.2 + 0.6 * x
    if kind == "mild":
        return 0.4 + 0.2 * x
    if kind == "ushape":
        return np.where(np.abs(x - 0.5) < 0.25, 0.8, 0.2)
    if kind.startswith("overlap"):
        return 1 / (1 + np.exp(-float(kind[7:]) * (x - 0.5)))
    return np.full(len(x), 0.1 if kind == "treated10" else 0.5)


def data(kind, n, p, gap, rng, assign=None):
    """X, t, y, true effect per row. ``kind`` is the outcome/effect shape, ``assign`` who is treated."""
    X = rng.random((n, p))
    tau = effect(kind, X, gap)
    e = propensity(assign or kind, X)
    t = (rng.random(n) < e).astype(float)
    if kind == "binary":
        y = (rng.random(n) < 0.1 + 0.2 * X[:, 1] + tau * t).astype(float)
        return X, t, y, tau
    noise = rng.standard_normal(n)
    if kind == "prognostic":  # four columns drive the outcome and none changes the effect
        mu = 4 * (X[:, 1] > 0.5) + 4 * (X[:, 2] > 0.5) + 3 * X[:, 3] + 3 * X[:, 4]
    elif kind == "crossover":  # the effect differs while the mean outcome does not
        return X, t, tau * (t - 0.5) + noise, tau
    elif assign == "ushape":
        mu = 3.0 * (np.abs(X[:, 1] - 0.5) < 0.25)
    else:
        mu = 3 * X[:, 1]
    return X, t, mu + tau * t + noise, tau


# ---------------------------------------------------------------- prototype split search


def min_child(n, min_rows=15, minprob=0.02):
    return max(min_rows, math.ceil(minprob * n))


def scan(X, y, t, rows, min_arm=10, min_rows=15, min_events=0):
    """Best cut of a node by causal gain and by |t|. ``t=None``: a plain tree on scores ``y``."""
    n = len(rows)
    m_ = min_child(n, min_rows)
    best_gain = best_t = None
    ncuts = {}
    yr = y[rows] - y[rows].mean()
    arms = [(np.ones(n), 1.0)] if t is None else [(t[rows], 1.0), (1 - t[rows], -1.0)]
    for j in range(X.shape[1]):
        v = X[rows, j]
        o = np.argsort(v, kind="stable")
        vs = v[o]
        cut = np.nonzero(vs[1:] != vs[:-1])[0]  # left = sorted positions 0..cut
        cut = cut[(cut + 1 >= m_) & (n - cut - 1 >= m_)]
        if not len(cut):
            continue
        tl = tr = vl = vr = 0.0
        ok = np.ones(len(cut), bool)
        for mask, sign in arms:
            mk, yk = mask[o], yr[o]
            c, s, q = np.cumsum(mk), np.cumsum(mk * yk), np.cumsum(mk * yk * yk)
            for side, (nn, ss, qq) in enumerate(
                ((c[cut], s[cut], q[cut]), (c[-1] - c[cut], s[-1] - s[cut], q[-1] - q[cut]))
            ):
                ok &= nn >= (min_arm if t is not None else 2)
                if min_events:  # 0/1 outcomes: events and non-events in this arm and side
                    ev = np.cumsum(mk * y[rows][o])
                    ev = ev[cut] if side == 0 else ev[-1] - ev[cut]
                    ok &= (ev >= min_events) & (nn - ev >= min_events)
                nn = np.maximum(nn, 2)
                mean = ss / nn
                var = np.maximum(qq - nn * mean * mean, 0) / (nn - 1) / nn
                if side == 0:
                    tl, vl = tl + sign * mean, vl + var
                else:
                    tr, vr = tr + sign * mean, vr + var
        if not ok.any():
            continue
        cut, tl, tr, vl, vr = cut[ok], tl[ok], tr[ok], vl[ok], vr[ok]
        nl = cut + 1
        gain = nl * (n - nl) / n * (tl - tr) ** 2
        z = np.abs(tl - tr) / np.sqrt(np.maximum(vl + vr, 1e-300))
        ncuts[j] = len(cut)
        for k, is_gain in ((int(np.argmax(gain)), True), (int(np.argmax(z)), False)):
            key = float(gain[k] if is_gain else z[k])
            found = (key, j, float((vs[cut[k]] + vs[cut[k] + 1]) / 2), float(z[k]))
            if is_gain and (best_gain is None or key > best_gain[0]):
                best_gain = found
            if not is_gain and (best_t is None or key > best_t[0]):
                best_t = found
    return best_gain, best_t, ncuts, m_ / n


def p_two(z):
    return math.erfc(abs(z) / math.sqrt(2))


def p_maxsel(z, ncuts, eps):
    """Miller-Siegmund p-value of the best cut of each column, Bonferroni over columns."""
    raw = p_two(z)
    ms = 1.0
    if z > 1:
        phi = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        ms = phi * (z - 1 / z) * math.log(((1 - eps) / eps) ** 2) + 4 * phi / z
    return min(1.0, sum(min(1.0, k * raw, max(ms, raw)) for k in ncuts.values()))


def chow_p(X, y, rows, j, thr):
    """The library's split_test='chow' with mean leaves: F test on the mean OUTCOME of the sides."""
    v = y[rows]
    left = X[rows, j] <= thr
    a, b = v[left], v[~left]
    rss = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
    f = (((v - v.mean()) ** 2).sum() - rss) / (rss / (len(v) - 2))
    return math.erfc(math.sqrt(max(f, 0) / 2))  # F(1, large) = chi-square(1)


TESTS = ("chow", "chow+bonf", "effect", "effect+bonf", "effect+maxsel", "maxt+maxsel", "half")


def pvalues(X, y, t, rows, rng, **kw):
    """p-value of every test at one node, with the split each test would make."""
    bg, bt, ncuts, eps = scan(X, y, t, rows, **kw)
    if bg is None:
        return {}
    _, j, thr, z = bg
    total = sum(ncuts.values())
    chow = chow_p(X, y, rows, j, thr)
    out = {
        "chow": (chow, j, thr),
        "chow+bonf": (min(1.0, chow * total), j, thr),
        "effect": (p_two(z), j, thr),
        "effect+bonf": (min(1.0, p_two(z) * total), j, thr),
        "effect+maxsel": (p_maxsel(z, ncuts, eps), j, thr),
        "maxt+maxsel": (p_maxsel(bt[3], ncuts, eps), bt[1], bt[2]),
    }
    # split-sample: choose the cut on one half, test it on the other
    first = rng.random(len(rows)) < 0.5
    a, b = rows[first], rows[~first]
    ha = scan(X, y, t, a, **kw)[0]
    if ha is not None:
        _, j, thr, _ = ha
        out["half"] = (p_two(cut_z(X, y, t, b, j, thr)), j, thr)
    return out


def arm_stats(y, t, rows):
    """Effect and unequal-variance SE of the rows (``t=None``: mean of scores)."""
    out, var = 0.0, 0.0
    arms = [(rows, 1.0)] if t is None else [(rows[t[rows] == 1], 1.0), (rows[t[rows] == 0], -1.0)]
    for r, sign in arms:
        if len(r) < 2:
            return math.nan, math.nan
        out += sign * y[r].mean()
        var += y[r].var(ddof=1) / len(r)
    return out, math.sqrt(var)


def cut_z(X, y, t, rows, j, thr):
    left = X[rows, j] <= thr
    a, sa = arm_stats(y, t, rows[left])
    b, sb = arm_stats(y, t, rows[~left])
    z = (a - b) / math.sqrt(sa * sa + sb * sb) if sa + sb > 0 else 0.0
    return z if math.isfinite(z) else 0.0


def grow(X, y, t, rows, gate, depth=3, rng=None, **kw):
    """Tree as nested tuples (col, thr, left, right); a leaf is None. ``gate`` = (test, alpha)."""
    if depth == 0 or len(rows) < 2 * min_child(len(rows), kw.get("min_rows", 15)):
        return None
    test, alpha = gate
    if test == "none":
        bg = scan(X, y, t, rows, **kw)[0]
        if bg is None:
            return None
        j, thr = bg[1], bg[2]
    else:
        found = pvalues(X, y, t, rows, rng or rng_for("half", len(rows)), **kw).get(test)
        if found is None or not found[0] < alpha:
            return None
        _, j, thr = found
    left = X[rows, j] <= thr
    return (
        j,
        thr,
        grow(X, y, t, rows[left], gate, depth - 1, rng, **kw),
        grow(X, y, t, rows[~left], gate, depth - 1, rng, **kw),
    )


def leaf_rows(node, X, rows):
    if node is None:
        return [rows]
    j, thr, a, b = node
    left = X[rows, j] <= thr
    return leaf_rows(a, X, rows[left]) + leaf_rows(b, X, rows[~left])


def ols(A, y):
    """Coefficients and the two covariance matrices (classic, HC2 sandwich)."""
    inv = np.linalg.pinv(A.T @ A)
    beta = inv @ (A.T @ y)
    res = y - A @ beta
    classic = inv * (res @ res / max(len(y) - A.shape[1], 1))
    h = np.clip(np.einsum("ij,jk,ik->i", A, inv, A), 0, 0.999)
    sandwich = inv @ (A.T * (res**2 / (1 - h))) @ A @ inv
    return beta, classic, sandwich


def linear_arms(X, y, t, rows):
    """Per-arm linear fits; None when an arm cannot support one."""
    fits = []
    for arm in (1, 0):
        r = rows[t[rows] == arm]
        if len(r) < X.shape[1] + 2:
            return None
        fits.append(ols(np.column_stack([np.ones(len(r)), X[r]]), y[r]))
    return fits


def predict_leaves(tree, X, y, t, est, Z, kind):
    """Effect per row of ``Z`` from leaves estimated on the rows ``est``."""
    out = np.zeros(len(Z))
    root = arm_stats(y, t, est)[0]
    for r, zr in zip(leaf_rows(tree, X, est), leaf_rows(tree, Z, np.arange(len(Z)))):
        tau = arm_stats(y, t, r)[0]
        fits = linear_arms(X, y, t, r) if kind == "linear" else None
        if fits:
            A = np.column_stack([np.ones(len(zr)), Z[zr]])
            out[zr] = A @ (fits[0][0] - fits[1][0])
        else:
            out[zr] = tau if math.isfinite(tau) else root
    return out


# ---------------------------------------------------------------- Q1/Q2: false and real segments


def one_tests(job):
    kind, assign, n, p, gap, seed = job
    rng = rng_for("tests", kind, assign, n, p, gap, seed)
    X, t, y, _ = data(kind, n, p, gap, rng, assign)
    rows = np.arange(n)
    found = pvalues(X, y, t, rows, rng)
    # min_arm=1 reproduces what the library's split search allows today
    today = pvalues(X, y, t, rows, rng, min_arm=1)
    out = {}
    for name, src in [(k, found) for k in TESTS] + [("chow today", today)]:
        key = "chow" if name == "chow today" else name
        if key in src:
            pv, j, thr = src[key]
            out[name] = (pv, j == 0 and abs(thr - 0.5) < 0.1)
    return out


def table_tests(kind, n, p, gap, trials, assign=None):
    res = pmap(one_tests, [(kind, assign, n, p, gap, s) for s in range(trials)])
    print(f"\n{kind}{'/' + assign if assign else ''} n={n} p={p} gap={gap} trials={trials}")
    print(f"  {'test':15}" + "".join(f"  split@{a}" + ("  right@" + str(a) if gap else "") for a in (0.01, 0.05, 0.10)))
    for name in ("chow today",) + TESTS:
        line = f"  {name:15}"
        for a in (0.01, 0.05, 0.10):
            hit = [r[name][1] for r in res if name in r and r[name][0] < a]
            line += f"{len(hit) / trials:10.1%}"
            if gap:
                line += f"{sum(hit) / trials:11.1%}"
        print(line, flush=True)


def sec_tests(trials):
    N = trials or 500
    print("Root split only: 'split' = the trial reports more than one segment; 'right' = on column 0 near 0.5")
    for p in (5, 20):
        for n in (1000, 4000, 20000):
            table_tests("base", n, p, 0.0, N)
    for kind, assign in (("prognostic", None), ("binary", None), ("base", "treated10"), ("base", "conf")):
        for n in (1000, 4000, 20000):
            table_tests(kind, n, 5, 0.0, N, assign)
    table_tests("prognostic", 4000, 20, 0.0, N)
    for n in (1000, 4000, 20000):
        for gap in (0.2, 0.5, 1.0):
            table_tests("base", n, 5, gap, N)
    for gap in (0.5, 1.0):
        table_tests("base", 4000, 20, gap, N)
        table_tests("prognostic", 4000, 5, gap, N)
        table_tests("crossover", 4000, 5, gap, N)
    for gap in GAPS["binary"][1:]:
        table_tests("binary", 4000, 5, gap, N)


# ---------------------------------------------------------------- Q2/Q3: full trees

GATES = [("none", 1), ("chow", 0.05), ("effect+maxsel", 0.05), ("effect+maxsel", 0.10), ("maxt+maxsel", 0.10), ("half", 0.05)]


def one_tree(job):
    kind, n, p, gap, seed, gates = job
    rng = rng_for("trees", kind, n, p, gap, seed)
    X, t, y, _ = data(kind, n, p, gap, rng)
    Z = rng.random((2000, p))
    F = effect(kind, Z, gap)
    rows = np.arange(n)
    out = []
    for gate in gates:
        tree = grow(X, y, t, rows, gate, min_arm=1 if gate[0] in ("none", "chow") else 10)
        leaves = len(leaf_rows(tree, X, rows))
        for kl in ("mean", "linear"):
            pred = predict_leaves(tree, X, y, t, rows, Z, kl)
            out.append((leaves, math.sqrt(np.mean((pred - F) ** 2)), float(pred.max() - pred.min())))
    return out


def sec_trees(trials):
    N = trials or 200
    print("Depth 3, no pruning. err = RMSE of the effect per row; spread = max - min predicted effect.")
    cells = [
        ("base", 4000, 5, 0.0),
        ("base", 4000, 5, 0.5),
        ("base", 4000, 5, 1.0),
        ("base", 1000, 5, 0.0),
        ("base", 1000, 5, 1.0),
        ("base", 20000, 5, 0.2),
        ("base", 4000, 20, 0.0),
        ("base", 4000, 20, 1.0),
        ("smooth", 4000, 5, 1.0),
        ("smooth", 4000, 5, 2.0),
        ("prognostic", 4000, 5, 0.0),
        ("prognostic", 4000, 5, 1.0),
        ("binary", 4000, 5, 0.0),
        ("binary", 4000, 5, 0.1),
    ]
    for kind, n, p, gap in cells:
        res = np.array(pmap(one_tree, [(kind, n, p, gap, s, GATES) for s in range(N)]))
        print(f"\n{kind} n={n} p={p} gap={gap} trials={N}")
        print(f"  {'gate':20}{'leaves':>7}{'err mean':>10}{'err lin':>9}{'spread mean':>13}{'spread lin':>12}")
        for i, (g, a) in enumerate(GATES):
            mn, ln = res[:, 2 * i].mean(0), res[:, 2 * i + 1].mean(0)
            print(f"  {g + ' ' + str(a):20}{mn[0]:7.2f}{mn[1]:10.3f}{ln[1]:9.3f}{mn[2]:13.3f}{ln[2]:12.3f}", flush=True)


# ---------------------------------------------------------------- Q4: interval coverage


def one_se(job):
    kind, n, gap, seed, gate, honest = job
    rng = rng_for("se", kind, n, gap, seed)
    X, t, y, _ = data(kind, n, 5, gap, rng)
    rows = np.arange(n)
    if honest:
        mask = rng.random(n) < 0.5
        s, est = rows[mask], rows[~mask]
    else:
        s = est = rows
    tree = grow(X, y, t, s, gate, min_arm=10)
    Z = rng_for("pop", gap).random((100_000, 5))
    F = effect(kind, Z, gap)
    pop = leaf_rows(tree, Z, np.arange(len(Z)))
    got = []
    for r, zr in zip(leaf_rows(tree, X, est), pop):
        tau, se = arm_stats(y, t, r)
        if not math.isfinite(se) or not len(zr):
            continue
        truth = F[zr].mean()
        a, b = r[t[r] == 1], r[t[r] == 0]
        pooled = math.sqrt(
            (((y[a] - y[a].mean()) ** 2).sum() + ((y[b] - y[b].mean()) ** 2).sum())
            / (len(r) - 2)
            * (1 / len(a) + 1 / len(b))
        )
        rec = {"split": len(pop) > 1, "welch": abs(tau - truth) <= Z95 * se, "pooled": abs(tau - truth) <= Z95 * pooled, "width": 2 * Z95 * se}
        fits = linear_arms(X, y, t, r)
        if fits:
            beta = fits[0][0] - fits[1][0]
            c = np.concatenate([[1.0], X[r].mean(0)])
            A = np.column_stack([np.ones(len(zr)), Z[zr]])
            pick = np.arange(0, len(A), max(1, len(A) // 200))
            for name, k in (("lin classic", 1), ("lin HC2", 2)):
                V = fits[0][k] + fits[1][k]
                rec[name] = abs(c @ beta - truth) <= Z95 * math.sqrt(max(c @ V @ c, 0))
                half = Z95 * np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", A[pick], V, A[pick]), 0))
                rec[name + " per row"] = float(np.mean(np.abs(A[pick] @ beta - F[zr][pick]) <= half))
        got.append(rec)
    return got


def sec_se(trials):
    N = trials or 400
    names = ("welch", "pooled", "lin classic", "lin HC2", "lin classic per row", "lin HC2 per row")
    for kind, gap in (("base", 0.0), ("base", 0.5), ("base", 1.0), ("smooth", 1.0), ("binary", 0.06)):
        for n in (1000, 4000):
            for label, gate, honest in (
                ("root only", ("effect", 0.0), False),
                ("no test", ("none", 1), False),
                ("no test, honest", ("none", 1), True),
                ("effect+maxsel .10", ("effect+maxsel", 0.10), False),
                ("effect+maxsel .10, honest", ("effect+maxsel", 0.10), True),
            ):
                recs = [r for tr in pmap(one_se, [(kind, n, gap, s, gate, honest) for s in range(N)]) for r in tr]
                if label != "root only":
                    recs = [r for r in recs if r["split"]]
                line = f"{kind:6} gap={gap} n={n:5} {label:26} leaves={len(recs):5}"
                if recs:
                    for k in names:
                        line += f"  {k}={np.mean([r[k] for r in recs if k in r]):.1%}"
                    line += f"  width={np.mean([r['width'] for r in recs]):.2f}"
                print(line, flush=True)


# ---------------------------------------------------------------- Q5: rows per arm


def draw(kind, size, rng):
    if kind == "normal":
        return rng.standard_normal(size), 0.0
    if kind == "lognormal":
        return rng.lognormal(0, 1.5, size), math.exp(1.125)
    p = float(kind[3:])
    return (rng.random(size) < p).astype(float), p


def sec_arms(trials):
    N = trials or 20000
    print(f"No split: coverage of a 95% interval for a zero effect, {N} trials per cell.")
    print("z = 1.96 x unequal-variance SE; t = the same with Welch degrees of freedom; se0 = SE is exactly 0.")
    for kind in ("normal", "unequal sd", "lognormal", "bin0.5", "bin0.15", "bin0.05"):
        print(f"\n{kind:10}{'small arm':>10}{'other':>7}{'cov z':>8}{'cov t':>8}{'se0':>7}{'rmse':>8}{'pooled':>8}")
        for k in (2, 5, 10, 20, 30, 50, 100, 200, 500):
            for other in (k, 10 * k):
                rng = rng_for("arms", kind, k, other)
                shape = "normal" if kind == "unequal sd" else kind
                a = draw(shape, (N, k), rng)[0] * (3 if kind == "unequal sd" else 1)
                b = draw(shape, (N, other), rng)[0]
                va, vb = a.var(1, ddof=1) / k, b.var(1, ddof=1) / other
                d = a.mean(1) - b.mean(1)
                se = np.sqrt(va + vb)
                sp = np.sqrt((va * k * (k - 1) + vb * other * (other - 1)) / (k + other - 2) * (1 / k + 1 / other))
                df = (va + vb) ** 2 / np.maximum(va**2 / (k - 1) + vb**2 / (other - 1), 1e-300)
                df = np.maximum(df, 1)
                z = Z95
                tq = z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
                tq = np.where(df < 3, 4.303, tq)
                print(
                    f"{'':10}{k:10}{other:7}{np.mean(np.abs(d) <= z * se):8.1%}{np.mean(np.abs(d) <= tq * se):8.1%}"
                    f"{np.mean(se == 0):7.1%}{math.sqrt(np.mean(d * d)):8.3f}{np.mean(np.abs(d) <= z * sp):8.1%}",
                    flush=True,
                )


# ---------------------------------------------------------------- Q6: corrected scores


def logistic(X, t, iters=25):
    """Logistic regression by Newton steps; returns coefficients and log likelihood."""
    A = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        H = (A.T * (p * (1 - p))) @ A + 1e-8 * np.eye(len(b))
        step = np.linalg.solve(H, A.T @ (t - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    p = np.clip(1 / (1 + np.exp(-np.clip(A @ b, -30, 30))), 1e-12, 1 - 1e-12)
    return b, float(np.sum(t * np.log(p) + (1 - t) * np.log(1 - p)))


def nuisances(X, t, y, outcome="tree", folds=5):
    """Cross-fitted propensity and the two outcome models."""
    n = len(y)
    e, mu = np.zeros(n), np.zeros((2, n))
    D = ["numeric"] * X.shape[1]
    for k in range(folds):
        test = np.arange(n) % folds == k
        train = ~test
        b, _ = logistic(X[train], t[train])
        e[test] = 1 / (1 + np.exp(-(b[0] + X[test] @ b[1:])))
        for w in (0, 1):
            s = train & (t == w)
            if outcome == "tree":
                fit = m.ModelTree(max_depth=3).fit(X[s].tolist(), y[s].tolist(), dtypes=D)
                mu[w, test] = fit.predict(X[test].tolist())
            else:
                beta = np.linalg.lstsq(np.column_stack([np.ones(s.sum()), X[s]]), y[s], rcond=None)[0]
                mu[w, test] = beta[0] + X[test] @ beta[1:]
    return e, mu


def aipw_scores(t, y, e, mu, limit=0.02, trim=False):
    keep = (e >= limit) & (e <= 1 - limit) if trim else np.ones(len(y), bool)
    p = np.clip(e, limit, 1 - limit)
    g = mu[1] - mu[0] + t * (y - mu[1]) / p - (1 - t) * (y - mu[0]) / (1 - p)
    return g[keep], keep


SCORE_TESTS = ("chow", "effect", "effect+maxsel", "maxt+maxsel")


def one_score(job):
    n, assign, source, seed = job
    rng = rng_for("score", n, assign, seed)
    X, t, y, tau = data("base", n, 5, 0.0, rng, assign)
    if source == "iid noise":
        g = rng.standard_normal(n)
    else:
        e, mu = (propensity(assign or "base", X), np.array([3 * X[:, 1], 3 * X[:, 1] + 1])) if source == "true models" else nuisances(X, t, y)
        g, _ = aipw_scores(t, y, e, mu)
    rows = np.arange(n)
    found = pvalues(X, g, None, rows, rng)
    fixed = abs(cut_z(X, g, None, rows, 0, 0.5))  # one cut chosen before looking at the data
    z = (g - g.mean()) / g.std()
    out = {k: found[k][0] for k in SCORE_TESTS}
    out["one fixed cut"] = p_two(fixed)
    out["kurtosis"] = float(np.mean(z**4))
    return out


def one_robust(job):
    prop, out_model, limit, trim, seed = job
    rng = rng_for("robust", prop, seed)
    n = 4000
    assign = "conf" if prop == "right" else prop
    X, t, y, tau = data("base", n, 5, 0.0, rng, assign)
    if prop == "ushape":  # the linear propensity model cannot express this assignment
        assign = "ushape"
    e, mu = nuisances(X, t, y, out_model)
    g, keep = aipw_scores(t, y, e, mu, limit, trim)
    Xk = X[keep]
    found = pvalues(Xk, g, None, np.arange(len(g)), rng)
    naive = y[t == 1].mean() - y[t == 0].mean()
    return g.mean() - 1.0, naive - 1.0, found["effect+maxsel"][0] < 0.05, float(np.mean((e < limit) | (e > 1 - limit)))


def sec_corrected(trials):
    N = trials or 500
    print(f"Why corrected scores gave false segments. No effect; share of trials whose root splits; {N} trials.")
    print("Library check of the spec's setting (n=2000, confounded, library tree on scores, chow .01, default pruning):")
    k = min(N, 200)
    print("  library:", f"{np.mean(pmap(one_library_score, list(range(k)))):.1%}", f"({k} trials)")
    for n in (1000, 2000, 4000, 20000):
        for assign in (None, "conf"):
            for source in ("iid noise", "true models", "cross-fitted"):
                if source == "cross-fitted" and n == 20000:
                    res = pmap(one_score, [(n, assign, source, s) for s in range(min(N, 200))])
                else:
                    res = pmap(one_score, [(n, assign, source, s) for s in range(N)])
                line = f"n={n:5} {assign or 'random':6} {source:12} kurt={np.median([r['kurtosis'] for r in res]):4.1f} "
                for name in ("one fixed cut",) + SCORE_TESTS:
                    line += f" | {name} " + "/".join(f"{np.mean([r[name] < a for r in res]):.0%}" for a in (0.01, 0.05, 0.10))
                print(line, flush=True)
    R = min(N, 200)
    print(f"\nWrong models (n=4000, effect 1 everywhere, limit 0.02), {R} trials: bias of the average effect")
    for prop in ("right", "ushape"):
        for out_model in ("tree", "linear"):
            r = np.array(pmap(one_robust, [(prop, out_model, 0.02, False, s) for s in range(R)]), float)
            print(
                f"  assignment {'linear' if prop == 'right' else 'U-shaped':9} outcome model {out_model:7}"
                f" bias {r[:, 0].mean():+.3f} (uncorrected {r[:, 1].mean():+.3f}) sd {r[:, 0].std():.3f}"
                f" false split {r[:, 2].mean():.1%}",
                flush=True,
            )
    print(f"\nPoor overlap and the overlap limit (propensity = logistic(k(x1-0.5))), {R} trials")
    for strength in (4, 8, 14):
        for limit, trim in ((0.001, False), (0.01, False), (0.02, False), (0.05, False), (0.1, False), (0.05, True), (0.1, True)):
            r = np.array(pmap(one_robust, [(f"overlap{strength}", "tree", limit, trim, s) for s in range(R)]), float)
            print(
                f"  k={strength:2} limit={limit:<5} {'drop' if trim else 'cap ':4} rows outside {r[:, 3].mean():6.1%}"
                f" bias {r[:, 0].mean():+.3f} sd {r[:, 0].std():.3f} rmse {math.sqrt(np.mean(r[:, 0] ** 2)):.3f}"
                f" false split {r[:, 2].mean():.1%}",
                flush=True,
            )


def one_library_score(seed):
    X, T, Y, _ = gen(2000, seed, 0.0, 1)
    return aipw(X, T, Y, X[:5], split_test="chow", split_alpha=0.01)[1] > 1


# ---------------------------------------------------------------- Q7: does treatment look random?


def chi2_sf(x, k):
    """Wilson-Hilferty approximation; the library has the exact incomplete gamma."""
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def cut_warn(X, t):
    """Best cut of any column against treatment itself, pooled variance, p_maxsel."""
    n = len(t)
    m_ = min_child(n)
    best, ncuts = 0.0, {}
    var = t.mean() * (1 - t.mean())
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j], kind="stable")
        c = np.cumsum(t[o])
        nl = np.arange(m_, n - m_ + 1)
        a = c[nl - 1]
        z = np.abs(a / nl - (c[-1] - a) / (n - nl)) / np.sqrt(var * (1 / nl + 1 / (n - nl)))
        best, ncuts[j] = max(best, float(z.max())), len(nl)
    return p_maxsel(best, ncuts, m_ / n)


def one_warn(job):
    assign, n, p, seed = job
    rng = rng_for("warn", assign, n, p, seed)
    X = rng.random((n, p))
    t = (rng.random(n) < propensity(assign, X)).astype(float)
    share = t.mean()
    _, ll = logistic(X, t)
    lr = 2 * (ll - n * (share * math.log(share) + (1 - share) * math.log(1 - share)))
    a, b = X[t == 1], X[t == 0]
    smd = np.abs(a.mean(0) - b.mean(0)) / np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2)
    z = smd / math.sqrt(1 / len(a) + 1 / len(b))
    return chi2_sf(lr, p), float(smd.max()), min(1.0, p * p_two(float(z.max()))), cut_warn(X, t)


def sec_warn(trials):
    N = trials or 1000
    print(f"Share of trials that warn, {N} trials per cell")
    print(f"{'assignment':10}{'n':>7}{'p':>4}{'LR<.05':>8}{'LR<.01':>8}{'LR<.001':>9}{'SMD>.1':>8}{'SMD test<.01':>14}{'LR<.001 & SMD>.1':>18}{'cut<.01':>9}{'LR or cut':>11}")
    for assign in ("base", "treated10", "mild", "conf", "ushape"):
        for n in (1000, 4000, 20000):
            for p in (5, 20):
                r = np.array(pmap(one_warn, [(assign, n, p, s) for s in range(N)]))
                lr, smd, bf, cut = r.T
                print(
                    f"{'random' if assign == 'base' else assign:10}{n:7}{p:4}{np.mean(lr < 0.05):8.1%}{np.mean(lr < 0.01):8.1%}"
                    f"{np.mean(lr < 0.001):9.1%}{np.mean(smd > 0.1):8.1%}{np.mean(bf < 0.01):14.1%}{np.mean((lr < 0.001) & (smd > 0.1)):18.1%}{np.mean(cut < 0.01):9.1%}{np.mean((lr < 0.01) | (cut < 0.01)):11.1%}",
                    flush=True,
                )


# ---------------------------------------------------------------- Q8: Hillstrom


def sec_hillstrom(_):
    import pandas as pd
    from mltreelib import MetricsReport, dataset_path, uplift_threshold
    from mltreelib.data import Dataset

    features = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]
    raw = pd.read_csv(dataset_path("hillstrom_email"))
    for arm in ("Womens E-Mail", "Mens E-Mail"):
        df = raw[raw["segment"].isin([arm, "No E-Mail"])].copy()
        df["treat"] = (df["segment"] == arm).astype(int)
        ds = Dataset(
            {k: df[k].tolist() for k in [*features, "treat", "visit"]},
            outcome="visit",
            treatment="treat",
            features=features,
            name="hillstrom",
        )
        train, val, test = ds.split(val_size=0.2, test_size=0.2, stratify=True, seed=2026)
        levels = {c: sorted(df[c].unique()) for c in ("zip_code", "channel")}
        names = [f for f in features if f not in levels] + [f"{c}={v}" for c, vs in levels.items() for v in vs]

        def matrix(frame):
            cols = [np.asarray(frame[f], float) for f in features if f not in levels]
            cols += [(np.asarray(frame[c]) == v).astype(float) for c, vs in levels.items() for v in vs]
            return np.column_stack(cols)

        full = matrix(df)
        ft, fy = df["treat"].to_numpy(float), df["visit"].to_numpy(float)
        # the guide's split, as numeric columns for the prototype
        parts = {}
        for key, d in (("train", train), ("val", val), ("test", test)):
            cols = dict(zip(features, zip(*d.x)))
            parts[key] = (matrix(cols), np.asarray(d.treatment, float), np.asarray(d.y, float))
        print(f"\n=== {arm} vs No E-Mail: {len(df)} rows; average effect {fy[ft == 1].mean() - fy[ft == 0].mean():+.4f}")

        def score(label, val_scores, test_scores, leaves):
            thr = uplift_threshold(val.y, val.treatment, val_scores)
            rep = MetricsReport("uplift", y_true=test.y, treatment=test.treatment, tau_pred=test_scores, threshold=thr)
            text = str(rep).splitlines()
            keep = [x.strip() for x in text if x.strip().split(" ")[0] in ("qini_norm", "selected", "treat_all", "top_decile_uplift")]
            print(f"  {label}: leaves={leaves} threshold={thr:.4f} " + " | ".join(" ".join(x.split()) for x in keep))

        for label, honesty in (("library, guide settings (honest)", True), ("library, causal defaults", False)):
            kw = dict(max_depth=4, min_rows=250, prune="none", honesty=True, seed=42) if honesty else {}
            tree = m.ModelTree(gain="causal", leaf="mean", **kw).fit(train)
            score(label, tree.predict(val, kind="uplift"), tree.predict(test, kind="uplift"), tree.n_leaves())

        X, t, y = parts["train"]
        for label, gate, depth, min_rows in (
            ("effect+maxsel .05, depth 4, min_rows 250", ("effect+maxsel", 0.05), 4, 250),
            ("effect+maxsel .10, depth 6, min_rows 15", ("effect+maxsel", 0.10), 6, 15),
            ("maxt+maxsel .10, depth 6, min_rows 15", ("maxt+maxsel", 0.10), 6, 15),
            ("chow .05, depth 6, min_rows 15", ("chow", 0.05), 6, 15),
        ):
            tree = grow(X, y, t, np.arange(len(y)), gate, depth, min_rows=min_rows)
            preds = [predict_leaves(tree, X, y, t, np.arange(len(y)), parts[k][0], "mean").tolist() for k in ("val", "test")]
            score("prototype " + label, *preds, len(leaf_rows(tree, X, np.arange(len(y)))))

        tree = grow(X, y, t, np.arange(len(y)), ("effect+maxsel", 0.05), 6)
        Xs, ts, ys = parts["test"]
        print("  tree from the train rows, leaves estimated on the test rows:")
        describe(tree, Xs, ys, ts, np.arange(len(ys)), names, [])
        rows = np.arange(len(ft))
        for alpha in (0.05, 0.10):
            tree = grow(full, fy, ft, rows, ("effect+maxsel", alpha), 6)
            print(f"  all {len(ft)} rows, effect+maxsel {alpha}:")
            describe(tree, full, fy, ft, rows, names, [])


def describe(node, X, y, t, rows, names, path):
    if node is None:
        tau, se = arm_stats(y, t, rows)
        nt = int(t[rows].sum())
        print(f"    {' & '.join(path) or 'all'}: treated {nt}, control {len(rows) - nt}, effect {tau:+.4f} +/- {Z95 * se:.4f}")
        return
    j, thr, a, b = node
    left = X[rows, j] <= thr
    describe(a, X, y, t, rows[left], names, path + [f"{names[j]}<={thr:.3g}"])
    describe(b, X, y, t, rows[~left], names, path + [f"{names[j]}>{thr:.3g}"])


# ---------------------------------------------------------------- the cost of honesty, rows per arm


def one_honest(job):
    kind, n, gap, seed, alpha, honest = job
    rng = rng_for("honest", kind, n, gap, seed)
    X, t, y, _ = data(kind, n, 5, gap, rng)
    Z = rng.random((2000, 5))
    F = effect(kind, Z, gap)
    rows = np.arange(n)
    s, est = rows, rows
    if honest:
        mask = rng.random(n) < 0.5
        s, est = rows[mask], rows[~mask]
    tree = grow(X, y, t, s, ("effect+maxsel", alpha))
    pred = predict_leaves(tree, X, y, t, est, Z, "mean")
    found = tree is not None and tree[0] == 0 and abs(tree[1] - 0.5) < 0.1
    return tree is not None, found, math.sqrt(np.mean((pred - F) ** 2))


def sec_honesty(trials):
    N = trials or 500
    print(f"effect+maxsel, depth 3, {N} trials: split share, right-root share, RMSE of the effect per row")
    for kind, n, gap in (
        ("base", 4000, 0.0),
        ("base", 1000, 0.5),
        ("base", 1000, 1.0),
        ("base", 4000, 0.2),
        ("base", 4000, 0.5),
        ("base", 4000, 1.0),
        ("base", 20000, 0.2),
        ("prognostic", 4000, 1.0),
        ("binary", 4000, 0.1),
    ):
        for alpha in (0.05, 0.10):
            line = f"{kind:10} n={n:5} gap={gap} alpha={alpha}"
            for honest in (False, True):
                r = np.array(pmap(one_honest, [(kind, n, gap, s, alpha, honest) for s in range(N)]), float)
                line += f" | {'honest  ' if honest else 'adaptive'} split {r[:, 0].mean():6.1%} right {r[:, 1].mean():6.1%} err {r[:, 2].mean():.3f}"
            print(line, flush=True)


def one_arm_floor(job):
    kind, assign, n, gap, seed = job
    rng = rng_for("minarm", kind, assign, n, gap, seed)
    X, t, y, _ = data(kind, n, 5, gap, rng, assign)
    out = []
    for min_arm in (1, 10, 20, 30):
        bg, _, ncuts, eps = scan(X, y, t, np.arange(n), min_arm=min_arm)
        out.append(p_maxsel(bg[3], ncuts, eps) if bg else 1.0)
    return out


def sec_minarm(trials):
    N = trials or 1000
    print(f"Root split share of effect+maxsel by the minimum rows per arm in a child, {N} trials")
    for kind, assign, n, gap in (
        ("base", None, 1000, 0.0),
        ("base", None, 4000, 0.0),
        ("base", "treated10", 1000, 0.0),
        ("base", "treated10", 4000, 0.0),
        ("binary", None, 1000, 0.0),
        ("binary", "treated10", 4000, 0.0),
        ("base", None, 1000, 1.0),
        ("base", "treated10", 4000, 1.0),
    ):
        r = np.array(pmap(one_arm_floor, [(kind, assign, n, gap, s) for s in range(N)]))
        line = f"{kind:7} {assign or '50%':9} n={n:5} gap={gap}"
        for i, k in enumerate((1, 10, 20, 30)):
            line += f" | arm>={k}: " + "/".join(f"{np.mean(r[:, i] < a):.1%}" for a in (0.05, 0.10))
        print(line, flush=True)


# ---------------------------------------------------------------- the recommended design as a whole

FLOORS = (("arm>=20", {"min_arm": 20}), ("arm>=30", {"min_arm": 30}), ("arm>=20 events>=5", {"min_arm": 20, "min_events": 5}))


def one_final(job):
    kind, assign, n, p, gap, seed = job
    rng = rng_for("final", kind, assign, n, p, gap, seed)
    X, t, y, _ = data(kind, n, p, gap, rng, assign)
    out = []
    for _, kw in FLOORS:
        if "min_events" in kw and kind != "binary":
            kw = {"min_arm": kw["min_arm"]}
        bg, _, ncuts, eps = scan(X, y, t, np.arange(n), **kw)
        hit = bg is not None and p_maxsel(bg[3], ncuts, eps) < 0.05
        out.append((hit, hit and bg[1] == 0 and abs(bg[2] - 0.5) < 0.1))
    return out


def one_score_power(job):
    assign, n, gap, seed = job
    rng = rng_for("scorepower", assign, n, gap, seed)
    X, t, y, _ = data("base", n, 5, gap, rng, assign)
    e, mu = nuisances(X, t, y)
    g, keep = aipw_scores(t, y, e, mu, 0.05, True)
    bg, _, ncuts, eps = scan(X[keep], g, None, np.arange(len(g)))
    hit = p_maxsel(bg[3], ncuts, eps) < 0.05
    return hit, hit and bg[1] == 0 and abs(bg[2] - 0.5) < 0.1


def sec_final(trials):
    N = trials or 1000
    print(f"effect test, Miller-Siegmund + Bonferroni over columns, level 0.05, root split, {N} trials")
    print(f"{'cell':42}" + "".join(f"{name:>26}" for name, _ in FLOORS))
    cells = [
        (kind, assign, n, p, 0.0)
        for kind, assign in (("base", None), ("prognostic", None), ("binary", None), ("base", "treated10"), ("binary", "treated10"))
        for n in (1000, 4000, 20000)
        for p in (5, 20)
    ]
    cells += [("base", None, 1000, 5, 1.0), ("base", None, 4000, 5, 0.2), ("base", None, 4000, 5, 0.5), ("base", None, 20000, 5, 0.2)]
    cells += [("base", "treated10", 1000, 5, 1.0), ("base", "treated10", 4000, 5, 0.5), ("binary", None, 4000, 5, 0.1)]
    cells += [("binary", "treated10", 4000, 5, 0.1), ("binary", "treated10", 20000, 5, 0.1), ("prognostic", None, 4000, 5, 1.0)]
    for kind, assign, n, p, gap in cells:
        r = np.array(pmap(one_final, [(kind, assign, n, p, gap, s) for s in range(N)]), float)
        line = f"{kind + '/' + (assign or '50%'):22} n={n:5} p={p:2} gap={gap:<4}"
        for i in range(len(FLOORS)):
            line += f"{r[:, i, 0].mean():18.1%}" + (f" ({r[:, i, 1].mean():5.1%})" if gap else " " * 8)
        print(line, flush=True)
    R = min(N, 500)
    print(f"\nCorrected scores (cross-fitted, rows outside 0.05 dropped), level 0.05, {R} trials: split (right cut)")
    for assign in (None, "conf"):
        for n, gap in ((1000, 1.0), (4000, 0.0), (4000, 0.5), (4000, 1.0), (20000, 0.2)):
            r = np.array(pmap(one_score_power, [(assign, n, gap, s) for s in range(R)]), float)
            print(f"  {assign or 'random':6} n={n:5} gap={gap:<4} {r[:, 0].mean():6.1%} ({r[:, 1].mean():.1%})", flush=True)


# ---------------------------------------------------------------- the built library (phase B)

CAT = ["categorical"] * 4


def built_data(case, n, p, gap, rng):
    """Rows, dtypes, treatment, outcome and sample weights of one acceptance case."""
    kind, assign = "base", None
    for k in ("prognostic", "binary", "crossover"):
        if case.startswith(k):
            kind = k
    for k in ("treated10", "conf", "mild", "ushape"):
        if case.endswith(k):
            assign = k
    X, t, y, _ = data(kind, n, p, gap, rng, assign)
    rows, D, w = X.tolist(), ["numeric"] * p, None
    if case.startswith("cat"):  # columns 1-4 are levels; level frequencies are uneven for 'zipf'
        k = int(case.split()[1])
        share = 1 / np.arange(1, k + 1) if "zipf" in case else np.ones(k)
        codes = rng.choice(k, (n, 4), p=share / share.sum())
        y = y - 3 * X[:, 1] + 3 * (codes[:, 0] % 2)
        D = ["numeric"] + CAT
        rows = [[float(X[i, 0]), *map(str, codes[i])] for i in range(n)]
    if "missing" in case:  # a fifth of every column, column 0 included
        hole = rng.random((n, p)) < 0.2
        rows = [[None if hole[i, j] else v for j, v in enumerate(r)] for i, r in enumerate(rows)]
    if "weights" in case:
        w = np.exp(rng.standard_normal(n))
        if "variance" in case:  # noisy rows carry less weight
            sd = 0.5 + 3 * X[:, 2]
            y = y + (sd - 1) * rng.standard_normal(n)
            w = 1 / sd**2
        w = w.tolist()
    return X, rows, D, t, y, w


def built_fit(case, n, p, gap, trial, **kw):
    rng = rng_for("built", case, n, p, gap, trial)
    X, rows, D, t, y, w = built_data(case, n, p, gap, rng)
    if case.endswith("single_vs_rest"):
        kw["cat_search"] = "single_vs_rest"
    tree = m.ModelTree(gain="causal", **kw).fit(rows, (y.tolist(), t.tolist()), dtypes=D, sample_weight=w)
    return X, rows, tree


def one_built(job):
    """(any split, root on column 0 near 0.5, any false split: on another column, or on column 0
    in a node where at least 98% of the rows share one true effect)."""
    case, n, p, gap, trial = job
    X, rows, tree = built_fit(*job)
    model = json.loads(tree.to_json())["model"]
    nodes = model["nodes"]
    top = nodes[model["root"]]["split"]  # nodes are stored children first: splits()[0] is not the root
    root = top is not None and top["col"] == 0 and abs(top["threshold"] - 0.5) < 0.1
    if top is None or gap == 0:
        return top is not None, root, top is not None
    # The effect the model can see: a row without column 0 has the average of both sides.
    truth = effect("binary" if case.startswith("binary") else "base", X, gap)
    hidden = np.array([row[0] is None for row in rows])
    truth = np.where(hidden, truth.min() + gap / 2, truth)
    leaf = np.asarray(tree.apply(rows))
    wrong = []

    def below(i):
        node = nodes[i]
        if node["split"] is None:
            return [node["leaf_id"]]
        ids = below(node["left"]) + below(node["right"])
        here = truth[np.isin(leaf, ids)]
        same = np.unique(here, return_counts=True)[1].max() / len(here)
        wrong.append(node["split"]["col"] != 0 or same >= 0.98)
        return ids

    below(model["root"])
    return True, root, any(wrong)


def one_built_warn(job):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        built_fit(*job, max_depth=0)
    return any("treatment is related" in str(w.message) for w in seen)


def one_built_cover(job):
    case, n, gap, seed, corrected = job
    kw = {"honesty": True, "seed": seed}
    if corrected:
        kw["correction"] = "doubly_robust"
    X, rows, tree = built_fit(case, n, 5, gap, seed, **kw)
    Z = rng_for("pop").random((20000, 5))
    zrows = Z.tolist()
    truth = effect("binary" if case.startswith("binary") else "base", Z, gap)
    ids = tree.apply(zrows)
    out = []
    for leaf in tree.leaves():
        member = np.asarray(ids) == leaf["id"]
        if leaf["effect_ci"] is not None and member.any():
            lo, hi = leaf["effect_ci"]
            out.append(lo <= truth[member].mean() <= hi)
    return out


def sec_below(trials):
    """A real difference exists: is it found, and is anything invented below it?"""
    R = min(trials or 1000, 500)
    print(f"\nReal root split, {R} trials: any split | root on column 0 near 0.5 | a false split (other column, or one effect in 98% of the node)")
    for case, n, gap in (
        ("base", 1000, 1.0), ("base", 4000, 0.2), ("base", 4000, 0.5), ("base", 4000, 1.0), ("base", 4000, 2.0),
        ("base", 20000, 0.2), ("base", 20000, 1.0), ("crossover", 4000, 1.0), ("binary", 4000, 0.1),
        ("treated10", 4000, 0.5), ("prognostic", 4000, 1.0), ("missing", 4000, 1.0), ("weights", 4000, 1.0),
        ("cat 12", 4000, 1.0),
    ):
        r = np.array(pmap(one_built, [(case, n, 5, gap, s) for s in range(R)]), float)
        print(f"  {case:12} n={n:5} gap={gap:<4}" + "".join(f"{v:8.1%}" for v in r.mean(0)), flush=True)

def sec_built(trials):
    N = trials or 1000
    print(f"Library defaults (depth 6). Share of trials with any split when there is no effect, {N} trials")
    cells = [(c, n, p) for c in ("base", "prognostic", "binary", "treated10", "binary treated10") for n in (1000, 4000, 20000) for p in (5, 20)]
    cells += [(f"cat {k}{z}", n, 5) for k in (3, 12, 50) for z in ("", " zipf") for n in (1000, 4000)]
    cells += [("cat 12 single_vs_rest", 4000, 5), ("cat 50 zipf single_vs_rest", 4000, 5)]
    cells += [(c, n, 5) for c in ("missing", "binary missing", "cat 12 missing", "weights", "weights variance", "binary weights") for n in (1000, 4000)]
    for case, n, p in cells:
        r = np.array(pmap(one_built, [(case, n, p, 0.0, s) for s in range(N)]), float)
        print(f"  {case:28} n={n:5} p={p:2} {r[:, 0].mean():6.1%}", flush=True)
    sec_below(trials)
    print(f"\nWarning 'treatment is related to' on randomised trials, {N} trials")
    for case, n, p in [(c, n, p) for c, p in (("base", 5), ("treated10", 5), ("missing", 5), ("cat 3", 5), ("cat 50 zipf", 5), ("cat 12 missing", 5), ("base", 20), ("weights", 5)) for n in (1000, 4000)]:
        r = pmap(one_built_warn, [(case, n, p, 0.0, s) for s in range(N)])
        print(f"  {case:16} n={n:5} p={p:2} {np.mean(r):6.1%}", flush=True)
    print(f"\nThe same warning where assignment is not random (detection), {N} trials")
    for case, n in [(c, n) for c in ("conf", "mild", "ushape") for n in (1000, 4000)]:
        r = pmap(one_built_warn, [(case, n, 5, 0.0, s) for s in range(N)])
        print(f"  {case:16} n={n:5} {np.mean(r):6.1%}", flush=True)
    print(f"\nCoverage of the 95% interval with honesty=True, {R} trials")
    for case, n, gap, corrected in (
        ("base", 1000, 0.0, False), ("base", 4000, 0.0, False), ("base", 1000, 1.0, False), ("base", 4000, 0.5, False),
        ("binary", 4000, 0.1, False), ("treated10", 4000, 1.0, False), ("weights", 4000, 1.0, False),
        ("weights variance", 4000, 1.0, False), ("base", 4000, 0.0, True), ("base", 4000, 1.0, True),
    ):
        got = [v for tr in pmap(one_built_cover, [(case, n, gap, s, corrected) for s in range(R)]) for v in tr]
        print(f"  {case:18} n={n:5} gap={gap:<4} corrected={corrected!s:5} leaves={len(got):5} {np.mean(got):6.1%}", flush=True)


# ---------------------------------------------------------------- the prototype against the library


def one_check(job):
    kind, gap, seed = job
    rng = rng_for("check", kind, gap, seed)
    X, t, y, _ = data(kind, 2000, 5, gap, rng)
    D = ["numeric"] * 5
    Xl, yt = X.tolist(), (y.tolist(), t.tolist())
    rows = np.arange(2000)
    bg = scan(X, y, t, rows, min_arm=1)[0]
    old = {"gain": "causal", "leaf": "mean", "max_depth": 1, "split_test": "none", "min_arm_rows": 1, "min_arm_events": 0}
    stump = m.ModelTree(**old, prune="none", split_precision=None).fit(Xl, yt, dtypes=D)
    s = stump.splits()[0]
    same_cut = s["col"] in (bg[1], f"x{bg[1]}") and abs(s["threshold"] - bg[2]) < 0.005
    pruned = m.ModelTree(**old, prune="cp").fit(Xl, yt, dtypes=D).n_leaves() > 1
    lin = m.ModelTree(gain="causal", leaf="linear", max_depth=0, prune="none").fit(Xl, yt, dtypes=D)
    mine = predict_leaves(None, X, y, t, rows, X[:50], "linear")
    return same_cut, pruned, float(np.abs(np.asarray(lin.predict(Xl[:50], kind="uplift")) - mine).max())


def sec_check(trials):
    N = trials or 100
    for kind, gap in (("base", 0.0), ("base", 0.5), ("binary", 0.0), ("binary", 0.1), ("crossover", 1.0)):
        r = np.array(pmap(one_check, [(kind, gap, s) for s in range(N)]), float)
        print(
            f"{kind} gap={gap}: prototype cut = library cut {r[:, 0].mean():.0%}; "
            f" root split survives cp pruning {r[:, 1].mean():.0%}; linear leaf max difference {r[:, 2].max():.4f}",
            flush=True,
        )


# ---------------------------------------------------------------- the first table of the spec


def gen(n, seed, tau, conf):
    r = random.Random(seed)
    X = []
    T = []
    Y = []
    E = []
    for _ in range(n):
        x = [r.random() for _ in range(5)]
        e = (0.2 + 0.6 * x[1]) if conf else 0.5
        t = int(r.random() < e)
        d = 1.0 + tau * (x[0] > 0.5)
        X.append(x)
        T.append(t)
        E.append(d)
        Y.append(3 * x[1] + d * t + r.gauss(0, 1))
    return X, T, Y, E


D = ["numeric"] * 5


def direct(X, T, Y, Z, **o):
    t = m.ModelTree(gain="causal", leaf="mean", max_depth=3, **o)
    t.fit(X, (Y, T), dtypes=D)
    return t.predict(Z, kind="uplift"), t.n_leaves()


def scores(X, T, Y, folds=5):
    n = len(X)
    G = [0] * n
    for k in range(folds):
        a = [i for i in range(n) if i % folds != k]
        b = [i for i in range(n) if i % folds == k]
        Xb = [X[i] for i in b]
        e = m.ModelStump(leaf_family="binomial").fit([X[i] for i in a], [T[i] for i in a], dtypes=D).predict_proba(Xb)
        e = [q[1] if isinstance(q, (list, tuple)) else q for q in e]
        mu = []
        for w in (0, 1):
            s = [i for i in a if T[i] == w]
            mu.append(m.ModelTree(max_depth=3).fit([X[i] for i in s], [Y[i] for i in s], dtypes=D).predict(Xb))
        for j, i in enumerate(b):
            p = min(max(e[j], 0.02), 0.98)
            G[i] = mu[1][j] - mu[0][j] + T[i] * (Y[i] - mu[1][j]) / p - (1 - T[i]) * (Y[i] - mu[0][j]) / (1 - p)
    return G


def aipw(X, T, Y, Z, **o):
    t = m.ModelTree(leaf="mean", max_depth=3, **o)
    t.fit(X, scores(X, T, Y), dtypes=D)
    return t.predict(Z), t.n_leaves()


def sec_now(trials):
    R = trials or 200
    old = {"split_test": "none", "prune": "cp", "min_arm_rows": 0, "min_arm_events": 0}
    M = {
        "0.4.22 settings, average leaves": (direct, old),
        "new defaults": (direct, {}),
        "new, honesty": (direct, {"honesty": True}),
        "new, correction": (direct, {"correction": "doubly_robust"}),
    }
    for conf in (0, 1):
        print(
            "\ntreatment",
            "NOT random" if conf else "random",
            "- share of trials with more than one segment, by true gap between two groups; last: average-effect bias and effect RMSE at gap 0.5",
        )
        for lab, (f, o) in M.items():
            out = []
            for tau in (0, 0.2, 0.5, 1.0):
                c = 0
                b = 0
                e = 0
                for s in range(R):
                    X, T, Y, _ = gen(2000, s, tau, conf)
                    Z, _, _, F = gen(1000, 900 + s, tau, conf)
                    p, l = f(X, T, Y, Z, **o)
                    c += l > 1
                    b += sum(p) / 1000 - sum(F) / 1000
                    e += math.sqrt(sum((a - d) ** 2 for a, d in zip(p, F)) / 1000)
                out.append(f"{c / R:5.0%}")
                if tau == 0.5:
                    q = f"bias {b / R:+.3f} rmse {e / R:.3f}"
            print(f"  {lab:22}" + " ".join(out) + "   " + q, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sections = {k[4:]: v for k, v in globals().items() if k.startswith("sec_")}
    ap.add_argument("section", choices=sections)
    ap.add_argument("--trials", type=int, default=None)
    a = ap.parse_args()
    sections[a.section](a.trials)
