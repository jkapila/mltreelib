"""Part G6: conformance matrix of the single linear leaf against statsmodels.

Run (statsmodels and numpy are reference tools only, never dependencies):

    uv run --with statsmodels --with numpy python benchmarks/suites/linear_leaf_conformance.py

Every cell is family x penalty x solver on fixed seeded data (n=500, p=5 and
p=30) fitted as a depth-0 ModelTree with a linear leaf. Three scenarios:
  A  pre-standardized columns, standardize=False  (direct coefficient compare)
  B  raw columns of mixed scale, standardize=True (back-transformed compare)
  C  raw columns of mixed scale, standardize=False (reference penalises raw coefficients)
The statsmodels penalty strength is searched over a few scalings of the
mltreelib (sum-form) penalty so the file also answers which mapping agrees.
Group cells have no statsmodels analogue: the reference is a FISTA solve of the
documented objective (0.5*deviance + group_l2 * sqrt(size) * ||b_g||).
Softmax exposes no coefficient table, so it is compared on predict_proba.
"""

import csv
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy import optimize, stats

from mltreelib import ModelTree

ROOT = Path(__file__).resolve().parents[2]
OUT_CSV = ROOT / "benchmarks/results/part-g-conformance-v0.4.21-partg.csv"
OUT_MD = ROOT / "benchmarks/results/part-g-conformance-v0.4.21-partg.md"

N = 500
FAMILIES = ["gaussian", "binomial", "poisson", "softmax", "probit", "gamma", "tweedie",
            "negative_binomial"]
SOLVERS = ["irls", "lbfgs", "ccd", "cmaes", "shade", "nes", "ga"]
# sum-form strengths: 0.05 n ridge-ish; chosen so lasso zeroes some of the null columns
PENALTIES = {
    "none": dict(l1=0.0, l2=0.0),
    "ridge": dict(l1=0.0, l2=25.0),
    "lasso": dict(l1=15.0, l2=0.0),
    "elastic_net": dict(l1=15.0, l2=25.0),
    "group": dict(l1=0.0, l2=0.0, group_l2=30.0),
}
# statsmodels alpha = factor * l, factor candidates (mapping question)
MAPPINGS = {"l/n": 1.0 / N, "l": 1.0, "2l/n": 2.0 / N, "l/(2n)": 0.5 / N}
SEVERITY = ["AGREE", "CLOSE", "NO-REF", "RAISES", "DIFFER", "SILENT-IGNORE", "CRASH"]


def sm_family(name):
    F = sm.families
    return {
        "gaussian": F.Gaussian(),
        "binomial": F.Binomial(),
        "probit": F.Binomial(link=F.links.Probit()),
        "poisson": F.Poisson(),
        "gamma": F.Gamma(link=F.links.Log()),
        "tweedie": F.Tweedie(var_power=1.5, link=F.links.Log()),
        "negative_binomial": F.NegativeBinomial(alpha=0.5, link=F.links.Log()),
    }[name]


def make_data(family, p, seed=20261203):
    rng = np.random.default_rng(seed + p + 1000 * FAMILIES.index(family))
    Z = rng.normal(size=(N, p))
    Z = (Z - Z.mean(0)) / Z.std(0)  # population sd 1 exactly
    beta = np.zeros(p)
    beta[:5] = [1.0, -1.0, 0.5, 0.25, -0.5]
    eta = Z @ beta
    if family == "gaussian":
        y = 1.0 + 0.8 * eta + rng.normal(size=N)
    elif family == "binomial":
        y = (rng.random(N) < 1 / (1 + np.exp(-0.9 * eta))).astype(float)
    elif family == "probit":
        y = (rng.random(N) < stats.norm.cdf(0.6 * eta)).astype(float)
    elif family == "poisson":
        y = rng.poisson(np.exp(0.5 + 0.4 * eta)).astype(float)
    elif family == "gamma":
        y = rng.gamma(2.0, np.exp(1.0 + 0.3 * eta) / 2.0)
    elif family == "tweedie":
        mu, pw, phi = np.exp(0.7 + 0.3 * eta), 1.5, 1.0
        lam = mu ** (2 - pw) / (phi * (2 - pw))
        k = rng.poisson(lam)
        a, scale = (2 - pw) / (pw - 1), phi * (pw - 1) * mu ** (pw - 1)
        y = np.where(k > 0, rng.gamma(np.maximum(k * a, 1e-12), scale), 0.0)
    elif family == "negative_binomial":
        mu = np.exp(0.8 + 0.3 * eta)
        r = 1 / 0.5
        y = rng.negative_binomial(r, r / (r + mu)).astype(float)
    elif family == "softmax":
        B = np.zeros((p, 3))
        B[:5] = rng.normal(size=(5, 3)) * 0.7
        lg = Z @ B
        P = np.exp(lg - lg.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        y = (P.cumsum(1) < rng.random((N, 1))).sum(1).astype(float)
    scales = np.resize([1.0, 3.0, 0.5, 10.0, 2.0], p)
    means = np.resize([0.0, 5.0, -2.0, 20.0, 1.0], p)
    return Z, Z * scales + means, y, scales


# ---------------------------------------------------------------- references
def sm_fit(family, Xs, y, l1, l2, factor):
    """statsmodels coefficients [intercept, b...] for sum-form (l1, l2) * factor."""
    Xc = sm.add_constant(Xs, prepend=True)
    m = sm.GLM(y, Xc, family=sm_family(family))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if l1 == 0 and l2 == 0:
            return np.asarray(m.fit(maxiter=200, tol=1e-12).params)
        a = factor * (l1 + l2)
        alpha = np.r_[0.0, np.full(Xs.shape[1], a)]
        r = m.fit_regularized(method="elastic_net", alpha=alpha, L1_wt=l1 / (l1 + l2),
                              maxiter=5000, cnvrg_tol=1e-12, zero_tol=1e-10)
        return np.asarray(r.params)


def own_enet(family, Xs, y, L1, L2, start, outer=300):
    """glmnet-style IRLS + coordinate descent on 0.5*dev + L1|b| + L2/2 b^2 (sum form,
    intercept free). Tight tolerances; used to check statsmodels is a true minimiser."""
    fam = sm_family(family)
    Xc = np.c_[np.ones(len(y)), Xs]
    b = np.array(start, float)
    for _ in range(outer):
        eta = Xc @ b
        mu = fam.link.inverse(eta)
        gp = fam.link.deriv(mu)
        w = 1.0 / (fam.variance(mu) * gp ** 2)
        z = eta + (y - mu) * gp
        xw2 = (w[:, None] * Xc ** 2).sum(0)
        bn = b.copy()
        r = z - Xc @ bn
        for _ in range(5000):
            chg = 0.0
            for j in range(len(bn)):
                rj = r + Xc[:, j] * bn[j]
                num = float((w * Xc[:, j] * rj).sum())
                new = num / xw2[j] if j == 0 else np.sign(num) * max(abs(num) - L1, 0.0) / (xw2[j] + L2)
                chg = max(chg, abs(new - bn[j]))
                r = rj - Xc[:, j] * new
                bn[j] = new
            if chg < 1e-15:
                break
        done = np.max(np.abs(bn - b)) < 1e-13
        b = bn
        if done:
            break
    return b


def deviance_half(family, Xs, y, b):
    mu = sm_family(family).link.inverse(b[0] + Xs @ b[1:])
    return 0.5 * float(np.sum(sm_family(family).resid_dev(y, mu) ** 2))


def objective(family, Xs, y, b, l1, l2, factor):
    return deviance_half(family, Xs, y, b) / N + factor * (
        0.5 * l2 * float(b[1:] @ b[1:]) + l1 * float(np.abs(b[1:]).sum()))


def group_fista(family, Xs, y, lam, groups, iters=20000):
    """Minimise 0.5*dev/N-free sum-form objective 0.5*dev + lam*sqrt|g|*||b_g||."""
    fam = sm_family(family)
    Xc = np.c_[np.ones(len(y)), Xs]
    gi = [np.array(g) for g in groups]  # design indices (1-based)
    w = [np.sqrt(len(g)) for g in gi]

    def grad(b):
        eta = Xc @ b
        mu = fam.link.inverse(eta)
        # d(0.5 dev)/d eta = -(y-mu) / (V(mu) g'(mu))
        return -Xc.T @ ((y - mu) / (fam.variance(mu) * fam.link.deriv(mu)))

    b = sm.GLM(y, Xc, family=fam).fit().params.copy() * 0.0
    b[0] = float(fam.link(max(y.mean(), 1e-3)))
    z, t, L = b.copy(), 1.0, 1.0
    for _ in range(iters):
        g = grad(z)
        while True:
            u = z - g / L
            nb = u.copy()
            for gg, ww in zip(gi, w):
                nrm = np.linalg.norm(u[gg])
                nb[gg] = 0.0 if nrm <= lam * ww / L else u[gg] * (1 - lam * ww / (L * nrm))
            d = nb - z
            f = lambda v: deviance_half(family, Xs, y, v)
            if f(nb) <= f(z) + g @ d + 0.5 * L * d @ d + 1e-14:
                break
            L *= 2
        t2 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = nb + (t - 1) / t2 * (nb - b)
        if np.max(np.abs(nb - b)) < 1e-13:
            b = nb
            break
        b, t = nb, t2
        L = max(L * 0.9, 1e-8)
    return b


def softmax_probs(Xs, B):
    lg = np.c_[np.ones(len(Xs)), Xs] @ B
    P = np.exp(lg - lg.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def softmax_ref(Xs, y, l1, l2, factor, full_k):
    """Probabilities of the reference multinomial fit (None when no reference)."""
    K = 3
    yi = y.astype(int)
    Xc = np.c_[np.ones(len(y)), Xs]
    q = Xs.shape[1]
    if l1 == 0 and l2 == 0:
        fit = sm.MNLogit(yi, Xc).fit(method="newton", maxiter=200, tol=1e-12, disp=0)
        if not fit.mle_retvals["converged"]:
            return None
        return np.asarray(fit.predict(Xc))
    if l1 > 0 and l2 == 0:
        a = np.r_[0.0, np.full(q, factor * l1)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sm.MNLogit(yi, Xc).fit_regularized(method="l1", alpha=np.tile(a[:, None], (1, K - 1)) * N,
                                                   maxiter=2000, acc=1e-12, disp=0, trim_mode="off")
        B = np.c_[np.zeros(q + 1), np.asarray(r.params)]
        return softmax_probs(Xs, B)
    if l1 > 0:
        return None
    Y = np.eye(K)[yi]
    k = K if full_k else K - 1

    def f(v):
        B = v.reshape(q + 1, k)
        if not full_k:
            B = np.c_[np.zeros(q + 1), B]
        lg = Xc @ B
        m = lg.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(lg - m).sum(1))
        nll = float(np.sum(lse - (lg * Y).sum(1)))
        gb = Xc.T @ (np.exp(lg - lse[:, None]) - Y)
        pen = 0.5 * l2 * float((B[1:] ** 2).sum())
        gp = l2 * np.r_[np.zeros((1, K)), B[1:]]
        G = gb + gp
        return nll + pen, (G if full_k else G[:, 1:]).ravel()

    r = optimize.minimize(f, np.zeros((q + 1) * k), jac=True, method="L-BFGS-B",
                          options=dict(maxiter=20000, ftol=1e-15, gtol=1e-10))
    B = r.x.reshape(q + 1, k)
    return softmax_probs(Xs, B if full_k else np.c_[np.zeros(q + 1), B])


# ------------------------------------------------------------------- mltreelib
def fit_mlt(family, X, y, solver, standardize, l1, l2, group_l2=0.0, groups=None):
    kw = dict(leaf="linear", max_depth=0, leaf_family=family, solver=solver, l1=l1, l2=l2,
              standardize=standardize, group_l2=group_l2)
    if groups is not None:
        kw["groups"] = groups
    if family == "negative_binomial":
        kw["nb_alpha"] = 0.5
    if family == "tweedie":
        kw["tweedie_p"] = 1.5
    if family == "softmax":
        kw["n_classes"] = 3
    m = ModelTree(**kw)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.fit(X, y)
    dt = time.perf_counter() - t0
    if family == "softmax":
        return m, np.asarray(m.predict_proba(X)), dt, [str(x.message) for x in w]
    leaf = m.leaves()[0]
    coef = np.r_[leaf["intercept"] if leaf["intercept"] is not None else np.nan,
                 np.asarray(leaf["coef"], float)]
    return m, coef, dt, [str(x.message) for x in w]


def classify(diff, gap):
    if not np.all(np.isfinite(diff)) or not np.isfinite(gap):
        return "DIFFER"
    d = float(np.max(diff))
    if d < 1e-6 and gap < 1e-8:
        return "AGREE"
    if d < 1e-3:
        return "CLOSE"
    return "DIFFER"


def run_cell(family, pen, solver, p, scen, data, cache):
    Z, Xraw, y, scales = data
    std = scen == "B"
    X = Xraw if scen in "BC" else Z
    spec = PENALTIES[pen]
    l1, l2, gl2 = spec["l1"], spec["l2"], spec.get("group_l2", 0.0)
    groups = None
    if pen == "group":
        groups = {"a": [1, 2], "b": [3, 4, 5]} if p == 5 else {
            "a": [1, 2, 3, 4, 5], "b": list(range(6, 16)), "c": list(range(16, 31))}
    row = dict(family=family, penalty=pen, solver=solver, p=p, scenario=scen,
               class_="", max_coef_diff="", obj_gap="", mapping="", detail="", fit_s="")
    try:
        _, got, dt, warns = fit_mlt(family, X, y, solver, std, l1, l2, gl2, groups)
        row["fit_s"] = f"{dt:.4f}"
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")[:220]
        raiseish = isinstance(e, (ValueError, TypeError, RuntimeError)) and "panick" not in msg.lower()
        row["class_"] = "RAISES" if raiseish else "CRASH"
        row["detail"] = f"{type(e).__name__}: {msg}"
        return row
    if warns:
        row["detail"] = "warn: " + " | ".join(warns)[:160]
    if not np.all(np.isfinite(got)):
        row["class_"] = "CRASH"
        row["detail"] = (row["detail"] + " non-finite fit").strip()
        return row
    # the same solver without any penalty (ignore detection)
    key = ("unpen", family, solver, p, scen)
    if key not in cache:
        try:
            cache[key] = fit_mlt(family, X, y, solver, std, 0.0, 0.0)[1]
        except Exception:  # noqa: BLE001
            cache[key] = None
    unpen = cache[key]
    Xs = X / scales if std else X  # scaled design the reference sees
    sc = scales if std else np.ones(p)

    if family == "softmax":
        return softmax_cell(row, got, unpen, pen, l1, l2, gl2, Xs, y, p, scen, cache)

    ign = None
    if unpen is not None:
        ign = float(np.max(np.abs(np.r_[got[0] - unpen[0], (got[1:] - unpen[1:]) * sc])))
    # candidate column scalings the leaf might use internally (B only): population sd or RMS
    scalings = {"sd": sc}
    if std:
        scalings["rms"] = np.sqrt((X ** 2).mean(0))
    best = None  # (diffvec, mapping, ref, Xs_c, factor, got_s, src)
    for scn_name, sc_c in scalings.items():
        Xs_c = X / sc_c if std else X
        got_s = np.r_[got[0], got[1:] * sc_c]
        if pen == "group":
            rk = ("gref", family, p, scen, scn_name)
            if rk not in cache:
                gg = [np.array(g) for g in groups.values()]
                cache[rk] = group_fista(family, Xs_c, y, gl2, gg)
            opts = [("documented", 1.0 / N, cache[rk], "fista")]
        else:
            opts = []
            for mn, f in MAPPINGS.items():
                if pen == "none" and mn != "l/n":
                    continue
                rk = ("sm", family, pen, p, scen, scn_name, mn)
                if rk not in cache:
                    try:
                        r1 = sm_fit(family, Xs_c, y, l1, l2, f)
                        src = "sm"
                        if pen != "none":  # make sure the reference is a true minimiser
                            try:
                                r2 = own_enet(family, Xs_c, y, f * N * l1, f * N * l2, r1)
                                if objective(family, Xs_c, y, r2, l1, l2, f) < objective(
                                        family, Xs_c, y, r1, l1, l2, f):
                                    r1, src = r2, "own"
                            except Exception:  # noqa: BLE001
                                pass
                        cache[rk] = (r1, src)
                    except Exception as e:  # noqa: BLE001
                        cache[rk] = e
                if not isinstance(cache[rk], Exception):
                    opts.append((mn, f, cache[rk][0], cache[rk][1]))
        for mn, f, ref, src in opts:
            d = np.abs(got_s - ref) / (np.max(np.abs(ref)) + 1e-8)
            if best is None or d.max() < best[0].max():
                best = (d, f"{mn}|{scn_name}" if std else mn, ref, Xs_c, f, got_s, src, opts)
    if best is None:
        row["class_"] = "NO-REF"
        row["detail"] = "reference failed"
        return row
    d, mn, ref, Xs_c, fac, got_s, src, opts = best
    if pen == "group":
        def F(b):
            return deviance_half(family, Xs_c, y, b) + gl2 * sum(
                np.sqrt(len(g)) * np.linalg.norm(b[g]) for g in groups.values())
        gap = (F(got_s) - F(ref)) / N
    else:
        gap = objective(family, Xs_c, y, got_s, l1, l2, fac) - objective(
            family, Xs_c, y, ref, l1, l2, fac)
    refs = {m: r for m, _, r, _ in opts}
    if src != "sm" and pen != "group":
        row["detail"] = (row["detail"] + f" ref={src}").strip()
    Xs = Xs_c
    row["max_coef_diff"] = f"{d.max():.3e}"
    row["obj_gap"] = f"{gap:.3e}"
    row["mapping"] = mn if pen not in ("none",) else ""
    cls = classify(d, gap)
    # ambiguity of mapping
    if pen not in ("none", "group") and len(refs) > 1:
        sep = min(np.max(np.abs(refs[a] - refs[b])) for a, b in itertools.combinations(refs, 2))
        if sep < 1e-6:
            row["detail"] = (row["detail"] + " mapping-ambiguous").strip()
    # silent ignore: penalty had no effect on mltreelib although it should
    if pen != "none" and ign is not None and ign < 1e-7:
        if np.max(np.abs(ref - sm_fit(family, Xs, y, 0.0, 0.0, 1.0))) > 1e-3:
            cls = "SILENT-IGNORE"
    row["class_"] = cls
    return row


def softmax_cell(row, got, unpen, pen, l1, l2, gl2, Xs, y, p, scen, cache):
    ign = None if unpen is None else float(np.max(np.abs(got - unpen)))
    cands = {}
    if pen == "none":
        rk = ("smx", pen, p, scen)
        if rk not in cache:
            try:
                ref = softmax_ref(Xs, y, 0.0, 0.0, 1.0, False)
                cache[rk] = {"mnlogit": ref} if ref is not None else {}
            except Exception as e:  # noqa: BLE001
                cache[rk] = {}
        cands = cache[rk]
    elif pen in ("ridge", "lasso") and gl2 == 0:
        for mn, f in MAPPINGS.items():
            for fk in (True, False):
                rk = ("smx", pen, p, scen, mn, fk)
                if rk not in cache:
                    try:
                        cache[rk] = softmax_ref(Xs, y, l1, l2, f, fk)
                    except Exception:  # noqa: BLE001
                        cache[rk] = None
                if cache[rk] is not None and (pen == "ridge" or not fk):
                    cands[f"{mn}/{'K' if fk else 'K-1'}"] = cache[rk]
    if not cands:
        row["class_"] = "NO-REF"
        if pen != "none" and ign is not None and ign < 1e-9:
            row["class_"] = "SILENT-IGNORE"
        row["detail"] = (row["detail"] + f" no reference; max|p-p_unpen|={ign}").strip()
        return row
    best = min(((mn, np.max(np.abs(got - P))) for mn, P in cands.items()), key=lambda t: t[1])
    idx = np.arange(len(y)), y.astype(int)
    row["obj_gap"] = f"{-np.log(got[idx]).sum() + np.log(cands[best[0]][idx]).sum():.3e}"  # train NLL gap
    row["mapping"], row["max_coef_diff"] = best[0], f"{best[1]:.3e}"
    row["class_"] = "AGREE" if best[1] < 1e-6 else "CLOSE" if best[1] < 1e-3 else "DIFFER"
    if pen != "none" and ign is not None and ign < 1e-9:
        row["class_"] = "SILENT-IGNORE"
    row["detail"] = (row["detail"] + " metric=max|proba diff| (no coef table)").strip()
    return row


SCALING_CSV = ROOT / "benchmarks/results/part-g-penalty-scaling-v0.4.21-partg.csv"


def scaling_probe():
    """Effective sum-form -> reference mapping: find f minimising |b_mlt - b_ref(f*l)| where
    the reference minimises 0.5*dev + f*N*(l1|b| + l2/2 b^2). f*N == 1 means mltreelib's
    sum-form penalty equals statsmodels' alpha = l/n; f*N == N means alpha = l."""
    rows = []
    for family, pen, solver, scen, strength in itertools.product(
            ["gaussian", "binomial", "poisson"], ["ridge", "lasso"], ["irls", "lbfgs", "ccd"],
            "ABC", [1.0, 25.0, 100.0]):
        Z, Xraw, y, scales = make_data(family, 5)
        X, sc = (Xraw, scales) if scen == "B" else (Xraw, np.ones(5)) if scen == "C" else (Z, np.ones(5))
        Xs = X / sc
        l1, l2 = (strength, 0.0) if pen == "lasso" else (0.0, strength)
        try:
            _, got, _, _ = fit_mlt(family, X, y, solver, scen == "B", l1, l2)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(family=family, penalty=pen, solver=solver, scenario=scen, l=strength,
                             eff_factor_times_n="", resid="", detail=f"{type(e).__name__}: {e}"[:120]))
            continue
        got_s = np.r_[got[0], got[1:] * sc]
        start = sm_fit(family, Xs, y, 0.0, 0.0, 1.0)

        def err(lf):
            f = 10 ** lf
            ref = own_enet(family, Xs, y, f * N * l1, f * N * l2, start)
            return float(np.max(np.abs(got_s - ref)))

        grid = np.arange(-6, 1.01, 0.25)
        errs = [err(g) for g in grid]
        i = int(np.argmin(errs))
        r = optimize.minimize_scalar(err, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]),
                                     method="bounded", options=dict(xatol=1e-4))
        rows.append(dict(family=family, penalty=pen, solver=solver, scenario=scen, l=strength,
                         eff_factor_times_n=f"{10 ** r.x * N:.4g}", resid=f"{r.fun:.2e}", detail=""))
    with open(SCALING_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    cache, rows = {}, []
    t0 = time.time()
    for family in FAMILIES:
        for p in (5, 30):
            data = make_data(family, p)
            for pen, solver, scen in itertools.product(PENALTIES, SOLVERS, "ABC"):
                rows.append(run_cell(family, pen, solver, p, scen, data, cache))
        print(f"{family} done {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    cols = ["family", "penalty", "solver", "p", "scenario", "class_", "max_coef_diff", "obj_gap",
            "mapping", "fit_s", "detail"]
    OUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    write_md(rows)
    scaling_probe()
    return rows


def write_md(rows):
    cell = {}
    for r in rows:
        cell.setdefault((r["family"], r["penalty"], r["solver"]), []).append(r["class_"])
    out = ["# Linear-leaf conformance matrix, v0.4.21", "",
           "Cell = worst class over p in {5, 30} x scenario {A, B, C}; `+R` marks that some sub-cells RAISE.", "",
           "| family | penalty | " + " | ".join(SOLVERS) + " |", "|" + "---|" * (2 + len(SOLVERS))]
    counts = {}
    for fam in FAMILIES:
        for pen in PENALTIES:
            cs = []
            for s in SOLVERS:
                v = cell[(fam, pen, s)]
                non = [c for c in v if c != "RAISES"]
                lab = max(non, key=SEVERITY.index) if non else "RAISES"
                if non and len(non) < len(v):
                    lab += "+R"
                counts[lab.split("+")[0]] = counts.get(lab.split("+")[0], 0) + 1
                cs.append(lab)
            out.append(f"| {fam} | {pen} | " + " | ".join(cs) + " |")
    out += ["", "Cell counts: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())), ""]
    OUT_MD.write_text("\n".join(out))


if __name__ == "__main__":
    main()
