"""Which uplift design finds real segments without inventing false ones (Spec 43).

Simulated trials with a known effect: two groups whose effect differs by a set gap (0 = no real
segments), with treatment given at random or depending on a column that also drives the outcome.
Prints how often each design reports more than one segment, and at gap 0.5 the bias of the
average effect and the error (RMSE) of the effect per row. "corrected" fits an ordinary tree to
doubly robust (AIPW) scores from cross-fitted models; it is a prototype, not a library feature.

    uv run --no-sync python benchmarks/suites/uplift_designs.py
"""

import math
import random
import warnings

import mltreelib as m

warnings.simplefilter("ignore")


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


R = 40
M = {
    "now, avg leaves": (direct, {}),
    "cp_alpha 20": (direct, {"cp_alpha": 20.0}),
    "chow .05": (direct, {"split_test": "chow"}),
    "chow .01": (direct, {"split_test": "chow", "split_alpha": 0.01}),
    "chow+honest": (direct, {"split_test": "chow", "honesty": True}),
    "corrected": (aipw, {}),
    "corrected, chow .05": (aipw, {"split_test": "chow"}),
    "corrected, chow .01": (aipw, {"split_test": "chow", "split_alpha": 0.01}),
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
