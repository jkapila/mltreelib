"""Conformance tests for ModelTree.summary(), leaf_summary(), and report() (#24)."""

from __future__ import annotations

import math
import random

import pytest
from mltreelib import ModelTree


def _reg_data(n: int = 80) -> tuple[list[list[float]], list[float]]:
    rng = random.Random(101)
    x = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(n)]
    y = [2.0 * r[0] - 1.5 * r[1] + 0.5 * r[2] + rng.gauss(0.0, 0.2) for r in x]
    return x, y


def _pos_data(n: int = 80) -> tuple[list[list[float]], list[float]]:
    rng = random.Random(102)
    x = [[rng.uniform(0.2, 2.0) for _ in range(3)] for _ in range(n)]
    y = [math.exp(0.3 * r[0] + 0.2 * r[1]) + rng.uniform(0.1, 0.5) for r in x]
    return x, y


def _count_data(n: int = 80) -> tuple[list[list[float]], list[float]]:
    rng = random.Random(103)
    x = [[rng.uniform(0.0, 1.5) for _ in range(3)] for _ in range(n)]
    y = [float(int(round(math.exp(0.4 * r[0] + 0.3 * r[1])))) for r in x]
    return x, y


def _bin_data(n: int = 80) -> tuple[list[list[float]], list[float]]:
    rng = random.Random(104)
    x = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(n)]
    y = [1.0 if r[0] + 0.5 * r[1] > 0.0 else 0.0 for r in x]
    return x, y


def _beta_data(n: int = 80) -> tuple[list[list[float]], list[float]]:
    rng = random.Random(105)
    x = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(n)]
    y = [1.0 / (1.0 + math.exp(-(0.6 * r[0] - 0.4 * r[1]))) for r in x]
    return x, y


def _assert_valid_summary_and_report(tree: ModelTree, *, is_mean_leaf: bool) -> None:
    s = tree.summary()
    assert isinstance(s, str) and len(s.strip()) > 0
    assert "summary covariance not computed" not in s
    if not is_mean_leaf:
        assert "Mean leaf model" not in s

    leaves = tree.leaves()
    assert leaves
    first_id = leaves[0]["id"] if "id" in leaves[0] else leaves[0]["leaf_id"]
    ls = tree.leaf_summary(first_id)
    assert "summary covariance not computed" not in ls
    if not is_mean_leaf:
        assert "Mean leaf model" not in ls

    rep = tree.report()
    txt = rep.to_text()
    for section in ("1. OBJECTIVE", "2. LEARNER", "3. CONTROLLER", "4. DIAGNOSTICS"):
        assert section in txt


@pytest.mark.parametrize(
    "leaf,family,l2,data_fn",
    [
        ("mean", "gaussian", 0.0, _reg_data),
        ("median", "gaussian", 0.0, _reg_data),
        ("linear", "gaussian", 0.0, _reg_data),
        ("linear", "gaussian", 0.5, _reg_data),
        ("quantile", "gaussian", 0.0, _reg_data),
        ("huber", "gaussian", 0.0, _reg_data),
        ("mars", "gaussian", 0.0, _reg_data),
        ("knn", "gaussian", 0.0, _reg_data),
        ("linear", "binomial", 0.5, _bin_data),
        ("linear", "probit", 0.5, _bin_data),
        ("linear", "poisson", 0.5, _count_data),
        ("linear", "gamma", 0.5, _pos_data),
        ("linear", "tweedie", 0.5, _pos_data),
        ("linear", "tobit", 0.5, _pos_data),
        ("linear", "negbin", 0.5, _count_data),
        ("linear", "beta", 0.5, _beta_data),
        ("linear", "heteroscedastic", 0.5, _reg_data),
    ],
)
def test_model_tree_leaf_summary_conformance(leaf, family, l2, data_fn) -> None:
    x, y = data_fn()
    m = ModelTree(leaf=leaf, family=family, l2=l2, max_depth=2, min_rows=15)
    m.fit(x, y, col_names=["f0", "f1", "f2"])
    _assert_valid_summary_and_report(m, is_mean_leaf=(leaf == "mean" and family == "gaussian"))


def test_model_tree_special_families_conformance() -> None:
    rng = random.Random(106)
    x = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(90)]

    # Softmax
    y_multi = [float(i % 3) for i in range(90)]
    m_sm = ModelTree(leaf="mean", family="softmax", max_depth=2, min_rows=15, n_classes=3)
    m_sm.fit(x, y_multi)
    _assert_valid_summary_and_report(m_sm, is_mean_leaf=False)

    # Survival (KM)
    dur = [max(1.0, 5.0 + 2.0 * r[0] + rng.uniform(0.0, 3.0)) for r in x]
    ev = [1.0 if i % 3 != 0 else 0.0 for i in range(90)]
    m_surv = ModelTree(family="survival", max_depth=2, min_rows=15, prune="none")
    m_surv.fit(x, (dur, ev))
    _assert_valid_summary_and_report(m_surv, is_mean_leaf=False)
    assert "Survival" in m_surv.summary()

    # Causal
    tr = [float(i % 2) for i in range(90)]
    out = [r[0] + (1.5 * r[1] if t > 0.5 else 0.0) for r, t in zip(x, tr)]
    m_cau = ModelTree(gain="causal", leaf="mean", max_depth=2, min_rows=20, prune="none")
    m_cau.fit(x, (out, tr))
    _assert_valid_summary_and_report(m_cau, is_mean_leaf=False)
    assert "tau=" in m_cau.summary()

    # Causal linear leaf (#26) differs from causal mean leaf and preserves covariate signal
    m_cau_lin = ModelTree(gain="causal", leaf="linear", max_depth=1, min_rows=20, prune="none")
    m_cau_lin.fit(x, (out, tr))
    _assert_valid_summary_and_report(m_cau_lin, is_mean_leaf=False)
    preds_mean = m_cau.predict(x[:10], kind="uplift")
    preds_lin = m_cau_lin.predict(x[:10], kind="uplift")
    assert len(set(round(v, 6) for v in preds_lin)) > 2
    assert preds_lin != preds_mean


def test_cluster_and_anomaly_reports_and_summaries() -> None:  # issue #25
    from mltreelib import AnomalyModel, ClusterModel

    x, _ = _reg_data(80)
    for kind in ("pct", "cltree", "hdbscan", "urf"):
        cm = ClusterModel(kind=kind, n_clusters=2, max_depth=3, min_rows=10).fit(x)
        s = cm.summary()
        assert "Cluster Profiles:" in s
        assert "1. OBJECTIVE" in s
        assert "3. CONTROLLER" not in s
        assert "3. CONTROLLER" in cm.summary(full=True)
        assert cm.rules()  # non-empty for every engine

    # Categorical and mixed cluster profiles (F7) with dtypes=None auto-detection
    x_mix = [["a", 1.0], ["a", 1.2], ["b", 10.0], ["b", 10.2]] * 10
    cm_mix = ClusterModel(kind="pct", n_clusters=2, max_depth=2, min_rows=5).fit(
        x_mix, col_names=["cat", "num"]
    )
    profs = cm_mix._cluster_profiles
    assert profs
    assert all(p["missing_rate"][0] == 0.0 for p in profs)
    assert all(p["prototype"][0] in ("a", "b") for p in profs)
    assert all(isinstance(p["category_counts"][0], dict) and sum(p["category_counts"][0].values()) == p["size"] for p in profs)
    s_mix = cm_mix.summary()
    assert "cat=NA" not in s_mix
    assert "cat=a (" in s_mix or "cat=b (" in s_mix

    # Actual missing cells in mixed types (both categorical None and numeric NaN)
    x_na = [
        ["a", 1.0],
        [None, 1.0],
        ["a", float("nan")],
        ["b", 10.0],
        ["b", 10.0],
        ["b", 10.0],
    ] * 4
    cm_na = ClusterModel(kind="pct", n_clusters=2, max_depth=1, min_rows=4).fit(
        x_na, col_names=["cat", "num"], dtypes=["categorical", "float"]
    )
    profs_na = cm_na._cluster_profiles
    total_cat_obs = sum(sum(p["category_counts"][0].values()) for p in profs_na)
    assert total_cat_obs == 20  # 24 rows minus 4 None cells
    total_cat_miss = sum(round(p["missing_rate"][0] * p["size"]) for p in profs_na)
    assert total_cat_miss == 4
    total_num_miss = sum(round(p["missing_rate"][1] * p["size"]) for p in profs_na)
    assert total_num_miss == 4
    assert "miss=" in cm_na.summary()

    # Multi-level tie-breaking and all-missing cluster edge cases via _compute_profiles
    cm_na._labels = [0, 0, 1, 1]
    cm_na._feature_names = ["cat", "num"]
    cm_na._compute_profiles(
        [["z", 1.0], ["a", 3.0], [None, None], [None, float("nan")]],
        dtypes=["categorical", "float"],
    )
    p0, p1 = cm_na._cluster_profiles
    assert p0["prototype"] == ["a", 2.0]  # lexicographic tie-break 'a' < 'z'
    assert p0["category_counts"][0] == {"a": 1, "z": 1}
    assert p1["prototype"] == [None, None]
    assert p1["missing_rate"] == [1.0, 1.0]
    assert p1["category_counts"] == [{}, None]

    # Numeric-coded categorical column with explicit dtypes=['categorical', 'float']
    x_code = [[1, 1.0], [1, 1.2], [2, 10.0], [2, 10.2]] * 6
    cm_code = ClusterModel(kind="pct", n_clusters=2, max_depth=1, min_rows=4).fit(
        x_code, col_names=["code", "num"], dtypes=["categorical", "float"]
    )
    assert all(p["feature_kinds"][0] == "categorical" for p in cm_code._cluster_profiles)
    assert all(p["prototype"][0] in ("1", "2") for p in cm_code._cluster_profiles)

    for kind in ("eif", "det", "hst", "rct", "active"):
        am = AnomalyModel(kind=kind, max_depth=4, min_rows=10, contamination=0.1).fit(x)
        s = am.summary()
        assert "Top-Cases Review Queue:" in s
        assert "Standardized Deviations" in s
        assert "not engine attribution" in s
        assert "1. OBJECTIVE" in s
        assert "3. CONTROLLER" not in s
        assert "3. CONTROLLER" in am.summary(full=True)

    # Zero contamination shares fallback cutoff (0.5) between predict() and report (F10)
    x_zero = [[float(i), float(i % 3)] for i in range(40)]
    am0 = AnomalyModel(kind="eif", contamination=0.0, max_depth=4, min_rows=5).fit(x_zero)
    flagged0 = sum(am0.predict(x_zero))
    rep0 = am0.report.to_dict()
    diag0 = rep0["diagnostics"]["metrics"]
    assert diag0["threshold"] == 0.5
    assert "score(x) >= threshold (default=0.5)" == rep0["objective"]["math_form"]
    assert am0._top_cases[0]["threshold"] == 0.5
    assert int(diag0["n_flagged"]) == flagged0
    assert math.isclose(diag0["flagged_rate"], flagged0 / len(x_zero), rel_tol=1e-12)

    # Tied scores at contamination boundary use strict comparator consistently in predict() and report (F10)
    x_ties = [[0.0, 0.0] for _ in range(30)] + [[10.0, 10.0] for _ in range(2)]
    am_ties = AnomalyModel(kind="eif", contamination=0.2, max_depth=3, min_rows=5).fit(x_ties)
    flagged_ties = sum(am_ties.predict(x_ties))
    rep_ties = am_ties.report.to_dict()
    diag_ties = rep_ties["diagnostics"]["metrics"]
    assert flagged_ties == 2
    assert "score(x) > threshold" in rep_ties["objective"]["math_form"]
    assert int(diag_ties["n_flagged"]) == flagged_ties

    # Categorical-only and context anomaly inputs state explanation limits explicitly (F10)
    x_cat = [["a", "x"], ["a", "y"], ["b", "x"], ["c", "z"]] * 8
    am_cat = AnomalyModel(kind="eif", contamination=0.1, max_depth=3, min_rows=4).fit(
        x_cat, col_names=["c1", "c2"], dtypes=["categorical", "categorical"]
    )
    assert "unavailable" in am_cat.summary().lower()

    am_ctx = AnomalyModel(kind="context", max_depth=3, min_rows=2).fit([[1, 2, 1, 2, 3]] * 6)
    assert am_ctx.report.to_dict()["diagnostics"]["metrics"] == {}
    assert "context sequence engine" in am_ctx.summary().lower()


def test_glm_inference_and_penalized_suppression() -> None:  # F1
    # Unpenalized parametric GLMs produce valid inference tables (not estimates-only)
    x_bin, y_bin = _bin_data(80)
    for fam in ("binomial", "probit"):
        m = ModelTree(leaf="linear", family=fam, l2=0.0, max_depth=0, min_rows=5, prune="none")
        m.fit(x_bin, y_bin, col_names=["f0", "f1", "f2"])
        s = m.leaf_summary(0)
        assert "Inference unavailable" not in s
        assert "Std. Error" in s and "Pr(>|z|)" in s

    x_cnt, y_cnt = _count_data(80)
    for fam in ("poisson", "negbin"):
        m = ModelTree(leaf="linear", family=fam, l2=0.0, max_depth=0, min_rows=5, prune="none")
        m.fit(x_cnt, y_cnt, col_names=["f0", "f1", "f2"])
        s = m.leaf_summary(0)
        assert "Inference unavailable" not in s
        assert "Std. Error" in s and "Pr(>|z|)" in s

    x_pos, y_pos = _pos_data(80)
    for fam in ("gamma", "tweedie"):
        m = ModelTree(leaf="linear", family=fam, l2=0.0, max_depth=0, min_rows=5, prune="none")
        m.fit(x_pos, y_pos, col_names=["f0", "f1", "f2"])
        s = m.leaf_summary(0)
        assert "Inference unavailable" not in s
        assert "Std. Error" in s and "Pr(>|t|)" in s

    m_tobit = ModelTree(leaf="linear", family="tobit", l2=0.0, max_depth=0, min_rows=5, prune="none")
    m_tobit.fit(x_pos, y_pos, col_names=["f0", "f1", "f2"])
    s_tobit = m_tobit.leaf_summary(0)
    assert "Inference unavailable" not in s_tobit
    assert "Std. Error" in s_tobit and "Pr(>|z|)" in s_tobit

    x_beta, y_beta = _beta_data(80)
    m_beta = ModelTree(leaf="linear", family="beta", l2=0.0, max_depth=0, min_rows=5, prune="none")
    m_beta.fit(x_beta, y_beta, col_names=["f0", "f1", "f2"])
    assert "Inference unavailable" not in m_beta.leaf_summary(0)

    # Penalized GLMs and Gaussian, shrunk, constrained, and singular fits suppress inference
    m_bin_ridge = ModelTree(leaf="linear", family="binomial", l2=0.5, max_depth=0, min_rows=5, prune="none")
    m_bin_ridge.fit(x_bin, y_bin)
    assert "Inference unavailable" in m_bin_ridge.leaf_summary(0)

    x_reg, y_reg = _reg_data(60)
    m_ridge = ModelTree(leaf="linear", family="gaussian", l2=0.5, max_depth=0, min_rows=5, prune="none")
    m_ridge.fit(x_reg, y_reg)
    s_ridge = m_ridge.leaf_summary(0)
    assert "Inference unavailable" in s_ridge and "Pr(>|t|)" not in s_ridge

    m_shrunk = ModelTree(
        leaf="linear", family="gaussian", l2=0.0, shrinkage=1.0, max_depth=1, min_rows=10, prune="none"
    )
    m_shrunk.fit(x_reg, y_reg)
    assert "Inference unavailable" in m_shrunk.leaf_summary(0)

    m_mono = ModelTree(
        leaf="linear", family="gaussian", l2=0.0, monotone=[1, 0, 0], max_depth=0, min_rows=5, prune="none"
    )
    m_mono.fit(x_reg, y_reg)
    s_mono = m_mono.leaf_summary(0)
    assert "Inference unavailable" in s_mono and "Pr(>|t|)" not in s_mono

    x_sing = [[r[0], 2.0 * r[0]] for r in x_reg]
    m_sing = ModelTree(leaf="linear", family="gaussian", l2=0.0, max_depth=0, min_rows=5, prune="none")
    m_sing.fit(x_sing, y_reg)
    assert "singular" in m_sing.leaf_summary(0).lower()


def test_model_tree_report_fitted_loss_and_controls() -> None:
    x = [[float(i)] for i in range(50)]
    y = [2.0 * row[0] + 3.0 for row in x]
    m = ModelTree(leaf="linear", l2=0.0, max_depth=0, min_rows=5, prune="none")
    m.fit(x, y)
    rep = m.report().to_dict()
    assert math.isclose(rep["objective"]["final_value"], 0.0, rel_tol=1e-12, abs_tol=1e-12)
    assert rep["objective"]["units"] == "SSE"
    assert rep["objective"]["direction"] == "minimize"
    assert rep["diagnostics"]["converged"] is None
    cfg = rep["controller"]["config"]
    for key in ("min_gain", "leaf_cols", "leaf_na_policy", "leaf_solver", "minprob"):
        assert key in cfg

    # Quantile linear leaf with tau=0.9 computes pinball loss with tau=0.9 (not 0.5)
    y_q = [1.0 if i < 9 else 11.0 for i in range(10)]
    x_q = [[0.0] for _ in range(10)]
    mq = ModelTree(leaf="mean", family="quantile", tau=0.9, max_depth=0, min_rows=5, prune="none")
    mq.fit(x_q, y_q)
    rep_q = mq.report().to_dict()
    assert rep_q["objective"]["units"] == "pinball loss"
    assert rep_q["controller"]["config"]["tau"] == "0.9"
    preds_q = mq.predict(x_q)
    expected_pinball = sum(
        0.9 * (yt - yp) if yt >= yp else (0.9 - 1.0) * (yt - yp)
        for yt, yp in zip(y_q, preds_q)
    )
    assert math.isclose(rep_q["objective"]["final_value"], expected_pinball, rel_tol=1e-12, abs_tol=1e-12)

    # Causal model has unavailable scalar outcome loss and maximize split objective
    tr = [float(i % 2) for i in range(40)]
    x_c = [[float(i % 10), float(i)] for i in range(40)]
    y_c = [row[0] + t for row, t in zip(x_c, tr)]
    mc = ModelTree(gain="causal", leaf="mean", max_depth=1, min_rows=10, prune="none")
    mc.fit(x_c, (y_c, tr))
    rep_c = mc.report().to_dict()
    assert rep_c["objective"]["final_value"] is None
    assert rep_c["objective"]["direction"] == "maximize"

