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
    y = [1.0 if r[0] + 0.5 * r[1] + 0.5 * rng.gauss(0.0, 1.0) > 0.0 else 0.0 for r in x]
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
    am_cat = AnomalyModel(kind="det", contamination=0.1, max_depth=3, min_rows=4).fit(
        x_cat, col_names=["c1", "c2"], dtypes=["categorical", "categorical"]
    )
    assert "unavailable" in am_cat.summary().lower()

    am_ctx = AnomalyModel(kind="context", max_depth=3, min_rows=2).fit([[1, 2, 1, 2, 3]] * 6)
    assert am_ctx.report.to_dict()["diagnostics"]["metrics"] == {}
    assert "context sequence engine" in am_ctx.summary().lower()


def test_structured_reports_include_profiles_queues_validity_and_pca_nmf() -> None:  # F9
    import json
    from mltreelib import AnomalyModel, ClusterModel

    # ClusterModel.report embeds all features (>4), missing rates, validity (silhouette), and stability (ARI)
    x_cl = [
        [0.0, 0.1, 1.0, 2.0, 3.0, "a"] if i < 20 else [10.0, 10.1, 11.0, 12.0, 13.0, "b"]
        for i in range(40)
    ]
    x_cl[0][4] = None
    cm = ClusterModel(kind="pct", n_clusters=2, max_depth=2, min_rows=5, seed=7).fit(
        x_cl, col_names=["f0", "f1", "f2", "f3", "f4", "cat"]
    )
    rep_cl = cm.report
    d_cl = rep_cl.to_dict()
    assert "cluster_profiles" in d_cl and len(d_cl["cluster_profiles"]) == cm.n_clusters_
    diag_m = d_cl["diagnostics"]["metrics"]
    assert "silhouette" in diag_m and diag_m["silhouette"] > 0.7
    assert "stability_ari" in diag_m and diag_m["stability_ari"] > 0.7
    txt_cl = rep_cl.to_text(full=False)
    md_cl = rep_cl.to_markdown()
    assert cm.summary(full=False) == txt_cl
    assert "f4=" in txt_cl and "cat=" in txt_cl and "[miss=" in txt_cl
    assert "## Cluster Profiles" in md_cl and "f4=" in md_cl and "cat=" in md_cl
    assert json.loads(rep_cl.to_json())["cluster_profiles"] == d_cl["cluster_profiles"]

    # Single-cluster edge case reports unavailability warnings rather than invented validity/stability
    cm_one = ClusterModel(kind="pct", n_clusters=1, max_depth=0, min_rows=5).fit(x_cl)
    d_one = cm_one.report.to_dict()
    assert "silhouette" not in d_one["diagnostics"]["metrics"]
    assert "stability_ari" not in d_one["diagnostics"]["metrics"]
    assert any("silhouette" in w.lower() for w in d_one["diagnostics"]["warnings"])

    # AnomalyModel.report embeds anomaly_queue with per-case threshold in dict/JSON/text/Markdown
    x_an = [[float(i % 4), float(i % 3)] for i in range(36)] + [[50.0, 50.0], [45.0, 45.0]]
    for kind in ("eif", "det", "hst", "rct", "active", "pca", "nmf"):
        x_in = [[abs(v) + 1.0 for v in row] for row in x_an] if kind == "nmf" else x_an
        am = AnomalyModel(kind=kind, contamination=0.1, max_depth=3, min_rows=5, seed=7).fit(
            x_in, col_names=["a", "b"]
        )
        rep_an = am.report
        d_an = rep_an.to_dict()
        assert d_an["learner"]["family"] == "Anomaly Detection"
        assert "threshold" in d_an["diagnostics"]["metrics"]
        assert "n_flagged" in d_an["diagnostics"]["metrics"]
        assert "anomaly_queue" in d_an and len(d_an["anomaly_queue"]["cases"]) > 0
        thr_val = d_an["anomaly_queue"]["cases"][0]["threshold"]
        txt_an = rep_an.to_text(full=False)
        md_an = rep_an.to_markdown()
        assert am.summary(full=False) == txt_an
        assert "Threshold" in txt_an and f"{thr_val:.4f}" in txt_an
        assert "## Top-Cases Review Queue" in md_an and "| Threshold |" in md_an
        assert json.loads(rep_an.to_json())["anomaly_queue"] == d_an["anomaly_queue"]

    # Clustering engines (hdbscan with manhattan metric, cltree, urf) emit cluster_profiles & validity
    x_num = [[0.0, 0.1] if i < 15 else [20.0, 20.1] for i in range(30)] + [[100.0, 100.0]]
    for cl_kwargs in (
        {"kind": "hdbscan", "metric": "manhattan", "min_rows": 4},
        {"kind": "cltree", "min_rows": 4},
        {"kind": "urf", "n_clusters": 2, "min_rows": 4, "seed": 7},
    ):
        cm_k = ClusterModel(**cl_kwargs).fit(x_num[:30] if cl_kwargs["kind"] != "hdbscan" else x_num, col_names=["x0", "x1"])
        d_k = cm_k.report.to_dict()
        assert "cluster_profiles" in d_k
        assert cm_k.summary(full=False) == cm_k.report.to_text(full=False)
        assert d_k["controller"]["missing_policy"] == "allow_native"


def test_unsupervised_save_load_preserves_schema_profiles_queues_and_errors(tmp_path: Any) -> None:  # F6
    import json
    import pytest
    from mltreelib import AnomalyModel, ClusterModel

    # 1. ClusterModel across all engines: schema width check, names, profiles, metrics, predictions
    x_cl = [[0.0, 0.1] if i < 15 else [20.0, 20.1] for i in range(30)]
    for idx, cl_kwargs in enumerate((
        {"kind": "pct", "n_clusters": 2, "max_depth": 2, "min_rows": 5, "seed": 7},
        {"kind": "cltree", "min_rows": 5},
        {"kind": "hdbscan", "min_rows": 4},
        {"kind": "urf", "n_clusters": 2, "min_rows": 5, "seed": 7},
    )):
        cm = ClusterModel(**cl_kwargs).fit(x_cl, col_names=["c_a", "c_b"])
        p = tmp_path / f"cluster_{idx}.json"
        cm.save(p)
        cm_loaded = ClusterModel.load(p)
        cm_json = ClusterModel.from_json(cm.to_json())
        for restored in (cm_loaded, cm_json):
            assert restored.predict(x_cl) == cm.predict(x_cl)
            assert restored.report.to_dict() == cm.report.to_dict()
            assert restored.summary() == cm.summary()
            assert restored._feature_names == ["c_a", "c_b"]
            with pytest.raises(ValueError, match="Expected 2 feature columns"):
                restored.predict([[1.0, 2.0, 3.0]])

    # 2. AnomalyModel across all engines including context, pca, nmf
    x_an = [[float(i % 4), float(i % 3)] for i in range(32)] + [[50.0, 50.0]]
    for idx, kind in enumerate(("eif", "det", "hst", "rct", "active", "pca", "nmf")):
        x_in = [[abs(v) + 1.0 for v in row] for row in x_an] if kind == "nmf" else x_an
        am = AnomalyModel(kind=kind, contamination=0.1, max_depth=3, min_rows=5, seed=7).fit(
            x_in, col_names=["a_x", "a_y"]
        )
        p = tmp_path / f"anom_{idx}.json"
        am.save(p)
        am_loaded = AnomalyModel.load(p)
        am_json = AnomalyModel.from_json(am.to_json())
        for restored in (am_loaded, am_json):
            assert restored.score_samples(x_in) == am.score_samples(x_in)
            assert restored.predict(x_in) == am.predict(x_in)
            assert restored.report.to_dict() == am.report.to_dict()
            assert restored.summary() == am.summary()
            assert restored._feature_names == ["a_x", "a_y"]
            with pytest.raises(ValueError, match="Expected 2 feature columns"):
                restored.score_samples([[1.0, 2.0, 3.0]])

    # Context sequence anomaly engine in the engine matrix
    am_ctx = AnomalyModel(kind="context", max_depth=3, min_rows=2).fit(
        [[1, 2, 1, 2, 3]] * 6, col_names=["t0", "t1", "t2", "t3", "t4"]
    )
    p_ctx = tmp_path / "anom_ctx.json"
    am_ctx.save(p_ctx)
    am_ctx_loaded = AnomalyModel.load(p_ctx)
    assert am_ctx_loaded.surprise_score([1, 2], 1) == am_ctx.surprise_score([1, 2], 1)
    assert am_ctx_loaded.report.to_dict() == am_ctx.report.to_dict()
    assert am_ctx_loaded.summary() == am_ctx.summary()
    assert am_ctx_loaded._feature_names == ["t0", "t1", "t2", "t3", "t4"]

    # 3. Corrupted snapshot state, envelope version checks (F12), & legacy v1 compatibility
    am_pca = AnomalyModel(kind="pca", contamination=0.1, seed=7).fit(x_an, col_names=["a_x", "a_y"])
    am_nmf = AnomalyModel(
        kind="nmf", contamination=0.1, seed=7
    ).fit([[abs(v) + 1.0 for v in row] for row in x_an], col_names=["a_x", "a_y"])
    for comp_am in (am_pca, am_nmf):
        bad_ver = json.loads(comp_am.to_json())
        bad_ver["format_version"] = 999
        with pytest.raises(ValueError, match="format version"):
            AnomalyModel.from_json(json.dumps(bad_ver))

        bad_cfg = json.loads(comp_am.to_json())
        bad_cfg["configuration"] = {"kind": comp_am.kind, "unknown_param": 123}
        with pytest.raises(ValueError, match="Invalid AnomalyModel snapshot"):
            AnomalyModel.from_json(json.dumps(bad_cfg))

        bad_state = json.loads(comp_am.to_json())
        del bad_state["state"]
        with pytest.raises(ValueError, match="Invalid AnomalyModel snapshot"):
            AnomalyModel.from_json(json.dumps(bad_state))

        bad_comp = json.loads(comp_am.to_json())
        del bad_comp["component_json"]
        with pytest.raises(ValueError, match="Invalid AnomalyModel snapshot"):
            AnomalyModel.from_json(json.dumps(bad_comp))

        bad_comp_ver = json.loads(comp_am.to_json())
        bad_comp_ver["component_json"]["format_version"] = 999
        with pytest.raises(ValueError, match="Invalid AnomalyModel snapshot"):
            AnomalyModel.from_json(json.dumps(bad_comp_ver))

        bad_comp_kind = json.loads(comp_am.to_json())
        bad_comp_kind["component_json"]["configuration"]["kind"] = 123
        with pytest.raises(ValueError, match="Invalid AnomalyModel snapshot"):
            AnomalyModel.from_json(json.dumps(bad_comp_kind))

    bad_an = json.loads(am.to_json())
    bad_an["state"]["n_flagged"] = 9999
    with pytest.raises(ValueError, match="sample count"):
        AnomalyModel.from_json(json.dumps(bad_an))

    bad_an2 = json.loads(am.to_json())
    del bad_an2["state"]["threshold"]
    with pytest.raises(ValueError, match="threshold"):
        AnomalyModel.from_json(json.dumps(bad_an2))

    bad_cl = json.loads(cm.to_json())
    bad_cl["state"]["feature_names"] = ["only_one"]
    with pytest.raises(ValueError, match="feature_names"):
        ClusterModel.from_json(json.dumps(bad_cl))

    bad_cl2 = json.loads(cm.to_json())
    bad_cl2["state"]["cluster_profiles"] = [{}]
    with pytest.raises(ValueError, match="cluster_profiles"):
        ClusterModel.from_json(json.dumps(bad_cl2))

    # Legacy v1 snapshot without new state keys still loads cleanly
    leg_cl = json.loads(cm.to_json())
    leg_cl["state"] = {"labels": leg_cl["state"]["labels"]}
    assert ClusterModel.from_json(json.dumps(leg_cl)).predict(x_cl) == cm.predict(x_cl)

    leg_an = json.loads(am.to_json())
    leg_an["state"] = {
        "threshold": leg_an["state"]["threshold"],
        "strict": leg_an["state"]["strict"],
        "n_features": leg_an["state"]["n_features"],
    }
    assert AnomalyModel.from_json(json.dumps(leg_an)).score_samples(x_in) == am.score_samples(x_in)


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
    assert "Inference unavailable" not in s_ridge and "Pr(>|t|)" in s_ridge and "Effective df" in s_ridge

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
    assert rep["diagnostics"]["converged"] is True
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


def test_faithful_family_summaries_and_knn_query_gam_python() -> None:
    from mltreelib import GamRegressor

    x = [[i * 0.1, ((i * 7) % 13) * 0.2] for i in range(80)]
    y = [1.5 + 2.0 * r[0] - 0.5 * r[1] + ((i % 5) - 2.0) * 0.15 for i, r in enumerate(x)]

    # Quantile linear: Powell sandwich SE + pinball diagnostics + penalized suppression
    mq = ModelTree(leaf="linear", family="quantile", tau=0.75, l2=0.0, leaf_cols="all", max_depth=0, min_rows=5, prune="none")
    mq.fit(x, y, col_names=["f0", "f1"])
    sq = mq.leaf_summary(0)
    assert "Quantile tau=0.750" in sq
    assert "pinball_loss=" in sq and "pseudo_R1=" in sq
    assert "Powell kernel sandwich" in sq

    mq_pen = ModelTree(leaf="linear", family="quantile", tau=0.75, l2=0.5, leaf_cols="all", max_depth=0, min_rows=5, prune="none")
    mq_pen.fit(x, y, col_names=["f0", "f1"])
    assert "Inference unavailable" in mq_pen.leaf_summary(0)

    # Huber linear: delta, robust_scale, huber_loss
    mh = ModelTree(leaf="linear", family="huber", l2=0.0, leaf_cols="all", max_depth=0, min_rows=5, prune="none")
    mh.fit(x, y, col_names=["f0", "f1"])
    sh = mh.leaf_summary(0)
    assert "delta=1.345" in sh and "robust_scale=" in sh and "huber_loss=" in sh

    # MARS: interaction count, order, post-selection inference note
    y_mars = [max(0.0, r[0] - 3.0) * 2.0 + r[0] * r[1] * 0.3 for r in x]
    mm = ModelTree(leaf="mars", max_depth=0, min_rows=5, prune="none")
    mm.fit(x, y_mars, col_names=["f0", "f1"])
    sm = mm.leaf_summary(0)
    assert "max_degree=" in sm and "interaction_terms=" in sm
    assert "Inference unavailable: knot locations" in sm

    # k-NN: global config + query explanation via explain_knn and leaf_summary(..., query=...)
    mk = ModelTree(leaf="knn", knn_k=3, max_depth=0, min_rows=5, prune="none")
    mk.fit(x, y, col_names=["f0", "f1"])
    sk = mk.leaf_summary(0)
    assert "k=3, variant=uniform" in sk
    q_row = [[1.0, 0.4]]
    pred = mk.predict(q_row)[0]
    ek1 = mk.explain_knn(q_row)
    ek2 = mk.leaf_summary(0, query=q_row)
    assert ek1 == ek2
    assert f"Prediction: {pred:.4f}" in ek1
    assert "Aggregation: sum(NormWeight * Target)" in ek1
    assert "RowID" in ek1 and "NormWeight" in ek1

    # k-NN query with id_col and multi-row validation
    import pytest
    with pytest.raises(ValueError, match="single query row"):
        mk.explain_knn([[1.0, 0.4], [2.0, 0.4]])

    x_id = [[f"id_{i}", r[0], r[1]] for i, r in enumerate(x)]
    mk_id = ModelTree(leaf="knn", knn_k=3, max_depth=0, min_rows=5, prune="none")
    mk_id.fit(x_id, y, col_names=["row_id", "f0", "f1"], id_col="row_id")
    ek_id = mk_id.explain_knn([["id_999", 1.0, 0.4]])
    assert f"Prediction: {mk_id.predict([['id_999', 1.0, 0.4]])[0]:.4f}" in ek_id

    # Quantile JSON persistence round-trip preserves quantile_info
    mq_rt = ModelTree.from_json(mq.to_json())
    assert "Quantile tau=0.750" in mq_rt.leaf_summary(0)

    # Softmax: class ordering, parameterization, per-class feature names
    y_sm = [0 if r[0] < 2.5 else (1 if r[0] < 5.0 else 2) for r in x]
    msm = ModelTree(leaf="linear", family="softmax", leaf_cols="all", max_depth=0, min_rows=5, prune="none")
    msm.fit(x, y_sm, col_names=["f0", "f1"])
    ssm = msm.leaf_summary(0)
    assert "multinomial logit (class 0 is the reference)" in ssm
    assert "f0" in ssm and "f1" in ssm

    # Heteroscedastic: separate location + Harvey 1976 scale links & terms
    mhet = ModelTree(leaf="linear", family="heteroscedastic", leaf_cols="all", max_depth=0, min_rows=5, prune="none")
    mhet.fit(x, y, col_names=["f0", "f1"])
    shet = mhet.leaf_summary(0)
    assert "Location function (link=identity" in shet
    assert "Scale function (link=log-scale Harvey 1976" in shet
    assert "Interval coverage is not evaluated automatically" in shet

    # Survival: AtRisk, Events, 95% CI (Greenwood), not reached median
    t_surv = [float(i + 1) for i in range(20)]
    e_surv = [1 if i < 3 else 0 for i in range(20)]
    x_surv = [[float(i)] for i in range(20)]
    ms = ModelTree(leaf="mean", family="survival", gain="logrank", max_depth=0, min_rows=5, prune="none")
    ms.fit(x_surv, (t_surv, e_surv))
    ss = ms.leaf_summary(0)
    assert "AtRisk" in ss and "95% CI (Greenwood)" in ss and "median_time=not reached" in ss

    # Causal: standard error, and an interval only for an honest leaf
    tr_c = [float(i % 2) for i in range(40)]
    x_c = [[float(i % 10)] for i in range(40)]
    y_c = [r[0] + 3.0 * t for r, t in zip(x_c, tr_c)]
    mc = ModelTree(gain="causal", leaf="mean", honesty=True, honesty_fraction=0.5, max_depth=0, min_rows=5, prune="none")
    mc.fit(x_c, (y_c, tr_c))
    sc = mc.leaf_summary(0)
    assert "standard error=" in sc and "95% interval [" in sc and "did not choose the splits" in sc

    # Standalone GAM summary
    gam = GamRegressor(n_knots=6)
    gam.fit(x[:40], [math.sin(r[0]) + 0.5 * r[1] for r in x[:40]])
    gs = gam.summary(col_names=["f0", "f1"])
    assert "Standalone Penalized B-Spline GAM Summary" in gs
    assert "Centering convention:" in gs
    assert "no bivariate interactions and no ModelTree leaf wiring" in gs

