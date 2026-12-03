"""Sanity matrix: tasks, inputs, missing values, edge sizes, determinism, persistence, defaults, metrics."""
import math
import random

import pytest
from mltreelib import (
    AnomalyModel,
    ClusterModel,
    MetricsReport,
    ModelTree,
    RuleModel,
)
from mltreelib.data import Dataset

N = 60
TASKS = ["regression", "classification", "survival", "uplift", "cluster", "anomaly"]
NUMERIC = ["regression", "classification", "survival", "cluster", "anomaly"]

def _data():
    rng = random.Random(7)
    a = [rng.gauss(0, 1) for _ in range(N)]
    b = [rng.gauss(0, 1) for _ in range(N)]
    yr = [2 * u + rng.gauss(0, 0.1) for u in a]
    ev = [int(u > 0) for u in a]
    return {"x": [[u, v] for u, v in zip(a, b)], "a": a, "b": b, "regression": yr,
            "classification": ev, "survival": ([1.0 + abs(v) for v in b], ev),
            "treat": [float(i % 2) for i in range(N)]}

def _model(task, seed=None):
    kw = {} if seed is None else {"seed": seed}
    tree = {"leaf": "mean", "max_depth": 3, "min_rows": 10}
    return {
        "regression": lambda: ModelTree(**tree),
        "classification": lambda: ModelTree(gain="gini", **tree),
        "survival": lambda: ModelTree(gain="pseudo_value", **tree),
        "uplift": lambda: ModelTree(gain="causal", leaf="mean", max_depth=3, min_rows=20),
        "cluster": lambda: ClusterModel(kind="pct", n_clusters=2, max_depth=3, min_rows=10, **kw),
        "anomaly": lambda: AnomalyModel(kind="eif", max_depth=4, **kw),
    }[task]()

def _case(task, x=None, seed=None):
    d = _data()
    m = _model(task, seed)
    if task == "uplift":  # Dataset input: treatment and target roles travel with the data
        ds = Dataset({"a": d["a"], "b": d["b"], "arm": d["treat"], "y": d["regression"]}, target="y", treatment="arm")
        m.fit(ds)
        return m, ds, lambda mm, z: mm.predict(z, kind="uplift")
    xs = d["x"] if x is None else x
    m.fit(xs) if task in ("cluster", "anomaly") else m.fit(xs, d[task])
    return m, xs, lambda mm, z: mm.predict(z)

def _finite(v):
    return all(_finite(z) for z in v) if isinstance(v, (list, tuple)) else math.isfinite(float(v))

@pytest.mark.parametrize("task", TASKS)  # 1
def test_fit_predict_length_and_finite(task):
    m, z, pred = _case(task)
    p = pred(m, z)
    assert len(p) == N and _finite(p)

@pytest.mark.parametrize("form", ["list", "numpy", "pandas"])  # 2
@pytest.mark.parametrize("task", NUMERIC)
def test_input_forms(task, form):
    conv = {"list": lambda x: x, "numpy": lambda x: pytest.importorskip("numpy").array(x),
            "pandas": lambda x: pytest.importorskip("pandas").DataFrame(x, columns=["a", "b"])}
    m, z, pred = _case(task, x=conv[form](_data()["x"]))
    assert len(pred(m, z)) == N

@pytest.mark.parametrize("miss", [None, math.nan], ids=["none", "nan"])  # 3
@pytest.mark.parametrize("task", NUMERIC)
def test_missing_values_in_x(task, miss):
    x = [row[:] for row in _data()["x"]]
    x[3][0] = x[7][1] = miss
    m, z, pred = _case(task, x=x)
    p = pred(m, z)
    assert len(p) == N and _finite(p)

RAMP = [0.1 * i for i in range(N)]
EDGE = {  # 4
    "one_row": ([[1.0, 2.0]], [1.0]), "two_rows": ([[0.0, 1.0], [1.0, 0.0]], [0.0, 1.0]),
    "all_missing_col": ([[math.nan, v] for v in RAMP], RAMP), "constant_col": ([[3.0, v] for v in RAMP], RAMP),
}

@pytest.mark.parametrize("case", list(EDGE))
@pytest.mark.parametrize("task", ["regression", "cluster", "anomaly"])
def test_edge_inputs_fit_or_clear_error(task, case):
    x, y = EDGE[case]
    m = _model(task)
    try:
        m.fit(x) if task in ("cluster", "anomaly") else m.fit(x, y)
    except Exception as exc:  # noqa: BLE001  pyo3 PanicException is a BaseException and escapes this
        assert str(exc).strip(), "exception has no message"
        return
    assert len(m.predict(x)) == len(x), "silent wrong-length output"

@pytest.mark.parametrize("task", TASKS)  # 5: same seed, then save/load round trip
def test_seed_determinism_and_save_load_round_trip(task, tmp_path):
    m1, z, pred = _case(task, seed=1)
    m2, _, _ = _case(task, seed=1)
    assert pred(m1, z) == pred(m2, z)
    m1.save(tmp_path / "model.json")
    assert pred(type(m1).load(tmp_path / "model.json"), z) == pred(m1, z)

# Each family owns its defaults; ModelTree's are the headline ones.
_FAMILY_DEFAULTS = {
    ModelTree: {"max_depth": 6, "min_rows": 15, "l2": 0.5},
    ClusterModel: {"max_depth": 6, "min_rows": 20},
    RuleModel: {"max_depth": 6, "min_rows": 20},
    AnomalyModel: {"max_depth": 10, "min_rows": 20},
}

@pytest.mark.parametrize("cls", list(_FAMILY_DEFAULTS))
def test_family_defaults(cls):
    cfg = cls().config()
    assert {k: cfg[k] for k in _FAMILY_DEFAULTS[cls]} == _FAMILY_DEFAULTS[cls]

def test_headline_defaults_in_rust_core():  # 6
    c = ModelTree.core_defaults()
    assert [c["max_depth"], c["min_rows"], c["l2"]] == [6, 15, 0.5]

def test_perfect_predictions_give_best_score():  # 7
    d = _data()
    assert MetricsReport("regression", y_true=d["regression"], y_pred=d["regression"])["rmse"] == 0
    assert MetricsReport("classification", y_true=d["classification"], y_pred=d["classification"])["accuracy"] == 1

@pytest.mark.parametrize("task,y_true,y_pred", [  # 7
    ("regression", [1.0, math.nan, 3.0], [1.0, 2.0, 3.0]),
    ("regression", [1.0, 2.0, 3.0], [1.0, math.nan, 3.0]),
    ("classification", [1, math.nan, 0], [1, 0, 0]),
])
def test_nan_in_metrics_is_dropped_and_reported(task, y_true, y_pred):
    rep = MetricsReport(task, y_true=y_true, y_pred=y_pred)
    assert rep["n"] == 2 and rep["n_missing"] == 1

@pytest.mark.parametrize("task,y_true,y_pred", [
    ("regression", [1.0, math.nan, 3.0], [1.0, 2.0, 3.0]),
    ("classification", [1, math.nan, 0], [1, 0, 0]),
])
def test_on_missing_error_raises(task, y_true, y_pred):
    with pytest.raises(ValueError, match="on_missing"):
        MetricsReport(task, y_true=y_true, y_pred=y_pred, on_missing="error")


def test_polars_and_pyarrow_table_inputs():  # issue #30
    pa = pytest.importorskip("pyarrow")
    d = _data()
    tbl = pa.table({"a": d["a"], "b": d["b"]})
    m = ModelTree(leaf="mean", max_depth=3, min_rows=10)
    m.fit(tbl, d["regression"])
    preds = m.predict(tbl)
    assert len(preds) == N and _finite(preds)

    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"a": d["a"], "b": d["b"]})
    m_pl = ModelTree(leaf="mean", max_depth=3, min_rows=10)
    m_pl.fit(df, d["regression"])
    assert m_pl.predict(df) == preds


def test_predict_column_count_check():  # issue #31a
    d = _data()
    m = ModelTree(leaf="mean", max_depth=3, min_rows=10)
    m.fit({"a": d["a"], "b": d["b"]}, d["regression"])
    with pytest.warns(UserWarning, match="missing"):
        p_few = m.predict([[row[0]] for row in d["x"]])
    assert len(p_few) == N
    with pytest.raises(ValueError, match="missing"):
        m.predict([[row[0]] for row in d["x"]], on_missing_columns="error")
    with pytest.raises(ValueError, match="expected 2"):
        m.predict([[row[0], row[1], 0.0] for row in d["x"]])


def test_fit_missing_y_warns_or_errors():  # issue #31b
    d = _data()
    y_na = [None] + d["regression"][1:]
    with pytest.warns(UserWarning, match="missing values"):
        m = ModelTree(leaf="mean", max_depth=3, min_rows=10)
        m.fit(d["x"], y_na)
    assert len(m.predict(d["x"])) == N
    with pytest.raises(ValueError, match="missing values"):
        ModelTree(leaf="mean", max_depth=3, min_rows=10).fit(d["x"], y_na, y_missing="error")


def test_id_col_resolution_and_predict_layout():  # issue #32a, #32b
    d = _data()
    x_with_id = [[float(i), row[0], row[1]] for i, row in enumerate(d["x"])]
    with pytest.raises(ValueError, match="id_col"):
        ModelTree(max_depth=3, min_rows=10).fit(x_with_id, d["regression"], id_col="id")
    with pytest.raises(ValueError, match="id_col"):
        ModelTree(max_depth=3, min_rows=10).fit(
            x_with_id, d["regression"], id_col="nope", col_names=["id", "a", "b"]
        )
    m = ModelTree(leaf="mean", max_depth=3, min_rows=10)
    m.fit(x_with_id, d["regression"], id_col=0, col_names=["id", "a", "b"])
    assert m.predict(x_with_id) == m.predict(d["x"])


def test_input_boundary_error_messages():  # issue #33a-d
    np = pytest.importorskip("numpy")
    d = _data()
    m = ModelTree(max_depth=3, min_rows=10)
    with pytest.raises(ValueError, match="2-D"):
        m.fit(np.array([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="same length"):
        m.fit({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0]}, [1.0, 2.0, 3.0])
    pa = pytest.importorskip("pyarrow")
    y_pa = pa.array([None] + d["regression"][1:])
    with pytest.warns(UserWarning, match="missing values"):
        m.fit(d["x"], y_pa)
    with pytest.raises(ValueError, match="at least 2 distinct classes"):
        ModelTree(gain="gini", max_depth=3, min_rows=10).fit(d["x"], ["a"] * N)
    m_str = ModelTree(gain="gini", max_depth=3, min_rows=10)
    m_str.fit(d["x"], ["a", "b"] * (N // 2))
    assert m_str.classes_ == ["a", "b"]


def test_metrics_report_competing_risks():
    dur = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ev = [1, 0, 2, 1, 0, 2]
    times = [2.0, 4.0]
    cif1 = [[0.2, 0.4], [0.1, 0.2], [0.1, 0.3], [0.3, 0.5], [0.1, 0.2], [0.2, 0.3]]
    cif2 = [[0.1, 0.2], [0.1, 0.2], [0.3, 0.5], [0.1, 0.2], [0.1, 0.2], [0.4, 0.6]]
    rep = MetricsReport(
        "competing_risks",
        durations=dur,
        events=ev,
        cif_curves={1: cif1, 2: cif2},
        risk_scores={1: [row[-1] for row in cif1], 2: [row[-1] for row in cif2]},
        times=times,
    )
    assert rep["causes"] == 2
    assert rep["cause_1_ibs"] >= 0.0
    assert "per_cause" in rep.tables

    # Issue #34: NaN/None in durations must drop incomplete rows cleanly (no hang or panic)
    dur_na = [math.nan] + dur
    ev_na = [1] + ev
    c1_na = [[0.2, 0.4]] + cif1
    c2_na = [[0.1, 0.2]] + cif2
    rep_na = MetricsReport(
        "competing_risks",
        durations=dur_na,
        events=ev_na,
        cif_curves={1: c1_na, 2: c2_na},
        risk_scores={1: [row[-1] for row in c1_na], 2: [row[-1] for row in c2_na]},
        times=times,
    )
    assert rep_na["causes"] == 2
    with pytest.raises(ValueError, match="on_missing"):
        MetricsReport(
            "competing_risks",
            durations=dur_na,
            events=ev_na,
            cif_curves={1: c1_na, 2: c2_na},
            risk_scores={1: [row[-1] for row in c1_na], 2: [row[-1] for row in c2_na]},
            times=times,
            on_missing="error",
        )


def test_group_col_and_leaf_samples_validation():  # issues #35, #36b, #36c
    d = _data()
    with pytest.raises(ValueError, match="group_col"):
        ModelTree(max_depth=2, min_rows=10).fit(
            d["x"], d["regression"], group_col="zzz", col_names=["a", "b"]
        )
    with pytest.raises(ValueError, match="group_col"):
        ModelTree(max_depth=2, min_rows=10).fit(d["x"], d["regression"], group_col=7)
    with pytest.raises(ValueError, match="group_col"):
        ModelTree(max_depth=2, min_rows=10).fit(d["x"], d["regression"], group_col="g")

    with pytest.raises(ValueError, match="dtypes="):
        ModelTree(max_depth=2, min_rows=10).fit([["a", 1.0], ["b", 2.0]], [1.0, 2.0])

    x_with_id = [[float(i), row[0], row[1]] for i, row in enumerate(d["x"])]
    m = ModelTree(leaf="mean", max_depth=3, min_rows=10)
    m.fit(x_with_id, d["regression"], id_col=0, col_names=["id", "a", "b"])
    with pytest.raises(ValueError, match="without the id column"):
        m.leaf_samples(d["x"], id_col=0)


def test_protected_col_name_and_unknown_kwargs():  # issue #36 leftovers
    d = _data()
    m = ModelTree(leaf="mean", max_depth=2, min_rows=10)
    m.fit(d["x"], d["regression"], protected_col="a", col_names=["a", "b"])
    with pytest.raises(ValueError, match="protected_col"):
        ModelTree(leaf="mean", max_depth=2, min_rows=10).fit(
            d["x"], d["regression"], protected_col="missing", col_names=["a", "b"]
        )
    with pytest.raises(ValueError, match="protected_col"):
        ModelTree(leaf="mean", max_depth=2, min_rows=10).fit(
            d["x"], d["regression"], protected_col="a"
        )

    with pytest.raises(TypeError):
        AnomalyModel(method="pca", n_components=2)
    with pytest.raises(TypeError):
        ClusterModel(bogus_kwarg=True)


def test_unsupervised_dataset_and_missing_audit():  # issues #23, Spec 22
    from mltreelib import ComponentModel

    d = _data()
    ds = Dataset({"a": d["a"], "b": d["b"], "y": d["regression"]}, target="y")

    # Dataset input & column-width enforcement on all three unsupervised facades
    cm = ClusterModel(kind="pct", n_clusters=2, max_depth=2, min_rows=10).fit(ds)
    assert len(cm.predict(ds)) == N
    with pytest.raises(ValueError, match="Expected 2 feature columns"):
        cm.predict([[1.0, 2.0, 3.0]])

    am = AnomalyModel(kind="eif", max_depth=4, min_rows=10).fit(ds)
    assert len(am.score_samples(ds)) == N
    with pytest.raises(ValueError, match="Expected 2 feature columns"):
        am.score_samples([[1.0, 2.0, 3.0]])

    comp = ComponentModel(kind="pca", n_components=1).fit(ds)
    assert len(comp.transform(ds)) == N
    with pytest.raises(ValueError, match="Expected 2 feature columns"):
        comp.transform([[1.0, 2.0, 3.0]])

    # Missing-value audit across all engines
    rng = random.Random(11)
    x_pos = [[abs(rng.gauss(1.0, 0.4)) + 0.1 for _ in range(3)] for _ in range(40)]
    x_na = [list(r) for r in x_pos]
    x_na[0][0] = None
    x_na[2][1] = float("nan")

    for kind in ("pct", "cltree", "hdbscan", "urf"):
        c = ClusterModel(kind=kind, n_clusters=2, max_depth=3, min_rows=5).fit(x_na)
        assert len(c.predict(x_na)) == len(x_na)

    for kind in ("eif", "det", "hst", "rct", "active"):
        a = AnomalyModel(kind=kind, max_depth=4, min_rows=5).fit(x_na)
        assert len(a.score_samples(x_na)) == len(x_na)

    for kind in ("pca", "nmf"):
        with pytest.raises(ValueError, match="Missing or non-finite"):
            AnomalyModel(kind=kind).fit(x_na)

    for kind in ("pca", "svd", "whitening", "ica", "nmf", "fa"):
        with pytest.raises(ValueError, match="Missing or non-finite"):
            ComponentModel(kind=kind).fit(x_na)


def test_string_class_labels_and_survival_policy(tmp_path):  # issues #40, #41
    from mltreelib import survival_threshold

    d = _data()
    # Binary string labels
    y_bin = ["cat" if v == 1 else "dog" for v in d["classification"]]
    m2 = ModelTree(leaf="mean", max_depth=3, min_rows=10)
    m2.fit(d["x"], y_bin)
    assert m2.classes_ == ["cat", "dog"]
    preds2 = m2.predict(d["x"], kind="class")
    assert all(p in ("cat", "dog") for p in preds2)
    assert m2.predict(d["x"]) == preds2
    # Default binary string model supports kind="proba" (F4)
    m_bin_default = ModelTree(max_depth=1, min_rows=5, prune="none")
    m_bin_default.fit(d["x"], y_bin)
    assert m_bin_default.classes_ == ["cat", "dog"]
    proba_bin = m_bin_default.predict(d["x"][:5], kind="proba")
    cls_bin = m_bin_default.predict(d["x"][:5], kind="class")
    assert len(proba_bin) == 5 and all(isinstance(p, float) and 0.0 <= p <= 1.0 for p in proba_bin)
    assert cls_bin == ["dog" if p >= 0.5 else "cat" for p in proba_bin]
    bin_json = m_bin_default.to_json()
    m_bin_loaded = ModelTree.from_json(bin_json)
    assert m_bin_loaded.classes_ == ["cat", "dog"]
    assert m_bin_loaded.predict(d["x"][:5], kind="proba") == proba_bin

    # Explicit constructor settings (family="probit", gain="entropy") preserved across refits
    m_explicit = ModelTree(family="probit", gain="entropy", max_depth=1, min_rows=5, prune="none")
    m_explicit.fit(d["x"], y_bin)
    assert m_explicit.config()["leaf_family"] == "probit"
    assert m_explicit.report().to_dict()["controller"]["config"]["gain"] == "Entropy"

    # Binary -> multiclass -> numeric refitting resets inferred metadata (F4)
    m_refit = ModelTree(max_depth=0, min_rows=5, prune="none")
    m_refit.fit(d["x"], y_bin)
    assert m_refit.classes_ == ["cat", "dog"]
    y_tri_refit = ["low" if a < -0.4 else ("high" if a > 0.4 else "mid") for a in d["a"]]
    m_refit.fit(d["x"], y_tri_refit)
    assert m_refit.classes_ == ["high", "low", "mid"]
    proba_tri = m_refit.predict(d["x"][:4], kind="proba")
    assert len(proba_tri) == 4 and all(len(row) == 3 for row in proba_tri)
    assert all(math.isclose(sum(row), 1.0, rel_tol=1e-9) for row in proba_tri)
    # Failed refit does not clobber previous fitted tree
    with pytest.raises(ValueError, match="2 distinct classes"):
        m_refit.fit(d["x"], ["only_one"] * len(d["x"]))
    assert m_refit.classes_ == ["high", "low", "mid"]
    # Refitting back to numeric regression clears classes_ and returns floats
    m_refit.fit(d["x"], d["regression"])
    assert m_refit.classes_ is None
    assert m_refit.config()["leaf_family"] == "gaussian"
    num_preds = m_refit.predict(d["x"][:4])
    assert all(isinstance(v, float) for v in num_preds)
    # Save/load preserves refitted state
    refit_path = tmp_path / "refit_num.json"
    m_refit.save(refit_path)
    loaded_num = ModelTree.load(refit_path)
    assert loaded_num.classes_ is None
    assert loaded_num.predict(d["x"][:4]) == num_preds

    # Multiclass string labels + save/load + MetricsReport
    y_tri = ["low" if a < -0.4 else ("high" if a > 0.4 else "mid") for a in d["a"]]
    m3 = ModelTree(max_depth=3, min_rows=10)
    m3.fit(d["x"], y_tri)
    assert m3.classes_ == ["high", "low", "mid"]
    preds3 = m3.predict(d["x"], kind="class")
    proba3 = m3.predict(d["x"], kind="proba")
    assert len(proba3[0]) == 3
    p = tmp_path / "str_clf.json"
    m3.save(p)
    loaded = ModelTree.load(p)
    assert loaded.classes_ == ["high", "low", "mid"]
    assert loaded.predict(d["x"], kind="class") == preds3

    rep_clf = MetricsReport("classification", y_true=y_tri, y_pred=preds3, proba=proba3)
    assert [row["class"] for row in rep_clf.tables["per_class"]] == ["high", "low", "mid"]

    # Survival policy table (#41)
    dur, ev = d["survival"]
    risk = [float(i) / N for i in range(N)]
    rep_no_thr = MetricsReport("survival", durations=dur, events=ev, risk=risk)
    assert "policy" not in rep_no_thr.tables

    thr = survival_threshold(dur, ev, risk, horizon=2.0, cost=10.0)
    rep_pol = MetricsReport(
        "survival", durations=dur, events=ev, risk=risk, horizon=2.0, threshold=thr, cost=10.0
    )
    pol = rep_pol.tables["policy"]
    assert [r["policy"] for r in pol] == ["flagged", "everyone", "no_one"]
    assert "cost" in pol[0] and "cost_per_event" in pol[0]


def test_save_load_all_unsupervised_and_rule_engines(tmp_path):  # issue #42
    from mltreelib import ComponentModel

    rng = random.Random(42)
    x_pos = [[abs(rng.gauss(1.0, 0.5)) + 0.1 for _ in range(3)] for _ in range(40)]
    y_reg = [2.0 * r[0] + r[1] for r in x_pos]
    p = tmp_path / "model.json"

    for k in ("pct", "cltree", "hdbscan", "urf"):
        m = ClusterModel(kind=k, n_clusters=2, max_depth=3, min_rows=5).fit(x_pos)
        m.save(p)
        m2 = ClusterModel.load(p)
        assert m2.predict(x_pos[:5]) == m.predict(x_pos[:5])

    for k in ("eif", "det", "hst", "rct", "active", "pca", "nmf"):
        m = AnomalyModel(kind=k, max_depth=4, min_rows=5).fit(x_pos)
        m.save(p)
        m2 = AnomalyModel.load(p)
        assert m2.score_samples(x_pos[:5]) == m.score_samples(x_pos[:5])

    for k in ("pca", "svd", "whitening", "ica", "nmf", "fa"):
        m = ComponentModel(kind=k, n_components=2).fit(x_pos)
        m.save(p)
        m2 = ComponentModel.load(p)
        assert m2.transform(x_pos[:5]) == m.transform(x_pos[:5])

    rm = RuleModel(kind="c50", max_depth=3, min_rows=5).fit(x_pos, y_reg)
    rm.save(p)
    rm2 = RuleModel.load(p)
    assert rm2.predict(x_pos[:5]) == rm.predict(x_pos[:5])
