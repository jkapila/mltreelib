"""Tests for PredictiveClusteringTree (PCT / CLUS):
Multi-target variance reduction clustering tree with rule extraction.
"""

import warnings

import pytest
from mltreelib import ClusterModel, PredictiveClusteringTree


@pytest.mark.parametrize(
    "kind", ["pct", "predictive", "clus", "cltree", "density", "hdbscan", "hierarchical"]
)
def test_cluster_warns_when_kind_does_not_use_n_clusters(kind):
    with pytest.warns(UserWarning, match="n_clusters.*not used.*" + kind):
        ClusterModel(kind=kind, n_clusters=2)


@pytest.mark.parametrize("kind", ["pct", "cltree", "hdbscan"])
def test_cluster_load_does_not_rewarn_unused_n_clusters(kind, tmp_path):
    x = [[float(i), float(i % 4)] for i in range(24)]
    with pytest.warns(UserWarning, match="n_clusters.*not used.*" + kind):
        model = ClusterModel(kind=kind, n_clusters=2, max_depth=3, min_rows=4)
    model.fit(x)
    path = tmp_path / f"{kind}.json"
    model.save(path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = ClusterModel.load(path)
        from_json = ClusterModel.from_json(model.to_json())
    assert not caught
    assert loaded.n_clusters == 2
    assert from_json.n_clusters == 2
    assert loaded.predict(x) == model.predict(x)


@pytest.mark.parametrize("kind", ["pct", "cltree", "hdbscan", "urf"])
def test_cluster_omitted_n_clusters_does_not_warn(kind):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ClusterModel(kind=kind)
    assert not caught


@pytest.mark.parametrize("kind", ["urf", "proximity", "forest"])
def test_urf_still_uses_requested_cluster_count(kind):
    x = [[float(i), float(i % 3)] for i in range(24)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = ClusterModel(kind=kind, n_clusters=3, n_trees=5, max_depth=3, min_rows=2)
        model.fit(x)
    assert not caught
    assert model.n_clusters_ == 3
    assert len(set(model.labels_)) == 3


def test_pct_multi_target_clustering():
    pct = PredictiveClusteringTree(max_depth=5, min_samples_split=6, min_samples_leaf=3)

    # 2 distinct clusters in descriptive space X:
    # Group A: x0 in [0, 5], category "A" -> targets y0 ~ 10.0, y1 ~ 1.0
    # Group B: x0 in [50, 55], category "B" -> targets y0 ~ 500.0, y1 ~ 50.0
    x = []
    y = []

    for i in range(25):
        x.append([float(i * 0.2), "A"])
        y.append([10.0 + i * 0.05, 1.0])

    for i in range(25):
        x.append([50.0 + float(i * 0.2), "B"])
        y.append([500.0 + i * 0.05, 50.0])

    pct.fit(
        x,
        y=y,
        col_names=["val", "dept"],
        dtypes=["float", "cat"],
        target_names=["cost", "risk"],
    )

    assert pct.n_clusters >= 2

    # Predict cluster membership
    c_a = pct.predict_cluster([[2.0, "A"]])[0]
    c_b = pct.predict_cluster([[52.0, "B"]])[0]
    assert c_a != c_b, "Different data modes must map to different clusters"

    # Predict target prototypes
    proto_a = pct.predict_prototype([[2.0, "A"]])[0]
    proto_b = pct.predict_prototype([[52.0, "B"]])[0]
    assert proto_a[0] < 20.0 and proto_a[1] < 5.0
    assert proto_b[0] > 400.0 and proto_b[1] > 40.0

    # Verify rule extraction
    rules = pct.cluster_rules()
    assert len(rules) == pct.n_clusters
    for cid, rule_text, proto, size in rules:
        assert isinstance(cid, int)
        assert isinstance(rule_text, str)
        assert len(proto) == 2
        assert size >= 3


def test_pct_unsupervised_clustering():
    pct = PredictiveClusteringTree(max_depth=4, min_samples_split=6, min_samples_leaf=3)

    x = []
    for _ in range(20):
        x.append([1.0, 1.0])
    for _ in range(20):
        x.append([100.0, 100.0])

    # Unsupervised: target y is None
    pct.fit(x, col_names=["dim1", "dim2"], dtypes=["float", "float"])
    assert pct.n_clusters >= 2

    c1 = pct.predict_cluster([[1.0, 1.0]])[0]
    c2 = pct.predict_cluster([[100.0, 100.0]])[0]
    assert c1 != c2


def test_cluster_missing_values_never_coerce_to_zero():
    import math

    # 1. PCT unsupervised with None/NaN splits cleanly and routes missing left (not 0.0).
    # Col 1 is constant 0.0 so only col 0 can separate [-10] from [+10].
    x_pct = [[-10.0 - i * 0.05, 0.0] for i in range(15)] + [
        [10.0 + i * 0.05, 0.0] for i in range(15)
    ]
    x_pct[0][0] = None
    x_pct[1][0] = float("nan")
    m_pct = ClusterModel(kind="pct", max_depth=1, min_rows=4).fit(x_pct)
    assert m_pct.n_clusters_ >= 2
    c_neg = m_pct.predict([[-10.0, 0.0]])[0]
    c_pos = m_pct.predict([[10.0, 0.0]])[0]
    assert c_neg != c_pos
    assert m_pct.predict([[None, 0.0]])[0] == c_neg

    # 2. Supervised PCT with None in targets y and all-missing leaf target -> NaN prototype, never 0.0.
    pct_raw = PredictiveClusteringTree(max_depth=2, min_samples_split=4, min_samples_leaf=2)
    sx = [[-10.0] for _ in range(10)] + [[10.0] for _ in range(10)]
    sy = [[None] for _ in range(10)] + [[50.0 + i] for i in range(10)]
    pct_raw.fit(sx, y=sy)
    assert pct_raw.n_clusters >= 2
    proto_miss = pct_raw.predict_prototype([[-10.0]])[0]
    assert math.isnan(proto_miss[0])

    # 3. CLTree, URF, HDBSCAN never coerce None/NaN to 0.0:
    # Clusters around (-20, 0) and (0, 0) with split threshold near -10:
    # 0.0 goes RIGHT (into the 0-cluster), whereas None/NaN routes LEFT (into the -20 cluster)!
    x_sep = [[-20.0 - i * 0.05, 0.0] for i in range(15)] + [
        [-1.0 + i * 0.15, 0.0] for i in range(15)
    ]
    x_miss_fit = [list(r) for r in x_sep]
    x_miss_fit[0][0] = None
    x_miss_fit[1][0] = float("nan")
    for kind in ("cltree", "urf"):
        kw = {"n_clusters": 2} if kind == "urf" else {}
        cm = ClusterModel(kind=kind, max_depth=3, min_rows=8, seed=42, **kw).fit(x_miss_fit)
        assert cm.n_clusters_ >= 2
        c_left = cm.predict([[-20.6, 0.0]])[0]
        c_zero = cm.predict([[0.0, 0.0]])[0]
        assert c_left is not None and c_zero is not None and c_left != c_zero
        assert cm.predict([[None, 0.0]])[0] == c_left
        assert cm.predict([[float("nan"), 0.0]])[0] == c_left

    # HDBSCAN: pairwise observed coordinates ignore missing dims instead of coercing to 0.0.
    x_hdb = (
        [[0.0 + i * 0.01, 0.0 + i * 0.01] for i in range(10)]
        + [[20.0 + i * 0.01, 20.0 + i * 0.01] for i in range(10)]
    )
    hdb = ClusterModel(kind="hdbscan", min_rows=4).fit(x_hdb)
    c_zero = hdb.predict([[0.0, 0.0]])[0]
    c_twenty = hdb.predict([[20.0, 20.0]])[0]
    assert c_zero is not None and c_twenty is not None and c_zero != c_twenty
    assert hdb.predict([[None, 20.0]])[0] == c_twenty
    assert hdb.predict([[None, None]])[0] is None
