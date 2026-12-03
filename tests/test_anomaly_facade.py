import json

import pytest
from mltreelib import AnomalyTree, ClusterTree


@pytest.mark.parametrize("kind, scale", [
    ("pca", 1.0), ("pca", 1e-8), ("pca", 1e8), ("nmf", 1.0),
])
def test_component_threshold_ignores_roundoff_but_detects_real_residuals(kind, scale):
    data = [[scale * i, scale * 2 * i] for i in range(1, 21)]
    model = AnomalyTree(kind=kind, n_components=1, contamination=0.05).fit(data)
    assert model.predict(data) == [0] * len(data)
    outlier = [[21 * scale, 0.0]]
    assert model.predict(outlier) == [1]
    restored = AnomalyTree.from_json(model.to_json())
    assert restored.threshold == model.threshold
    assert restored.score_samples(data) == model.score_samples(data)
    assert restored.predict(data) == model.predict(data)
    assert restored.predict(outlier) == [1]


def test_pca_roundoff_guard_preserves_small_residual_beside_large_constant():
    data = [[1e12, float(i), float(2 * i)] for i in range(1, 21)]
    query = [[1e12, 21.0, 42.01]]
    model = AnomalyTree(kind="pca", n_components=1, contamination=0.05).fit(data)
    reference = AnomalyTree(kind="pca", n_components=1, contamination=0.05).fit(
        [row[1:] for row in data]
    )
    assert model.predict(query) == reference.predict([query[0][1:]]) == [1]
    assert model.predict(data) == [0] * len(data)
    restored = AnomalyTree.from_json(model.to_json())
    assert restored.threshold == model.threshold
    assert restored.score_samples(query) == model.score_samples(query)
    assert restored.predict(query) == [1]
    assert restored.predict(data) == [0] * len(data)


def test_pca_roundoff_guard_keeps_meaningful_training_residual_beside_large_constant():
    data = [[1e12, float(i), float(2 * i)] for i in range(1, 101)]
    data[-1][-1] += 0.01
    model = AnomalyTree(kind="pca", n_components=1, contamination=0.05).fit(data)
    assert model.predict(data)[-1] == 1
    restored = AnomalyTree.from_json(model.to_json())
    assert restored.predict(data) == model.predict(data)


def test_anomaly_tree_context_surprise():
    ct = AnomalyTree(kind="context", max_depth=3)
    ct.fit([[1, 2, 3, 4, 1, 2, 3, 4]])
    surprise = ct.surprise_score([1, 2, 3], 4)
    prob = ct.conditional_prob([1, 2, 3], 4)
    assert surprise > 0.0
    assert 0.0 < prob <= 1.0

    # Non-context engine should raise ValueError
    at = AnomalyTree(kind="hst", max_depth=3)
    at.fit([[1.0, 2.0], [2.0, 3.0]])
    with pytest.raises(ValueError, match="surprise_score is only supported by 'context'"):
        at.surprise_score([1, 2], 3)


def test_context_missing_symbol_breaks_transition_history():
    ct = AnomalyTree(kind="context", max_depth=3, alphabet_size=20)
    ct.fit([[1, 2, None, 3]])
    assert ct.conditional_prob([], 3) == ct.conditional_prob([2], 3)

def test_anomaly_tree_active_feedback():
    at = AnomalyTree(kind="active", max_depth=4)
    at.fit([[1.0, 2.0], [1.1, 2.1], [10.0, 10.0]])
    at.score_samples([[10.0, 10.0]])
    at.feedback([10.0, 10.0], is_anomaly=True, eta=0.5)
    scores_after = at.score_samples([[10.0, 10.0]])
    assert len(scores_after) == 1

    # Non-active engine should raise ValueError
    ct = AnomalyTree(kind="context", max_depth=3)
    with pytest.raises(ValueError, match="update_feedback is only supported by 'active'"):
        ct.feedback([1.0, 2.0], is_anomaly=True)

    with pytest.raises(ValueError, match="eta must be finite and nonnegative"):
        at.feedback([10.0, 10.0], is_anomaly=True, eta=-1.0)

def test_anomaly_tree_threshold_tie_behavior():
    # If all inliers have exact same score (e.g. 0.0), strict tie-breaking ensures inliers aren't marked anomalies
    data = [[0.0, 0.0]] * 95 + [[10.0, 10.0]] * 5
    at = AnomalyTree(kind="hst", contamination=0.05, seed=42)
    at.fit(data)
    preds = at.predict(data)
    # The anomalies should be flagged, but the 95 inliers should not all be 1
    assert sum(preds) <= 10

    tied = AnomalyTree(kind="hst", contamination=0.1, seed=42)
    tied.fit([[1.0, 1.0]] * 10)
    assert sum(tied.predict([[1.0, 1.0]] * 10)) == 0

def test_anomaly_and_cluster_missing_value_handling():
    data = [[1.0, 2.0], [1.2, None], [0.9, 2.1], [10.0, 10.0]]
    at = AnomalyTree(kind="hst", contamination=0.25)
    at.fit(data)
    preds = at.predict(data)
    assert len(preds) == 4
    assert preds[-1] == 1

    clt = ClusterTree(kind="cltree", max_depth=3)
    clt.fit(data)
    preds_clt = clt.predict(data)
    assert len(preds_clt) == 4


def test_native_unsupervised_snapshots_round_trip_and_reject_bad_topology():
    data = [[0.0, 0.0], [0.1, 0.1], [5.0, 5.0], [5.1, 5.1]]
    anomaly = AnomalyTree(kind="hst", max_depth=3).fit(data)
    restored_anomaly = AnomalyTree.from_json(anomaly.to_json())
    assert restored_anomaly.score_samples(data) == anomaly.score_samples(data)

    cluster = ClusterTree(kind="cltree", min_rows=2).fit(data)
    restored_cluster = ClusterTree.from_json(cluster.to_json())
    assert restored_cluster.predict(data) == cluster.predict(data)

    broken = json.loads(anomaly.to_json())
    broken["native"]["model"]["nodes"][0]["left_child"] = 0
    with pytest.raises(ValueError, match="topology|node"):
        AnomalyTree.from_json(json.dumps(broken))


def test_roundoff_guard_is_per_feature_not_global():
    kind = "nmf"  # PCA explains this rank-1 data exactly, so only NMF has a real residual
    data = [[1e12, 1.0]] * 99 + [[1e12, 1.01]]
    model = AnomalyTree(kind=kind, n_components=1, contamination=0.01).fit(data)
    assert model.predict(data)[-1] == 1


def test_roundoff_guard_survives_huge_columns():
    AnomalyTree(kind="nmf", n_components=1, contamination=0.05).fit([[1e170, 1.0]] * 16)
