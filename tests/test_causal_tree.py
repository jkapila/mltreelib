from mltreelib import ModelTree


def test_causal_tree_tuple_targets_and_uplift_prediction():
    # 200 samples with treatment effect heterogeneity:
    # x < 0.0 -> tau = 10.0
    # x >= 0.0 -> tau = -5.0
    X = [[-1.0 + i * (2.0 / 199.0)] for i in range(200)]
    treat = [1.0 if i % 2 == 0 else 0.0 for i in range(200)]
    outcomes = [2.0 + (10.0 if X[i][0] < 0.0 else -5.0) * treat[i] for i in range(200)]

    tree = ModelTree(gain="causal", max_depth=2, min_rows=10, leaf="mean")
    tree.fit(X, (outcomes, treat))

    test_X = [[-0.5], [0.5]]
    uplifts = tree.predict(test_X, kind="uplift")
    assert len(uplifts) == 2
    assert abs(uplifts[0] - 10.0) < 0.01
    assert abs(uplifts[1] - (-5.0)) < 0.01


def test_train_groups_and_train_ids_filtering():
    X = [[i, 100.0, -1.0 + i * (2.0 / 199.0)] for i in range(200)]
    treat = [1.0 if i % 2 == 0 else 0.0 for i in range(200)]
    outcomes = [2.0 + (10.0 if X[i][2] < 0.0 else -5.0) * treat[i] for i in range(200)]

    # By default, train_groups=True and train_ids=False:
    # id_col is dropped from feature matrix, while group_col remains
    tree = ModelTree(
        gain="causal",
        max_depth=2,
        min_rows=10,
        leaf="mean",
        train_groups=True,
        train_ids=False,
    )
    tree.fit(
        X, (outcomes, treat), id_col=0, group_col=1, col_names=["id", "grp", "feature"]
    )

    # Predict with only the remaining features [grp, feature]
    test_X = [[100.0, -0.5], [100.0, 0.5]]
    uplifts = tree.predict(test_X, kind="uplift")
    assert abs(uplifts[0] - 10.0) < 0.01
    assert abs(uplifts[1] - (-5.0)) < 0.01


def test_train_groups_false_drops_group_column():
    X = [[i, 100.0, -1.0 + i * (2.0 / 199.0)] for i in range(200)]
    treat = [1.0 if i % 2 == 0 else 0.0 for i in range(200)]
    outcomes = [2.0 + (10.0 if X[i][2] < 0.0 else -5.0) * treat[i] for i in range(200)]

    # If train_groups=False and train_ids=False: both are dropped
    tree = ModelTree(
        gain="causal",
        max_depth=2,
        min_rows=10,
        leaf="mean",
        train_groups=False,
        train_ids=False,
    )
    tree.fit(
        X, (outcomes, treat), id_col=0, group_col=1, col_names=["id", "grp", "feature"]
    )

    # Predict with only [feature]
    test_X = [[-0.5], [0.5]]
    uplifts = tree.predict(test_X, kind="uplift")
    assert abs(uplifts[0] - 10.0) < 0.01
    assert abs(uplifts[1] - (-5.0)) < 0.01


def test_causal_linear_honors_controls_units_and_na_policy():  # F8
    import math

    x = [[float(i)] for i in range(-5, 6)] * 4
    tr = [float(i % 2) for i in range(44)]
    y = [t * r[0] for r, t in zip(x, tr)]

    # Exact tau(x) = x with l2=0 and scale invariance under 1e-5
    m_raw = ModelTree(gain="causal", leaf="linear", l2=0.0, max_depth=0, min_rows=5, prune="none")
    m_raw.fit(x, (y, tr))
    p_raw = m_raw.predict([[-5.0], [5.0]], kind="uplift")
    assert math.isclose(p_raw[0], -5.0, abs_tol=1e-9)
    assert math.isclose(p_raw[1], 5.0, abs_tol=1e-9)

    x_scaled = [[r[0] * 1e-5] for r in x]
    m_scaled = ModelTree(gain="causal", leaf="linear", l2=0.0, max_depth=0, min_rows=5, prune="none")
    m_scaled.fit(x_scaled, (y, tr))
    p_scaled = m_scaled.predict([[-5e-5], [5e-5]], kind="uplift")
    assert math.isclose(p_scaled[0], -5.0, abs_tol=1e-6)
    assert math.isclose(p_scaled[1], 5.0, abs_tol=1e-6)

    # leaf_cols='path_used' on root-only tree gives constant CATE
    m_path = ModelTree(
        gain="causal", leaf="linear", leaf_cols="path_used", l2=0.0, max_depth=0, min_rows=5, prune="none"
    )
    m_path.fit(x, (y, tr))
    p_path = m_path.predict([[-5.0], [5.0]], kind="uplift")
    assert math.isclose(p_path[0], p_path[1], abs_tol=1e-12)

    # leaf_na_policy: 'impute_local' vs 'drop_fallback' vs 'indicator'
    x_na = [list(r) for r in x]
    x_na[0][0] = None
    x_na[1][0] = None
    m_imp = ModelTree(
        gain="causal", leaf="linear", leaf_na_policy="impute_local", l2=0.0, max_depth=0, min_rows=5, prune="none"
    )
    m_imp.fit(x_na, (y, tr))
    m_drop = ModelTree(
        gain="causal", leaf="linear", leaf_na_policy="drop_fallback", l2=0.0, max_depth=0, min_rows=5, prune="none"
    )
    m_drop.fit(x_na, (y, tr))
    m_ind = ModelTree(
        gain="causal", leaf="linear", leaf_na_policy="indicator", l2=0.0, max_depth=0, min_rows=5, prune="none"
    )
    m_ind.fit(x_na, (y, tr))
    imp_na = m_imp.predict([[None]], kind="uplift")[0]
    drop_na = m_drop.predict([[None]], kind="uplift")[0]
    ind_na = m_ind.predict([[None]], kind="uplift")[0]
    assert math.isclose(ind_na, -4.0, abs_tol=1e-6)
    assert math.isfinite(imp_na) and not math.isclose(imp_na, ind_na, abs_tol=1e-2)
    assert math.isfinite(drop_na)

    # Sample weights: zeroing x < 0 rows ignores poisoned outcomes there
    y_poison = [yv + (100.0 * tv if r[0] < 0 else 0.0) for r, yv, tv in zip(x, y, tr)]
    w_pos = [1.0 if r[0] >= 0 else 0.0 for r in x]
    m_w = ModelTree(gain="causal", leaf="linear", l2=0.0, max_depth=0, min_rows=5, prune="none")
    m_w.fit(x, (y_poison, tr), sample_weight=w_pos)
    p_w = m_w.predict([[-5.0], [5.0]], kind="uplift")
    assert math.isclose(p_w[0], -5.0, abs_tol=1e-8)
    assert math.isclose(p_w[1], 5.0, abs_tol=1e-8)

    # Explicit l2 > 0 shrinks slope relative to l2=0
    m_l2 = ModelTree(gain="causal", leaf="linear", l2=50.0, max_depth=0, min_rows=5, prune="none")
    m_l2.fit(x, (y, tr))
    p_l2 = m_l2.predict([[-5.0], [5.0]], kind="uplift")
    assert (p_l2[1] - p_l2[0]) < (p_raw[1] - p_raw[0]) - 1.0

    # Honest estimation with sufficient support
    m_hon = ModelTree(
        gain="causal", leaf="linear", l2=0.0, max_depth=0, min_rows=5, prune="none", honesty=True, seed=42
    )
    m_hon.fit(x, (y, tr))
    p_hon = m_hon.predict([[-5.0], [5.0]], kind="uplift")
    assert math.isclose(p_hon[0], -5.0, abs_tol=1e-9)
    assert math.isclose(p_hon[1], 5.0, abs_tol=1e-9)
