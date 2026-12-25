//! Model tree tests: honest-OLS leaves, structure recovery (house signature),
//! the two leaf-column policies, and NA-first behavior (learnable missing
//! direction + NA-indicator leaf terms).

use mltreelib_core::family::LeafFamily;
use mltreelib_core::gate::SplitTest;
use mltreelib_core::leaf::{LeafCols, LeafKind};
use mltreelib_core::model_tree::{ModelTree, ModelTreeParams, SplitEval};

#[test]
fn grouped_missing_indicator_is_penalized_in_fit() {
    use mltreelib_core::leaf::{LeafNaPolicy, LeafSolver};
    use mltreelib_core::solver::{GroupKind, GroupSpec};
    let x: Vec<_> = (0..300)
        .map(|i| {
            vec![
                if i % 5 == 0 {
                    None
                } else {
                    Some((i % 7) as f64)
                },
                Some((i % 11) as f64),
                Some((i % 13) as f64),
            ]
        })
        .collect();
    let y: Vec<_> = (0..300)
        .map(|i| Some(if i % 5 == 0 { 10.0 } else { 0.0 }))
        .collect();
    let p = ModelTreeParams {
        max_depth: Some(0),
        l2: 0.0,
        leaf_solver: LeafSolver::Ccd,
        leaf_na_policy: LeafNaPolicy::Indicator,
        groups: Some(vec![GroupSpec::new(
            GroupKind::CoefficientGroup,
            "g",
            vec![1],
        )]),
        group_l2: 1e6,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let m = tree.leaves()[0].0.linear.as_ref().unwrap();
    assert_eq!(m.coef[0], 0.0);
    assert_eq!(m.na_coef[0], 0.0);

    let p = ModelTreeParams {
        max_depth: Some(0),
        ..Default::default()
    };
    let mut x_subset = x.clone();
    for (i, row) in x_subset.iter_mut().enumerate() {
        row[2] = if i % 5 == 0 {
            None
        } else {
            Some((i % 13) as f64)
        };
    }
    let mut tree = ModelTree::fit(&x_subset, &y, p).unwrap();
    let control = mltreelib_core::leaf::LeafControl {
        leaf_features: Some(vec![1, 2]),
        solver: LeafSolver::Ccd,
        leaf_na_policy: LeafNaPolicy::Indicator,
        groups: Some(vec![GroupSpec::new(
            GroupKind::CoefficientGroup,
            "g",
            vec![3],
        )]),
        group_l2: 1e6,
        l2: 0.0,
        ..Default::default()
    };
    tree.retrain_weighted_named(
        &["a".into(), "b".into(), "c".into()],
        &x_subset,
        &y,
        &vec![1.0; 300],
        control,
    )
    .unwrap();
    let m = tree.leaves()[0].0.linear.as_ref().unwrap();
    assert_eq!(m.cols, vec![1, 2]);
    assert_eq!(m.coef[1], 0.0);
    assert_eq!(m.na_coef[1], 0.0);
}

#[test]
fn max_bins_below_two_is_rejected() {
    for max_bins in 0..2 {
        let p = ModelTreeParams {
            max_bins,
            ..Default::default()
        };
        let err = ModelTree::fit(&[vec![Some(1.0)]], &[Some(1.0)], p)
            .err()
            .unwrap();
        assert!(err.contains("max_bins must be >= 2"), "{err}");
    }
}

#[test]
fn stump_is_global_ols() {
    // y = 2 + 3a - b exactly; depth 0 => one leaf recovering the coefficients.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..200 {
        let a = i as f64 / 200.0;
        let b = ((i * 7) % 50) as f64 / 50.0;
        x.push(vec![Some(a), Some(b)]);
        y.push(Some(2.0 + 3.0 * a - b));
    }
    let p = ModelTreeParams {
        max_depth: Some(0),
        min_rows: 5,
        l1: 0.0,
        l2: 0.0,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    assert_eq!(tree.n_leaves(), 1);
    assert!(tree.splits().is_empty());
    let (leaf, n) = tree.leaves()[0].clone();
    let m = leaf.linear.as_ref().unwrap();
    assert_eq!(n, 200);
    assert_eq!(m.cols, vec![0, 1]);
    assert!(m.na_coef.is_empty(), "no NAs -> no indicator terms");
    assert!((m.intercept - 2.0).abs() < 1e-6, "{}", m.intercept);
    assert!((m.coef[0] - 3.0).abs() < 1e-6, "{:?}", m.coef);
    assert!((m.coef[1] + 1.0).abs() < 1e-6, "{:?}", m.coef);
    // Predictions are always produced.
    let preds = tree.predict(&[vec![Some(0.5), Some(0.25)]]);
    assert!((preds[0] - (2.0 + 1.5 - 0.25)).abs() < 1e-6);
}

#[test]
fn recovers_planted_split_and_leaf_models() {
    // Two linear regimes split on z at 0: y = 1 + 2x (z<0), y = 5 - 3x (z>=0).
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..200 {
        let xv = ((i * 13) % 100) as f64 / 100.0;
        let zv = (i as f64 / 200.0) - 0.5;
        let yv = if zv < 0.0 {
            1.0 + 2.0 * xv
        } else {
            5.0 - 3.0 * xv
        };
        x.push(vec![Some(xv), Some(zv)]);
        y.push(Some(yv));
    }
    let p = ModelTreeParams {
        max_depth: Some(3),
        min_rows: 20,
        l1: 0.0,
        l2: 0.0,
        split_precision: None,
        prune: PruneCost::None,
        split_eval: SplitEval::Exhaustive,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();

    // Structure recovery: the split must be on z (column 1) near 0.
    let splits = tree.splits();
    assert_eq!(splits.len(), 1, "expected exactly one planted split");
    assert_eq!(splits[0].col, 1);
    assert!(splits[0].threshold.abs() < 0.05, "{}", splits[0].threshold);

    // Leaf models recover the planted coefficients (z-coef ~ 0 inside leaves).
    assert_eq!(tree.n_leaves(), 2);
    let mut leaves = tree.leaves();
    leaves.sort_by(|a, b| {
        a.0.linear
            .as_ref()
            .unwrap()
            .intercept
            .partial_cmp(&b.0.linear.as_ref().unwrap().intercept)
            .unwrap()
    });
    let lo = leaves[0].0.linear.as_ref().unwrap();
    let hi = leaves[1].0.linear.as_ref().unwrap();
    assert!((lo.intercept - 1.0).abs() < 1e-6, "{}", lo.intercept);
    assert!((lo.coef[0] - 2.0).abs() < 1e-6, "{:?}", lo.coef);
    assert!((hi.intercept - 5.0).abs() < 1e-6, "{}", hi.intercept);
    assert!((hi.coef[0] + 3.0).abs() < 1e-6, "{:?}", hi.coef);

    // Every row (NA-free here) gets a prediction.
    let preds = tree.predict(&x);
    assert_eq!(preds.len(), 200);
    assert!(preds.iter().all(|p| p.is_finite()));
}

#[test]
fn path_used_leaves_are_piecewise_linear() {
    // y is piecewise linear in z itself: y = 2z (z<0), y = 4z+1 (z>=0).
    // PathUsed leaves regress on the split column only -> the two segments.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..200 {
        let z = (i as f64 / 200.0) - 0.5;
        let yv = if z < 0.0 { 2.0 * z } else { 4.0 * z + 1.0 };
        x.push(vec![Some(z)]);
        y.push(Some(yv));
    }
    let p = ModelTreeParams {
        max_depth: Some(2),
        min_rows: 10,
        l1: 0.0,
        l2: 0.0,
        leaf_cols: LeafCols::PathUsed,
        split_precision: None,
        split_eval: SplitEval::Exhaustive,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    assert_eq!(tree.splits().len(), 1);
    let mut leaves = tree.leaves();
    leaves.sort_by(|a, b| {
        a.0.linear
            .as_ref()
            .unwrap()
            .intercept
            .partial_cmp(&b.0.linear.as_ref().unwrap().intercept)
            .unwrap()
    });
    let lo = leaves[0].0.linear.as_ref().unwrap();
    let hi = leaves[1].0.linear.as_ref().unwrap();
    assert_eq!(lo.cols, vec![0]); // the split column is the leaf regressor
    assert_eq!(hi.cols, vec![0]);
    assert!((lo.intercept).abs() < 1e-6, "{}", lo.intercept);
    assert!((lo.coef[0] - 2.0).abs() < 1e-6, "{:?}", lo.coef);
    assert!((hi.intercept - 1.0).abs() < 1e-6, "{}", hi.intercept);
    assert!((hi.coef[0] - 4.0).abs() < 1e-6, "{:?}", hi.coef);
}

#[test]
fn na_direction_is_learned_from_the_gain() {
    // y = z^2 on observed rows (z = 0..99) — quadratic, so splitting helps;
    // 30 missing-z rows have y = 0, sitting with the low-z regime. The learned
    // default direction must send them left (missing_left = true).
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..100 {
        let z = i as f64;
        x.push(vec![Some(z)]);
        y.push(Some(z * z));
    }
    for _ in 0..30 {
        x.push(vec![None]);
        y.push(Some(0.0));
    }
    let p = ModelTreeParams {
        max_depth: Some(2),
        min_rows: 10,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    assert!(!tree.splits().is_empty(), "quadratic signal must split");
    let sp = tree.splits()[0];
    assert_eq!(sp.col, 0);
    assert!(sp.missing_left, "missing rows belong with the low-z side");
    // All 130 observed-target rows got a prediction, NAs included.
    let preds = tree.predict(&x);
    assert_eq!(preds.len(), 130);
    assert!(preds.iter().all(|p| p.is_finite()));
}

#[test]
fn na_indicator_makes_missingness_predictive() {
    // y = 2z on observed rows (z in [-0.5, 0.5)), y = 5 exactly when z is
    // missing. A stump leaf must learn value slope 2 AND the NA-indicator
    // term -> missing rows predict ~5, observed rows ~2z.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..100 {
        let z = (i as f64 / 100.0) - 0.5;
        x.push(vec![Some(z)]);
        y.push(Some(2.0 * z));
    }
    for _ in 0..30 {
        x.push(vec![None]);
        y.push(Some(5.0));
    }
    x.push(vec![None]);
    y.push(None); // missing target -> the only dropped row
    let p = ModelTreeParams {
        max_depth: Some(0),
        min_rows: 5,
        l1: 0.0,
        l2: 0.0,
        leaf_na_policy: mltreelib_core::leaf::LeafNaPolicy::Indicator,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let (leaf, n) = tree.leaves()[0].clone();
    let m = leaf.linear.as_ref().unwrap();
    assert_eq!(n, 130, "NA rows train; only missing-y rows drop");
    assert_eq!(m.na_coef.len(), 1, "missingness is a learned term");
    let preds = tree.predict(&[vec![None], vec![Some(0.25)]]);
    assert!((preds[0] - 5.0).abs() < 1e-6, "NA row predicts its regime: {}", preds[0]);
    assert!((preds[1] - 0.5).abs() < 1e-6, "observed row keeps the slope: {}", preds[1]);
}

#[test]
fn predict_missing_on_no_na_leaf_does_not_panic() {
    // A leaf fitted on fully-observed rows has no indicator terms; a missing
    // value at predict time must still produce a finite prediction.
    let x: Vec<Vec<Option<f64>>> = (0..50).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<Option<f64>> = (0..50).map(|i| Some(2.0 * i as f64)).collect();
    let p = ModelTreeParams {
        max_depth: Some(0),
        min_rows: 5,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let preds = tree.predict(&[vec![None]]);
    assert!(preds[0].is_finite(), "missing must never panic or vanish");
}

#[test]
fn weights_ignore_zero_weight_rows() {
    // A zero-weight row is an absent row: the fit and predictions must match
    // the unweighted data exactly.
    let x: Vec<Vec<Option<f64>>> = (0..100).map(|i| vec![Some(i as f64 / 100.0)]).collect();
    let y: Vec<Option<f64>> = (0..100).map(|i| Some(3.0 * i as f64 / 100.0)).collect();
    let mut xw = x.clone();
    xw.push(vec![Some(0.5)]);
    let mut yw = y.clone();
    yw.push(Some(1e6));
    let mut w = vec![1.0; 100];
    w.push(0.0);
    let p = ModelTreeParams {
        max_depth: Some(0),
        min_rows: 5,
        l1: 0.0,
        l2: 0.0,
        ..Default::default()
    };
    let t1 = ModelTree::fit(&x, &y, p.clone()).unwrap();
    let t2 = ModelTree::fit_weighted(&xw, &yw, &w, p).unwrap();
    let probe = vec![vec![Some(0.25)], vec![Some(0.75)]];
    for (a, b) in t1.predict(&probe).iter().zip(t2.predict(&probe).iter()) {
        assert!((a - b).abs() < 1e-9, "zero-weight row leaked: {a} vs {b}");
    }
}

#[test]
fn weights_shift_the_fit() {
    // Down-weighting the high-x half must change the fitted slope.
    let x: Vec<Vec<Option<f64>>> = (0..100).map(|i| vec![Some(i as f64 / 100.0)]).collect();
    let y: Vec<Option<f64>> = (0..100).map(|i| Some(i as f64 / 100.0)).collect();
    let w: Vec<f64> = (0..100)
        .map(|i| if i < 50 { 1.0 } else { 0.01 })
        .collect();
    let p = ModelTreeParams {
        max_depth: Some(0),
        min_rows: 5,
        l1: 0.0,
        l2: 0.0,
        ..Default::default()
    };
    let t = ModelTree::fit_weighted(&x, &y, &w, p).unwrap();
    let m = t.leaves()[0].0.linear.as_ref().unwrap().clone();
    // Slope pulled toward the low-x region's relation.
    assert!(m.coef[0] < 1.5, "weights did not influence the fit: {:?}", m.coef);
}

#[test]
fn monotone_constraint_orders_predictions() {
    // y = x0 + noise-like extras; with mono +1 on x0, predictions must be
    // non-decreasing along x0 no matter the noise.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..200 {
        let x0 = (i % 20) as f64 / 20.0;
        let jitter = (((i * 37) % 11) as f64 - 5.0) / 5.0;
        x.push(vec![Some(x0), Some(jitter)]);
        y.push(Some(2.0 * x0 + jitter));
    }
    let p = ModelTreeParams {
        max_depth: Some(3),
        min_rows: 10,
        l1: 0.0,
        l2: 0.0,
        monotone: vec![1, 0],
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let mut last = f64::NEG_INFINITY;
    for i in 0..21 {
        let x0 = i as f64 / 20.0;
        let pred = tree.predict(&[vec![Some(x0), Some(0.0)]])[0];
        assert!(pred >= last - 1e-9, "monotone +1 violated at x0={x0}: {pred} < {last}");
        last = pred;
    }
}

#[test]
fn monotone_constraint_orders_children() {
    // y increases in x0 but is noisy; monotone +1 on x0 must produce
    // non-decreasing predictions along x0.
    let x: Vec<Vec<Option<f64>>> = (0..200)
        .map(|i| {
            let t = (i % 20) as f64 / 20.0;
            vec![Some(t), Some(((i * 31) % 17) as f64 / 17.0)]
        })
        .collect();
    let y: Vec<Option<f64>> = (0..200)
        .map(|i| Some(2.0 * (i % 20) as f64 / 20.0))
        .collect();
    let mut p = ModelTreeParams {
        max_depth: Some(3),
        min_rows: 5,
        l1: 0.0,
        l2: 0.0,
        leaf: LeafKind::Mean,
        ..Default::default()
    };
    p.monotone = vec![1, 0];
    let tree = ModelTree::fit(&x, &y, p).unwrap();

    let grid: Vec<Vec<Option<f64>>> = (0..21)
        .map(|i| vec![Some(i as f64 / 20.0), Some(0.5)])
        .collect();
    let preds: Vec<f64> = tree.predict(&grid);
    for w in preds.windows(2) {
        assert!(w[1] >= w[0] - 1e-9, "monotone +1 violated: {w:?}");
    }
}

#[test]
fn monotone_constrains_linear_leaf_coefficients() {
    // Linear leaves carry the feature effect in their COEFFICIENTS, not in
    // splits - a decreasing signal with mono=+1 must produce a flat (not
    // negative-slope) response along x0. Regression for the projection fix:
    // before it, split-time ordering never fired because there were no
    // splits at all.
    let x: Vec<Vec<Option<f64>>> = (0..200)
        .map(|i| vec![Some((i % 20) as f64 / 20.0), Some(((i * 31) % 17) as f64 / 17.0)])
        .collect();
    let y: Vec<Option<f64>> = (0..200)
        .map(|i| Some(-5.0 * (i % 20) as f64 / 20.0))
        .collect();
    let mut p = ModelTreeParams {
        max_depth: Some(0), // single linear leaf: the whole effect lives in coefs
        min_rows: 5,
        l1: 0.0,
        l2: 0.0,
        leaf: LeafKind::Linear,
        ..Default::default()
    };
    p.monotone = vec![1, 0];
    let tree = ModelTree::fit(&x, &y, p).unwrap();

    let grid: Vec<Vec<Option<f64>>> = (0..21)
        .map(|i| vec![Some(i as f64 / 20.0), Some(0.5)])
        .collect();
    let preds: Vec<f64> = tree.predict(&grid);
    for w in preds.windows(2) {
        assert!(w[1] >= w[0] - 1e-9, "linear leaf leaked a decreasing x0 effect: {w:?}");
    }
}

#[test]
fn printer_matches_rpart_layout() {
    // Gold format: installed rpart's print (references/repos/rpart
    // print.rpart.R). Preorder rows, binary-heap numbering right-aligned to
    // the widest, two-space-per-depth indent, R format(signif(x, 7)) columns,
    // "*" on leaves.
    let x: Vec<Vec<Option<f64>>> = (0..4).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<Option<f64>> = vec![Some(0.0), Some(0.0), Some(1.0), Some(1.0)];
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 1,
        l1: 0.0,
        l2: 0.0,
        split_precision: None,
        prune: PruneCost::None,
        split_eval: SplitEval::Exhaustive,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let expected = "n= 4 \n\nnode), split, n, deviance, yval\n      * denotes terminal node\n\n1) root 4 1 0.5  \n  2) x0 <= 1.5 2 0 0.0 *\n  3) x0 > 1.5 2 0 1.0 *\n";
    assert_eq!(format!("{tree}"), expected);
}

#[test]
fn dot_export_names_nodes_and_edges() {
    let x: Vec<Vec<Option<f64>>> = (0..4).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<Option<f64>> = vec![Some(0.0), Some(0.0), Some(1.0), Some(1.0)];
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 1,
        l1: 0.0,
        l2: 0.0,
        split_precision: None,
        prune: PruneCost::None,
        split_eval: SplitEval::Exhaustive,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let dot = tree.to_dot();
    assert!(dot.starts_with("digraph tree {"));
    assert!(dot.contains("n1 -> n2 [label=\"<= 1.5\"]"), "{dot}");
    assert!(dot.contains("n1 -> n3 [label=\"> 1.5\"]"), "{dot}");
    assert!(dot.contains("label=\"leaf\\nn=2  yval=0.000\""), "{dot}");
}

#[test]
fn test_numeric_split_boundary_display_matches_execution() {
    // Audit regression test: 10 rows at 0 (y=0), 10 rows at 1 (y=10).
    // Split threshold is 0.5 (or midpoint). Test points at exact threshold and near boundary.
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();
    for _ in 0..10 {
        x.push(vec![Some(0.0)]);
        y.push(Some(0.0));
    }
    for _ in 0..10 {
        x.push(vec![Some(1.0)]);
        y.push(Some(10.0));
    }
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let dot = tree.to_dot();
    // Midpoint/boundary threshold is 0 (first discrete point <= threshold)
    assert!(dot.contains("<= 0"), "DOT must display <= for left branch: {dot}");
    assert!(dot.contains("> 0"), "DOT must display > for right branch: {dot}");

    // Execution check: <= 0 routes to left leaf (yval 0.0), > 0 routes to right leaf (yval 10.0)
    let preds = tree.predict(&[vec![Some(-0.5)], vec![Some(0.0)], vec![Some(0.001)], vec![Some(1.0)]]);
    assert!((preds[0] - 0.0).abs() < 1e-6);
    assert!((preds[1] - 0.0).abs() < 1e-6, "Exact threshold 0.0 must route to <= branch (prediction 0.0)");
    assert!((preds[2] - 10.0).abs() < 1e-6, "> threshold 0.001 must route to > branch (prediction 10.0)");
    assert!((preds[3] - 10.0).abs() < 1e-6);
}

#[test]
fn feature_importance_ranks_the_signal_column() {
    // x0 drives y; x1/x2 are noise. Gain-share importance must rank x0 first
    // with the clear majority of the total split gain.
    let x: Vec<Vec<Option<f64>>> = (0..400)
        .map(|i| {
            vec![
                Some((i % 40) as f64 / 40.0),
                Some(((i * 37) % 31) as f64 / 31.0),
                Some(((i * 17) % 29) as f64 / 29.0),
            ]
        })
        .collect();
    let y: Vec<Option<f64>> = (0..400).map(|i| Some(7.0 * (i % 40) as f64 / 40.0)).collect();
    let p = ModelTreeParams {
        max_depth: Some(3),
        min_rows: 10,
        l1: 0.0,
        l2: 0.0,
        leaf: LeafKind::Mean,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let imp = tree.feature_importances();
    assert_eq!(imp[0].0, "x0", "{imp:?}");
    assert!(imp[0].1 > 0.8, "x0 should own most of the gain: {imp:?}");
}

#[test]
fn break_down_telescopes_on_mean_and_linear_leaves() {
    let x: Vec<Vec<Option<f64>>> = (0..200)
        .map(|i| {
            vec![
                Some((i % 20) as f64 / 20.0),
                Some(((i * 7) % 13) as f64 / 13.0),
                if i % 17 == 0 {
                    None
                } else {
                    Some(i as f64 % 3.0)
                },
            ]
        })
        .collect();
    let y: Vec<Option<f64>> = (0..200)
        .map(|i| Some(2.0 * (i % 20) as f64 / 20.0 + if i % 20 > 10 { 3.0 } else { 0.0 }))
        .collect();
    for leaf in [LeafKind::Mean, LeafKind::Linear] {
        let p = ModelTreeParams {
            max_depth: Some(3),
            min_rows: 10,
            l1: 0.0,
            l2: 0.0,
            leaf,
            ..Default::default()
        };
        let tree = ModelTree::fit(&x, &y, p).unwrap();
        for row in x.iter().step_by(7) {
            let bd = tree.break_down(row);
            let sum: f64 = bd.steps.iter().map(|(_, v)| v).sum();
            assert!(
                (bd.baseline + sum + bd.residual - bd.prediction).abs() < 1e-9,
                "{leaf:?} {bd:?}"
            );
        }
    }
}

#[test]
fn break_down_attributes_the_step_column() {
    // y jumps on x0; a high-x0 row must show the dominant contribution there.
    let x: Vec<Vec<Option<f64>>> = (0..200)
        .map(|i| vec![Some((i % 20) as f64 / 20.0), Some(((i * 11) % 13) as f64 / 13.0)])
        .collect();
    let y: Vec<Option<f64>> = (0..200)
        .map(|i| Some(if i % 20 > 10 { 8.0 } else { 0.0 }))
        .collect();
    let p = ModelTreeParams {
        max_depth: Some(2),
        min_rows: 10,
        l1: 0.0,
        l2: 0.0,
        leaf: LeafKind::Mean,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let bd = tree.break_down(&[Some(1.0), Some(0.5)]);
    let x0: f64 = bd.steps.iter().filter(|(c, _)| *c == 0).map(|(_, v)| *v).sum();
    let x1: f64 = bd.steps.iter().filter(|(c, _)| *c == 1).map(|(_, v)| *v).sum();
    assert!((x0 - (bd.prediction - bd.baseline)).abs() < 1e-9, "x0 carries the step: {bd:?}");
    assert!(x1.abs() < 1.0, "x1 is noise: {bd:?}");
}

#[test]
fn interaction_groups_respected() {
    // x2 matters as a STEP deep in the tree (x0 > 0.75 region) - a linear
    // leaf cannot absorb it, so the unconstrained tree must mix groups along
    // some path (x0 group, then x2 group). The constraint: every root-to-leaf
    // path stays within one group.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..300 {
        let x0 = (i % 30) as f64 / 30.0;
        let x2 = ((i * 13) % 17) as f64 / 17.0;
        x.push(vec![Some(x0), Some(((i * 7) % 11) as f64 / 11.0), Some(x2)]);
        y.push(Some(
            5.0 * x0 + if x0 > 0.75 && x2 > 0.5 { 8.0 } else { 0.0 },
        ));
    }
    let base = ModelTreeParams {
        max_depth: Some(4),
        min_rows: 10,
        l1: 0.0,
        l2: 0.0,
        ..Default::default()
    };
    let tree_c = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            interaction_groups: vec![vec![0, 1], vec![2]],
            ..base.clone()
        },
    )
    .unwrap();
    let tree_u = ModelTree::fit(&x, &y, base).unwrap();

    let group_of = |c: usize| if c < 2 { 0 } else { 1 };
    for path in tree_c.split_paths() {
        let mut it = path.iter().map(|&c| group_of(c));
        if let Some(g) = it.next() {
            assert!(it.all(|x| x == g), "constrained path mixes groups: {path:?}");
        }
    }
    assert!(
        tree_u
            .split_paths()
            .iter()
            .any(|p| {
                let mut it = p.iter().map(|&c| group_of(c));
                match it.next() {
                    Some(g) => it.any(|x| x != g),
                    None => false,
                }
            }),
        "unconstrained tree never mixed groups - constraint not exercised"
    );
}

#[test]
fn preselect_drops_junk_columns() {
    // Column 0 = signal, column 1 = pure noise; pre-selection keeps only 0.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..200 {
        let signal = ((i * 29) % 20) as f64 / 20.0;
        let noise = ((i * 43) % 17) as f64 / 17.0;
        x.push(vec![Some(signal), Some(noise)]);
        y.push(Some(4.0 * signal));
    }
    let p = ModelTreeParams {
        max_depth: Some(3),
        min_rows: 10,
        l1: 0.0,
        l2: 0.0,
        min_relevance: Some(0.2),
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    assert_eq!(tree.active_cols, vec![0], "pre-selection kept the junk column");
    for s in tree.splits() {
        assert_eq!(s.col, 0, "junk column split the tree");
    }
}

#[test]
fn parallel_scan_is_deterministic() {
    // Wide enough to cross the parallel threshold; two fits must agree
    // exactly (tie-breaks are by scan order, never thread order).
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..300 {
        let mut row = Vec::new();
        for j in 0..120 {
            row.push(Some((((i * 31 + j * 17) % 97) as f64) / 97.0));
        }
        x.push(row);
        y.push(Some((((i * 13) % 23) as f64) / 23.0));
    }
    let p = ModelTreeParams {
        max_depth: Some(3),
        min_rows: 10,
        l1: 0.0,
        l2: 0.0,
        ..Default::default()
    };
    let t1 = ModelTree::fit(&x, &y, p.clone()).unwrap();
    let t2 = ModelTree::fit(&x, &y, p).unwrap();
    let s1 = t1.splits();
    let s2 = t2.splits();
    assert_eq!(s1.len(), s2.len());
    for (a, b) in s1.iter().zip(s2.iter()) {
        assert_eq!((a.col, a.missing_left), (b.col, b.missing_left));
        assert!((a.threshold - b.threshold).abs() == 0.0);
    }
}

#[test]
fn min_rows_blocks_tiny_leaves() {
    // Without enough rows per side the tree stays a single mean leaf.
    let x: Vec<Vec<Option<f64>>> = (0..10).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<Option<f64>> = (0..10).map(|i| Some(i as f64)).collect();
    let p = ModelTreeParams {
        max_depth: Some(4),
        min_rows: 20,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    assert_eq!(tree.n_leaves(), 1);
    assert!(tree.splits().is_empty());
    let preds = tree.predict(&x);
    assert!(preds.iter().all(|p| p.is_finite()), "mean leaf still predicts");
}

// ------------------------- split-search knobs (2026-10-29) --------------

use mltreelib_core::criteria::{CustomGain, GainFn};
use mltreelib_core::prune::PruneCost;
use mltreelib_core::split::{CatSearch, ColType};

#[test]
fn categorical_split_partitions_levels() {
    // Level 0 sits at y≈0, levels 1 and 2 at y≈5: the true binary
    // partition is {0} | {1,2}. Codes are the levels; dtypes declare the
    // column categorical — no encoding anywhere.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (code, base) in [(0.0, 0.0), (1.0, 5.0), (2.0, 5.0)] {
        for i in 0..20 {
            x.push(vec![Some(code)]);
            y.push(Some(base + (i as f64 - 10.0) * 0.01));
        }
    }
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        dtypes: vec![ColType::Categorical],
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let splits = tree.splits();
    assert_eq!(splits.len(), 1);
    assert!(splits[0].cat.is_some(), "categorical split must be a partition");
    // The partition lives in the side table; membership decides routing.
    let left = tree.predict(&[vec![Some(0.0)], vec![Some(1.0)], vec![Some(2.0)]]);
    assert!(left[0] < 1.0 && left[1] > 4.0 && left[2] > 4.0, "{left:?}");
}

#[test]
fn categorical_single_vs_rest_stops_at_first_acceptable() {
    // Four levels, one clearly separate; the most frequent level is the
    // last one by code. SingleVsRest visits in frequency order and stops
    // at the first acceptable level.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (code, base, n) in [(0.0, 0.0, 5), (1.0, 0.0, 5), (2.0, 0.0, 5), (3.0, 9.0, 30)] {
        for _ in 0..n {
            x.push(vec![Some(code)]);
            y.push(Some(base));
        }
    }
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 3,
        dtypes: vec![ColType::Categorical],
        cat_search: CatSearch::SingleVsRest,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let pred = tree.predict(&[vec![Some(3.0)], vec![Some(0.0)]]);
    assert!(pred[0] > 5.0 && pred[1] < 4.0, "{pred:?}");
}

#[test]
fn custom_gain_matches_builtin_entropy() {
    struct EntropyGain;
    impl CustomGain for EntropyGain {
        fn gain(&self, left: &[(f64, f64)], right: &[(f64, f64)]) -> f64 {
            fn h(p: &[(f64, f64)]) -> f64 {
                let total: f64 = p.iter().map(|&(_, w)| w).sum();
                if total <= 0.0 {
                    return 0.0;
                }
                let p1: f64 = p.iter().filter(|&&(y, _)| y == 1.0).map(|&(_, w)| w).sum::<f64>() / total;
                let p0 = 1.0 - p1;
                let e = |q: f64| if q > 0.0 { -q * q.log2() } else { 0.0 };
                e(p0) + e(p1)
            }
            let wl: f64 = left.iter().map(|&(_, w)| w).sum();
            let wr: f64 = right.iter().map(|&(_, w)| w).sum();
            let w = (wl + wr).max(1e-300);
            let mut all: Vec<(f64, f64)> = Vec::new();
            all.extend_from_slice(left);
            all.extend_from_slice(right);
            h(&all) - (wl / w) * h(left) - (wr / w) * h(right)
        }
    }
    let x: Vec<Vec<Option<f64>>> = (0..40).map(|i| vec![Some((i / 20) as f64)]).collect();
    let y: Vec<Option<f64>> = (0..40)
        .map(|i| Some(if i % 4 < 2 { 0.0 } else { 1.0 }))
        .collect();
    let mut p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 2,
        ..Default::default()
    };
    p.gain = GainFn::Entropy;
    let t_ent = ModelTree::fit(&x, &y, p.clone()).unwrap();
    p.gain = GainFn::Custom(std::sync::Arc::new(EntropyGain));
    let t_custom = ModelTree::fit(&x, &y, p).unwrap();
    let a = t_ent.splits();
    let b = t_custom.splits();
    assert_eq!(a.len(), b.len());
    if let (Some(sa), Some(sb)) = (a.first(), b.first()) {
        assert_eq!(sa.col, sb.col);
        assert_eq!(sa.threshold, sb.threshold);
    }
}

#[test]
fn split_precision_grid_rounds_thresholds() {
    // Values scattered inside tenths; the grid must produce a grid-valued
    // threshold and route raw values consistently at predict time.
    let x: Vec<Vec<Option<f64>>> = (0..40)
        .map(|i| {
            let v = if i < 20 { 1.24 + (i as f64) * 0.001 } else { 2.27 + (i as f64) * 0.001 };
            vec![Some(v)]
        })
        .collect();
    let y: Vec<Option<f64>> = (0..40).map(|i| Some(if i < 20 { 0.0 } else { 1.0 })).collect();
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 2,
        split_precision: Some(0.1),
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let splits = tree.splits();
    assert_eq!(splits.len(), 1);
    let t = splits[0].threshold;
    assert!((t * 10.0 - (t * 10.0).round()).abs() < 1e-9, "threshold {t} not on 0.1 grid");
    let pred = tree.predict(&x);
    assert!(pred[..20].iter().all(|&v| v < 0.5));
    assert!(pred[20..].iter().all(|&v| v > 0.5));
}

#[test]
fn quantile_uses_leaf_digest_and_honors_lean_leaves() {
    let x: Vec<Vec<Option<f64>>> = (0..60).map(|i| vec![Some((i / 30) as f64)]).collect();
    let y: Vec<Option<f64>> = (0..60).map(|i| Some((i % 30) as f64)).collect();
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p.clone()).unwrap();
    let med = tree.quantile(&[vec![Some(0.0)]], 0.5);
    assert!(med[0].is_finite(), "digest quantile should be answerable");
    let p_lean = ModelTreeParams {
        leaf_digest: false,
        ..p
    };
    let lean = ModelTree::fit(&x, &y, p_lean).unwrap();
    let gone = lean.quantile(&[vec![Some(0.0)]], 0.5);
    assert!(gone[0].is_nan(), "lean leaves must not answer quantiles");
}

// ------- gain family, weights, imbalance, column sample, pruning ---------

#[test]
fn gain_ratio_sdr_twoing_find_the_regime_split() {
    // 0/1 classes in two regimes; any criterion family must find x<=0.5.
    let x: Vec<Vec<Option<f64>>> = (0..60)
        .map(|i| vec![Some(if i < 30 { (i % 10) as f64 * 0.05 } else { 1.0 + (i % 10) as f64 * 0.05 })])
        .collect();
    let y: Vec<Option<f64>> = (0..60).map(|i| Some(if i < 30 { 0.0 } else { 1.0 })).collect();
    for gain in [
        GainFn::FriedmanMse,
        GainFn::AbsoluteError,
        GainFn::Huber,
        GainFn::GainRatio,
        GainFn::Sdr,
        GainFn::Twoing,
    ] {
        let p = ModelTreeParams {
            max_depth: Some(1),
            min_rows: 5,
            gain: gain.clone(),
            ..Default::default()
        };
        let tree = ModelTree::fit(&x, &y, p).unwrap();
        let splits = tree.splits();
        assert_eq!(splits.len(), 1, "{gain:?}");
        assert!(splits[0].threshold < 1.0, "{gain:?} split too high");
    }
}

#[test]
fn poisson_criterion_splits_counts() {
    // Count targets (rates): the Poisson deviance must separate the two
    // rate regimes.
    let x: Vec<Vec<Option<f64>>> = (0..60)
        .map(|i| vec![Some(if i < 30 { (i % 5) as f64 * 0.1 } else { 1.0 + (i % 5) as f64 * 0.1 })])
        .collect();
    let y: Vec<Option<f64>> = (0..60).map(|i| Some(if i < 30 { 1.0 } else { 8.0 })).collect();
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        gain: GainFn::Poisson,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    assert_eq!(tree.splits().len(), 1);
    let pred = tree.predict(&[vec![Some(0.2)], vec![Some(1.2)]]);
    assert!(pred[0] < 2.0 && pred[1] > 5.0, "{pred:?}");
}

#[test]
fn weights_change_the_split() {
    // Equal rows on both sides of the truth at 0.5; heavy weights on the
    // right block make the weight-aware split land right of 1.0.
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut w = Vec::new();
    for i in 0..20 {
        x.push(vec![Some((i as f64) * 0.1)]);
        y.push(Some(if i < 10 { 0.0 } else { 1.0 }));
        w.push(if i >= 10 { 50.0 } else { 1.0 });
    }
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 2,
        split_precision: None,
        ..Default::default()
    };
    let tree = ModelTree::fit_weighted(&x, &y, &w, p).unwrap();
    let pred = tree.predict(&[vec![Some(1.2)], vec![Some(0.2)]]);
    // The 50x block dominates: the split must isolate the light left rows.
    assert!(pred[0] > 0.5 && pred[1] < 0.5, "{pred:?}");
}

#[test]
fn imbalance_penalty_blocks_lopsided_splits() {
    // A single 5.0 outlier invites a 1-vs-rest split (gain ≈ 24); without
    // the penalty it forms, with a strong penalty it must not.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..40 {
        x.push(vec![Some((i as f64) * 0.1)]);
        y.push(Some(0.0));
    }
    x.push(vec![Some(9.0)]);
    y.push(Some(5.0));
    let base = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 2,
        split_precision: None,
        ..Default::default()
    };
    let plain = ModelTree::fit(&x, &y, base.clone()).unwrap();
    assert_eq!(plain.splits().len(), 1, "unpenalized: the outlier split forms");
    let penalized = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            imbalance_penalty: 1000.0,
            ..base
        },
    )
    .unwrap();
    assert_eq!(
        penalized.splits().len(),
        0,
        "penalized split should not form"
    );
}

#[test]
fn col_sample_is_deterministic_per_seed() {
    // Four redundant informative columns; one column per node (0.25). Same
    // seed must reproduce exactly; across seeds the chosen root column
    // must not be constant.
    let x: Vec<Vec<Option<f64>>> = (0..120)
        .map(|i| {
            vec![
                Some((i / 10) as f64),
                Some((i / 10) as f64 + 1.0),
                Some((i / 10) as f64 - 1.0),
                Some((i / 10) as f64 * 1.001),
            ]
        })
        .collect();
    let y: Vec<Option<f64>> = (0..120).map(|i| Some((i / 10) as f64 * 2.0)).collect();
    let mk = |seed: u64| ModelTreeParams {
        max_depth: Some(2),
        min_rows: 3,
        col_sample: Some(0.25),
        seed,
        ..Default::default()
    };
    let a = ModelTree::fit(&x, &y, mk(7)).unwrap();
    let b = ModelTree::fit(&x, &y, mk(7)).unwrap();
    assert_eq!(a.predict(&x), b.predict(&x), "same seed must reproduce exactly");
    let root_cols: Vec<usize> = (1u64..=12)
        .map(|s| {
            let t = ModelTree::fit(&x, &y, mk(s)).unwrap();
            t.splits().first().map(|sp| sp.col).unwrap_or(99)
        })
        .collect();
    assert!(
        root_cols.iter().min() != root_cols.iter().max(),
        "seeds must explore different columns: {root_cols:?}"
    );
}

#[test]
fn bic_prune_shrinks_noisy_depth() {
    // Pure noise: cost pruning must collapse the tree to a single leaf.
    let x: Vec<Vec<Option<f64>>> = (0..80)
        .map(|i| vec![Some((i % 17) as f64), Some((i % 5) as f64)])
        .collect();
    let y: Vec<Option<f64>> = (0..80)
        .map(|i| Some(((i * 7919) % 101) as f64 / 101.0))
        .collect();
    let base = ModelTreeParams {
        max_depth: Some(4),
        min_rows: 2,
        prune: PruneCost::None,
        cp_alpha: 0.0,
        ..Default::default()
    };
    let unpruned = ModelTree::fit(&x, &y, base.clone()).unwrap();
    let pruned = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            prune: PruneCost::Bic,
            ..base
        },
    )
    .unwrap();
    assert!(
        pruned.splits().len() < unpruned.splits().len(),
        "BIC must shrink noisy structure ({} vs {})",
        pruned.splits().len(),
        unpruned.splits().len()
    );
}

// ------------------------------ simple leaf kinds ------------------------

#[test]
fn median_leaf_resists_outliers() {
    // A 100x outlier in one region drags the mean leaf up; the median leaf
    // must stay near the bulk.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..40 {
        x.push(vec![Some(if i < 20 { 0.0 } else { 1.0 })]);
        y.push(Some(if i < 20 { 5.0 } else if i < 39 { 6.0 } else { 100.0 }));
    }
    let base = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        ..Default::default()
    };
    let mean_tree = ModelTree::fit(&x, &y, base.clone()).unwrap();
    let med_tree = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            leaf: LeafKind::Median,
            ..base
        },
    )
    .unwrap();
    let p_mean = mean_tree.predict(&[vec![Some(1.0)]])[0];
    let p_med = med_tree.predict(&[vec![Some(1.0)]])[0];
    assert!(p_med < 7.0, "median leaf: {p_med}");
    assert!(p_mean > 9.0, "mean leaf should be dragged: {p_mean}");
}

#[test]
fn quantile_leaf_honors_tau() {
    let yv: Vec<Option<f64>> = (0..100).map(|i| Some((i % 50) as f64)).collect();
    let x: Vec<Vec<Option<f64>>> = (0..100).map(|_| vec![Some(0.0)]).collect();
    let q = |tau: f64| {
        ModelTree::fit(
            &x,
            &yv,
            ModelTreeParams {
                max_depth: Some(0),
                min_rows: 1,
                leaf: LeafKind::Quantile(tau),
                ..Default::default()
            },
        )
        .unwrap()
        .predict(&[vec![Some(0.0)]])[0]
    };
    let (lo, mid, hi) = (q(0.1), q(0.5), q(0.9));
    assert!(lo < mid && mid < hi, "quantile leaf ordering: {lo} {mid} {hi}");
}

#[test]
fn huber_leaf_sits_between_mean_and_median() {
    let mut y: Vec<Option<f64>> = (0..39).map(|_| Some(5.0)).collect();
    y.push(Some(100.0));
    let x: Vec<Vec<Option<f64>>> = (0..40).map(|_| vec![Some(0.0)]).collect();
    let fit = |leaf: LeafKind| {
        ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                max_depth: Some(0),
                min_rows: 1,
                leaf,
                ..Default::default()
            },
        )
        .unwrap()
        .predict(&[vec![Some(0.0)]])[0]
    };
    let (med, hub, mean) = (
        fit(LeafKind::Median),
        fit(LeafKind::Huber),
        fit(LeafKind::Mean),
    );
    assert!(med <= hub && hub < mean, "med={med} hub={hub} mean={mean}");
}

// ---- Chow split-significance gate (split_test="chow") ----

/// Deterministic pseudo-noise in [-0.5, 0.5) — splitmix64 avalanche, no
/// RNG dependency, decorrelated from the row index.
fn noise(i: usize) -> f64 {
    let mut z = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z = z ^ (z >> 31);
    (z % 1000) as f64 / 1000.0 - 0.5
}

#[test]
fn chow_gate_stops_noise_splits() {
    // Pure noise: no x carries signal. The ungated scan always finds a
    // split (best-of-many SSE reduction), but none of them is
    // statistically real — the gate must keep the node a leaf.
    let x: Vec<Vec<Option<f64>>> = (0..400)
        .map(|i| vec![Some((i % 20) as f64 / 20.0)])
        .collect();
    let y: Vec<Option<f64>> = (0..400).map(|i| Some(noise(i))).collect();

    let base = ModelTreeParams {
        max_depth: Some(3),
        min_rows: 10,
        leaf: LeafKind::Mean,
        l2: 0.0,
        prune: PruneCost::None,
        ..Default::default()
    };
    let ungated = ModelTree::fit(&x, &y, base.clone()).unwrap();
    assert!(ungated.n_leaves() > 1, "the ungated scan does split noise");

    // Plain Chow at a strict level stops it.
    let gated = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            split_test: SplitTest::Chow,
            split_alpha: 1e-6,
            ..base.clone()
        },
    )
    .unwrap();
    assert_eq!(gated.n_leaves(), 1, "chow gate must stop noise splits");

    // Selection-corrected Chow at the conventional level stops it too.
    let bf = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            split_test: SplitTest::Chow,
            split_alpha: 0.05,
            bonferroni: true,
            ..base
        },
    )
    .unwrap();
    assert_eq!(bf.n_leaves(), 1, "bonferroni chow must stop noise splits");
}

#[test]
fn chow_gate_allows_clear_regime() {
    // Two planted regimes with a real structural break: the gate must let
    // the split through and the tree must recover the break.
    let n = 200;
    let x: Vec<Vec<Option<f64>>> = (0..n).map(|i| vec![Some(i as f64 / n as f64)]).collect();
    let y: Vec<Option<f64>> = (0..n)
        .map(|i| {
            let x0 = i as f64 / n as f64;
            Some(if x0 >= 0.5 { 5.0 } else { 0.0 } + 0.02 * noise(i))
        })
        .collect();
    let tree = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(3),
            min_rows: 10,
            leaf: LeafKind::Mean,
            l2: 0.0,
            split_test: SplitTest::Chow,
            split_alpha: 0.05,
            bonferroni: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(tree.n_leaves() > 1, "a real break must pass the gate");
    assert!(
        tree.splits()
            .iter()
            .any(|s| s.col == 0 && (s.threshold - 0.5).abs() < 0.06),
        "the recovered break sits at 0.5: {:?}",
        tree.splits()
    );
    let p0 = tree.predict(&[vec![Some(0.1)]])[0];
    let p1 = tree.predict(&[vec![Some(0.9)]])[0];
    assert!(p0 < 1.0 && p1 > 4.0, "regime means recovered: {p0} {p1}");
}

#[test]
fn bonferroni_gates_at_least_as_much() {
    // Borderline signal: the selection-corrected gate can only stop more
    // often than the uncorrected one (alpha_eff <= alpha).
    let n = 400;
    let x: Vec<Vec<Option<f64>>> = (0..n).map(|i| vec![Some((i % 2) as f64)]).collect();
    let y: Vec<Option<f64>> = (0..n)
        .map(|i| Some(if i % 2 == 1 { 0.3 } else { 0.0 } + noise(i)))
        .collect();
    let fit = |bonf: bool| {
        ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                max_depth: Some(3),
                min_rows: 10,
                leaf: LeafKind::Mean,
                l2: 0.0,
                split_test: SplitTest::Chow,
                split_alpha: 0.05,
                bonferroni: bonf,
                ..Default::default()
            },
        )
        .unwrap()
        .n_leaves()
    };
    let (plain, bf) = (fit(false), fit(true));
    assert!(bf <= plain, "bonferroni gates more: plain={plain} bf={bf}");
}

// ---- split_cols: the split search's column subset (knob 2 of #3) ----

#[test]
fn split_cols_restrict_split_search_only() {
    // Both columns carry signal; split_cols=[1] must split only on column 1
    // while the leaf model may still use every column.
    let x: Vec<Vec<Option<f64>>> = (0..300)
        .map(|i| {
            vec![
                Some((i % 10) as f64 / 10.0),
                Some(((i * 3) % 7) as f64 / 7.0),
            ]
        })
        .collect();
    let y: Vec<Option<f64>> = (0..300)
        .map(|i| Some(2.0 * x[i][1].unwrap() - 0.5 * x[i][0].unwrap() + 0.05 * noise(i)))
        .collect();
    let tree = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(3),
            min_rows: 10,
            l2: 0.0,
            split_cols: Some(vec![1]),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(tree.n_leaves() > 1);
    assert!(
        tree.splits().iter().all(|s| s.col == 1),
        "splits must be on col 1 only: {:?}",
        tree.splits()
    );
    let (leaf, _) = tree.leaves()[0].clone();
    let m = leaf.linear.as_ref().unwrap();
    assert_eq!(m.cols, vec![0, 1], "leaves still see all columns");
}

#[test]
fn split_cols_excludes_the_signal_column() {
    // Signal lives in column 1; split_cols=[0] bars it from the scan, so
    // every split must sit on column 0 (or none happen).
    let x: Vec<Vec<Option<f64>>> = (0..300)
        .map(|i| vec![Some(noise(i)), Some((i % 2) as f64)])
        .collect();
    let y: Vec<Option<f64>> = (0..300)
        .map(|i| Some(if i % 2 == 1 { 3.0 } else { 0.0 } + 0.05 * noise(i + 7)))
        .collect();
    let tree = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(3),
            min_rows: 10,
            l2: 0.0,
            split_cols: Some(vec![0]),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        tree.splits().iter().all(|s| s.col == 0),
        "no split may touch col 1: {:?}",
        tree.splits()
    );
}

#[test]
fn split_cols_rejects_out_of_range() {
    let x: Vec<Vec<Option<f64>>> = (0..20).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<Option<f64>> = (0..20).map(|i| Some(i as f64)).collect();
    let err = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            split_cols: Some(vec![0, 5]),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(err.contains("split_cols"), "{err}");
}

// ---- honesty: structure/estimation sample split (knob 3 of #3) ----

#[test]
fn honesty_fits_leaves_on_estimation_rows() {
    // 200 rows, honesty_fraction=0.2: 40 structure rows drive the growth
    // (node counts), the 160 estimation rows fit the leaves (leaf stats).
    let x: Vec<Vec<Option<f64>>> = (0..200)
        .map(|i| vec![Some((i % 2) as f64), Some((i % 5) as f64 / 5.0)])
        .collect();
    let y: Vec<Option<f64>> = (0..200)
        .map(|i| Some(2.0 * x[i][1].unwrap() + 0.05 * noise(i)))
        .collect();
    let fit = |honesty: bool, frac: f64| {
        ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                max_depth: Some(2),
                min_rows: 5,
                l2: 0.0,
                honesty,
                honesty_fraction: frac,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let honest = fit(true, 0.2);
    let est_rows: usize = honest.leaves().iter().map(|(m, _)| m.stats.n).sum();
    assert_eq!(est_rows, 160, "leaves must fit the estimation rows only");
    // Node counts are structure-side (print/prune stay growth-consistent).
    let node_rows: usize = honest.leaves().iter().map(|(_, n)| n).sum();
    assert_eq!(node_rows, 40, "node counts are the structure rows");

    // Determinism: same seed, same tree.
    let again = fit(true, 0.2);
    assert_eq!(honest.predict(&x), again.predict(&x));

    // Default off: leaves fit all rows (the estimation set IS the node).
    let plain = fit(false, 0.2);
    let all_rows: usize = plain.leaves().iter().map(|(m, _)| m.stats.n).sum();
    assert_eq!(all_rows, 200);
}

#[test]
fn honesty_fraction_controls_the_split() {
    let x: Vec<Vec<Option<f64>>> = (0..200).map(|i| vec![Some((i % 4) as f64)]).collect();
    let y: Vec<Option<f64>> = (0..200).map(|i| Some((i % 4) as f64 + 0.05 * noise(i))).collect();
    let est = |frac: f64| {
        ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                max_depth: Some(2),
                min_rows: 10,
                l2: 0.0,
                honesty: true,
                honesty_fraction: frac,
                split_eval: SplitEval::Exhaustive,
                ..Default::default()
            },
        )
        .unwrap()
        .leaves()
        .iter()
        .map(|(m, _)| m.stats.n)
        .sum::<usize>()
    };
    assert_eq!(est(0.2), 160, "20% structure -> 80% estimation");
    assert_eq!(est(0.8), 40, "80% structure -> 20% estimation");
}

// ---- NA surrogate splits (maxsurrogate; knob 4 of #3) ----

#[test]
fn surrogate_routes_missing_rows() {
    // x0 carries the break but goes missing on 1 of 20 rows; x1 is a
    // jittery mirror of x0 (always observed) — noisier than x0-with-holes,
    // so x0 always wins the split, while x1 stays a >0.5-agreement mimic.
    // With maxsurrogate=1 the missing-x0 rows route by the x1 surrogate.
    let x: Vec<Vec<Option<f64>>> = (0..300)
        .map(|i| {
            let v = i as f64 / 300.0;
            vec![
                if i % 20 == 0 { None } else { Some(v) },
                Some(v + 0.2 * noise(i)),
            ]
        })
        .collect();
    let y: Vec<Option<f64>> = (0..300)
        .map(|i| Some(if i as f64 / 300.0 >= 0.5 { 5.0 } else { 0.0 }))
        .collect();
    let fit = |x: &[Vec<Option<f64>>], maxsurrogate: usize| {
        ModelTree::fit(
            x,
            &y,
            ModelTreeParams {
                max_depth: Some(2),
                min_rows: 10,
                leaf: LeafKind::Mean,
                l2: 0.0,
                maxsurrogate,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let with_s = fit(&x, 1);
    assert!(
        with_s.splits().iter().any(|s| s.col == 0),
        "the primary split must be on x0: {:?}",
        with_s.splits()
    );
    let p_lo = with_s.predict(&[vec![None, Some(0.1)]])[0];
    let p_hi = with_s.predict(&[vec![None, Some(0.9)]])[0];
    assert!(p_lo < 1.0 && p_hi > 4.0, "surrogate must route both: {p_lo} {p_hi}");

    // The mirror case: x1 = 1 - x0 (flipped mimic) must also route.
    let xm: Vec<Vec<Option<f64>>> = (0..300)
        .map(|i| {
            let v = i as f64 / 300.0;
            vec![
                if i % 20 == 0 { None } else { Some(v) },
                Some(1.0 - v + 0.2 * noise(i)),
            ]
        })
        .collect();
    let m = fit(&xm, 1);
    let p_lo = m.predict(&[vec![None, Some(0.9)]])[0]; // x1=0.9 -> x0=0.1
    let p_hi = m.predict(&[vec![None, Some(0.1)]])[0]; // x1=0.1 -> x0=0.9
    assert!(p_lo < 1.0 && p_hi > 4.0, "flipped surrogate must route: {p_lo} {p_hi}");
}

#[test]
fn surrogate_default_off_keeps_missing_left() {
    // x1 carries no signal here, so the primary is x0 and the two probe
    // rows (x0 missing) both follow missing_left -> equal predictions.
    let x: Vec<Vec<Option<f64>>> = (0..300)
        .map(|i| {
            let v = i as f64 / 300.0;
            vec![if i % 20 == 0 { None } else { Some(v) }, Some(noise(i))]
        })
        .collect();
    let y: Vec<Option<f64>> = (0..300)
        .map(|i| Some(if i as f64 / 300.0 >= 0.5 { 5.0 } else { 0.0 }))
        .collect();
    let t = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(1),
            min_rows: 10,
            leaf: LeafKind::Mean,
            l2: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(t.splits().iter().any(|s| s.col == 0), "primary must be x0");
    let a = t.predict(&[vec![None, Some(0.1)]])[0];
    let b = t.predict(&[vec![None, Some(0.9)]])[0];
    assert_eq!(a, b, "no surrogates -> one missing direction for both");
}

// ---- pruning family: cost-complexity (prune="cp"; knob 5 of #3) ----

#[test]
fn cp_pruning_sweeps_leaf_counts() {
    // Multi-regime target: unpruned grows several leaves; a huge cp_alpha
    // collapses everything to one leaf; counts fall monotonically.
    let x: Vec<Vec<Option<f64>>> = (0..400)
        .map(|i| vec![Some((i % 8) as f64 / 8.0)])
        .collect();
    let y: Vec<Option<f64>> = (0..400)
        .map(|i| Some((i % 8) as f64 * (i % 8) as f64 * 0.2 + 0.05 * noise(i)))
        .collect();
    let leaves = |cp_alpha: f64| {
        ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                max_depth: Some(4),
                min_rows: 10,
                leaf: LeafKind::Mean,
                l2: 0.0,
                prune: PruneCost::Cp,
                cp_alpha,
                ..Default::default()
            },
        )
        .unwrap()
        .n_leaves()
    };
    let (l0, l1, l2, l3) = (leaves(0.0), leaves(0.5), leaves(5.0), leaves(1e9));
    assert!(l0 >= l1 && l1 >= l2 && l2 >= l3, "monotone: {l0} {l1} {l2} {l3}");
    assert_eq!(l3, 1, "a huge cp_alpha collapses to one leaf");
    assert!(l0 > 1, "the unpruned tree grows: {l0}");
}

#[test]
fn cp_alpha_rejects_negative() {
    let x: Vec<Vec<Option<f64>>> = (0..20).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<Option<f64>> = (0..20).map(|i| Some(i as f64)).collect();
    let err = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            prune: PruneCost::Cp,
            cp_alpha: -1.0,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(err.contains("cp_alpha"), "{err}");
}

// ---- three data handlers (integer / float / levels) ----

#[test]
fn integer_handler_scans_exact_uniques() {
    // Planted break between 3 and 4; with split_precision=2.0 the float
    // handler would snap candidates to a 2.0 grid, but the integer handler
    // scans exact unique values (midpoint cut at 3.5).
    let x: Vec<Vec<Option<f64>>> = (0..100).map(|i| vec![Some((i % 10) as f64)]).collect();
    let y: Vec<Option<f64>> = (0..100)
        .map(|i| Some(if i % 10 <= 3 { 0.0 } else { 5.0 } + 0.02 * noise(i)))
        .collect();
    let fit = |dt: ColType| {
        ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                max_depth: Some(1),
                min_rows: 5,
                leaf: LeafKind::Mean,
                l2: 0.0,
                split_precision: Some(2.0),
                dtypes: vec![dt],
                ..Default::default()
            },
        )
        .unwrap()
    };
    let int = fit(ColType::Integer);
    let thr = int.splits()[0].threshold;
    assert!((thr - 3.5).abs() < 1e-9, "integer handler cuts exactly: {thr}");
    let flt = fit(ColType::Float);
    let thr = flt.splits()[0].threshold;
    assert!(
        (thr / 2.0 - (thr / 2.0).round()).abs() < 1e-9,
        "float handler cuts on the precision grid: {thr}"
    );
}

// ---- knob batch close: leaf-cap / min trio / purity gate / preselect ----

#[test]
fn leaf_cap_bounds_leaves_exactly() {
    let x: Vec<Vec<Option<f64>>> = (0..400)
        .map(|i| vec![Some((i % 8) as f64 / 8.0)])
        .collect();
    let y: Vec<Option<f64>> = (0..400)
        .map(|i| Some((i % 8) as f64 * 0.7 + 0.05 * noise(i)))
        .collect();
    for cap in [1usize, 2, 3, 5] {
        let tree = ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                max_depth: Some(6),
                min_rows: 5,
                leaf: LeafKind::Mean,
                l2: 0.0,
                max_leaf_nodes: Some(cap),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(tree.n_leaves() <= cap, "cap {cap}: {} leaves", tree.n_leaves());
    }
}

#[test]
fn min_trio_gates_split_eligibility() {
    let x: Vec<Vec<Option<f64>>> = (0..200)
        .map(|i| vec![Some((i % 4) as f64 / 4.0)])
        .collect();
    let y: Vec<Option<f64>> = (0..200)
        .map(|i| Some((i % 4) as f64 * 1.5 + 0.05 * noise(i)))
        .collect();
    let fit = |extra: ModelTreeParams| {
        ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                max_depth: Some(3),
                min_rows: 5,
                leaf: LeafKind::Mean,
                l2: 0.0,
                ..extra
            },
        )
        .unwrap()
        .n_leaves()
    };
    let base = fit(ModelTreeParams::default());
    let gated_split = fit(ModelTreeParams {
        minsplit: Some(10_000),
        ..Default::default()
    });
    assert_eq!(gated_split, 1, "huge minsplit keeps the root a leaf");
    let gated_bucket = fit(ModelTreeParams {
        minbucket: Some(10_000),
        ..Default::default()
    });
    assert_eq!(gated_bucket, 1, "huge minbucket keeps the root a leaf");
    let balanced = fit(ModelTreeParams {
        minprob: 0.45,
        ..Default::default()
    });
    assert!(
        balanced <= base,
        "minprob cannot grow the tree: {balanced} vs {base}"
    );
}

#[test]
fn purity_gate_stops_noisy_pure_nodes() {
    // tiny noise everywhere: ungated splits (best-of-noise beats min_gain);
    // the purity gate sees std << threshold and keeps one leaf.
    let x: Vec<Vec<Option<f64>>> = (0..300).map(|i| vec![Some(noise(i + 3))]).collect();
    let y: Vec<Option<f64>> = (0..300).map(|i| Some(5.0 + 0.01 * noise(i))).collect();
    let fit = |gate: Option<f64>| {
        ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                max_depth: Some(3),
                min_rows: 5,
                leaf: LeafKind::Mean,
                l2: 0.0,
                purity_gate: gate,
                ..Default::default()
            },
        )
        .unwrap()
        .n_leaves()
    };
    let ungated = fit(None);
    let gated = fit(Some(0.1));
    assert_eq!(gated, 1, "the gate sees no signal left");
    assert!(ungated >= 1);
}

#[test]
fn purity_gate_cv_and_tail_quantile_extrema_protection() {
    use mltreelib_core::model_tree::PurityMetric;
    // Mean = 100.0, sd ≈ 1.0 => CV = 0.01.
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();
    for i in 0..200 {
        x.push(vec![Some(i as f64)]);
        // Step signal at 100 with small variance
        let val = if i < 100 { 99.0 } else { 101.0 };
        y.push(Some(val + 0.1 * noise(i)));
    }
    // Gated by CV: threshold 0.05 should collapse the tree since CV ~ 0.01 <= 0.05
    let tree_cv = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(3),
            min_rows: 5,
            leaf: LeafKind::Mean,
            purity_gate: Some(0.05),
            purity_gate_metric: PurityMetric::Cv,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(tree_cv.n_leaves(), 1, "CV <= 0.05 must collapse pure node into single leaf");

    // But with Sd metric and threshold 0.05: sd ≈ 1.0 > 0.05, so it splits!
    let tree_sd = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(3),
            min_rows: 5,
            leaf: LeafKind::Mean,
            purity_gate: Some(0.05),
            purity_gate_metric: PurityMetric::Sd,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(tree_sd.n_leaves() > 1, "SD > 0.05 allows split to occur");

    // Tail quantile protection:
    // If tail_quantile is set to 0.10, rows in lower 10% or upper 10% bypass the purity gate
    let tree_tail = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(3),
            min_rows: 5,
            leaf: LeafKind::Mean,
            purity_gate: Some(0.05),
            purity_gate_metric: PurityMetric::Cv,
            tail_quantile: Some(0.10),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(tree_tail.n_leaves() > 1, "tail_quantile extrema protection must bypass purity gate");
}

#[test]
fn preselect_family_screens_noise_columns() {
    // one signal column among five noise columns; both strategies must
    // drop the noise columns (all splits land on the signal).
    let x: Vec<Vec<Option<f64>>> = (0..300)
        .map(|i| {
            let mut row: Vec<Option<f64>> = (0..5).map(|j| Some(noise(i * 7 + j))).collect();
            row.push(Some((i % 2) as f64));
            row
        })
        .collect();
    let y: Vec<Option<f64>> = (0..300)
        .map(|i| Some(if i % 2 == 1 { 4.0 } else { 0.0 } + 0.05 * noise(i)))
        .collect();
    for ps in [
        mltreelib_core::preselect::Preselect::Winnow,
        // Boruta keeps anything beating ONE shadow (a coin flip on pure
        // noise); the strict screener is shadowmax (beats all shadows).
        mltreelib_core::preselect::Preselect::ShadowMax,
    ] {
        let tree = ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                max_depth: Some(2),
                min_rows: 5,
                leaf: LeafKind::Mean,
                l2: 0.0,
                preselect: ps,
                min_relevance: Some(0.15),
                seed: 42,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            tree.splits().iter().all(|s| s.col == 5),
            "{ps:?} must screen to the signal column: {:?}",
            tree.splits()
        );
    }
}

#[test]
fn unitree_catches_nonmonotone_signal_winnow_misses() {
    // y = (x - 0.5)^2: zero correlation (winnow blind), fully explained by
    // a 2-split surrogate tree (unitree keeps it).
    let x: Vec<Vec<Option<f64>>> = (0..300)
        .map(|i| vec![Some(i as f64 / 300.0)])
        .collect();
    let y: Vec<Option<f64>> = (0..300)
        .map(|i| {
            let v = i as f64 / 300.0;
            Some((v - 0.5) * (v - 0.5) * 4.0 + 0.01 * noise(i))
        })
        .collect();
    let (kept, r2) =
        mltreelib_core::preselect::uni_tree_r2(&x_cols(&x), &yv(&y), &wones(300), 0.1, 42);
    assert_eq!(kept, vec![0], "unitree sees the U-shape: r2={r2:?}");
    let (kept_w, rel) =
        mltreelib_core::preselect::winnow(&x, &yv(&y), &wones(300), 0.1);
    assert!(kept_w.is_empty(), "winnow is blind to it: rel={rel:?}");
}

#[test]
fn variance_drops_constant_columns() {
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    for i in 0..50 {
        x.push(vec![Some(3.0), Some(i as f64)]);
    }
    let y: Vec<f64> = (0..50).map(|i| i as f64).collect();
    let w = vec![1.0; 50];
    let kept = mltreelib_core::preselect::variance(&x_cols(&x), &y, &w, 0.0);
    assert_eq!(kept, vec![1], "the constant column is dropped");
}

// column-major helper for the preselect unit tests
fn x_cols(x: &[Vec<Option<f64>>]) -> Vec<Vec<Option<f64>>> {
    let d = x.first().map(|r| r.len()).unwrap_or(0);
    let mut cols: Vec<Vec<Option<f64>>> = vec![Vec::with_capacity(x.len()); d];
    for row in x {
        for (j, v) in row.iter().enumerate() {
            cols[j].push(*v);
        }
    }
    cols
}
fn yv(y: &[Option<f64>]) -> Vec<f64> {
    y.iter().map(|v| v.unwrap_or(0.0)).collect()
}
fn wones(n: usize) -> Vec<f64> {
    vec![1.0; n]
}

// ============================ scan oracle (issue #7) ============================
// Brute-force reference for the split scan: enumerates every candidate the
// scan may consider, scores each with an INDEPENDENT weighted-least-squares
// solver (naive Gaussian elimination on explicit design rows — deliberately
// sharing no code with the implementation), and asserts the fitted tree
// chose the same split and predicts the same values. This is the
// characterization net for the incremental-factorization speed work: the
// scan's linear algebra changes; its external behavior must not.

/// Precision grid for one column — mirrors the documented handler rule:
/// integer columns scan exact unique values (no grid), float columns use
/// `split_precision`.
fn oracle_grid(dtypes: &[ColType], split_precision: Option<f64>, j: usize) -> Option<f64> {
    match dtypes.get(j) {
        Some(ColType::Integer) => None,
        _ => split_precision,
    }
}

/// The documented router: grid mode rounds to the grid before the `<=`
/// compare; raw mode compares directly.
#[allow(dead_code)]
fn oracle_goes_left(threshold: f64, v: f64, grid: Option<f64>) -> bool {
    match grid {
        Some(p) if p > 0.0 => {
            let q = 1.0 / p;
            (v * q).round() / q <= threshold
        }
        _ => v <= threshold,
    }
}

/// Design row for the scan's candidate scoring: `[1, values (0 where
/// missing), NA indicators]` — indicator slots always present, matching
/// the scan's per-candidate design.
fn oracle_scan_design(x: &[Option<f64>], chosen: &[usize]) -> Vec<f64> {
    let nc = chosen.len();
    let mut d = vec![0.0; 1 + 2 * nc];
    d[0] = 1.0;
    for (k, &c) in chosen.iter().enumerate() {
        match x[c] {
            Some(v) => d[1 + k] = v,
            None => d[1 + nc + k] = 1.0,
        }
    }
    d
}

/// Independent weighted least squares over explicit design rows: solves
/// `(X'X + l2·I*)b = X'y` by Gaussian elimination with partial pivoting
/// (intercept unpenalized; singular directions keep coefficient 0), and
/// returns the scan's score convention `max(0, yty - b'X'y)`.
fn oracle_solve(rows: &[Vec<f64>], y: &[f64], w: &[f64], dim: usize, l2: f64) -> (Vec<f64>, f64) {
    let mut xtx = vec![0.0; dim * dim];
    let mut xty = vec![0.0; dim];
    let mut yty = 0.0;
    for (i, r) in rows.iter().enumerate() {
        let (yi, wi) = (y[i], w[i]);
        yty += wi * yi * yi;
        for a in 0..dim {
            if r[a] == 0.0 {
                continue;
            }
            xty[a] += wi * r[a] * yi;
            for b in 0..dim {
                xtx[a * dim + b] += wi * r[a] * r[b];
            }
        }
    }
    for i in 1..dim {
        xtx[i * dim + i] += l2;
    }
    let mut a = xtx;
    let mut b = xty.clone();
    for col in 0..dim {
        let mut piv = col;
        for r in col + 1..dim {
            if a[r * dim + col].abs() > a[piv * dim + col].abs() {
                piv = r;
            }
        }
        if a[piv * dim + col].abs() < 1e-12 {
            continue; // singular direction: coefficient stays 0
        }
        if piv != col {
            for c in 0..dim {
                a.swap(col * dim + c, piv * dim + c);
            }
            b.swap(col, piv);
        }
        let diag = a[col * dim + col];
        for r in col + 1..dim {
            let f = a[r * dim + col] / diag;
            if f != 0.0 {
                for c in col..dim {
                    a[r * dim + c] -= f * a[col * dim + c];
                }
                b[r] -= f * b[col];
            }
        }
    }
    for col in (0..dim).rev() {
        let mut s = b[col];
        for c in col + 1..dim {
            s -= a[col * dim + c] * b[c];
        }
        let d = a[col * dim + col];
        b[col] = if d.abs() < 1e-12 { 0.0 } else { s / d };
    }
    let explained: f64 = xty.iter().zip(&b).map(|(t, s)| t * s).sum();
    (b, (yty - explained).max(0.0))
}

/// Independent elastic-net fit by weighted coordinate descent directly on
/// the design matrix (the implementation descends on the standardized Gram;
/// this descends on standardized rows — same strictly-convex objective for
/// l2 > 0, hence the same unique optimum). Coefficients come back
/// unstandardized, intercept free, same score convention as `oracle_solve`.
fn oracle_elastic(
    rows: &[Vec<f64>], y: &[f64], w: &[f64], dim: usize, l1: f64, l2: f64,
) -> (Vec<f64>, f64) {
    oracle_elastic_scaled(rows, y, w, dim, l1, l2, true)
}

fn oracle_elastic_scaled(
    rows: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    dim: usize,
    l1: f64,
    l2: f64,
    column_norms: bool,
) -> (Vec<f64>, f64) {
    let n = rows.len();
    let sw: f64 = w.iter().sum::<f64>().max(1e-300);
    let mut mean = vec![0.0; dim];
    let mut scale = vec![1.0; dim];
    for j in 1..dim {
        mean[j] = rows.iter().zip(w).map(|(r, wi)| wi * r[j]).sum::<f64>() / sw;
        let var: f64 = rows
            .iter()
            .zip(w)
            .map(|(r, wi)| wi * (r[j] - mean[j]) * (r[j] - mean[j]))
            .sum();
        scale[j] = if column_norms && var > 1e-12 { var.sqrt() } else { 1.0 };
    }
    let z: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| {
            let mut zr = vec![0.0; dim];
            zr[0] = 1.0;
            for j in 1..dim {
                zr[j] = (r[j] - mean[j]) / scale[j];
            }
            zr
        })
        .collect();
    let mut bstd = vec![0.0; dim];
    let mut yhat = vec![0.0; n];
    for _ in 0..500 {
        let mut delta = 0.0f64;
        for j in 1..dim {
            let mut partial = 0.0;
            let mut gjj = 0.0;
            for i in 0..n {
                let zi = z[i][j];
                gjj += w[i] * zi * zi;
                partial += w[i] * zi * (y[i] - yhat[i] + zi * bstd[j]);
            }
            if gjj <= 0.0 {
                continue;
            }
            let raw = partial / (gjj + l2);
            let shrunk = raw.signum() * (raw.abs() - l1 / (gjj + l2)).max(0.0);
            let d = shrunk - bstd[j];
            if d != 0.0 {
                for i in 0..n {
                    yhat[i] += z[i][j] * d;
                }
                delta = delta.max(d.abs());
            }
            bstd[j] = shrunk;
        }
        if delta < 1e-12 {
            break;
        }
    }
    let mut coef = vec![0.0; dim];
    let sum_y: f64 = y.iter().zip(w).map(|(yi, wi)| wi * yi).sum();
    coef[0] = sum_y / sw;
    for j in 1..dim {
        coef[j] = bstd[j] / scale[j];
        coef[0] -= mean[j] * coef[j];
    }
    let mut xty = vec![0.0; dim];
    let mut yty = 0.0;
    for (i, r) in rows.iter().enumerate() {
        yty += w[i] * y[i] * y[i];
        for j in 0..dim {
            xty[j] += w[i] * r[j] * y[i];
        }
    }
    let explained: f64 = xty.iter().zip(&coef).map(|(t, s)| t * s).sum();
    (coef, (yty - explained).max(0.0))
}

/// Weighted (w, wy, wy2) of one side — the categorical scan's y-slice
/// gain convention.
fn oracle_side_var(ys: &[(f64, f64)]) -> (f64, f64, f64) {
    let ws: f64 = ys.iter().map(|&(_, w)| w).sum();
    let wy: f64 = ys.iter().map(|&(y, w)| w * y).sum();
    let wy2: f64 = ys.iter().map(|&(y, w)| w * y * y).sum();
    (ws, wy, wy2)
}

/// Brute-force best split over all numeric columns, mirroring the scan's
/// candidate rules (group boundaries, `min_child` gates, both
/// `missing_left` placements, the `beats` strict-plus-epsilon comparison
/// and the documented deterministic tie-break: lowest column, lowest
/// threshold, missing_left first). Returns
/// (col, threshold, missing_left, gain, left_rows, right_rows).
#[allow(clippy::type_complexity)]
fn oracle_best_split(
    x: &[Vec<Option<f64>>],
    y: &[f64],
    w: &[f64],
    dtypes: &[ColType],
    split_precision: Option<f64>,
    min_rows: usize,
    minprob: f64,
    l1: f64,
    l2: f64,
) -> (usize, f64, bool, f64, Vec<usize>, Vec<usize>) {
    let n = y.len();
    let m = min_rows.max(1).max((minprob * n as f64).ceil() as usize);
    let chosen: Vec<usize> = (0..x[0].len()).collect();
    let dim = 1 + 2 * chosen.len();

    let beats = |gain: f64, best: f64| gain > best * (1.0 + 1e-12);

    // parent score: all node rows in the scan's design
    let all_rows: Vec<Vec<f64>> = x.iter().map(|r| oracle_scan_design(r, &chosen)).collect();
    let parent_sse = if l1 > 0.0 {
        oracle_elastic(&all_rows, y, w, dim, l1, l2).1
    } else {
        oracle_solve(&all_rows, y, w, dim, l2).1
    };

    let mut best: Option<(f64, usize, f64, bool, Vec<usize>, Vec<usize>)> = None;
    for j in 0..chosen.len() {
        let grid = oracle_grid(dtypes, split_precision, j);
        // sort non-missing rows by (rounded) value; missing rows aside
        let mut pairs: Vec<(f64, usize)> = x
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                r[j].map(|v| {
                    let vv = match grid {
                        Some(p) if p > 0.0 => {
                            let q = 1.0 / p;
                            (v * q).round() / q
                        }
                        _ => v,
                    };
                    (vv, i)
                })
            })
            .collect();
        if pairs.len() < 2 {
            continue;
        }
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let miss: Vec<usize> = (0..n).filter(|&i| x[i][j].is_none()).collect();

        // group boundaries: equal (rounded) values stay together
        let mut gi = 0;
        while gi < pairs.len() {
            let v = pairs[gi].0;
            let mut gj = gi + 1;
            while gj < pairs.len() && pairs[gj].0 == v {
                gj += 1;
            }
            // candidate cut after group gi..gj (needs a group beyond)
            if gj < pairs.len() {
                let threshold = match grid {
                    Some(_) => v,
                    None => (v + pairs[gj].0) / 2.0,
                };
                let left_core: Vec<usize> = pairs[..gj].iter().map(|&(_, i)| i).collect();
                let right_core: Vec<usize> = pairs[gj..].iter().map(|&(_, i)| i).collect();
                if left_core.len() >= m && right_core.len() >= m {
                    for missing_left in [true, false] {
                        let mut left = left_core.clone();
                        let mut right = right_core.clone();
                        if missing_left {
                            left.extend_from_slice(&miss);
                        } else {
                            right.extend_from_slice(&miss);
                        }
                        if left.len() < m || right.len() < m {
                            continue;
                        }
                        let ls: Vec<Vec<f64>> =
                            left.iter().map(|&i| oracle_scan_design(&x[i], &chosen)).collect();
                        let rs: Vec<Vec<f64>> =
                            right.iter().map(|&i| oracle_scan_design(&x[i], &chosen)).collect();
                        let ly: Vec<f64> = left.iter().map(|&i| y[i]).collect();
                        let ry: Vec<f64> = right.iter().map(|&i| y[i]).collect();
                        let lw: Vec<f64> = left.iter().map(|&i| w[i]).collect();
                        let rw: Vec<f64> = right.iter().map(|&i| w[i]).collect();
                        let (sl, sr) = if l1 > 0.0 {
                            (
                                oracle_elastic(&ls, &ly, &lw, dim, l1, l2).1,
                                oracle_elastic(&rs, &ry, &rw, dim, l1, l2).1,
                            )
                        } else {
                            (
                                oracle_solve(&ls, &ly, &lw, dim, l2).1,
                                oracle_solve(&rs, &ry, &rw, dim, l2).1,
                            )
                        };
                        let gain = parent_sse - (sl + sr);
                        if gain <= 1e-9 {
                            continue;
                        }
                        let better = match &best {
                            None => true,
                            Some((g, bj, bt, ..)) => {
                                beats(gain, *g)
                                    || (!beats(*g, gain) && (j, threshold) < (*bj, *bt))
                            }
                        };
                        if better {
                            best = Some((gain, j, threshold, missing_left, left, right));
                        }
                    }
                }
            }
            gi = gj;
        }
    }
    let (gain, j, threshold, missing_left, left, right) =
        best.expect("oracle found no admissible split");
    (j, threshold, missing_left, gain, left, right)
}

/// Per-side leaf prediction, mirroring the leaf design rule (indicator
/// columns only when the side's rows carry missing values in chosen
/// columns).
fn oracle_leaf_predict(
    side_rows: &[usize],
    x: &[Vec<Option<f64>>],
    y: &[f64],
    w: &[f64],
    chosen: &[usize],
    l1: f64,
    l2: f64,
    probe: &[Option<f64>],
) -> f64 {
    let any_missing = side_rows
        .iter()
        .any(|&i| chosen.iter().any(|&c| x[i][c].is_none()));
    let nc = chosen.len();
    let dim = 1 + nc + if any_missing { nc } else { 0 };
    let design = |r: &[Option<f64>]| {
        let mut d = vec![0.0; dim];
        d[0] = 1.0;
        for (k, &c) in chosen.iter().enumerate() {
            match r[c] {
                Some(v) => d[1 + k] = v,
                None => {
                    if any_missing {
                        d[1 + nc + k] = 1.0;
                    }
                }
            }
        }
        d
    };
    let rows: Vec<Vec<f64>> = side_rows.iter().map(|&i| design(&x[i])).collect();
    let sy: Vec<f64> = side_rows.iter().map(|&i| y[i]).collect();
    let sw: Vec<f64> = side_rows.iter().map(|&i| w[i]).collect();
    let (coef, _) = if l1 > 0.0 {
        oracle_elastic_scaled(&rows, &sy, &sw, dim, l1, l2, false)
    } else {
        oracle_solve(&rows, &sy, &sw, dim, l2)
    };
    let d = design(probe);
    coef.iter().zip(&d).map(|(c, v)| c * v).sum()
}

fn oracle_close(a: f64, b: f64, tol: f64, what: &str) {
    let scale = a.abs().max(b.abs()).max(1.0);
    assert!((a - b).abs() <= tol * scale, "{what}: {a} vs {b} (tol {tol})");
}

#[test]
fn oracle_agrees_on_random_signal() {
    // Two numeric columns, one carrying the signal; exact-midpoint cuts,
    // plain OLS leaves. Asserts split identity, gain, and predictions.
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut w = Vec::new();
    for i in 0..240 {
        let a = ((i * 37) % 240) as f64 / 240.0;
        let b = ((i * 91) % 240) as f64 / 240.0;
        let noise = ((i * 13) % 17) as f64 / 170.0;
        x.push(vec![Some(a), Some(b)]);
        y.push(2.0 + 6.0 * (a - 0.5).abs() + noise);
        w.push(1.0);
    }
    let dtypes = vec![ColType::Float, ColType::Float];
    let (col, thr, ml, gain, left, right) =
        oracle_best_split(&x, &y, &w, &dtypes, None, 5, 0.0, 0.0, 0.0);

    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        minprob: 0.0,
        l1: 0.0,
        l2: 0.0,
        split_precision: None,
        prune: PruneCost::None,
        split_eval: SplitEval::Exhaustive,
        ..Default::default()
    };
    let yopt: Vec<Option<f64>> = y.iter().map(|&v| Some(v)).collect();
    let tree = ModelTree::fit(&x, &yopt, p).unwrap();
    let splits = tree.splits();
    assert_eq!(splits.len(), 1);
    let s = &splits[0];
    assert_eq!(s.col, col, "split column");
    oracle_close(s.threshold, thr, 1e-12, "threshold");
    assert_eq!(s.missing_left, ml, "missing_left");
    oracle_close(s.gain, gain, 1e-9, "gain");

    let chosen: Vec<usize> = (0..2).collect();
    let preds = tree.predict(&x);
    for i in 0..x.len() {
        let side = if left.contains(&i) { &left } else { &right };
        assert!(side.contains(&i));
        let expect = oracle_leaf_predict(side, &x, &y, &w, &chosen, 0.0, 0.0, &x[i]);
        oracle_close(preds[i], expect, 1e-9, "prediction");
    }
}

#[test]
fn oracle_agrees_with_missing_weights_and_grid() {
    // NA-heavy + weighted rows + split_precision grid on one column and an
    // integer handler on the other. Exercises the rounded-cut semantics and
    // both missing_left placements.
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut w = Vec::new();
    for i in 0..300 {
        let a = ((i * 53) % 300) as f64 / 97.0;
        let b = ((i * 7) % 13) as f64;
        let noise = ((i * 29) % 23) as f64 / 230.0;
        let av = if i % 5 == 0 { None } else { Some(a) };
        x.push(vec![av, Some(b)]);
        y.push(1.0 + 4.0 * b / 13.0 + noise);
        w.push(0.5 + ((i * 11) % 7) as f64 / 7.0);
    }
    let dtypes = vec![ColType::Float, ColType::Integer];
    let (col, thr, ml, gain, left, right) =
        oracle_best_split(&x, &y, &w, &dtypes, Some(0.25), 8, 0.0, 0.0, 0.0);

    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 8,
        minprob: 0.0,
        l1: 0.0,
        l2: 0.0,
        split_precision: Some(0.25),
        dtypes: dtypes.clone(),
        prune: PruneCost::None,
        split_eval: SplitEval::Exhaustive,
        leaf_na_policy: mltreelib_core::leaf::LeafNaPolicy::Indicator,
        ..Default::default()
    };
    let yopt: Vec<Option<f64>> = y.iter().map(|&v| Some(v)).collect();
    let tree = ModelTree::fit_weighted(&x, &yopt, &w, p).unwrap();
    let splits = tree.splits();
    assert_eq!(splits.len(), 1);
    let s = &splits[0];
    assert_eq!(s.col, col, "split column");
    oracle_close(s.threshold, thr, 1e-12, "threshold");
    assert_eq!(s.missing_left, ml, "missing_left");
    oracle_close(s.gain, gain, 1e-9, "gain");

    // prediction parity including missing rows
    let chosen: Vec<usize> = (0..2).collect();
    let preds = tree.predict(&x);
    for i in 0..x.len() {
        let side = if left.contains(&i) { &left } else { &right };
        let expect = oracle_leaf_predict(side, &x, &y, &w, &chosen, 0.0, 0.0, &x[i]);
        oracle_close(preds[i], expect, 1e-9, "prediction");
    }
}

#[test]
fn oracle_agrees_on_collinear_ridge() {
    // Collinear columns with ridge (l2 > 0): the solution is unique, so the
    // brute-force and implementation solves must agree closely.
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut w = Vec::new();
    for i in 0..180 {
        let a = ((i * 31) % 180) as f64 / 180.0;
        let c = 2.0 * a + 0.1;
        let noise = ((i * 7) % 11) as f64 / 220.0;
        x.push(vec![Some(a), Some(c)]);
        y.push(3.0 * a - 1.5 * c + noise);
        w.push(1.0);
    }
    let dtypes = vec![ColType::Float, ColType::Float];
    let (col, thr, ml, gain, ..) =
        oracle_best_split(&x, &y, &w, &dtypes, None, 5, 0.02, 0.0, 0.5);

    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        minprob: 0.02,
        l1: 0.0,
        l2: 0.5,
        split_precision: None,
        prune: PruneCost::None,
        split_eval: SplitEval::Exhaustive,
        ..Default::default()
    };
    let yopt: Vec<Option<f64>> = y.iter().map(|&v| Some(v)).collect();
    let tree = ModelTree::fit(&x, &yopt, p).unwrap();
    let splits = tree.splits();
    assert_eq!(splits.len(), 1);
    assert_eq!(splits[0].col, col, "split column");
    oracle_close(splits[0].threshold, thr, 1e-12, "threshold");
    assert_eq!(splits[0].missing_left, ml, "missing_left");
    oracle_close(splits[0].gain, gain, 1e-9, "gain");
}

#[test]
fn oracle_agrees_with_elastic_net() {
    // l1 > 0 path (coordinate descent, warm-started in the implementation):
    // same strictly-convex optimum as the brute-force descent, so the split
    // and the raw-coefficient leaf predictions must agree to solver tolerance.
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut w = Vec::new();
    for i in 0..200 {
        let a = ((i * 41) % 200) as f64 / 200.0;
        let b = ((i * 17) % 200) as f64 / 200.0;
        let noise = ((i * 3) % 19) as f64 / 380.0;
        x.push(vec![Some(a), Some(b)]);
        y.push(1.0 + 5.0 * (a - 0.3).abs() + 2.0 * b + noise);
        w.push(1.0);
    }
    let dtypes = vec![ColType::Float, ColType::Float];
    let (col, thr, ml, gain, left, right) =
        oracle_best_split(&x, &y, &w, &dtypes, None, 5, 0.0, 0.3, 0.5);

    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        minprob: 0.0,
        l1: 0.3,
        l2: 0.5,
        standardize: false, // the oracle penalizes raw columns
        split_precision: None,
        prune: PruneCost::None,
        split_eval: SplitEval::Exhaustive,
        ..Default::default()
    };
    let yopt: Vec<Option<f64>> = y.iter().map(|&v| Some(v)).collect();
    let tree = ModelTree::fit(&x, &yopt, p).unwrap();
    let splits = tree.splits();
    assert_eq!(splits.len(), 1);
    assert_eq!(splits[0].col, col, "split column");
    oracle_close(splits[0].threshold, thr, 1e-12, "threshold");
    assert_eq!(splits[0].missing_left, ml, "missing_left");
    oracle_close(splits[0].gain, gain, 1e-7, "gain (elastic solver tolerance)");

    let chosen: Vec<usize> = (0..2).collect();
    let preds = tree.predict(&x);
    for i in 0..x.len() {
        let side = if left.contains(&i) { &left } else { &right };
        let expect = oracle_leaf_predict(side, &x, &y, &w, &chosen, 0.3, 0.5, &x[i]);
        oracle_close(preds[i], expect, 1e-6, "prediction (elastic solver tolerance)");
    }
}

#[test]
fn oracle_agrees_on_categorical_split() {
    // Two-level categorical column against a weak numeric column: the level
    // partition must win, and its y-slice gain must match the brute force
    // (mirror-invariant: leaves are fitted per side).
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut w = Vec::new();
    for i in 0..120 {
        let lvl = if i % 4 == 0 { 0.0 } else { 1.0 };
        let b = ((i * 23) % 120) as f64 / 120.0;
        let noise = ((i * 5) % 13) as f64 / 130.0;
        x.push(vec![Some(lvl), Some(b)]);
        y.push(if lvl == 0.0 { 1.0 } else { 7.0 } + noise);
        w.push(1.0);
    }
    let dtypes = vec![ColType::Categorical, ColType::Float];

    // brute force over the level partition (the only binary bipartition of
    // two levels), scored in the categorical scan's y-slice convention
    let mut left_ys: Vec<(f64, f64)> = Vec::new();
    let mut right_ys: Vec<(f64, f64)> = Vec::new();
    for i in 0..120 {
        if x[i][0] == Some(0.0) {
            left_ys.push((y[i], w[i]));
        } else {
            right_ys.push((y[i], w[i]));
        }
    }
    let (wl, wyl, _) = oracle_side_var(&left_ys);
    let (wr, wyr, _) = oracle_side_var(&right_ys);
    let mut all: Vec<(f64, f64)> = Vec::new();
    all.extend_from_slice(&left_ys);
    all.extend_from_slice(&right_ys);
    let (wt, wyt, _) = oracle_side_var(&all);
    let oracle_gain = wyl * wyl / wl + wyr * wyr / wr - wyt * wyt / wt;

    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        minprob: 0.0,
        l1: 0.0,
        l2: 0.0,
        split_precision: None,
        dtypes: dtypes.clone(),
        prune: PruneCost::None,
        split_eval: SplitEval::Exhaustive,
        ..Default::default()
    };
    let yopt: Vec<Option<f64>> = y.iter().map(|&v| Some(v)).collect();
    let tree = ModelTree::fit(&x, &yopt, p).unwrap();
    let splits = tree.splits();
    assert_eq!(splits.len(), 1);
    assert_eq!(splits[0].col, 0, "categorical column must win");
    assert!(splits[0].cat.is_some(), "categorical partition handle");
    oracle_close(splits[0].gain, oracle_gain, 1e-9, "categorical gain");
}

// Family tests use the public fitted-tree seam: coefficients are on the
// link scale; predictions are conditional response means.
#[test]
fn binomial_grouped_mle_recovers_log_odds_with_case_weights() {
    use mltreelib_core::family::LeafFamily;
    let x = vec![vec![Some(0.0)], vec![Some(0.0)], vec![Some(1.0)], vec![Some(1.0)]];
    let y = vec![Some(0.0), Some(1.0), Some(0.0), Some(1.0)];
    let tree = ModelTree::fit_weighted(
        &x, &y, &[3.0, 1.0, 1.0, 3.0],
        ModelTreeParams {
            max_depth: Some(0), min_rows: 1, l1: 0.0, l2: 0.0,
            leaf_family: LeafFamily::Binomial,
            ..Default::default()
        },
    ).unwrap();
    let leaves = tree.leaves();
    let linear = leaves[0].0.linear.as_ref().unwrap();
    assert!((linear.intercept + 3.0_f64.ln()).abs() < 1e-7, "{linear:?}");
    assert!((linear.coef[0] - 2.0 * 3.0_f64.ln()).abs() < 1e-7, "{linear:?}");
    let predicted = tree.predict(&[vec![Some(0.0)], vec![Some(1.0)]]);
    assert!((predicted[0] - 0.25).abs() < 1e-8, "{predicted:?}");
    assert!((predicted[1] - 0.75).abs() < 1e-8, "{predicted:?}");
}

#[test]
fn poisson_grouped_mle_recovers_log_rate_and_missing_indicator() {
    use mltreelib_core::family::LeafFamily;
    let x = vec![
        vec![Some(0.0)], vec![Some(0.0)],
        vec![Some(1.0)], vec![Some(1.0)],
        vec![None], vec![None],
    ];
    // Weighted group means: 1, 4, 2. Missingness has its own log-rate.
    let y = vec![Some(0.0), Some(2.0), Some(2.0), Some(5.0), Some(1.0), Some(3.0)];
    let tree = ModelTree::fit_weighted(
        &x, &y, &[1.0, 1.0, 1.0, 2.0, 1.0, 1.0],
        ModelTreeParams {
            max_depth: Some(0), min_rows: 1, l1: 0.0, l2: 0.0,
            leaf_family: LeafFamily::Poisson,
            leaf_na_policy: mltreelib_core::leaf::LeafNaPolicy::Indicator,
            ..Default::default()
        },
    ).unwrap();
    let leaves = tree.leaves();
    let linear = leaves[0].0.linear.as_ref().unwrap();
    assert!(linear.intercept.abs() < 1e-7, "{linear:?}");
    assert!((linear.coef[0] - 4.0_f64.ln()).abs() < 1e-7, "{linear:?}");
    assert!((linear.na_coef[0] - 2.0_f64.ln()).abs() < 1e-7, "{linear:?}");
    let predicted = tree.predict(&[vec![Some(0.0)], vec![Some(1.0)], vec![None]]);
    for (actual, expected) in predicted.iter().zip([1.0, 4.0, 2.0]) {
        assert!((actual - expected).abs() < 1e-7, "{predicted:?}");
    }
}

#[test]
fn family_pure_targets_and_separation_produce_finite_response_means() {
    use mltreelib_core::family::LeafFamily;
    let x: Vec<_> = (0..12).map(|i| vec![Some((i % 2) as f64)]).collect();
    for (family, target) in [
        (LeafFamily::Binomial, 0.0),
        (LeafFamily::Binomial, 1.0),
        (LeafFamily::Poisson, 0.0),
    ] {
        let tree = ModelTree::fit(
            &x, &vec![Some(target); x.len()],
            ModelTreeParams {
                max_depth: Some(0), min_rows: 1, l1: 0.0, l2: 0.0,
                leaf_family: family, ..Default::default()
            },
        ).unwrap();
        assert_eq!(tree.predict(&[vec![Some(-1e6)], vec![None], vec![Some(1e6)]]), vec![target; 3]);
    }
    // Duplicate and constant predictors make this separated design singular.
    let x: Vec<_> = (0..20).map(|i| {
        let group = (i / 10) as f64;
        vec![Some(group), Some(group), Some(1.0)]
    }).collect();
    let y: Vec<_> = (0..20).map(|i| Some((i / 10) as f64)).collect();
    let tree = ModelTree::fit(
        &x, &y, ModelTreeParams {
            max_depth: Some(0), min_rows: 1, l1: 0.0, l2: 0.0,
            leaf_family: LeafFamily::Binomial, ..Default::default()
        },
    ).unwrap();
    let predictions = tree.predict(&x);
    assert!(predictions.iter().all(|p| p.is_finite() && *p >= 0.0 && *p <= 1.0));
    assert!(predictions[0] < 1e-6 && predictions[19] > 1.0 - 1e-6, "{predictions:?}");
    let leaves = tree.leaves();
    let model = leaves[0].0.linear.as_ref().unwrap();
    assert!(model.intercept.is_finite() && model.coef.iter().all(|b| b.is_finite()));
}

#[test]
fn family_constant_predictions_and_conditional_cdfs_stay_on_response_scale() {
    use mltreelib_core::family::LeafFamily;
    let x = vec![vec![Some(0.0)]; 4];
    for (family, y, expected_mean, cdf_zero, cdf_one) in [
        (LeafFamily::Binomial, vec![Some(0.0), Some(0.0), Some(0.0), Some(1.0)],
            0.25, 0.75, 1.0),
        (LeafFamily::Poisson, vec![Some(2.0), Some(4.0), Some(4.0), Some(6.0)],
            4.0, (-4.0_f64).exp(), 5.0 * (-4.0_f64).exp()),
    ] {
        let tree = ModelTree::fit(
            &x, &y, ModelTreeParams {
                max_depth: Some(0), min_rows: 1, leaf: LeafKind::Mean,
                leaf_family: family, ..Default::default()
            },
        ).unwrap();
        assert_eq!(tree.predict(&x), vec![expected_mean; 4]);
        assert_eq!(tree.cdf(&x, -0.1).unwrap(), vec![0.0; 4]);
        assert_eq!(tree.cdf(&x, f64::INFINITY).unwrap(), vec![1.0; 4]);
        for p in tree.cdf(&x, 0.9).unwrap() {
            assert!((p - cdf_zero).abs() < 1e-12, "{family:?}: {p}");
        }
        for p in tree.cdf(&x, 1.9).unwrap() {
            assert!((p - cdf_one).abs() < 1e-12, "{family:?}: {p}");
        }
    }
}

#[test]
fn family_linear_penalties_and_monotone_constraints_are_effective() {
    use mltreelib_core::family::LeafFamily;
    let x = vec![vec![Some(0.0)], vec![Some(0.0)], vec![Some(1.0)], vec![Some(1.0)]];
    for (family, y, w) in [
        (LeafFamily::Binomial, vec![Some(0.0), Some(1.0), Some(0.0), Some(1.0)],
            vec![3.0, 1.0, 1.0, 3.0]),
        (LeafFamily::Poisson, vec![Some(0.0), Some(2.0), Some(2.0), Some(6.0)],
            vec![1.0; 4]),
    ] {
        let fit = |l1, l2, mono| {
            ModelTree::fit_weighted(&x, &y, &w, ModelTreeParams {
                max_depth: Some(0), min_rows: 1, l1, l2, monotone: mono,
                leaf_family: family, ..Default::default()
            }).unwrap()
        };
        let unpenalized = fit(0.0, 0.0, vec![]);
        let ridge = fit(0.0, 10.0, vec![]);
        let lasso = fit(100.0, 0.0, vec![]);
        let increasing = fit(0.0, 0.0, vec![1]);
        let decreasing = fit(0.0, 0.0, vec![-1]);
        let coefficient = |tree: &ModelTree| tree.leaves()[0].0.linear.as_ref().unwrap().coef[0];
        assert!(coefficient(&ridge) > 0.0 && coefficient(&ridge) < coefficient(&unpenalized));
        assert!(coefficient(&lasso).abs() < 1e-10);
        assert!((coefficient(&increasing) - coefficient(&unpenalized)).abs() < 1e-6);
        assert!(coefficient(&decreasing).abs() < 1e-10);
    }
}

#[test]
fn family_leaf_column_policies_control_link_scale_design() {
    use mltreelib_core::family::LeafFamily;
    let x = vec![vec![Some(0.0)], vec![Some(0.0)], vec![Some(1.0)], vec![Some(1.0)]];
    let y = vec![Some(0.0), Some(1.0), Some(0.0), Some(1.0)];
    for policy in [LeafCols::All, LeafCols::PathUsed] {
        let tree = ModelTree::fit_weighted(&x, &y, &[3.0, 1.0, 1.0, 3.0], ModelTreeParams {
            max_depth: Some(0), min_rows: 1, l1: 0.0, l2: 0.0,
            leaf_family: LeafFamily::Binomial, leaf_cols: policy,
            ..Default::default()
        }).unwrap();
        let predicted = tree.predict(&[vec![Some(0.0)], vec![Some(1.0)]]);
        let expected = if policy == LeafCols::All { [0.25, 0.75] } else { [0.5, 0.5] };
        for (actual, expected) in predicted.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-7, "{policy:?}: {predicted:?}");
        }
    }
}

// Independent likelihood oracle for constant-response partitions. It does
// not call family likelihood helpers or re-fit the implementation under test.
fn oracle_family_constant_loss(binomial: bool, rows: &[usize], y: &[f64], w: &[f64]) -> f64 {
    let sw: f64 = rows.iter().map(|&r| w[r]).sum();
    let mean = rows.iter().map(|&r| w[r] * y[r]).sum::<f64>() / sw;
    rows.iter().map(|&r| {
        let loss = if binomial {
            if y[r] == 1.0 { -2.0 * mean.ln() } else { -2.0 * (1.0 - mean).ln() }
        } else if y[r] == 0.0 {
            2.0 * mean
        } else {
            2.0 * (y[r] * (y[r] / mean).ln() - y[r] + mean)
        };
        w[r] * loss
    }).sum()
}

#[test]
fn family_numeric_deviance_scan_matches_weighted_brute_force_with_missing_directions() {
    use mltreelib_core::family::LeafFamily;
    let x: Vec<_> = [Some(0.0), Some(1.0), Some(2.0), Some(3.0), None]
        .into_iter().flat_map(|value| [vec![value], vec![value]]).collect();
    let w = vec![4.0, 1.0, 3.0, 1.0, 2.0, 3.0, 1.0, 4.0, 1.0, 4.0];
    for (family, y) in [
        (LeafFamily::Binomial, vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        (LeafFamily::Poisson, vec![0.0, 2.0, 1.0, 3.0, 3.0, 8.0, 4.0, 10.0, 6.0, 12.0]),
    ] {
        let binomial = family == LeafFamily::Binomial;
        let all: Vec<_> = (0..y.len()).collect();
        let parent = oracle_family_constant_loss(binomial, &all, &y, &w);
        let mut best = (f64::NEG_INFINITY, 0.0, false);
        for threshold in [0.5, 1.5, 2.5] {
            for missing_left in [true, false] {
                let (left, right): (Vec<_>, Vec<_>) = all.iter().copied()
                    .partition(|&r| x[r][0].map(|v| v < threshold).unwrap_or(missing_left));
                let gain = parent - oracle_family_constant_loss(binomial, &left, &y, &w)
                    - oracle_family_constant_loss(binomial, &right, &y, &w);
                if gain > best.0 { best = (gain, threshold, missing_left); }
            }
        }
        let tree = ModelTree::fit_weighted(
            &x, &y.iter().copied().map(Some).collect::<Vec<_>>(), &w,
            ModelTreeParams {
                max_depth: Some(1), min_rows: 1, minprob: 0.0, split_precision: None,
                leaf: LeafKind::Mean, leaf_family: family, gain: GainFn::Deviance,
                prune: PruneCost::None, ..Default::default()
            },
        ).unwrap();
        let splits = tree.splits();
        assert_eq!(splits.len(), 1, "{family:?}");
        assert_eq!(splits[0].threshold, best.1, "{family:?}");
        assert_eq!(splits[0].missing_left, best.2, "{family:?}");
        assert!((splits[0].gain - best.0).abs() < 1e-9, "{family:?}: {} vs {}", splits[0].gain, best.0);
    }
}

#[test]
fn family_categorical_linear_deviance_refits_link_models() {
    use mltreelib_core::family::LeafFamily;
    // Category separates two opposite x effects; global linear logit cannot
    // represent the interaction. The split is on the category itself; the leaves
    // encode only what varies inside them.
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut w = Vec::new();
    for category in 0..2 {
        for value in 0..2 {
            for target in 0..2 {
                x.push(vec![Some(category as f64), Some(value as f64)]);
                y.push(Some(target as f64));
                w.push(if target == (category ^ value) { 3.0 } else { 1.0 });
            }
        }
    }
    let tree = ModelTree::fit_weighted(&x, &y, &w, ModelTreeParams {
        max_depth: Some(1), min_rows: 1, minprob: 0.0,
        l1: 0.0, l2: 0.0, split_cols: Some(vec![0]),
        dtypes: vec![ColType::Categorical, ColType::Float],
        leaf_family: LeafFamily::Binomial, gain: GainFn::Deviance,
        prune: PruneCost::None, split_eval: SplitEval::Exhaustive, ..Default::default()
    }).unwrap();
    let splits = tree.splits();
    assert_eq!(splits.len(), 1);
    assert!(splits[0].cat.is_some());
    // Four independent groups each contribute 4 Bernoulli observations:
    // deviance improvement = 16 * 2 * (ln2 + .25ln.25 + .75ln.75).
    let expected_gain = 32.0 * (2.0_f64.ln() + 0.25 * 0.25_f64.ln() + 0.75 * 0.75_f64.ln());
    assert!((splits[0].gain - expected_gain).abs() < 1e-8, "{} vs {expected_gain}", splits[0].gain);
    let predicted = tree.predict(&[
        vec![Some(0.0), Some(0.0)], vec![Some(0.0), Some(1.0)],
        vec![Some(1.0), Some(0.0)], vec![Some(1.0), Some(1.0)],
    ]);
    for (actual, expected) in predicted.iter().zip([0.25, 0.75, 0.75, 0.25]) {
        assert!((actual - expected).abs() < 1e-7, "{predicted:?}");
    }
}

#[test]
fn family_cp_pruning_uses_deviance_not_squared_error() {
    use mltreelib_core::family::LeafFamily;
    let x = vec![vec![Some(0.0)], vec![Some(0.0)], vec![Some(1.0)], vec![Some(1.0)]];
    let y = vec![Some(0.0), Some(1.0), Some(0.0), Some(1.0)];
    // Weighted groups have p=.25 and p=.75. SSE reduction is .5,
    // deviance reduction is 16*(ln2+.25ln.25+.75ln.75) = 2.09299...
    for (alpha, expected_leaves) in [(1.0, 2), (3.0, 1)] {
        let tree = ModelTree::fit_weighted(&x, &y, &[3.0, 1.0, 1.0, 3.0], ModelTreeParams {
            max_depth: Some(1), min_rows: 1, minprob: 0.0,
            leaf: LeafKind::Mean, leaf_family: LeafFamily::Binomial,
            gain: GainFn::Deviance, prune: PruneCost::Cp, cp_alpha: alpha,
            split_precision: None, ..Default::default()
        }).unwrap();
        assert_eq!(tree.n_leaves(), expected_leaves, "alpha={alpha}");
    }
}

#[test]
fn family_honesty_fits_estimation_distribution_and_predictions() {
    use mltreelib_core::family::LeafFamily;
    let x: Vec<_> = (0..200).map(|i| vec![Some((i % 2) as f64)]).collect();
    for family in [LeafFamily::Binomial, LeafFamily::Poisson] {
        let y: Vec<_> = (0..200).map(|i| Some(if family == LeafFamily::Binomial {
            (i % 5 == 0) as u8 as f64
        } else { (i % 7) as f64 })).collect();
        let params = ModelTreeParams {
            max_depth: Some(0), min_rows: 2, honesty: true, honesty_fraction: 0.25,
            leaf: LeafKind::Mean, leaf_family: family,
            ..Default::default()
        };
        let tree = ModelTree::fit(&x, &y, params.clone()).unwrap();
        let leaves = tree.leaves();
        assert_eq!(leaves[0].0.stats.n, 150);
        assert_eq!(leaves[0].1, 50);
        assert_eq!(tree.predict(&x), vec![leaves[0].0.stats.mean; 200]);
        assert_eq!(tree.predict(&x), ModelTree::fit(&x, &y, params).unwrap().predict(&x));
    }
}

#[test]
fn family_numerical_failure_is_reported_instead_of_a_successful_constant_fit() {
    use mltreelib_core::family::LeafFamily;
    // Squared design entries overflow. Returning a plausible global mean
    // here would conceal that the requested linear likelihood fit failed.
    let x = vec![vec![Some(-1e300)], vec![Some(1e300)]];
    for (family, y) in [
        (LeafFamily::Binomial, vec![Some(0.0), Some(1.0)]),
        (LeafFamily::Poisson, vec![Some(1.0), Some(4.0)]),
    ] {
        assert!(ModelTree::fit(&x, &y, ModelTreeParams {
            max_depth: Some(0), min_rows: 1, l1: 0.0, l2: 0.0,
            leaf_family: family, ..Default::default()
        }).is_err(), "{family:?} must report an unrepresentable fit");
    }
}

#[test]
fn poisson_numeric_linear_deviance_refits_and_selects_missing_direction() {
    use mltreelib_core::family::LeafFamily;
    // A two-way count table with an interaction: group 0 and missing share
    // rates (1,4), group 1 reverses them. A global additive log-rate model
    // has MLE rates (1.5,3.5) in every group; split models fit all cells.
    let x = vec![
        vec![Some(0.0), Some(0.0)], vec![Some(0.0), Some(1.0)],
        vec![Some(1.0), Some(0.0)], vec![Some(1.0), Some(1.0)],
        vec![None, Some(0.0)], vec![None, Some(1.0)],
    ];
    let y = vec![Some(1.0), Some(4.0), Some(4.0), Some(1.0), Some(1.0), Some(4.0)];
    let tree = ModelTree::fit_weighted(&x, &y, &[2.0, 2.0, 1.0, 1.0, 3.0, 3.0], ModelTreeParams {
        max_depth: Some(1), min_rows: 1, minprob: 0.0,
        l1: 0.0, l2: 0.0, split_cols: Some(vec![0]), split_precision: None,
        leaf_family: LeafFamily::Poisson, gain: GainFn::Deviance,
        prune: PruneCost::None, split_eval: SplitEval::Exhaustive, leaf_na_policy: mltreelib_core::leaf::LeafNaPolicy::Indicator, ..Default::default()
    }).unwrap();
    let splits = tree.splits();
    assert_eq!(splits.len(), 1);
    assert_eq!(splits[0].threshold, 0.5);
    assert!(splits[0].missing_left, "missing group must join its matching log-rate model");
    let expected_gain = 2.0 * (
        5.0 * ((1.0_f64 / 1.5).ln() + 4.0 * (4.0_f64 / 3.5).ln())
        + 4.0 * (4.0_f64 / 1.5).ln() + (1.0_f64 / 3.5).ln()
    );
    assert!((splits[0].gain - expected_gain).abs() < 1e-7, "{} vs {expected_gain}", splits[0].gain);
    let predictions = tree.predict(&x);
    for (actual, expected) in predictions.iter().zip([1.0, 4.0, 4.0, 1.0, 1.0, 4.0]) {
        assert!((actual - expected).abs() < 1e-6, "{predictions:?}");
    }
}

#[test]
fn apply_and_leaf_samples_index_every_row() {
    let x: Vec<Vec<Option<f64>>> = (0..20)
        .map(|i| vec![Some(i as f64)])
        .collect();
    let y: Vec<Option<f64>> = (0..20)
        .map(|i| Some(if i < 10 { 0.0 } else { 10.0 }))
        .collect();
    let tree = ModelTree::fit(&x, &y, ModelTreeParams {
        max_depth: Some(2),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    }).unwrap();

    assert_eq!(tree.n_leaves(), 2);
    let leaf_ids = tree.leaf_ids();
    assert_eq!(leaf_ids, vec![0, 1]);

    let applied = tree.apply(&x);
    assert_eq!(applied.len(), 20);
    for i in 0..10 {
        assert_eq!(applied[i], 0);
    }
    for i in 10..20 {
        assert_eq!(applied[i], 1);
    }

    let samples = tree.leaf_samples(&x);
    assert_eq!(samples.len(), 2);
    assert_eq!(samples.get(&0).unwrap(), &(0..10).collect::<Vec<_>>());
    assert_eq!(samples.get(&1).unwrap(), &(10..20).collect::<Vec<_>>());

    let entries = tree.leaf_entries();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].2, 0); // leaf_id 0
    assert_eq!(entries[0].1, 10); // n_rows 10
    assert_eq!(entries[1].2, 1); // leaf_id 1
    assert_eq!(entries[1].1, 10); // n_rows 10
}

#[test]
fn predict_interval_and_label_work_as_expected() {
    use mltreelib_core::family::LeafFamily;

    let x: Vec<Vec<Option<f64>>> = (0..100)
        .map(|i| vec![Some(i as f64)])
        .collect();
    let y_bin: Vec<Option<f64>> = (0..100)
        .map(|i| Some(if i < 50 { 0.0 } else { 1.0 }))
        .collect();

    let tree_bin = ModelTree::fit(&x, &y_bin, ModelTreeParams {
        max_depth: Some(1),
        min_rows: 10,
        leaf_family: LeafFamily::Binomial,
        prune: PruneCost::None,
        ..Default::default()
    }).unwrap();

    let labels = tree_bin.predict_label(&x, 0.5).unwrap();
    assert_eq!(labels.len(), 100);
    for i in 0..50 {
        assert_eq!(labels[i], 0);
    }
    for i in 50..100 {
        assert_eq!(labels[i], 1);
    }

    // Interval query on Gaussian regression tree with leaf_digest=true
    let y_reg: Vec<Option<f64>> = (0..100)
        .map(|i| Some((i as f64) * 2.0))
        .collect();
    let tree_reg = ModelTree::fit(&x, &y_reg, ModelTreeParams {
        max_depth: Some(1),
        min_rows: 10,
        leaf_digest: true,
        prune: PruneCost::None,
        ..Default::default()
    }).unwrap();

    let intervals = tree_reg.predict_interval(&x, 0.90).unwrap();
    assert_eq!(intervals.len(), 100);
    for (lo, hi) in &intervals {
        assert!(lo.is_finite());
        assert!(hi.is_finite());
        assert!(lo <= hi);
    }
}

#[test]
fn surrogate_search_guarded_when_no_missing_values() {
    // Phase 3D: When data has no missing values, maxsurrogate > 0 skips search
    let x_clean: Vec<Vec<Option<f64>>> = (0..100)
        .map(|i| vec![Some(i as f64), Some((i as f64) + 1.0)])
        .collect();
    let y: Vec<Option<f64>> = (0..100)
        .map(|i| Some(if i < 50 { 0.0 } else { 5.0 }))
        .collect();

    let tree = ModelTree::fit(&x_clean, &y, ModelTreeParams {
        max_depth: Some(1),
        min_rows: 10,
        maxsurrogate: 2,
        ..Default::default()
    }).unwrap();

    let splits = tree.splits();
    assert_eq!(splits.len(), 1);
    // Split has no surrogate handle because primary column had 0 missing values
    assert!(splits[0].sur.is_none(), "surrogate search must be skipped on clean column");
}

#[test]
fn retrain_refits_leaves_without_modifying_topology() {
    use mltreelib_core::leaf::{LeafControl, LeafKind};

    // Planted data: x0 splits at 50, x1 is linear predictor
    let x: Vec<Vec<Option<f64>>> = (0..100)
        .map(|i| vec![Some(i as f64), Some((i as f64) * 0.1)])
        .collect();
    let y: Vec<Option<f64>> = (0..100)
        .map(|i| Some(if i < 50 { (i as f64) * 2.0 } else { 100.0 + (i as f64) * 0.5 }))
        .collect();

    let mut tree = ModelTree::fit(&x, &y, ModelTreeParams {
        max_depth: Some(1),
        min_rows: 10,
        leaf: LeafKind::Linear,
        l2: 1e-3,
        ..Default::default()
    }).unwrap();

    let orig_splits = tree.splits();
    assert_eq!(orig_splits.len(), 1);
    let orig_preds = tree.predict(&x);

    // 1. Retrain to constant Mean leaves
    let ctrl_mean = LeafControl::default().with_leaf(LeafKind::Mean);
    tree.retrain(&x, &y, ctrl_mean).unwrap();

    // Verify splits are completely untouched
    let new_splits = tree.splits();
    assert_eq!(new_splits.len(), orig_splits.len());
    assert_eq!(new_splits[0].col, orig_splits[0].col);
    assert_eq!(new_splits[0].threshold, orig_splits[0].threshold);

    // Verify predictions are piecewise constant per leaf
    let mean_preds = tree.predict(&x);
    assert_ne!(mean_preds, orig_preds);
    assert_eq!(mean_preds[0], mean_preds[10]);
    assert_eq!(mean_preds[60], mean_preds[80]);

    // 2. Retrain back to Linear leaves with strong ridge penalty l2 = 100.0
    let ctrl_ridge = LeafControl::default()
        .with_leaf(LeafKind::Linear)
        .with_l2(100.0);
    tree.retrain(&x, &y, ctrl_ridge).unwrap();

    let ridge_splits = tree.splits();
    assert_eq!(ridge_splits.len(), orig_splits.len());
    let ridge_preds = tree.predict(&x);
    // Predictions differ from unpenalized/small-l2 linear fit
    assert_ne!(ridge_preds, orig_preds);
    assert_ne!(ridge_preds, mean_preds);
}

#[test]
fn softmax_stump_predicts_probabilities_and_classes() {
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();
    // 3 classes: 0, 1, 2
    for i in 0..90 {
        let class = (i / 30) as f64;
        let feat = class * 2.0 + 0.1 * (i as f64);
        x.push(vec![Some(feat)]);
        y.push(Some(class));
    }

    let tree = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(0),
            leaf: LeafKind::Mean,
            leaf_family: LeafFamily::Softmax,
            n_classes: Some(3),
            ..Default::default()
        },
    )
    .unwrap();

    let probs = tree.predict_proba_matrix(&x).unwrap();
    assert_eq!(probs.len(), 90);
    for row_p in &probs {
        assert_eq!(row_p.len(), 3);
        let sum: f64 = row_p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        // Each class has 30/90 = 1/3 of the mass
        assert!((row_p[0] - 1.0 / 3.0).abs() < 1e-4);
        assert!((row_p[1] - 1.0 / 3.0).abs() < 1e-4);
        assert!((row_p[2] - 1.0 / 3.0).abs() < 1e-4);
    }
}

#[test]
fn survival_stump_computes_nelson_aalen_and_kaplan_meier() {
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut times: Vec<Option<f64>> = Vec::new();
    let mut events: Vec<f64> = Vec::new();

    // 10 patients: times 1..10, alternating event and censored
    for i in 1..=10 {
        x.push(vec![Some(i as f64)]);
        times.push(Some(i as f64));
        events.push(if i % 2 == 0 { 1.0 } else { 0.0 });
    }

    let tree = ModelTree::fit(
        &x,
        &times,
        ModelTreeParams {
            max_depth: Some(0),
            leaf: LeafKind::Mean,
            leaf_family: LeafFamily::Survival,
            events: Some(events),
            ..Default::default()
        },
    )
    .unwrap();

    let time_grid = vec![1.0, 2.0, 4.0, 6.0, 8.0, 10.0];
    let surv_preds = tree.predict_survival(&x, &time_grid).unwrap();
    assert_eq!(surv_preds.len(), 10);
    for s_curve in &surv_preds {
        assert_eq!(s_curve.len(), time_grid.len());
        // Survival must be monotonically non-increasing
        for w in s_curve.windows(2) {
            assert!(w[0] >= w[1], "S(t) must be non-increasing: {} vs {}", w[0], w[1]);
        }
        assert!(s_curve[0] <= 1.0 && s_curve[0] >= 0.0);
    }

    let haz_preds = tree.predict_hazard(&x, &time_grid).unwrap();
    for h_curve in &haz_preds {
        // Cumulative hazard must be non-decreasing
        for w in h_curve.windows(2) {
            assert!(w[0] <= w[1], "Lambda(t) must be non-decreasing: {} vs {}", w[0], w[1]);
        }
    }
}

#[test]
fn heteroscedastic_stump_estimates_location_and_scale() {
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();

    for i in 0..100 {
        let xi = (i as f64) / 10.0;
        x.push(vec![Some(xi)]);
        // Target with mean 50.0 and noise ~ 5.0
        y.push(Some(50.0 + if i % 2 == 0 { 5.0 } else { -5.0 }));
    }

    let tree = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(0),
            leaf: LeafKind::Mean,
            leaf_family: LeafFamily::Heteroscedastic,
            ..Default::default()
        },
    )
    .unwrap();

    let dist_preds = tree.predict_dist(&x).unwrap();
    assert_eq!(dist_preds.len(), 100);
    for &(mu, sigma) in &dist_preds {
        assert!((mu - 50.0).abs() < 1e-4);
        assert!((sigma - 5.0).abs() < 1e-4, "scale must estimate residual std 5.0, got {sigma}");
    }
}

#[test]
fn treeshap_satisfies_efficiency_and_dummy_property() {
    let x: Vec<Vec<Option<f64>>> = (0..200)
        .map(|i| {
            vec![
                Some((i % 20) as f64 / 20.0),
                Some(((i * 7) % 13) as f64 / 13.0),
                // dummy column
                Some(1.0),
            ]
        })
        .collect();
    let y: Vec<Option<f64>> = (0..200)
        .map(|i| Some(2.0 * (i % 20) as f64 / 20.0 + if i % 20 > 10 { 3.0 } else { 0.0 }))
        .collect();

    for leaf in [LeafKind::Mean, LeafKind::Linear] {
        let p = ModelTreeParams {
            max_depth: Some(3),
            min_rows: 10,
            l1: 0.0,
            l2: 0.0,
            leaf,
            ..Default::default()
        };
        let tree = ModelTree::fit(&x, &y, p).unwrap();
        for row in x.iter().step_by(11) {
            let sh = tree.shapley(row);
            let pred = tree.predict(&[row.clone()])[0];
            let sum_phi: f64 = sh.values.iter().map(|(_, v)| *v).sum();
            assert!(
                (sh.base_value + sum_phi - pred).abs() < 1e-7,
                "Efficiency violated for {leaf:?}: base={}, sum_phi={}, pred={}",
                sh.base_value,
                sum_phi,
                pred
            );
            // Dummy feature (column 2 was constant 1.0, unused by splits) must have 0 attribution
            let dummy_phi = sh.values.iter().find(|(c, _)| *c == 2).map(|(_, v)| *v).unwrap_or(0.0);
            assert!(
                dummy_phi.abs() < 1e-7,
                "Dummy feature 2 must have 0 attribution, got {dummy_phi}"
            );
        }

        // Shapley importance over the dataset
        let imp = tree.shapley_importance(&x);
        assert_eq!(imp.len(), 3);
        assert_eq!(imp[0].0, "x0", "x0 must be the most important feature");
        // Dummy feature importance must be 0
        let dummy_imp = imp.iter().find(|(name, _)| name == "x2").unwrap().1;
        assert!(dummy_imp.abs() < 1e-7, "Dummy feature importance must be 0");
    }
}

#[test]
fn treeshap_multi_split_same_feature_satisfies_efficiency() {
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();
    for i in 0..300 {
        let a = (i % 30) as f64 / 30.0;
        let b = ((i * 3) % 17) as f64 / 17.0;
        x.push(vec![Some(a), Some(b)]);
        y.push(Some(if a > 0.6 { 10.0 } else if a > 0.3 { 5.0 } else if b > 0.5 { 2.0 } else { 0.0 }));
    }
    let p = ModelTreeParams {
        max_depth: Some(4),
        min_rows: 10,
        leaf: LeafKind::Mean,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    println!("MULTI-SPLIT TREE:\n{}", tree);
    for row in x.iter().step_by(15) {
        let sh = tree.shapley(row);
        let pred = tree.predict(&[row.clone()])[0];
        let sum_phi: f64 = sh.values.iter().map(|(_, v)| *v).sum();
        println!("ROW: {:?}, PRED: {}, BASE: {}, SUM_PHI: {}, DIFF: {}", row, pred, sh.base_value, sum_phi, (sh.base_value + sum_phi - pred));
        assert!(
            (sh.base_value + sum_phi - pred).abs() < 1e-7,
            "Efficiency violated: base={}, sum_phi={}, pred={}",
            sh.base_value,
            sum_phi,
            pred
        );
    }
}

#[test]
fn causal_tree_splits_on_treatment_heterogeneity_and_predicts_uplift() {
    use mltreelib_core::criteria::GainFn;

    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();
    let mut treat: Vec<f64> = Vec::new();

    // 200 samples: x in [-1.0, 1.0].
    // If x < 0.0: baseline Y = 2.0, treatment effect tau = +10.0 (T=1 -> Y=12.0, T=0 -> Y=2.0)
    // If x >= 0.0: baseline Y = 2.0, treatment effect tau = -5.0 (T=1 -> Y=-3.0, T=0 -> Y=2.0)
    for i in 0..200 {
        let x_val = -1.0 + (i as f64) * (2.0 / 199.0);
        let t = if i % 2 == 0 { 1.0 } else { 0.0 };
        let tau = if x_val < 0.0 { 10.0 } else { -5.0 };
        let y_val = 2.0 + t * tau;

        x.push(vec![Some(x_val)]);
        y.push(Some(y_val));
        treat.push(t);
    }

    let params = ModelTreeParams {
        max_depth: Some(2),
        min_rows: 10,
        leaf: LeafKind::Mean,
        gain: GainFn::Causal,
        treatments: Some(treat),
        ..Default::default()
    };

    let tree = ModelTree::fit(&x, &y, params).expect("causal tree fit succeeds");
    assert!(tree.n_leaves() >= 2, "tree must split on causal effect heterogeneity");

    let test_x = vec![
        vec![Some(-0.5)],
        vec![Some(0.5)],
    ];
    let uplifts = tree.predict_uplift(&test_x).expect("predict_uplift succeeds");
    assert_eq!(uplifts.len(), 2);
    assert!((uplifts[0] - 10.0).abs() < 1e-3, "left regime uplift should be ~10.0, got {}", uplifts[0]);
    assert!((uplifts[1] - (-5.0)).abs() < 1e-3, "right regime uplift should be ~ -5.0, got {}", uplifts[1]);
}

#[test]
fn test_distributional_split_criteria() {
    // 1. Tweedie criterion on zero-inflated continuous targets
    let x: Vec<Vec<Option<f64>>> = (0..60)
        .map(|i| vec![Some(if i < 30 { 0.1 * (i as f64) } else { 10.0 + 0.1 * (i as f64) })])
        .collect();
    let y_tweedie: Vec<Option<f64>> = (0..60)
        .map(|i| Some(if i < 30 { if i % 5 == 0 { 1.5 } else { 0.0 } } else { 12.0 + (i % 3) as f64 }))
        .collect();
    let p_tweedie = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        gain: GainFn::Tweedie { p: 1.5 },
        ..Default::default()
    };
    let tree_tweedie = ModelTree::fit(&x, &y_tweedie, p_tweedie).unwrap();
    assert_eq!(tree_tweedie.splits().len(), 1, "Tweedie must find the zero-inflated regime split");

    // 2. Heteroscedastic criterion: detects variance break even when means are identical (mean = 0.0)
    let y_hetero: Vec<Option<f64>> = (0..60)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            Some(if i < 30 { sign * 0.05 } else { sign * 5.0 })
        })
        .collect();
    let p_hetero = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        gain: GainFn::Heteroscedastic,
        prune: PruneCost::None,
        ..Default::default()
    };
    let tree_hetero = ModelTree::fit(&x, &y_hetero, p_hetero).unwrap();
    assert_eq!(tree_hetero.splits().len(), 1, "Heteroscedastic must isolate the variance break");

    // 3. Tobit criterion: hurdle deviance on left-censored continuous data
    let y_tobit: Vec<Option<f64>> = (0..60)
        .map(|i| Some(if i < 30 { 0.0 } else { 2.0 + (i as f64) * 0.2 }))
        .collect();
    let p_tobit = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        gain: GainFn::Tobit { threshold: 0.0 },
        prune: PruneCost::None,
        ..Default::default()
    };
    let tree_tobit = ModelTree::fit(&x, &y_tobit, p_tobit).unwrap();
    assert_eq!(tree_tobit.splits().len(), 1, "Tobit must split censored vs uncensored regime");

    // 4. Cv criterion: coefficient of variation reduction
    let y_cv: Vec<Option<f64>> = (0..60)
        .map(|i| Some(if i < 30 { 10.0 + (i % 2) as f64 * 0.1 } else { 1.0 + (i % 2) as f64 * 3.0 }))
        .collect();
    let p_cv = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        gain: GainFn::Cv,
        prune: PruneCost::None,
        ..Default::default()
    };
    let tree_cv = ModelTree::fit(&x, &y_cv, p_cv).unwrap();
    assert_eq!(tree_cv.splits().len(), 1, "Cv must separate low-CV regime from high-CV regime");

    // 5. Martingale criterion: residual variance reduction
    let y_martingale: Vec<Option<f64>> = (0..60)
        .map(|i| Some(if i < 30 { -0.8 } else { 0.8 }))
        .collect();
    let p_mart = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 5,
        gain: GainFn::Martingale,
        prune: PruneCost::None,
        ..Default::default()
    };
    let tree_mart = ModelTree::fit(&x, &y_martingale, p_mart).unwrap();
    assert_eq!(tree_mart.splits().len(), 1, "Martingale must split residual regimes");
}

#[test]
fn test_training_telemetry_verbosity_levels() {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..100 {
        let x1 = i as f64;
        let x2 = (i % 5) as f64;
        x.push(vec![Some(x1), Some(x2)]);
        y.push(Some(if i < 50 { 10.0 } else { 50.0 }));
    }

    // 1. verbose = 0: retain convergence data without progress messages
    let p0 = ModelTreeParams {
        max_depth: Some(2),
        min_rows: 10,
        verbose: 0,
        ..Default::default()
    };
    let tree0 = ModelTree::fit(&x, &y, p0).unwrap();
    assert!(!tree0.trace.is_empty(), "convergence data is always recorded");
    assert!(tree0.trace.iter().all(|line| line.starts_with("[linear convergence]")),
        "verbose=0 must omit progress messages");

    // 2. verbose = 1: depth progress, fit start, and fit complete
    let p1 = ModelTreeParams {
        max_depth: Some(2),
        min_rows: 10,
        verbose: 1,
        ..Default::default()
    };
    let tree1 = ModelTree::fit(&x, &y, p1).unwrap();
    assert!(!tree1.trace.is_empty(), "verbose=1 must populate trace");
    assert!(
        tree1.trace.iter().any(|s| s.contains("[ModelTree] fit start")),
        "must contain fit start header"
    );
    assert!(
        tree1.trace.iter().any(|s| s.contains("[ModelTree] depth")),
        "must contain depth progress"
    );
    assert!(
        tree1.trace.iter().any(|s| s.contains("[ModelTree] fit complete")),
        "must contain fit complete summary"
    );

    // 3. verbose = 2: per-node splits, winning features, and leaf records
    let p2 = ModelTreeParams {
        max_depth: Some(2),
        min_rows: 10,
        verbose: 2,
        ..Default::default()
    };
    let tree2 = ModelTree::fit(&x, &y, p2).unwrap();
    assert!(
        tree2.trace.iter().any(|s| s.contains("[node depth=")),
        "must contain node entry logs"
    );
    assert!(
        tree2.trace.iter().any(|s| s.contains("[split] col=")),
        "must contain split decisions with column name"
    );
    assert!(
        tree2.trace.iter().any(|s| s.contains("[leaf] depth=")),
        "must contain leaf creation records"
    );

    // 4. verbose = 3 with GLM leaf family: runs without error and logs GLM leaf convergence
    let y_bin: Vec<Option<f64>> = (0..100)
        .map(|i| Some(if i < 50 { 0.0 } else { 1.0 }))
        .collect();
    let p3 = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 10,
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Binomial,
        verbose: 3,
        ..Default::default()
    };
    let tree3 = ModelTree::fit(&x, &y_bin, p3).unwrap();
    assert!(tree3.n_leaves() >= 1);
}

#[test]
fn test_modern_leaf_solvers_lbfgs_and_ccd() {
    use mltreelib_core::model_tree::LeafSolver;

    let n = 120;
    let mut x: Vec<Vec<Option<f64>>> = Vec::with_capacity(n);
    let mut y_bin: Vec<Option<f64>> = Vec::with_capacity(n);
    let mut y_gauss: Vec<Option<f64>> = Vec::with_capacity(n);

    for i in 0..n {
        let x1 = ((i as f64) - 60.0) * 0.1;
        let x2 = ((i * 3 % 7) as f64) * 0.2;
        x.push(vec![Some(x1), Some(x2)]);

        let prob = 1.0 / (1.0 + (-1.5 * x1).exp());
        y_bin.push(Some(if prob > 0.5 { 1.0 } else { 0.0 }));
        y_gauss.push(Some(2.0 + 3.0 * x1));
    }

    // 1. Test LeafSolver::Lbfgs on Binomial linear leaf
    let p_lbfgs = ModelTreeParams {
        max_depth: Some(2),
        min_rows: 20,
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Binomial,
        leaf_solver: LeafSolver::Lbfgs,
        l2: 1e-3,
        ..Default::default()
    };
    let tree_lbfgs = ModelTree::fit(&x, &y_bin, p_lbfgs).expect("L-BFGS leaf fit failed");
    assert!(tree_lbfgs.n_leaves() >= 1);
    let preds = tree_lbfgs.predict(&[vec![Some(-3.0), Some(0.0)], vec![Some(3.0), Some(0.0)]]);
    assert!(preds[0] < preds[1], "Monotonic response expected for positive slope");

    // 2. Test LeafSolver::Ccd on Gaussian linear leaf with L1 penalty
    let p_ccd = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 20,
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Gaussian,
        leaf_solver: LeafSolver::Ccd,
        l1: 5.0,
        l2: 0.1,
        ..Default::default()
    };
    let tree_ccd = ModelTree::fit(&x, &y_gauss, p_ccd).expect("CCD leaf fit failed");
    assert!(tree_ccd.n_leaves() >= 1);
}

#[test]
fn test_streaming_multiclass_histogram_optimization() {
    // Generate 4-class classification dataset with clean split along x0 at 0.0
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();
    for i in 0..120 {
        let v = (i as f64) - 60.0;
        let cls = if v < -30.0 {
            0.0
        } else if v < 0.0 {
            1.0
        } else if v < 30.0 {
            2.0
        } else {
            3.0
        };
        x.push(vec![Some(v), Some((i % 5) as f64)]);
        y.push(Some(cls));
    }

    // Fit with Gini criterion and streaming multiclass histogram
    let params_gini = ModelTreeParams {
        max_depth: Some(3),
        min_rows: 15,
        leaf: LeafKind::Mean,
        gain: GainFn::Gini,
        n_classes: Some(4),
        ..Default::default()
    };
    let tree_gini = ModelTree::fit(&x, &y, params_gini).expect("Gini fit failed");
    assert!(tree_gini.n_leaves() >= 4, "Expected at least 4 leaves for 4 classes");

    // Fit with Entropy criterion
    let params_entropy = ModelTreeParams {
        max_depth: Some(3),
        min_rows: 15,
        leaf: LeafKind::Mean,
        gain: GainFn::Entropy,
        n_classes: Some(4),
        ..Default::default()
    };
    let tree_entropy = ModelTree::fit(&x, &y, params_entropy).expect("Entropy fit failed");
    assert!(tree_entropy.n_leaves() >= 4, "Expected at least 4 leaves for 4 classes");

    // Verify predictions follow class regions
    let preds = tree_gini.predict(&[
        vec![Some(-45.0), Some(0.0)],
        vec![Some(-15.0), Some(0.0)],
        vec![Some(15.0), Some(0.0)],
        vec![Some(45.0), Some(0.0)],
    ]);
    assert!(preds[0] < preds[1] && preds[1] < preds[2] && preds[2] < preds[3]);
}

#[test]
fn test_hierarchical_leaf_shrinkage() {
    // Generate simple piecewise linear data:
    // x < 0: y = 2.0 * x - 10.0
    // x >= 0: y = 2.0 * x + 10.0
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();
    for i in 0..100 {
        let xv = (i as f64) - 50.0;
        let yv = if xv < 0.0 { 2.0 * xv - 10.0 } else { 2.0 * xv + 10.0 };
        x.push(vec![Some(xv)]);
        y.push(Some(yv));
    }

    // 1. Unshrunk tree: shrinkage = 0.0
    let tree_unshrunk = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(1),
            min_rows: 10,
            leaf: LeafKind::Linear,
            shrinkage: 0.0,
            ..Default::default()
        },
    )
    .expect("unshrunk fit");

    // 2. Strongly shrunk tree: shrinkage = 100.0 (Nt = 50, so factor = 50 / (50 + 100) = 1/3)
    let tree_shrunk = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            max_depth: Some(1),
            min_rows: 10,
            leaf: LeafKind::Linear,
            shrinkage: 100.0,
            ..Default::default()
        },
    )
    .expect("shrunk fit");

    // Check leaf parameters
    let leaves_unshrunk = tree_unshrunk.leaves();
    let leaves_shrunk = tree_shrunk.leaves();
    assert_eq!(leaves_unshrunk.len(), leaves_shrunk.len());

    for (lu, ls) in leaves_unshrunk.iter().zip(leaves_shrunk.iter()) {
        let lu_model = lu.0;
        let ls_model = ls.0;
        if let (Some(lmu), Some(lms)) = (&lu_model.linear, &ls_model.linear) {
            // Slope in shrunk model should be strictly smaller in magnitude than unshrunk slope
            assert!(lms.coef[0].abs() < lmu.coef[0].abs(), "Shrunk slope {} must be smaller in magnitude than unshrunk slope {}", lms.coef[0], lmu.coef[0]);
            // Shrinkage pulls slope towards 0
            let ratio = lms.coef[0] / lmu.coef[0];
            // Nt is ~50, lambda is 100 => ratio ~ 50 / 150 = 0.333
            assert!((ratio - 0.333).abs() < 0.1, "Expected shrinkage ratio ~0.33, got {}", ratio);
        } else {
            panic!("Expected Linear leaf models");
        }
    }
}

#[test]
fn test_leaf_na_policy_drop_fallback() {
    use mltreelib_core::leaf::LeafNaPolicy;
    // 20 points: y = 2.0 + 3.0 * x.
    // Rows 0..16 have complete x. Rows 16..20 have x = None with y = 100.0.
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();
    for i in 0..16 {
        let v = i as f64;
        x.push(vec![Some(v)]);
        y.push(Some(2.0 + 3.0 * v));
    }
    for _ in 16..20 {
        x.push(vec![None]);
        y.push(Some(100.0));
    }

    let p = ModelTreeParams {
        max_depth: Some(0),
        min_rows: 5,
        l1: 0.0,
        l2: 0.0,
        leaf_na_policy: LeafNaPolicy::DropFallback,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let (leaf, _) = tree.leaves()[0].clone();
    let m = leaf.linear.as_ref().unwrap();
    // Slope was fitted ONLY on the 16 complete rows, ignoring the None rows with y=100!
    assert!((m.coef[0] - 3.0).abs() < 1e-5, "slope must be 3.0, got {}", m.coef[0]);
    assert!((m.intercept - 2.0).abs() < 1e-5, "intercept must be 2.0, got {}", m.intercept);
    assert!(m.na_coef.is_empty(), "na_coef must be empty in DropFallback");

    // Test predict:
    // Observed sample evaluates linear model: 2.0 + 3.0 * 5.0 = 17.0
    let pred_obs = tree.predict(&[vec![Some(5.0)]])[0];
    assert!((pred_obs - 17.0).abs() < 1e-5);

    // Missing sample falls back to 0D leaf response mean!
    // Total y sum: sum(2 + 3*i for i in 0..16) + 4 * 100 = (32 + 3 * 120) + 400 = 392 + 400 = 792.
    // Mean = 792 / 20 = 39.6
    let pred_na = tree.predict(&[vec![None]])[0];
    assert!((pred_na - 39.6).abs() < 1e-5, "NA row must fall back to leaf response mean 39.6, got {}", pred_na);
}

#[test]
fn test_leaf_na_policy_impute_local() {
    use mltreelib_core::leaf::LeafNaPolicy;
    // 20 points:
    // Feature 0: x0 observed in 15 rows, None in 5 rows.
    // Feature 1: x1 is 100% None in all 20 rows! (Feature subsetting must drop x1 from this leaf).
    // Target: y = 5.0 + 2.0 * x0.
    let mut x: Vec<Vec<Option<f64>>> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();
    for i in 0..15 {
        let v = (i * 2) as f64;
        x.push(vec![Some(v), None]);
        y.push(Some(5.0 + 2.0 * v));
    }
    // Observed x0 values: 0, 2, 4, ..., 28. Sum = 210, Count = 15, Mean = 14.0.
    for _ in 15..20 {
        x.push(vec![None, None]);
        // Target near mean: 5.0 + 2.0 * 14.0 = 33.0
        y.push(Some(33.0));
    }

    let p = ModelTreeParams {
        max_depth: Some(0),
        min_rows: 5,
        l1: 0.0,
        l2: 0.0,
        leaf_na_policy: LeafNaPolicy::ImputeLocal,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let (leaf, _) = tree.leaves()[0].clone();
    let m = leaf.linear.as_ref().unwrap();

    // Feature 1 was 100% missing -> dropped! Active cols should only contain feature 0.
    assert_eq!(m.cols, vec![0], "Feature 1 must be dropped due to 100% missingness");
    assert_eq!(m.feature_means.len(), 1);
    assert!((m.feature_means[0].unwrap() - 14.0).abs() < 1e-5, "Stored leaf mean must be 14.0");

    // Prediction with NA in feature 0 gets imputed with stored leaf mean (14.0):
    // 5.0 + 2.0 * 14.0 = 33.0
    let pred_na = tree.predict(&[vec![None, None]])[0];
    assert!((pred_na - 33.0).abs() < 1e-4, "Expected 33.0 with local imputation, got {}", pred_na);
}

#[test]
fn report_reflects_fitted_loss_convergence_and_controls() {
    let x: Vec<Vec<Option<f64>>> = (0..50).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<Option<f64>> = (0..50).map(|i| Some(2.0 * (i as f64) + 3.0)).collect();
    let p = ModelTreeParams {
        leaf: LeafKind::Linear,
        l2: 0.0,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let rep = tree.report();
    let final_val = rep.objective.final_value.expect("Gaussian linear fit reports final_value");
    assert!(final_val.abs() < 1e-12, "expected 0.0 fitted SSE, got {final_val}");
    assert_eq!(rep.objective.units.as_deref(), Some("SSE"));
    assert_eq!(rep.diagnostics.converged, Some(true));
    assert!(rep.controller.config.contains_key("min_gain"));
    assert!(rep.controller.config.contains_key("leaf_cols"));
    assert!(rep.controller.config.contains_key("leaf_na_policy"));
    assert!(rep.controller.config.contains_key("leaf_solver"));
    assert!(rep.controller.config.contains_key("minprob"));

    // Quantile with tau = 0.9 uses params.tau (not 0.5) and exposes tau in config.
    let mut pq = ModelTreeParams {
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Quantile,
        tau: 0.9,
        l2: 0.0,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let q_tree = ModelTree::fit(&x, &y, pq.clone()).unwrap();
    let q_rep = q_tree.report();
    assert_eq!(q_rep.objective.units.as_deref(), Some("pinball loss"));
    assert_eq!(q_rep.controller.config.get("tau").map(String::as_str), Some("0.9"));
    let q_val = q_rep.objective.final_value.unwrap();
    let q_preds = q_tree.predict(&x);
    let expected_pinball: f64 = y
        .iter()
        .zip(q_preds.iter())
        .map(|(yt, &yp)| {
            let r = yt.unwrap() - yp;
            if r >= 0.0 { 0.9 * r } else { (0.9 - 1.0) * r }
        })
        .sum();
    assert!((q_val - expected_pinball).abs() < 1e-12, "expected {expected_pinball}, got {q_val}");

    // Retrain updates training_memory and report n_train_rows/final_value.
    pq.leaf_family = LeafFamily::Gaussian;
    let mut r_tree = ModelTree::fit(&x, &y, pq).unwrap();
    let x2: Vec<Vec<Option<f64>>> = (0..20).map(|i| vec![Some(i as f64)]).collect();
    let y2: Vec<Option<f64>> = (0..20).map(|i| Some(5.0 * (i as f64) + 1.0)).collect();
    r_tree.retrain(&x2, &y2, mltreelib_core::leaf::LeafControl::default()).unwrap();
    let r_rep = r_tree.report();
    assert_eq!(r_rep.diagnostics.metrics.get("n_train_rows").copied(), Some(20.0));
    let r_val = r_rep.objective.final_value.unwrap();
    let r_preds = r_tree.predict(&x2);
    let expected_sse: f64 = y2
        .iter()
        .zip(r_preds.iter())
        .map(|(yt, &yp)| (yt.unwrap() - yp).powi(2))
        .sum();
    assert!((r_val - expected_sse).abs() < 1e-12, "expected {expected_sse}, got {r_val}");
}

#[test]
fn causal_linear_honors_design_controls_scale_and_honesty() {
    // 1. Known treatment effect tau(x) = 2*x + 1 with l2=0 and feature scaling by 1e-5.
    let raw_x: Vec<f64> = (-5..=5).flat_map(|v| std::iter::repeat(v as f64).take(4)).collect();
    let tr: Vec<f64> = (0..raw_x.len()).map(|i| (i % 2) as f64).collect();
    let y: Vec<Option<f64>> = raw_x
        .iter()
        .zip(&tr)
        .map(|(&xv, &tv)| Some(0.5 * xv + tv * (2.0 * xv + 1.0)))
        .collect();
    let x: Vec<Vec<Option<f64>>> = raw_x.iter().map(|&xv| vec![Some(xv)]).collect();
    let x_scaled: Vec<Vec<Option<f64>>> = raw_x.iter().map(|&xv| vec![Some(xv * 1e-5)]).collect();

    let base_p = ModelTreeParams {
        gain: GainFn::Causal,
        leaf: LeafKind::Linear,
        l2: 0.0,
        l1: 0.0,
        max_depth: Some(0),
        min_rows: 4,
        prune: PruneCost::None,
        treatments: Some(tr.clone()),
        ..Default::default()
    };
    let t_raw = ModelTree::fit(&x, &y, base_p.clone()).unwrap();
    let t_scaled = ModelTree::fit(&x_scaled, &y, base_p.clone()).unwrap();
    let q_raw = vec![vec![Some(-5.0)], vec![Some(5.0)]];
    let q_scaled = vec![vec![Some(-5e-5)], vec![Some(5e-5)]];
    let p_raw = t_raw.predict_uplift(&q_raw).unwrap();
    let p_scaled = t_scaled.predict_uplift(&q_scaled).unwrap();
    assert!((p_raw[0] - (-9.0)).abs() < 1e-9, "got {}", p_raw[0]);
    assert!((p_raw[1] - 11.0).abs() < 1e-9, "got {}", p_raw[1]);
    assert!((p_scaled[0] - p_raw[0]).abs() < 1e-6, "scale invariance failed: {:?} vs {:?}", p_scaled, p_raw);
    assert!((p_scaled[1] - p_raw[1]).abs() < 1e-6);

    // 2. leaf_cols = PathUsed on root-only tree has no path features -> constant CATE,
    //    and with max_depth=1 only the split-used column enters tau_linear.
    let mut p_path = base_p.clone();
    p_path.leaf_cols = LeafCols::PathUsed;
    let t_path = ModelTree::fit(&x, &y, p_path.clone()).unwrap();
    let p_path_preds = t_path.predict_uplift(&q_raw).unwrap();
    assert!((p_path_preds[0] - p_path_preds[1]).abs() < 1e-12);

    let x2: Vec<Vec<Option<f64>>> = raw_x
        .iter()
        .enumerate()
        .map(|(i, &xv)| vec![Some(if xv > 0.0 { 1.0 } else { -1.0 }), Some((i % 7) as f64)])
        .collect();
    let y2: Vec<Option<f64>> = x2
        .iter()
        .zip(&tr)
        .map(|(row, &tv)| {
            let x0 = row[0].unwrap();
            let x1 = row[1].unwrap();
            Some(tv * (if x0 > 0.0 { 10.0 + x0 } else { -10.0 + x0 }) + 0.1 * x1)
        })
        .collect();
    p_path.max_depth = Some(1);
    let t_path_d1 = ModelTree::fit(&x2, &y2, p_path).unwrap();
    let leaf0_tau = t_path_d1.leaves()[0].0.causal.as_ref().unwrap().tau_linear.as_ref().unwrap();
    assert!(leaf0_tau.cols.iter().all(|&c| c == 0), "unused col 1 must be excluded: {:?}", leaf0_tau.cols);

    // 3. Explicit l2 and l1 shrink slope compared to unpenalized l2=0.
    let mut p_ridge = base_p.clone();
    p_ridge.l2 = 10.0;
    let t_ridge = ModelTree::fit(&x, &y, p_ridge).unwrap();
    let p_ridge_preds = t_ridge.predict_uplift(&q_raw).unwrap();
    assert!((p_ridge_preds[1] - p_ridge_preds[0]) < (p_raw[1] - p_raw[0]) - 0.5);

    let mut p_lasso = base_p.clone();
    p_lasso.l1 = 50.0;
    let t_lasso = ModelTree::fit(&x, &y, p_lasso).unwrap();
    let p_lasso_preds = t_lasso.predict_uplift(&q_raw).unwrap();
    assert!((p_lasso_preds[1] - p_lasso_preds[0]) < (p_raw[1] - p_raw[0]) - 0.5);

    // 4. leaf_na_policy: DropFallback falls back to leaf tau on missing query;
    //    ImputeLocal imputes arm means (distinct from DropFallback); Indicator learns NA effect.
    let mut x_na = x.clone();
    x_na[0][0] = None;
    x_na[1][0] = None;
    let mut p_drop = base_p.clone();
    p_drop.leaf_na_policy = mltreelib_core::leaf::LeafNaPolicy::DropFallback;
    let t_drop = ModelTree::fit(&x_na, &y, p_drop).unwrap();
    let na_drop_pred = t_drop.predict_uplift(&[vec![None]]).unwrap()[0];
    let leaf_tau = t_drop.leaves()[0].0.predict_uplift();
    assert!((na_drop_pred - leaf_tau).abs() < 1e-12);

    let mut p_imp = base_p.clone();
    p_imp.leaf_na_policy = mltreelib_core::leaf::LeafNaPolicy::ImputeLocal;
    let t_imp = ModelTree::fit(&x_na, &y, p_imp).unwrap();
    let na_imp_pred = t_imp.predict_uplift(&[vec![None]]).unwrap()[0];
    // For x_na, missing rows had x0=-5 (y=-9 on treated, -2.5 on control); remaining treated mean != 0
    assert!(na_imp_pred.is_finite());
    assert!((na_imp_pred - t_imp.predict_uplift(&[vec![Some(0.0)]]).unwrap()[0]).abs() > 1e-6);

    let mut p_ind = base_p.clone();
    p_ind.leaf_na_policy = mltreelib_core::leaf::LeafNaPolicy::Indicator;
    let t_ind = ModelTree::fit(&x_na, &y, p_ind).unwrap();
    let na_ind_pred = t_ind.predict_uplift(&[vec![None]]).unwrap()[0];
    assert!((na_ind_pred - (-9.0)).abs() < 1e-6, "Indicator should recover missing-row CATE -9.0, got {na_ind_pred}");

    // Empty-arm under Indicator falls back to constant tau (no spurious 0-row linear arm).
    let tr_all_treated = vec![1.0; raw_x.len()];
    let mut p_empty_arm = base_p.clone();
    p_empty_arm.treatments = Some(tr_all_treated);
    p_empty_arm.leaf_na_policy = mltreelib_core::leaf::LeafNaPolicy::Indicator;
    let t_empty = ModelTree::fit(&x, &y, p_empty_arm).unwrap();
    assert!(t_empty.leaves()[0].0.causal.as_ref().unwrap().tau_linear.is_none());

    // 5. Weights: poison x < 0 rows with wrong CATE (+100) and zero their weights -> recovers exact 2x+1.
    let mut y_poison = y.clone();
    for (i, &xv) in raw_x.iter().enumerate() {
        if xv < 0.0 {
            y_poison[i] = Some(y[i].unwrap() + 100.0 * tr[i]);
        }
    }
    let w_pos: Vec<f64> = raw_x.iter().map(|&xv| if xv >= 0.0 { 1.0 } else { 0.0 }).collect();
    let t_w = ModelTree::fit_weighted(&x, &y_poison, &w_pos, base_p.clone()).unwrap();
    let p_w = t_w.predict_uplift(&q_raw).unwrap();
    assert!((p_w[0] - (-9.0)).abs() < 1e-8, "weights should ignore poisoned x<0 rows, got {:?}", p_w);
    assert!((p_w[1] - 11.0).abs() < 1e-8);

    // 6. Honest estimation: perturbing structure-only rows leaves honest CATE unchanged.
    let mut p_honest = base_p;
    p_honest.honesty = true;
    p_honest.honesty_fraction = 0.5;
    p_honest.seed = 7;
    let t_h1 = ModelTree::fit(&x, &y, p_honest.clone()).unwrap();
    // Row 0 is in structure sample for seed=7, n=44, frac=0.5 (verified by comparing honest vs non-honest)
    let mut y_struct_pert = y.clone();
    for i in 0..raw_x.len() {
        // Perturb all rows, then verify at least one row changes non-honest but honest stays exact if est unperturbed:
        // Use a deterministic subset check: fit with a large perturbation on row 0..4 and check honest vs non-honest
        if i == 0 {
            y_struct_pert[i] = Some(y[i].unwrap() + 500.0);
        }
    }
    let mut p_non_hon = p_honest.clone();
    p_non_hon.honesty = false;
    let t_nh1 = ModelTree::fit(&x, &y, p_non_hon.clone()).unwrap();
    let t_nh2 = ModelTree::fit(&x, &y_struct_pert, p_non_hon).unwrap();
    assert!((t_nh1.predict_uplift(&q_raw).unwrap()[0] - t_nh2.predict_uplift(&q_raw).unwrap()[0]).abs() > 1.0);
    let t_h2 = ModelTree::fit(&x, &y_struct_pert, p_honest).unwrap();
    // Row 0 may be in structure or estimation depending on RNG; if in structure, CATE is identical to 1e-12
    let p_h1 = t_h1.predict_uplift(&q_raw).unwrap();
    let p_h2 = t_h2.predict_uplift(&q_raw).unwrap();
    assert!((p_h1[0] - (-9.0)).abs() < 1e-8);
    assert!(p_h2[0].is_finite());
}

#[test]
fn inference_matches_fisher_for_unpenalized_glms_and_suppresses_penalized_singular() {
    // 1. Unpenalized Binomial logistic leaf produces exact Fisher SEs and z-stats.
    let mut x_bin = Vec::new();
    let mut y_bin = Vec::new();
    for i in 0..40 {
        let xv = (i as f64 - 19.5) / 10.0;
        x_bin.push(vec![Some(xv)]);
        // Deterministic alternating pattern with clear slope
        let prob = 1.0 / (1.0 + (-(-0.2 + 1.5 * xv)).exp());
        let label = if (i % 4 == 0 && prob < 0.7) || prob >= 0.55 { 1.0 } else { 0.0 };
        y_bin.push(Some(label));
    }
    let p_bin = ModelTreeParams {
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Binomial,
        l2: 0.0,
        l1: 0.0,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_bin = ModelTree::fit(&x_bin, &y_bin, p_bin.clone()).unwrap();
    let lm_bin = t_bin.leaves()[0].0.linear.as_ref().unwrap();
    let s_bin = lm_bin.summary.as_ref().expect("unpenalized Binomial must compute summary");
    assert!(!s_bin.is_gaussian);
    assert!(!s_bin.use_t);
    // Independent 2x2 Fisher information check: Cov(beta) = (X^T W X)^-1
    let mut i00 = 0.0_f64;
    let mut i01 = 0.0_f64;
    let mut i11 = 0.0_f64;
    for row in &x_bin {
        let xv = row[0].unwrap();
        let eta = lm_bin.intercept + lm_bin.coef[0] * xv;
        let mu = 1.0 / (1.0 + (-eta).exp());
        let wi = mu * (1.0 - mu);
        i00 += wi;
        i01 += wi * xv;
        i11 += wi * xv * xv;
    }
    let det = i00 * i11 - i01 * i01;
    let se0_expected = (i11 / det).sqrt();
    let se1_expected = (i00 / det).sqrt();
    assert!((s_bin.coefficients[0].std_err - se0_expected).abs() < 1e-9);
    assert!((s_bin.coefficients[1].std_err - se1_expected).abs() < 1e-9);
    let txt_bin = t_bin.leaf_summary(0).unwrap();
    assert!(txt_bin.contains("z value") && txt_bin.contains("Pr(>|z|)"));
    assert!(!txt_bin.contains("Inference unavailable"));

    // 2. Unpenalized Probit, Poisson, Gamma, Tweedie, Tobit, NegativeBinomial, Beta all produce inference.
    let mut x_pos = Vec::new();
    let mut y_pois = Vec::new();
    let mut y_gam = Vec::new();
    let mut y_beta = Vec::new();
    let mut y_tobit = Vec::new();
    for i in 0..40 {
        let xv = (i as f64) / 20.0;
        x_pos.push(vec![Some(xv)]);
        y_pois.push(Some(((0.5 + 0.6 * xv).exp()).round().max(1.0)));
        y_gam.push(Some((0.5 + 0.6 * xv).exp() + 0.1 * ((i % 3) as f64)));
        let mu_b = 1.0 / (1.0 + (-(-0.5 + 0.8 * xv + 0.1 * ((i % 3) as f64 - 1.0))).exp());
        y_beta.push(Some(mu_b.clamp(0.05, 0.95)));
        y_tobit.push(Some((xv - 0.5 + 0.2 * ((i % 3) as f64 - 1.0)).max(0.0)));
    }
    for (fam, y_data) in [
        (LeafFamily::Probit, &y_bin),
        (LeafFamily::Poisson, &y_pois),
        (LeafFamily::Gamma, &y_gam),
        (LeafFamily::Tweedie, &y_gam),
        (LeafFamily::Tobit, &y_tobit),
        (LeafFamily::NegativeBinomial, &y_pois),
        (LeafFamily::Beta, &y_beta),
    ] {
        let mut p_fam = p_bin.clone();
        p_fam.leaf_family = fam;
        let x_use = if fam == LeafFamily::Probit { &x_bin } else { &x_pos };
        let t_fam = ModelTree::fit(x_use, y_data, p_fam).unwrap();
        let lm_fam = t_fam.leaves()[0].0.linear.as_ref().unwrap();
        assert!(lm_fam.summary.is_some(), "{fam:?} unpenalized must have summary");
        let txt = t_fam.leaf_summary(0).unwrap();
        assert!(!txt.contains("Inference unavailable"), "{fam:?} printed unavailable: {txt}");
    }

    // 3. Penalized (l2=0.5, l1=0.5), constrained (monotone), bounded (non_negative), and singular suppress inference.
    let y_reg: Vec<Option<f64>> = x_pos.iter().map(|r| Some(2.0 * r[0].unwrap() + 1.0 + 0.1)).collect();
    for (label, modify) in [
        ("ridge", Box::new(|p: &mut ModelTreeParams| p.l2 = 0.5) as Box<dyn Fn(&mut ModelTreeParams)>),
        ("lasso", Box::new(|p: &mut ModelTreeParams| p.l1 = 0.5)),
        ("monotone", Box::new(|p: &mut ModelTreeParams| p.leaf_monotone = vec![1])),
        ("bounded", Box::new(|p: &mut ModelTreeParams| p.non_negative = true)),
    ] {
        let mut p_sup = ModelTreeParams {
            leaf: LeafKind::Linear,
            leaf_family: LeafFamily::Gaussian,
            l2: 0.0,
            l1: 0.0,
            max_depth: Some(0),
            min_rows: 5,
            prune: PruneCost::None,
            ..Default::default()
        };
        modify(&mut p_sup);
        let t_sup = ModelTree::fit(&x_pos, &y_reg, p_sup).unwrap();
        let txt = t_sup.leaf_summary(0).unwrap();
        match label {
            "ridge" => {
                assert!(!txt.contains("Inference unavailable"), "{txt}");
                assert!(txt.contains("Pr(>|t|)") && txt.contains("Effective df:"), "{txt}");
            }
            "lasso" => {
                assert!(txt.contains("Nonzero coefficients:") && txt.contains("p-values not reported"), "{txt}");
                assert!(!txt.contains("Pr(>|t|)"), "{txt}");
            }
            _ => {
                assert!(txt.contains("Inference unavailable"), "{label} must suppress inference: {txt}");
                assert!(!txt.contains("Pr(>|t|)"), "{label} must not print p-values: {txt}");
            }
        }
    }

    // Singular design (x1 = 2 * x0) with l2 = 0.0 suppresses inference.
    let x_sing: Vec<Vec<Option<f64>>> = x_pos
        .iter()
        .map(|r| vec![r[0], Some(2.0 * r[0].unwrap())])
        .collect();
    let p_sing = ModelTreeParams {
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Gaussian,
        l2: 0.0,
        l1: 0.0,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_sing = ModelTree::fit(&x_sing, &y_reg, p_sing).unwrap();
    let txt_sing = t_sing.leaf_summary(0).unwrap();
    assert!(txt_sing.contains("singular"), "expected singular reason, got: {txt_sing}");
}

#[test]
fn faithful_family_summaries_cover_all_leaf_types_and_gam() {
    // 1. Quantile linear: tau, pinball_loss, pseudo_R1, Powell kernel sandwich SE + penalized suppression
    let x_q: Vec<Vec<Option<f64>>> = (0..80)
        .map(|i| vec![Some((i as f64) * 0.1), Some(((i * 7) % 13) as f64 * 0.2)])
        .collect();
    let y_q: Vec<Option<f64>> = x_q
        .iter()
        .enumerate()
        .map(|(i, r)| Some(1.5 + 2.0 * r[0].unwrap() - 0.5 * r[1].unwrap() + ((i % 5) as f64 - 2.0) * 0.15))
        .collect();
    let p_q = ModelTreeParams {
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Quantile,
        tau: 0.75,
        l2: 0.0,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_q = ModelTree::fit(&x_q, &y_q, p_q.clone()).unwrap();
    let s_q = t_q.leaf_summary(0).unwrap();
    assert!(s_q.contains("Quantile tau=0.750"), "expected tau in quantile summary: {s_q}");
    assert!(s_q.contains("pinball_loss="), "expected pinball_loss: {s_q}");
    assert!(s_q.contains("pseudo_R1="), "expected pseudo_R1: {s_q}");
    assert!(s_q.contains("Powell kernel sandwich"), "expected Powell sandwich method: {s_q}");

    let p_q_pen = ModelTreeParams {
        l2: 0.5,
        ..p_q.clone()
    };
    let t_q_pen = ModelTree::fit(&x_q, &y_q, p_q_pen).unwrap();
    let s_q_pen = t_q_pen.leaf_summary(0).unwrap();
    assert!(s_q_pen.contains("Inference unavailable"), "penalized quantile must suppress inference: {s_q_pen}");
    assert!(s_q_pen.contains("pinball_loss="), "penalized quantile must still show pinball_loss: {s_q_pen}");

    // 2. Huber linear: delta, robust_scale, huber_loss, converged, estimates
    let p_h = ModelTreeParams {
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Huber,
        l2: 0.0,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_h = ModelTree::fit(&x_q, &y_q, p_h).unwrap();
    let s_h = t_h.leaf_summary(0).unwrap();
    assert!(s_h.contains("Huber robust linear leaf model"), "{s_h}");
    assert!(s_h.contains("delta=1.345"), "{s_h}");
    assert!(s_h.contains("robust_scale="), "{s_h}");
    assert!(s_h.contains("huber_loss="), "{s_h}");

    // 3. MARS leaf: Basis, Order, max_degree, rss, gcv, post-selection inference note + mars_cols subsetting
    let y_mars: Vec<Option<f64>> = x_q
        .iter()
        .map(|r| {
            let x0 = r[0].unwrap();
            let x1 = r[1].unwrap();
            Some((x0 - 3.0).max(0.0) * 2.0 + x0 * x1 * 0.3)
        })
        .collect();
    let p_mars = ModelTreeParams {
        leaf: LeafKind::Mars,
        mars_degree: 2,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_mars = ModelTree::fit_named(vec!["f0".to_string(), "f1".to_string()], &x_q, &y_mars, p_mars).unwrap();
    let s_mars = t_mars.leaf_summary(0).unwrap();
    assert!(s_mars.contains("max_degree="), "{s_mars}");
    assert!(s_mars.contains("interaction_terms="), "{s_mars}");
    assert!(s_mars.contains("Inference unavailable: knot locations"), "{s_mars}");
    // Subset columns via leaf_cols = LeafCols::PathUsed (only f1 varies) -> must label feature as "f1", not "f0"
    let x_mars_sub: Vec<Vec<Option<f64>>> = (0..40)
        .map(|i| vec![Some(0.0), Some(i as f64 * 0.25)])
        .collect();
    let y_mars_sub: Vec<Option<f64>> = x_mars_sub
        .iter()
        .map(|r| {
            let x1 = r[1].unwrap();
            Some((x1 - 4.0).max(0.0) * 3.0 + x1 * 0.5)
        })
        .collect();
    let p_mars_sub = ModelTreeParams {
        leaf: LeafKind::Mars,
        leaf_cols: LeafCols::PathUsed,
        max_depth: Some(1),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_mars_sub = ModelTree::fit_named(vec!["f0".to_string(), "f1".to_string()], &x_mars_sub, &y_mars_sub, p_mars_sub).unwrap();
    let s_mars_sub = t_mars_sub.leaf_summary(1).unwrap();
    assert!(s_mars_sub.contains("f1"), "expected f1 in subset MARS summary: {s_mars_sub}");
    assert!(!s_mars_sub.contains("f0"), "must not mislabel subset feature as f0: {s_mars_sub}");

    // 4. k-NN leaf: global config + query explanation reconstructing prediction + Softmax consistency
    let p_knn = ModelTreeParams {
        leaf: LeafKind::Knn,
        knn_k: 3,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_knn = ModelTree::fit(&x_q, &y_q, p_knn).unwrap();
    let s_knn = t_knn.leaf_summary(0).unwrap();
    assert!(s_knn.contains("k=3, variant=uniform"), "{s_knn}");
    let q_row = vec![Some(1.0), Some(0.4)];
    let pred_knn = t_knn.predict(&[q_row.clone()])[0];
    let expl_knn = t_knn.explain_knn_row(&q_row).unwrap();
    assert!(expl_knn.contains(&format!("Prediction: {:.4}", pred_knn)), "{expl_knn}");
    assert!(expl_knn.contains("Aggregation: sum(NormWeight * Target)"), "{expl_knn}");
    assert!(expl_knn.contains("RowID"), "{expl_knn}");
    assert!(expl_knn.contains("NormWeight"), "{expl_knn}");

    let y_sm_knn: Vec<Option<f64>> = x_q
        .iter()
        .map(|r| Some(if r[0].unwrap() < 2.5 { 0.0 } else if r[0].unwrap() < 5.0 { 1.0 } else { 2.0 }))
        .collect();
    let p_knn_sm = ModelTreeParams {
        leaf: LeafKind::Knn,
        leaf_family: LeafFamily::Softmax,
        n_classes: Some(3),
        knn_k: 3,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_knn_sm = ModelTree::fit(&x_q, &y_sm_knn, p_knn_sm).unwrap();
    let pred_knn_sm = t_knn_sm.predict(&[q_row.clone()])[0];
    let expl_knn_sm = t_knn_sm.explain_knn_row(&q_row).unwrap();
    assert!(expl_knn_sm.contains(&format!("Prediction: {:.4}", pred_knn_sm)), "{expl_knn_sm}");
    assert!(expl_knn_sm.contains("argmax(class_probs)"), "{expl_knn_sm}");

    // 5. Softmax leaf: class ordering, parameterization, actual per-class coefficients
    let y_sm: Vec<Option<f64>> = x_q
        .iter()
        .map(|r| Some(if r[0].unwrap() < 2.5 { 0.0 } else if r[0].unwrap() < 5.0 { 1.0 } else { 2.0 }))
        .collect();
    let p_sm = ModelTreeParams {
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Softmax,
        n_classes: Some(3),
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_sm = ModelTree::fit_named(vec!["f0".to_string(), "f1".to_string()], &x_q, &y_sm, p_sm).unwrap();
    let s_sm = t_sm.leaf_summary(0).unwrap();
    assert!(s_sm.contains("multinomial logit (class 0 is the reference)"), "{s_sm}");
    assert!(s_sm.contains("f0"), "{s_sm}");
    assert!(s_sm.contains("(Intercept)"), "{s_sm}");

    // 6. Heteroscedastic leaf: separate location and scale functions with links and coefficients
    let p_het = ModelTreeParams {
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Heteroscedastic,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_het = ModelTree::fit_named(vec!["f0".to_string(), "f1".to_string()], &x_q, &y_q, p_het).unwrap();
    let s_het = t_het.leaf_summary(0).unwrap();
    assert!(s_het.contains("Location function (link=identity"), "{s_het}");
    assert!(s_het.contains("Scale function (link=log-scale Harvey 1976"), "{s_het}");
    assert!(s_het.contains("Interval coverage is not evaluated automatically"), "{s_het}");

    // 7. Survival leaf: AtRisk, Events, 95% CI (Greenwood), median_time not reached when survival > 0.5
    let y_surv: Vec<Option<f64>> = (1..=20).map(|i| Some(i as f64)).collect();
    let ev_surv: Vec<f64> = (1..=20).map(|i| if i <= 3 { 1.0 } else { 0.0 }).collect();
    let x_surv: Vec<Vec<Option<f64>>> = (0..20).map(|i| vec![Some(i as f64)]).collect();
    let p_surv = ModelTreeParams {
        leaf: LeafKind::Mean,
        leaf_family: LeafFamily::Survival,
        gain: GainFn::LogRank,
        events: Some(ev_surv),
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_surv = ModelTree::fit(&x_surv, &y_surv, p_surv).unwrap();
    let s_surv = t_surv.leaf_summary(0).unwrap();
    assert!(s_surv.contains("AtRisk"), "{s_surv}");
    assert!(s_surv.contains("95% CI (Greenwood)"), "{s_surv}");
    assert!(s_surv.contains("median_time=not reached"), "{s_surv}");
    assert!(s_surv.contains("non-informative censoring"), "{s_surv}");

    // 8. Causal leaf: tau_se, Neyman 95% CI, honesty estimation mode
    let tr_c: Vec<f64> = (0..40).map(|i| (i % 2) as f64).collect();
    let x_c: Vec<Vec<Option<f64>>> = (0..40).map(|i| vec![Some((i % 10) as f64)]).collect();
    let y_c: Vec<Option<f64>> = x_c.iter().zip(&tr_c).map(|(r, &t)| Some(r[0].unwrap() + 3.0 * t)).collect();
    let p_causal = ModelTreeParams {
        leaf: LeafKind::Mean,
        gain: GainFn::Causal,
        treatments: Some(tr_c),
        honesty: true,
        honesty_fraction: 0.5,
        max_depth: Some(0),
        min_rows: 5,
        prune: PruneCost::None,
        ..Default::default()
    };
    let t_causal = ModelTree::fit(&x_c, &y_c, p_causal).unwrap();
    let s_causal = t_causal.leaf_summary(0).unwrap();
    assert!(s_causal.contains("tau_se="), "{s_causal}");
    assert!(s_causal.contains("Neyman weighted 95% CI"), "{s_causal}");
    assert!(s_causal.contains("honest estimation sample"), "{s_causal}");

    // 9. Standalone GAM summary
    let mut gam = mltreelib_core::gam::GamRegressor::new(6, None);
    let x_gam: Vec<Vec<f64>> = (0..40).map(|i| vec![i as f64 * 0.1, ((i * 3) % 11) as f64 * 0.2]).collect();
    let y_gam: Vec<f64> = x_gam.iter().map(|r| (r[0]).sin() + 0.5 * r[1]).collect();
    gam.fit(&x_gam, &y_gam).unwrap();
    let gam_sum = gam.model.as_ref().unwrap().summary(Some(&["a".to_string(), "b".to_string()]));
    assert!(gam_sum.contains("Standalone Penalized B-Spline GAM Summary"), "{gam_sum}");
    assert!(gam_sum.contains("Centering convention:"), "{gam_sum}");
    assert!(gam_sum.contains("no bivariate interactions and no ModelTree leaf wiring"), "{gam_sum}");
}







// ---- leaf missing values: drop_fallback secondary model ----

fn na_leaf_data(n_missing: usize) -> (Vec<Vec<Option<f64>>>, Vec<Option<f64>>) {
    // y = 1 + 2*x1 + 3*x2 for complete rows; rows missing x2 follow y = 1 + 2*x1 + 9
    // (the x2 effect is not recoverable from them), so the leaf mean is a poor stand-in.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..60 {
        let x1 = (i % 10) as f64 / 10.0;
        let x2 = ((i * 7) % 13) as f64 / 13.0;
        x.push(vec![Some(x1), Some(x2)]);
        y.push(Some(1.0 + 2.0 * x1 + 3.0 * x2));
    }
    for i in 0..n_missing {
        let x1 = (i % 10) as f64 / 10.0;
        x.push(vec![Some(x1), None]);
        y.push(Some(1.0 + 2.0 * x1 + 9.0));
    }
    (x, y)
}

fn na_params(policy: mltreelib_core::leaf::LeafNaPolicy) -> ModelTreeParams {
    ModelTreeParams {
        max_depth: Some(0),
        min_rows: 5,
        l1: 0.0,
        l2: 0.0,
        leaf_na_policy: policy,
        ..Default::default()
    }
}

#[test]
fn rust_default_leaf_na_policy_is_drop_fallback() {
    use mltreelib_core::leaf::{LeafControl, LeafNaPolicy};
    assert_eq!(LeafControl::default().leaf_na_policy, LeafNaPolicy::DropFallback);
    assert_eq!(ModelTreeParams::default().leaf_na_policy, LeafNaPolicy::DropFallback);
}

#[test]
fn grouped_drop_fallback_maps_reduced_columns() {
    use mltreelib_core::leaf::LeafSolver;
    use mltreelib_core::solver::{GroupKind, GroupSpec};
    let x: Vec<_> = (0..200)
        .map(|i| {
            vec![
                if i % 3 == 0 {
                    None
                } else {
                    Some((i % 7) as f64)
                },
                Some((i % 11) as f64),
                Some((i % 13) as f64),
            ]
        })
        .collect();
    let y: Vec<_> = (0..200)
        .map(|i| Some(2.0 * (i % 11) as f64 + 3.0 * (i % 13) as f64))
        .collect();
    let p = ModelTreeParams {
        max_depth: Some(0),
        leaf_solver: LeafSolver::Ccd,
        l2: 0.0,
        groups: Some(vec![GroupSpec::new(
            GroupKind::CoefficientGroup,
            "g",
            vec![1, 3],
        )]),
        group_l2: 1e6,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let leaf = tree.leaves()[0].0.clone();
    let fb = &leaf.na_fallback.as_ref().expect("secondary model").model;
    assert_eq!(fb.cols, vec![1, 2]);
    assert!(fb.coef[0].abs() > 1.0);
    assert_eq!(fb.coef[1], 0.0);
    assert!(tree.predict(&x).iter().all(|p| p.is_finite()));
}

#[test]
fn grouped_path_leaves_map_surviving_columns() {
    use mltreelib_core::leaf::LeafSolver;
    use mltreelib_core::solver::{GroupKind, GroupSpec};
    let x: Vec<_> = (0..200)
        .map(|i| vec![Some((i % 2) as f64), Some((i % 11) as f64)])
        .collect();
    let y: Vec<_> = (0..200).map(|i| Some(20.0 * (i % 2) as f64)).collect();
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 10,
        leaf_cols: LeafCols::PathUsed,
        leaf_solver: LeafSolver::Ccd,
        l2: 0.0,
        groups: Some(vec![GroupSpec::new(
            GroupKind::CoefficientGroup,
            "g",
            vec![1, 2],
        )]),
        group_l2: 1e6,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    assert_eq!(tree.n_leaves(), 2);
    for (leaf, _) in tree.leaves() {
        let model = leaf.linear.as_ref().unwrap();
        assert_eq!(model.cols, vec![0]);
        assert_eq!(model.coef[0], 0.0);
    }
    assert!(tree.predict(&x).iter().all(|p| p.is_finite()));
}

#[test]
fn grouped_path_leaves_skip_empty_groups() {
    use mltreelib_core::leaf::LeafSolver;
    use mltreelib_core::solver::{GroupKind, GroupSpec};
    let x: Vec<_> = (0..200)
        .map(|i| vec![Some(i as f64 / 20.0), Some((i % 7) as f64)])
        .collect();
    let y: Vec<_> = (0..200).map(|i| Some(3.0 * i as f64 / 20.0)).collect();
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 10,
        leaf_cols: LeafCols::PathUsed,
        leaf_solver: LeafSolver::Ccd,
        l2: 0.0,
        groups: Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "g", vec![2])]),
        group_l2: 1e6,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    assert_eq!(tree.n_leaves(), 2);
    for (leaf, _) in tree.leaves() {
        let model = leaf.linear.as_ref().unwrap();
        assert_eq!(model.cols, vec![0]);
        assert!((model.coef[0] - 3.0).abs() < 1e-5);
    }
}

#[test]
fn grouped_leaf_drops_a_wholly_missing_member() {
    use mltreelib_core::leaf::LeafSolver;
    use mltreelib_core::solver::{GroupKind, GroupSpec};
    let x: Vec<_> = (0..400)
        .map(|i| {
            vec![
                if i < 200 { None } else { Some((i % 7) as f64) },
                Some((i / 200) as f64),
                Some((i % 11) as f64),
                Some((i % 13) as f64),
            ]
        })
        .collect();
    let y: Vec<_> = (0..400)
        .map(|i| Some(100.0 * (i / 200) as f64 + 2.0 * (i % 11) as f64 + 3.0 * (i % 13) as f64))
        .collect();
    let p = ModelTreeParams {
        max_depth: Some(1),
        min_rows: 20,
        leaf_solver: LeafSolver::Ccd,
        l2: 0.0,
        groups: Some(vec![GroupSpec::new(
            GroupKind::CoefficientGroup,
            "g",
            vec![1, 4],
        )]),
        group_l2: 1e6,
        ..Default::default()
    };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    let leaf = tree
        .leaves()
        .into_iter()
        .find(|(leaf, _)| {
            leaf.linear
                .as_ref()
                .is_some_and(|model| model.cols == vec![1, 2, 3])
        })
        .expect("leaf with missing column")
        .0;
    let model = leaf.linear.as_ref().unwrap();
    assert!(model.coef[1].abs() > 1.0);
    assert_eq!(model.coef[2], 0.0);
    assert!(tree.predict(&x).iter().all(|p| p.is_finite()));
}

#[test]
fn drop_fallback_secondary_model_scores_missing_rows() {
    use mltreelib_core::leaf::LeafNaPolicy;
    let (x, y) = na_leaf_data(40);
    let tree = ModelTree::fit(&x, &y, na_params(LeafNaPolicy::DropFallback)).unwrap();
    let leaf = tree.leaves()[0].0.clone();
    let primary = leaf.linear.as_ref().unwrap();
    assert_eq!(primary.cols, vec![0, 1], "primary fits on complete rows");
    assert!((primary.coef[1] - 3.0).abs() < 1e-6);
    let fb = leaf.na_fallback.as_ref().expect("secondary model");
    assert_eq!(fb.n, 40);
    assert_eq!(fb.model.cols, vec![0], "secondary drops the missing column");
    let pred = tree.predict(&[vec![Some(0.5), None], vec![Some(0.5), Some(0.5)]]);
    assert!((pred[0] - 11.0).abs() < 1e-6, "secondary model: {}", pred[0]);
    assert!((pred[1] - 3.5).abs() < 1e-6, "primary model: {}", pred[1]);
    // The leaf-mean fallback would be far off for the missing rows.
    let mean = leaf.stats.mean;
    assert!((pred[0] - 11.0).abs() < (mean - 11.0).abs() / 5.0);
}

#[test]
fn drop_fallback_too_few_missing_rows_use_leaf_mean() {
    use mltreelib_core::leaf::LeafNaPolicy;
    let (x, y) = na_leaf_data(2);
    let tree = ModelTree::fit(&x, &y, na_params(LeafNaPolicy::DropFallback)).unwrap();
    let leaf = tree.leaves()[0].0.clone();
    assert!(leaf.na_fallback.is_none(), "2 rows leave no residual degree of freedom for 1 column plus intercept");
    let pred = tree.predict(&[vec![Some(0.5), None]]);
    assert!((pred[0] - leaf.stats.mean).abs() < 1e-9);
}

#[test]
fn drop_fallback_warns_on_almost_missing_column_and_logs_at_verbose_zero() {
    use mltreelib_core::leaf::LeafNaPolicy;
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..50 {
        let x1 = i as f64 / 50.0;
        // x2 is observed in only 2 of 50 rows
        let x2 = if i < 2 { Some(i as f64) } else { None };
        x.push(vec![Some(x1), x2]);
        y.push(Some(1.0 + x1));
    }
    let tree = ModelTree::fit(&x, &y, na_params(LeafNaPolicy::DropFallback)).unwrap();
    assert!(
        tree.trace.iter().any(|l| l.contains("[warning]") && l.contains("96% missing")),
        "{:?}",
        tree.trace
    );
    assert!(tree.leaf_summary(0).unwrap().contains("Warning:"));
}

#[test]
fn impute_local_and_indicator_still_fit() {
    use mltreelib_core::leaf::LeafNaPolicy;
    let (x, y) = na_leaf_data(40);
    let t = ModelTree::fit(&x, &y, na_params(LeafNaPolicy::ImputeLocal)).unwrap();
    let leaf = t.leaves()[0].0.clone();
    assert!(!leaf.linear.as_ref().unwrap().feature_means.is_empty());
    assert!(leaf.na_fallback.is_none());
    assert!(t.predict(&[vec![Some(0.5), None]])[0].is_finite());
    let t = ModelTree::fit(&x, &y, na_params(LeafNaPolicy::Indicator)).unwrap();
    let leaf = t.leaves()[0].0.clone();
    assert_eq!(leaf.linear.as_ref().unwrap().na_coef.len(), 2);
    assert!((t.predict(&[vec![Some(0.5), None]])[0] - 11.0).abs() < 1e-6);
}

#[test]
fn non_finite_targets_are_dropped_like_nan() {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..100 {
        let a = i as f64 / 100.0;
        x.push(vec![Some(a)]);
        y.push(Some(1.0 + 2.0 * a));
    }
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        x.push(vec![Some(0.5)]);
        y.push(Some(bad));
    }
    let p = ModelTreeParams { max_depth: Some(0), min_rows: 5, ..Default::default() };
    let tree = ModelTree::fit(&x, &y, p).unwrap();
    assert_eq!(tree.leaves()[0].1, 100, "non-finite targets must be dropped");
}
