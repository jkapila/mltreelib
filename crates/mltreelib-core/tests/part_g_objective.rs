use mltreelib_core::family::LeafFamily;
use mltreelib_core::leaf::{LeafKind, LeafSolver};
use mltreelib_core::model_tree::{ModelTree, ModelTreeParams};

#[test]
fn irls_raw_l1_uses_given_columns() {
    let x: Vec<_> = (0..40).map(|i| vec![Some(if i % 2 == 0 { -2.0 } else { 2.0 })]).collect();
    for family in [LeafFamily::Gaussian, LeafFamily::Poisson] {
        let y: Vec<_> = (0..40).map(|i| Some(if family == LeafFamily::Gaussian {
            if i % 2 == 0 { -1.0 } else { 7.0 }
        } else if i % 2 == 0 { 1.0 } else { 9.0 })).collect();
        let tree = ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, leaf_family: family, leaf_solver: LeafSolver::Irls,
            l1: 8.0, l2: 0.0, standardize: false, max_depth: Some(0), ..Default::default()
        }).unwrap();
        let entries = tree.leaf_entries();
        let model = entries[0].0.linear.as_ref().unwrap();
        let expected = if family == LeafFamily::Gaussian { 1.95 } else { (8.9_f64 / 1.1).ln() / 4.0 };
        assert!((model.coef[0] - expected).abs() < 1e-7, "{family:?}: {:?}", model.coef);
    }
}

#[test]
fn ccd_raw_penalties_use_given_columns() {
    use mltreelib_core::solver::groups::{GroupKind, GroupSpec};
    let x: Vec<_> = (0..40).map(|i| vec![Some(if i % 2 == 0 { -2.0 } else { 2.0 })]).collect();
    let y: Vec<_> = (0..40).map(|i| Some(if i % 2 == 0 { -1.0 } else { 7.0 })).collect();
    for (l1, l2, group_l2) in [(8.0, 0.0, 0.0), (8.0, 4.0, 0.0), (0.0, 0.0, 8.0)] {
        for standardize in [false, true] {
            let tree = ModelTree::fit(&x, &y, ModelTreeParams {
                leaf: LeafKind::Linear, leaf_solver: LeafSolver::Ccd,
                l1, l2, group_l2, standardize, max_depth: Some(0),
                groups: (group_l2 > 0.0).then(|| vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![1])]),
                ..Default::default()
            }).unwrap();
            let entries = tree.leaf_entries();
            let model = entries[0].0.linear.as_ref().unwrap();
            let scale = if standardize { 2.0 } else { 1.0 };
            let expected = (320.0 - (l1 + group_l2) * scale) / (160.0 + l2 * scale * scale);
            assert!((model.coef[0] - expected).abs() < 1e-7, "{l1} {l2} {group_l2} {standardize}: {:?}", model.coef);
        }
    }
}

#[test]
fn nb_elastic_net_satisfies_fixed_shape_score() {
    let x: Vec<_> = (0..80).map(|i| vec![Some(if i % 2 == 0 { -2.0 } else { 2.0 })]).collect();
    let y: Vec<_> = (0..80).map(|i| Some(if i % 2 == 0 { 1.0 } else { 9.0 })).collect();
    for standardize in [false, true] {
        for l2 in [0.0, 4.0] {
            let tree = ModelTree::fit(&x, &y, ModelTreeParams {
                leaf: LeafKind::Linear, leaf_family: LeafFamily::NegativeBinomial,
                l1: 8.0, l2, standardize, nb_alpha: Some(0.5),
                max_depth: Some(0), ..Default::default()
            }).expect("NB elastic net must fit");
            let entries = tree.leaf_entries();
            let m = entries[0].0.linear.as_ref().unwrap();
            let lo = (m.intercept - 2.0 * m.coef[0]).exp();
            let hi = (m.intercept + 2.0 * m.coef[0]).exp();
            let a = 40.0 * (lo - 1.0) / (1.0 + 0.5 * lo);
            let b = 40.0 * (hi - 9.0) / (1.0 + 0.5 * hi);
            let scale = if standardize { 2.0 } else { 1.0 };
            assert!((a + b).abs() < 1e-5, "intercept score: {}", a+b);
            assert!((-2.0*a + 2.0*b + 8.0*scale + l2*scale*scale*m.coef[0]).abs() < 1e-5);
        }
    }
}

#[test]
fn stochastic_high_dimensional_penalties_change_fit() {
    let x: Vec<Vec<Option<f64>>> = (0..100).map(|i| (0..20).map(|j|
        Some(((i+1) as f64 * (j+1) as f64 * 0.17).sin())).collect()).collect();
    let y: Vec<_> = x.iter().map(|row| Some(2.0 + 3.0*row[0].unwrap())).collect();
    for solver in [LeafSolver::CmaEs, LeafSolver::Shade, LeafSolver::NaturalGradient, LeafSolver::GeneticAlgorithm] {
        let mut norms = Vec::new();
        for l1 in [0.0, 150.0] {
            let tree = ModelTree::fit(&x, &y, ModelTreeParams {
                leaf: LeafKind::Linear, leaf_solver: solver, l1, l2: 0.0,
                max_depth: Some(0), ..Default::default()
            }).expect("stochastic full-objective fit");
            norms.push(tree.leaf_entries()[0].0.linear.as_ref().unwrap().coef.iter().map(|v|v.abs()).sum::<f64>());
        }
        assert!(norms[1] < norms[0] * 0.5, "{solver:?}: {norms:?}");
    }
}

#[test]
fn linear_convergence_is_public_data() {
    let x: Vec<_> = (0..40).map(|i| vec![Some(i as f64 / 20.0)]).collect();
    let y: Vec<_> = (0..40).map(|i| Some(1.0 + 2.0*i as f64/20.0)).collect();
    let tree = ModelTree::fit(&x, &y, ModelTreeParams {
        leaf: LeafKind::Linear, max_depth: Some(0), ..Default::default()
    }).unwrap();
    let summary = tree.leaf_summary(0).unwrap();
    assert!(summary.contains("converged=true") && summary.contains("iterations=") && summary.contains("final_objective_gap="), "{summary}");
    assert_eq!(tree.report().diagnostics.converged, Some(true));
    assert!(tree.trace.iter().any(|s| s.contains("final_objective_gap=")));
}

#[test]
fn softmax_multinomial_matches_weighted_class_frequencies_and_ridge_score() {
    let x = vec![vec![Some(-2.0)]; 3]
        .into_iter()
        .chain(vec![vec![Some(2.0)]; 3])
        .collect::<Vec<_>>();
    let y = [Some(0.0), Some(1.0), Some(2.0), Some(0.0), Some(1.0), Some(2.0)];
    let w = [6.0, 1.0, 3.0, 1.0, 7.0, 2.0];
    for solver in [LeafSolver::Irls, LeafSolver::Lbfgs] {
        for (l2, standardize) in [(0.0, false), (4.0, false), (4.0, true)] {
            let tree = ModelTree::fit_weighted(
                &x,
                &y,
                &w,
                ModelTreeParams {
                    leaf: LeafKind::Linear,
                    leaf_family: LeafFamily::Softmax,
                    leaf_solver: solver,
                    max_depth: Some(0),
                    l2,
                    standardize,
                    // This checks the fitted model itself, not the smoothed report.
                    class_smooth: Some(0.0),
                    ..Default::default()
                },
            )
            .unwrap();
            let prediction = tree.predict_proba_matrix(&[x[0].clone(), x[3].clone()]).unwrap();
            let (lo, hi) = (&prediction[0], &prediction[1]);
            if l2 == 0.0 {
                for (actual, expected) in lo.iter().chain(hi).zip(w.map(|n| n / 10.0)) {
                    assert!((actual - expected).abs() < 1e-7, "{solver:?}: {prediction:?}");
                }
            }
            for class in 1..3 {
                let slope = ((hi[class] / hi[0]).ln() - (lo[class] / lo[0]).ln()) / 4.0;
                let lo_error = 10.0 * lo[class] - w[class];
                let hi_error = 10.0 * hi[class] - w[3 + class];
                let penalty_scale = if standardize { 4.0 } else { 1.0 };
                assert!((lo_error + hi_error).abs() < 1e-6, "{solver:?}: {prediction:?}");
                assert!(
                    (2.0 * (hi_error - lo_error) + l2 * penalty_scale * slope).abs() < 1e-6,
                    "{solver:?}: {prediction:?}"
                );
            }
            assert_eq!(tree.report().diagnostics.converged, Some(true));
        }
    }
}

#[test]
fn ccd_nonfinite_objective_falls_back_with_reason() {
    let x: Vec<_> = (0..30).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<_> = (0..30).map(|i| Some(if i % 2 == 0 { 1e200 } else { -1e200 })).collect();
    for solver in [LeafSolver::Ccd, LeafSolver::Auto] {
        let groups = (solver == LeafSolver::Auto).then(|| vec![
            mltreelib_core::solver::GroupSpec::new(
                mltreelib_core::solver::GroupKind::CoefficientGroup, "g", vec![1],
            )
        ]);
        let tree = ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, leaf_solver: solver, groups, max_depth: Some(0),
            ..Default::default()
        }).unwrap();
        let leaf = tree.leaf_entries()[0].0;
        let status = leaf.linear_convergence().expect("failure must be reported");
        assert!(!status.converged);
        assert!(status.stop_reason.contains("non-finite"), "{status:?}");
        assert!(tree.predict(&x).iter().all(|v| v.is_finite()));
    }
}

#[test]
fn tobit_default_matches_lbfgs_for_censored_data() {
    for (xs, ys) in [
        (vec![-1.0, -0.5, 0.5, 1.0], vec![0.0, 0.0, 0.5, 1.0]),
        (vec![-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0]),
    ] {
        let x: Vec<_> = xs.iter().map(|&v| vec![Some(v)]).collect();
        let y: Vec<_> = ys.iter().copied().map(Some).collect();
        let fit = |solver| ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, leaf_family: LeafFamily::Tobit, leaf_solver: solver,
            max_depth: Some(0), min_rows: 1, l2: 0.0, ..Default::default()
        }).unwrap();
        let a = fit(LeafSolver::Auto);
        let b = fit(LeafSolver::Lbfgs);
        let ae = a.leaf_entries();
        let be = b.leaf_entries();
        let am = ae[0].0.linear.as_ref().unwrap();
        let bm = be[0].0.linear.as_ref().unwrap();
        assert!((am.intercept - bm.intercept).abs() < 1e-5, "{} {}", am.intercept, bm.intercept);
        assert!((am.coef[0] - bm.coef[0]).abs() < 1e-5, "{} {}", am.coef[0], bm.coef[0]);
    }
}
