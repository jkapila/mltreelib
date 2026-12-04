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
            l1: 8.0, l2: 0.0, standardize: false, max_depth: 0, ..Default::default()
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
                l1, l2, group_l2, standardize, max_depth: 0,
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
                max_depth: 0, ..Default::default()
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
                max_depth: 0, ..Default::default()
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
        leaf: LeafKind::Linear, max_depth: 0, ..Default::default()
    }).unwrap();
    let summary = tree.leaf_summary(0).unwrap();
    assert!(summary.contains("converged=true") && summary.contains("iterations=") && summary.contains("final_objective_gap="), "{summary}");
    assert_eq!(tree.report().diagnostics.converged, Some(true));
    assert!(tree.trace.iter().any(|s| s.contains("final_objective_gap=")));
}
