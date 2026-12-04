use mltreelib_core::family::LeafFamily;
use mltreelib_core::leaf::{LeafKind, LeafSolver};
use mltreelib_core::model_tree::{ModelTree, ModelTreeParams};

#[test]
fn negative_binomial_l1_is_not_silently_ignored() {
    let x: Vec<_> = (0..40).map(|i| vec![Some(i as f64 / 40.0)]).collect();
    let y: Vec<_> = (0..40).map(|i| Some((i % 5) as f64)).collect();
    for solver in [LeafSolver::Lbfgs, LeafSolver::Ccd,
        LeafSolver::CmaEs, LeafSolver::Shade, LeafSolver::NaturalGradient, LeafSolver::GeneticAlgorithm] {
        for l2 in [0.0, 1.0] {
            let result = ModelTree::fit(&x, &y, ModelTreeParams {
                leaf: LeafKind::Linear, leaf_family: LeafFamily::NegativeBinomial,
                leaf_solver: solver, l1: 1.0, l2, max_depth: 0, ..Default::default()
            });
            assert!(result.is_err(), "{solver:?} must reject unsupported NB L1");
            let error = result.err().unwrap();
            assert!(error.contains("L1") && error.contains("irls"), "{error}");
        }
    }
}

#[test]
fn unsupported_group_families_raise_before_leaf_fallback() {
    use mltreelib_core::solver::{GroupKind, GroupSpec};
    let x: Vec<_> = (0..40).map(|i| vec![Some(i as f64 / 40.0)]).collect();
    let y: Vec<_> = (0..40).map(|i| Some((i % 3) as f64)).collect();
    for family in [LeafFamily::NegativeBinomial, LeafFamily::Softmax] {
        assert!(ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, leaf_family: family, leaf_solver: LeafSolver::Ccd,
            groups: Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![1])]),
            group_l2: 1.0, max_depth: 0, ..Default::default()
        }).is_err(), "{family:?} groups must raise");
    }
}


#[test]
fn stochastic_guard_uses_selected_predictors() {
    use mltreelib_core::leaf::{LeafCols, LeafControl};
    let x: Vec<_> = (0..40).map(|i| (0..30).map(|j| Some(((i * (j+1)) % 17) as f64)).collect()).collect();
    let y: Vec<_> = (0..40).map(|i| Some((i % 5) as f64)).collect();
    let mut tree = ModelTree::fit(&x, &y, ModelTreeParams {
        leaf: LeafKind::Linear, leaf_solver: LeafSolver::CmaEs,
        leaf_cols: LeafCols::PathUsed, l2: 1.0, max_depth: 0, ..Default::default()
    }).unwrap();
    tree.retrain(&x, &y, LeafControl {
        leaf: LeafKind::Linear, solver: LeafSolver::CmaEs,
        leaf_features: Some(vec![0]), l2: 1.0, ..Default::default()
    }).unwrap();
    assert!(tree.predict(&x).iter().all(|v| v.is_finite()));
}

#[test]
fn softmax_unsupported_solvers_and_l1_raise_and_summary_names_multinomial() {
    let x: Vec<_> = (0..60).map(|i| vec![Some((i % 7) as f64)]).collect();
    let y: Vec<_> = (0..60).map(|i| Some((i % 3) as f64)).collect();
    for solver in [
        LeafSolver::Ccd,
        LeafSolver::CmaEs,
        LeafSolver::Shade,
        LeafSolver::NaturalGradient,
        LeafSolver::GeneticAlgorithm,
    ] {
        let error = ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, leaf_family: LeafFamily::Softmax,
            leaf_solver: solver, max_depth: 0, ..Default::default()
        }).err().expect("softmax must not ignore unsupported solver");
        assert!(error.contains("irls") && error.contains("lbfgs"), "{error}");
    }
    for solver in [LeafSolver::Auto, LeafSolver::Irls, LeafSolver::Lbfgs] {
        let error = ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, leaf_family: LeafFamily::Softmax,
            leaf_solver: solver, l1: 1.0, max_depth: 0, ..Default::default()
        }).err().expect("softmax must reject L1 penalty");
        assert!(error.contains("L1"), "{error}");
    }
    let tree = ModelTree::fit(&x, &y, ModelTreeParams {
        leaf: LeafKind::Linear, leaf_family: LeafFamily::Softmax,
        max_depth: 0, ..Default::default()
    }).unwrap();
    let summary = tree.leaf_summary(0).unwrap();
    assert!(summary.contains("multinomial logit (class 0 is the reference)"), "{summary}");
    assert!(!summary.contains("one-vs-rest"), "{summary}");
}
