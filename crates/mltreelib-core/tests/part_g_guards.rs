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
                leaf_solver: solver, l1: 1.0, l2, max_depth: Some(0), ..Default::default()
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
            group_l2: 1.0, max_depth: Some(0), ..Default::default()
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
        leaf_cols: LeafCols::PathUsed, l2: 1.0, max_depth: Some(0), ..Default::default()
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
            leaf_solver: solver, max_depth: Some(0), ..Default::default()
        }).err().expect("softmax must not ignore unsupported solver");
        assert!(error.contains("irls") && error.contains("lbfgs"), "{error}");
    }
    for solver in [LeafSolver::Auto, LeafSolver::Irls, LeafSolver::Lbfgs] {
        let error = ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, leaf_family: LeafFamily::Softmax,
            leaf_solver: solver, l1: 1.0, max_depth: Some(0), ..Default::default()
        }).err().expect("softmax must reject L1 penalty");
        assert!(error.contains("L1"), "{error}");
    }
    let tree = ModelTree::fit(&x, &y, ModelTreeParams {
        leaf: LeafKind::Linear, leaf_family: LeafFamily::Softmax,
        max_depth: Some(0), ..Default::default()
    }).unwrap();
    let summary = tree.leaf_summary(0).unwrap();
    assert!(summary.contains("multinomial logit (class 0 is the reference)"), "{summary}");
    assert!(!summary.contains("one-vs-rest"), "{summary}");
}

#[test]
fn grouped_auto_rejects_unsupported_linear_families() {
    use mltreelib_core::leaf::LeafControl;
    use mltreelib_core::solver::{GroupKind, GroupSpec};
    let groups = Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![1])]);
    let x: Vec<_> = (0..40).map(|i| vec![Some(i as f64 / 40.0)]).collect();
    let y: Vec<_> = (0..40).map(|i| Some((i % 3) as f64)).collect();
    for family in [LeafFamily::Binomial, LeafFamily::Poisson, LeafFamily::Probit,
        LeafFamily::Gamma, LeafFamily::Tweedie, LeafFamily::Tobit, LeafFamily::Softmax,
        LeafFamily::Quantile, LeafFamily::Huber, LeafFamily::Expectile,
        LeafFamily::NegativeBinomial, LeafFamily::Beta, LeafFamily::Survival,
        LeafFamily::Heteroscedastic, LeafFamily::Aft, LeafFamily::Cure, LeafFamily::Spline] {
        let control = LeafControl { leaf: LeafKind::Linear, family, groups: groups.clone(), group_l2: 1.0, ..Default::default() };
        assert!(control.validate_solver().is_err(), "direct validation accepted {family:?}");
        let cols = vec![x.iter().map(|row| row[0]).collect()];
        let raw_y: Vec<_> = y.iter().map(|v| v.unwrap()).collect();
        let weights = vec![1.0; y.len()];
        let rows: Vec<_> = (0..y.len()).collect();
        assert!(mltreelib_core::leaf::fit_leaf_model(&cols, &raw_y, &weights, &rows, &[], &[0], &control).is_err(), "direct fit accepted {family:?}");
        let mut tree = ModelTree::fit(&x, &y, ModelTreeParams { max_depth: Some(0), ..Default::default() }).unwrap();
        assert!(tree.retrain(&x, &y, control).is_err(), "retrain accepted {family:?}");
        let result = ModelTree::fit(&x, &y, ModelTreeParams { leaf: LeafKind::Linear, leaf_family: family, groups: groups.clone(), group_l2: 1.0, max_depth: Some(0), ..Default::default() });
        assert!(result.is_err(), "tree accepted {family:?}");
    }
}

#[test]
fn grouped_gaussian_auto_matches_explicit_ccd() {
    use mltreelib_core::solver::{GroupKind, GroupSpec};
    let x: Vec<_> = (0..40).map(|i| vec![Some(i as f64 / 40.0)]).collect();
    let y: Vec<_> = (0..40).map(|i| Some(i as f64 / 20.0)).collect();
    let params = ModelTreeParams { leaf: LeafKind::Linear, groups: Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![1])]), group_l2: 0.1, max_depth: Some(0), ..Default::default() };
    let auto = ModelTree::fit(&x, &y, params.clone()).unwrap();
    let ccd = ModelTree::fit(&x, &y, ModelTreeParams { leaf_solver: LeafSolver::Ccd, ..params }).unwrap();
    assert_eq!(auto.predict(&x), ccd.predict(&x));
}

#[test]
fn old_grouped_non_gaussian_snapshot_still_predicts() {
    use mltreelib_core::solver::{GroupKind, GroupSpec};
    let x: Vec<_> = (0..40).map(|i| vec![Some(i as f64 / 40.0)]).collect();
    let y: Vec<_> = (0..40).map(|i| Some(i as f64 / 20.0)).collect();
    let mut tree = ModelTree::fit(&x, &y, ModelTreeParams { leaf: LeafKind::Linear, max_depth: Some(0), ..Default::default() }).unwrap();
    tree.params.leaf_family = LeafFamily::Poisson;
    tree.params.groups = Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![1])]);
    tree.params.group_l2 = 1.0;
    let expected = tree.predict(&x);
    let restored = ModelTree::from_json(&tree.to_json().unwrap()).unwrap();
    assert_eq!(expected, restored.predict(&x));
}
