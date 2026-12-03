use mltreelib_core::leaf::{LeafKind, LeafSolver};
use mltreelib_core::model_tree::{ModelTree, ModelTreeParams};
use mltreelib_core::solver::{GroupKind, GroupSpec};

#[test]
fn non_ccd_models_reject_group_controls_before_fallback() {
    let x: Vec<_> = (0..12).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<_> = (0..12).map(|i| Some(i as f64 + 0.25)).collect();
    for solver in [
        LeafSolver::Irls,
        LeafSolver::Lbfgs,
        LeafSolver::Shade,
        LeafSolver::CmaEs,
        LeafSolver::NaturalGradient,
        LeafSolver::GeneticAlgorithm,
    ] {
        for groups_only in [true, false] {
            let params = ModelTreeParams {
                leaf: LeafKind::Linear,
                leaf_solver: solver,
                groups: groups_only
                    .then(|| vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![0])]),
                group_l2: if groups_only { 0.0 } else { 1.0 },
                max_depth: 0,
                ..Default::default()
            };
            let error = ModelTree::fit(&x, &y, params)
                .err()
                .expect("unsupported group controls");
            assert!(error.contains("solver=\"ccd\""), "{error}");
        }
    }
}

#[test]
fn retrain_rejects_group_controls_before_mutating_model() {
    use mltreelib_core::leaf::LeafControl;
    let x: Vec<_> = (0..12).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<_> = (0..12).map(|i| Some(2.0 * i as f64 + 0.25)).collect();
    let mut tree = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            leaf: LeafKind::Linear,
            max_depth: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let before = tree.predict(&x);
    let error = tree
        .retrain(
            &x,
            &y,
            LeafControl {
                leaf: LeafKind::Linear,
                solver: LeafSolver::Irls,
                group_l2: 1.0,
                ..Default::default()
            },
        )
        .expect_err("unsupported retrain group controls");
    assert!(error.contains("solver=\"ccd\""), "{error}");
    assert_eq!(before, tree.predict(&x));
}
