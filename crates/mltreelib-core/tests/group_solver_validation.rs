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
                groups: Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![1])]),
                group_l2: if groups_only { 0.0 } else { 1.0 },
                max_depth: Some(0),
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
            max_depth: Some(0),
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
                groups: Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![1])]),
                group_l2: 1.0,
                ..Default::default()
            },
        )
        .expect_err("unsupported retrain group controls");
    assert!(error.contains("solver=\"ccd\""), "{error}");
    assert_eq!(before, tree.predict(&x));
}

#[test]
fn invalid_group_members_raise_before_fit_and_retrain() {
    use mltreelib_core::leaf::LeafControl;
    let x: Vec<_> = (0..20).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<_> = (0..20).map(|i| Some(2.0 * i as f64 + 0.25)).collect();
    for member in [0, 2, 99] {
        let groups = Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![member])]);
        let error = ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, leaf_solver: LeafSolver::Ccd,
            groups: groups.clone(), group_l2: 1.0, max_depth: Some(0),
            ..Default::default()
        }).err().expect("invalid group member must raise");
        assert!(error.contains("Intercept") || error.contains("out of range"), "{error}");
        let mut model = ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, max_depth: Some(0), ..Default::default()
        }).unwrap();
        let before = model.predict(&x);
        assert!(model.retrain(&x, &y, LeafControl {
            leaf: LeafKind::Linear, solver: LeafSolver::Ccd,
            groups, group_l2: 1.0, ..Default::default()
        }).is_err());
        assert_eq!(model.predict(&x), before);
    }
}

#[test]
fn groups_reject_indices_outside_explicit_leaf_features() {
    use mltreelib_core::leaf::LeafControl;
    let x: Vec<_> = (0..20).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<_> = (0..20).map(|i| Some(i as f64)).collect();
    let mut tree = ModelTree::fit(&x, &y, ModelTreeParams::default()).unwrap();
    let before = tree.predict(&x);
    let error = tree.retrain(&x, &y, LeafControl {
        leaf: LeafKind::Linear,
        solver: LeafSolver::Ccd,
        leaf_features: Some(vec![]),
        groups: Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![1])]),
        group_l2: 1.0,
        ..Default::default()
    }).expect_err("explicit selection must reject excluded group member");
    assert!(error.contains("out of range"), "{error}");
    assert_eq!(before, tree.predict(&x));
}

#[test]
fn positive_group_penalty_requires_coefficient_groups() {
    use mltreelib_core::solver::{solve_ccd, CcdOptions, DenseView};
    let dense_x = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
    let dense_y = vec![0.5, 1.5, 2.5, 3.5];
    let view = DenseView::new(&dense_x, &dense_y, None, true);
    let options = CcdOptions { group_l2: 1.0, ..Default::default() };
    assert_eq!(solve_ccd(&view, &options, None).unwrap_err(), "group_l2 > 0 requires groups");
    let panel = CcdOptions {
        groups: Some(vec![GroupSpec::new(GroupKind::PanelEntity, "panel", vec![0, 1])]),
        ..options
    };
    assert_eq!(solve_ccd(&view, &panel, None).unwrap_err(), "group_l2 > 0 requires groups");
    let x: Vec<_> = dense_x.iter().map(|r| vec![Some(r[0])]).collect();
    let y: Vec<_> = dense_y.iter().copied().map(Some).collect();
    for solver in [LeafSolver::Auto, LeafSolver::Ccd, LeafSolver::Irls] {
        let err = ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, leaf_solver: solver, group_l2: 1.0,
            max_depth: Some(0), ..Default::default()
        }).err().expect("group penalty without groups must fail");
        assert_eq!(err, "group_l2 > 0 requires groups");
    }
    let mut tree = ModelTree::fit(&x, &y, ModelTreeParams::default()).unwrap();
    let before = tree.predict(&x);
    let error = tree.retrain(&x, &y, mltreelib_core::leaf::LeafControl {
        leaf: LeafKind::Linear, solver: LeafSolver::Ccd, group_l2: 1.0,
        ..Default::default()
    }).unwrap_err();
    assert_eq!(error, "group_l2 > 0 requires groups");
    assert_eq!(before, tree.predict(&x));
}
