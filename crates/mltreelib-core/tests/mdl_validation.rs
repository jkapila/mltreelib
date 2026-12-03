use mltreelib_core::family::LeafFamily;
use mltreelib_core::leaf::LeafKind;
use mltreelib_core::model_tree::{ModelTask, ModelTree, ModelTreeParams};
use mltreelib_core::prune::PruneCost;

#[test]
fn mdl_rejects_regression_targets_before_growth() {
    let x: Vec<_> = (0..30).map(|i| vec![Some(i as f64)]).collect();
    for task in [ModelTask::Auto, ModelTask::Regression] {
        for offset in [0.0, 0.25] {
            let y: Vec<_> = (0..30).map(|i| Some(i as f64 + offset)).collect();
            let error = ModelTree::fit(
                &x,
                &y,
                ModelTreeParams {
                    task,
                    leaf: LeafKind::Mean,
                    prune: PruneCost::Mdl,
                    ..Default::default()
                },
            )
            .err()
            .expect("regression MDL must not silently fit");
            assert!(error.contains("mdl") && error.contains("classification"), "{error}");
        }
    }
}

#[test]
fn explicit_regression_mdl_rejects_classification_gain() {
    let x: Vec<_> = (0..30).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<_> = (0..30).map(|i| Some(i as f64 + 0.25)).collect();
    let error = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            task: ModelTask::Regression,
            leaf: LeafKind::Mean,
            gain: GainFn::Gini,
            prune: PruneCost::Mdl,
            min_rows: 3,
            ..Default::default()
        },
    )
    .err()
    .expect("explicit regression must not bypass MDL validation through its gain");
    assert!(error.contains("mdl") && error.contains("classification"), "{error}");
}

#[test]
fn mdl_keeps_classification_and_other_regression_pruners_available() {
    let x: Vec<_> = (0..40).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<_> = (0..40).map(|i| Some(f64::from(i >= 20))).collect();
    let tree = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            leaf_family: LeafFamily::Binomial,
            leaf: LeafKind::Mean,
            prune: PruneCost::Mdl,
            min_rows: 3,
            ..Default::default()
        },
    )
    .unwrap();
    let predictions = tree.predict(&x);
    assert!(predictions[0] < predictions[39]);
    for gain in [GainFn::Gini, GainFn::Entropy, GainFn::GainRatio, GainFn::Twoing, GainFn::Hellinger] {
        let tree = ModelTree::fit(
            &x,
            &y,
            ModelTreeParams { leaf: LeafKind::Mean, gain, prune: PruneCost::Mdl, min_rows: 3, ..Default::default() },
        )
        .unwrap();
        let predictions = tree.predict(&x);
        assert!(predictions[0] < predictions[39]);
    }
    for prune in [PruneCost::None, PruneCost::Cp, PruneCost::Bic] {
        let tree = ModelTree::fit(
            &x,
            &y,
            ModelTreeParams { leaf: LeafKind::Mean, prune, min_rows: 3, ..Default::default() },
        )
        .unwrap();
        assert!(tree.predict(&x).iter().all(|v| v.is_finite()));
    }
}
use mltreelib_core::criteria::GainFn;
