use mltreelib_core::criteria::GainFn;
use mltreelib_core::family::LeafFamily;
use mltreelib_core::leaf::LeafKind;
use mltreelib_core::model_tree::{ModelTree, ModelTreeParams};
use mltreelib_core::prune::PruneCost;

#[test]
fn survival_deviance_is_a_validation_error_before_scanning() {
    let x: Vec<_> = (1..=12).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<_> = (1..=12).map(|i| Some(i as f64)).collect();
    let error = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            leaf_family: LeafFamily::Survival,
            leaf: LeafKind::Mean,
            gain: GainFn::Deviance,
            max_depth: Some(2),
            min_rows: 2,
            prune: PruneCost::None,
            events: Some(vec![1.0; 12]),
            ..Default::default()
        },
    )
    .err()
    .expect("unsupported survival gain must return an error");
    assert!(error.contains("deviance") && error.contains("survival"), "{error}");
}

#[test]
fn supported_survival_gains_still_fit() {
    let x: Vec<_> = (1..=12).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<_> = (1..=12).map(|i| Some(i as f64)).collect();
    for gain in [GainFn::Sse, GainFn::LogRank] {
        let tree = ModelTree::fit(
            &x,
            &y,
            ModelTreeParams {
                leaf_family: LeafFamily::Survival,
                leaf: LeafKind::Mean,
                gain,
                max_depth: Some(1),
                min_rows: 2,
                prune: PruneCost::None,
                events: Some(vec![1.0; 12]),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(tree.predict(&x).iter().all(|p| p.is_finite()));
    }
}
