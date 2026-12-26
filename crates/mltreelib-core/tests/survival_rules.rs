use mltreelib_core::family::LeafFamily;
use mltreelib_core::leaf::LeafKind;
use mltreelib_core::model_tree::{ModelTree, ModelTreeParams};
use mltreelib_core::prune::PruneCost;

fn survival_stump(event: f64) -> (ModelTree, Vec<Vec<Option<f64>>>) {
    let x: Vec<_> = (1..=8).map(|i| vec![Some(i as f64)]).collect();
    let y: Vec<_> = (1..=8).map(|i| Some(i as f64)).collect();
    let tree = ModelTree::fit(
        &x,
        &y,
        ModelTreeParams {
            leaf_family: LeafFamily::Survival,
            leaf: LeafKind::Mean,
            max_depth: Some(0),
            min_rows: 2,
            prune: PruneCost::None,
            events: Some(vec![event; 8]),
            ..Default::default()
        },
    )
    .unwrap();
    (tree, x)
}

#[test]
fn survival_rule_displays_hand_checked_km_median() {
    let (tree, x) = survival_stump(1.0);
    let rules = tree.extract_rules(None, None, false, 0.25);
    assert_eq!(rules.rules[0].prediction, 4.0);
    assert_eq!(rules.predict(&x), tree.predict(&x));
    assert!(rules.rules[0].to_string().contains("survival median_time = 4.0000"));
    assert!(rules.to_text().contains("default cover-weighted survival fallback = 4.0000"));
}

#[test]
fn survival_rule_does_not_report_last_censoring_time_as_a_median() {
    let (tree, x) = survival_stump(0.0);
    let rules = tree.extract_rules(None, None, false, 0.25);
    assert_eq!(rules.rules[0].prediction, 8.0);
    assert_eq!(rules.predict(&x), tree.predict(&x));
    let text = rules.rules[0].to_string();
    assert!(text.contains("survival median_time = not reached"), "{text}");
    assert!(text.contains("S_min=1.0000"), "{text}");
    assert!(rules.to_text().contains("default cover-weighted survival fallback = 8.0000"));
}
