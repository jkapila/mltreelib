use mltreelib_core::model_tree::{ModelTree, ModelTreeParams};

fn fit() -> (ModelTree, Vec<Vec<Option<f64>>>) {
    // "narrow" spans 0..0.02 in training; "wide" spans 0..10.
    let wide: Vec<f64> = (0..200).map(|i| (i % 20) as f64 / 2.0).collect();
    let narrow: Vec<f64> = (0..200).map(|i| (i % 7) as f64 / 300.0).collect();
    let y: Vec<Option<f64>> = wide
        .iter()
        .zip(&narrow)
        .map(|(a, b)| Some(2.0 * a + 400.0 * b))
        .collect();
    let rows: Vec<Vec<Option<f64>>> = wide
        .iter()
        .zip(&narrow)
        .map(|(&a, &b)| vec![Some(a), Some(b)])
        .collect();
    let params = ModelTreeParams {
        max_depth: Some(0),
        ..ModelTreeParams::default()
    };
    let names = vec!["wide".to_string(), "narrow".to_string()];
    let tree = ModelTree::fit_named(names, &rows, &y, params).unwrap();
    (tree, rows)
}

#[test]
fn far_row_is_reported_with_its_column_and_prediction_is_untouched() {
    let (tree, _) = fit();
    let far = vec![vec![Some(5.0), Some(30.0)]];
    let (preds, warning) = tree.predict_checked(&far);
    assert_eq!(preds, tree.predict(&far));
    let warning = warning.expect("far row is flagged");
    assert!(warning.starts_with("1 of 1 predictions"), "{warning}");
    assert!(warning.contains("Column 'narrow' = 30"), "{warning}");

    let restored = ModelTree::from_json(&tree.to_json().unwrap()).unwrap();
    assert_eq!(
        restored.predict_checked(&far).1.as_deref(),
        Some(warning.as_str())
    );
}

#[test]
fn training_rows_are_not_reported() {
    let (tree, rows) = fit();
    assert_eq!(tree.predict_checked(&rows).1, None);
}
