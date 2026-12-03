use mltreelib_core::model_tree::{ClassValue, ModelTask, ModelTree, ModelTreeParams};

#[test]
fn model_task_defaults_to_auto() {
    assert_eq!(ModelTreeParams::default().task, ModelTask::Auto);
}

#[test]
fn typed_class_values_round_trip_and_old_models_default_task() {
    let x = vec![vec![Some(0.0)], vec![Some(1.0)]];
    let y = vec![Some(0.0), Some(1.0)];
    let mut tree = ModelTree::fit_named(
        vec!["x".to_string()],
        &x,
        &y,
        ModelTreeParams::default(),
    )
    .unwrap();
    tree.class_values = Some(vec![ClassValue::Integer(0), ClassValue::Integer(1)]);
    let json = tree.to_json().unwrap();
    let restored = ModelTree::from_json(&json).unwrap();
    assert_eq!(restored.params.task, ModelTask::Auto);
    assert_eq!(restored.class_values, tree.class_values);

    let mut old: serde_json::Value = serde_json::from_str(&json).unwrap();
    old["model"]["params"]
        .as_object_mut()
        .unwrap()
        .remove("task");
    old["model"]
        .as_object_mut()
        .unwrap()
        .remove("class_values");
    let old_json = serde_json::to_string(&old).unwrap();
    let old_restored = ModelTree::from_json(&old_json).unwrap();
    assert_eq!(old_restored.params.task, ModelTask::Auto);
    assert!(old_restored.class_values.is_none());
}
