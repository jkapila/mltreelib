use mltreelib_core::leaf::LeafKind;
use mltreelib_core::model_tree::{ModelTree, ModelTreeParams};

fn fixture() -> (Vec<Vec<Option<f64>>>, Vec<Option<f64>>) {
    let x = (0..600).map(|i| vec![Some(i as f64)]).collect();
    let y = (0..600).map(|i| Some(2.0_f64.powi(i / 30))).collect();
    (x, y)
}

fn fitted(depth: Option<usize>) -> ModelTree {
    let (x, y) = fixture();
    ModelTree::fit(&x, &y, ModelTreeParams {
        max_depth: depth, min_rows: 5, verbose: 2, leaf: LeafKind::Mean, prune: mltreelib_core::prune::PruneCost::None, ..Default::default()
    }).unwrap()
}

#[test]
fn unlimited_depth_grows_beyond_default_and_keeps_child_limits() {
    let unlimited = fitted(None);
    let six = fitted(Some(6));
    let zero = fitted(Some(0));
    assert!(unlimited.profiles().iter().map(|p| p.depth).max().unwrap() > 6);
    assert!(unlimited.leaf_entries().iter().all(|(leaf, _, _, _)| leaf.stats.n >= 5));
    assert!(unlimited.trace.iter().all(|line| !line.contains("reason=max_depth")));
    assert!(six.profiles().iter().all(|p| p.depth <= 6));
    let (x, y) = fixture();
    let default = ModelTree::fit(&x, &y, ModelTreeParams {
        min_rows: 5, leaf: LeafKind::Mean, prune: mltreelib_core::prune::PruneCost::None,
        ..Default::default()
    }).unwrap();
    assert_eq!(six.split_paths(), default.split_paths());
    assert_eq!(six.predict(&x), default.predict(&x));
    assert_eq!(zero.leaf_entries().len(), 1);
}

#[test]
fn depth_snapshot_roundtrips_and_old_integer_loads() {
    for depth in [None, Some(3)] {
        let tree = fitted(depth);
        let json = tree.to_json().unwrap();
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["model"]["params"]["max_depth"], serde_json::json!(depth));
        assert_eq!(ModelTree::from_json(&json).unwrap().params.max_depth, depth);
        assert_eq!(ModelTree::from_bytes(&tree.to_bytes().unwrap()).unwrap().params.max_depth, depth);
    }
    let old = fitted(Some(3)).to_json().unwrap();
    assert_eq!(ModelTree::from_json(&old).unwrap().params.max_depth, Some(3));
}
