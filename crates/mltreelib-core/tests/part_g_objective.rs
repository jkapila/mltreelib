use mltreelib_core::family::LeafFamily;
use mltreelib_core::leaf::{LeafKind, LeafSolver};
use mltreelib_core::model_tree::{ModelTree, ModelTreeParams};

#[test]
fn irls_raw_l1_uses_given_columns() {
    let x: Vec<_> = (0..40).map(|i| vec![Some(if i % 2 == 0 { -2.0 } else { 2.0 })]).collect();
    for family in [LeafFamily::Gaussian, LeafFamily::Poisson] {
        let y: Vec<_> = (0..40).map(|i| Some(if family == LeafFamily::Gaussian {
            if i % 2 == 0 { -1.0 } else { 7.0 }
        } else if i % 2 == 0 { 1.0 } else { 9.0 })).collect();
        let tree = ModelTree::fit(&x, &y, ModelTreeParams {
            leaf: LeafKind::Linear, leaf_family: family, leaf_solver: LeafSolver::Irls,
            l1: 8.0, l2: 0.0, standardize: false, max_depth: 0, ..Default::default()
        }).unwrap();
        let entries = tree.leaf_entries();
        let model = entries[0].0.linear.as_ref().unwrap();
        let expected = if family == LeafFamily::Gaussian { 1.95 } else { (8.9_f64 / 1.1).ln() / 4.0 };
        assert!((model.coef[0] - expected).abs() < 1e-7, "{family:?}: {:?}", model.coef);
    }
}
