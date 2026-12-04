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

#[test]
fn ccd_raw_penalties_use_given_columns() {
    use mltreelib_core::solver::groups::{GroupKind, GroupSpec};
    let x: Vec<_> = (0..40).map(|i| vec![Some(if i % 2 == 0 { -2.0 } else { 2.0 })]).collect();
    let y: Vec<_> = (0..40).map(|i| Some(if i % 2 == 0 { -1.0 } else { 7.0 })).collect();
    for (l1, l2, group_l2) in [(8.0, 0.0, 0.0), (8.0, 4.0, 0.0), (0.0, 0.0, 8.0)] {
        for standardize in [false, true] {
            let tree = ModelTree::fit(&x, &y, ModelTreeParams {
                leaf: LeafKind::Linear, leaf_solver: LeafSolver::Ccd,
                l1, l2, group_l2, standardize, max_depth: 0,
                groups: (group_l2 > 0.0).then(|| vec![GroupSpec::new(GroupKind::CoefficientGroup, "x", vec![1])]),
                ..Default::default()
            }).unwrap();
            let entries = tree.leaf_entries();
            let model = entries[0].0.linear.as_ref().unwrap();
            let scale = if standardize { 2.0 } else { 1.0 };
            let expected = (320.0 - (l1 + group_l2) * scale) / (160.0 + l2 * scale * scale);
            assert!((model.coef[0] - expected).abs() < 1e-7, "{l1} {l2} {group_l2} {standardize}: {:?}", model.coef);
        }
    }
}
