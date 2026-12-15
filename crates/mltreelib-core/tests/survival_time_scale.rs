//! Rank-based survival trees must not depend on the unit of time (issue #54).
use mltreelib_core::family::LeafFamily;
use mltreelib_core::model_tree::{ModelTree, ModelTreeParams};

type Xs = Vec<Vec<Option<f64>>>;

/// Deterministic exponential survival data: binary group (hazard ratio 3), a noise
/// column, exponential censoring; durations multiplied by `scale`.
fn scale_data(scale: f64) -> (Xs, Vec<Option<f64>>, Vec<f64>) {
    let mut s: u64 = 12345;
    let mut u = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let (mut x, mut d, mut e) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..600 {
        let g = if u() < 0.5 { 0.0 } else { 1.0 };
        let t = -u().ln() / if g == 1.0 { 3.0 } else { 1.0 };
        let c = -u().ln() * 2.0;
        x.push(vec![Some(g), Some(u())]);
        d.push(Some(t.min(c) * scale));
        e.push(if t <= c { 1.0 } else { 0.0 });
    }
    (x, d, e)
}

fn fit_scaled_family(family: LeafFamily, scale: f64) -> (ModelTree, Xs, Vec<Vec<f64>>) {
    let (x, d, e) = scale_data(scale);
    let mut p = ModelTreeParams::default();
    p.max_depth = Some(3);
    p.leaf_family = family;
    p.events = Some(e);
    p.seed = 1;
    let tree = ModelTree::fit(&x, &d, p).expect("fit");
    let times: Vec<f64> = [0.1, 0.3, 0.7, 1.2].iter().map(|t| t * scale).collect();
    let surv = tree.predict_survival(&x, &times).expect("predict survival");
    (tree, x, surv)
}

fn fit_scaled(scale: f64) -> (ModelTree, Xs, Vec<Vec<f64>>) {
    fit_scaled_family(LeafFamily::Survival, scale)
}

#[test]
fn survival_structure_and_predictions_are_invariant_to_time_scale() {
    let (t1, _, s1) = fit_scaled(1.0);
    assert!(t1.n_leaves() > 1, "the group effect must be found");
    for scale in [0.01, 100.0] {
        let (t, _, s) = fit_scaled(scale);
        assert_eq!(t.n_leaves(), t1.n_leaves(), "scale {scale}");
        for (a, b) in s1.iter().flatten().zip(s.iter().flatten()) {
            assert!((a - b).abs() <= 1e-12 * a.abs().max(1e-300), "scale {scale}: {a} vs {b}");
        }
    }
}

#[test]
fn aft_cure_spline_structure_is_invariant_to_time_scale() {
    for family in [LeafFamily::Aft, LeafFamily::Cure, LeafFamily::Spline] {
        let (t1, _, _) = fit_scaled_family(family, 1.0);
        assert!(t1.n_leaves() > 1, "{family:?} must split at scale 1.0");
        for scale in [0.01, 100.0] {
            let (t, _, _) = fit_scaled_family(family, scale);
            assert_eq!(
                t.n_leaves(),
                t1.n_leaves(),
                "{family:?} leaf count changed at scale {scale}"
            );
        }
    }
}

#[test]
fn survival_tree_splits_on_effect_with_short_durations() {
    let (t, x, s) = fit_scaled(0.01);
    assert!(t.n_leaves() >= 2);
    let g0 = x.iter().position(|r| r[0] == Some(0.0)).unwrap();
    let g1 = x.iter().position(|r| r[0] == Some(1.0)).unwrap();
    assert!(s[g0][1] > s[g1][1], "low-hazard group must survive longer");
}
