//! Classifier leaves (Spec 23) against values computed from the formulas.

use mltreelib_core::leaf::{LeafKind, LeafNaPolicy};
use mltreelib_core::leaf_classical::{
    fit, ClassifierData, ClassifierFit, ClassifierKind, ClassifierModel, ClassifierParams,
};

type Cols = Vec<Vec<Option<f64>>>;

fn cols(values: &[&[f64]]) -> Cols {
    values.iter().map(|c| c.iter().map(|&v| Some(v)).collect()).collect()
}

fn run(
    kind: ClassifierKind,
    x: &Cols,
    y: &[f64],
    w: &[f64],
    params: &ClassifierParams,
    l2: f64,
) -> ClassifierModel {
    let rows: Vec<usize> = (0..y.len()).collect();
    let chosen: Vec<usize> = (0..x.len()).collect();
    let n_classes = y.iter().fold(0, |m, &v| (v as usize + 1).max(m));
    let data = ClassifierData { cols: x, y, w, rows: &rows, chosen: &chosen, n_classes };
    fit(kind, &data, params, LeafNaPolicy::DropFallback, l2, true)
}

fn proba(model: &ClassifierModel, row: &[f64]) -> Vec<f64> {
    model.proba(|c| Some(row[c]))
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b}");
}

fn logistic(t: f64) -> f64 {
    1.0 / (1.0 + (-t).exp())
}

fn normal(x: f64, mean: f64, var: f64) -> f64 {
    (-(x - mean).powi(2) / (2.0 * var)).exp() / (2.0 * std::f64::consts::PI * var).sqrt()
}

fn settings(lda_shrinkage: f64, rda_lambda: f64, rda_gamma: f64) -> ClassifierParams {
    ClassifierParams {
        lda_shrinkage: Some(lda_shrinkage),
        rda_lambda,
        rda_gamma,
        ..Default::default()
    }
}

#[test]
fn lda_matches_the_two_gaussian_formula() {
    // Means 1 and 5, pooled ML variance 2/3: logit = (5 - 1) / (2/3) * (x - 3).
    let x = cols(&[&[0.0, 1.0, 2.0, 4.0, 5.0, 6.0]]);
    let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let params = settings(0.0, 1.0, 0.0);
    let lda = run(ClassifierKind::Lda, &x, &y, &[1.0; 6], &params, 0.0);
    let rda = run(ClassifierKind::Rda, &x, &y, &[1.0; 6], &params, 0.0);
    for v in [2.5, 3.0, 3.2, 4.0] {
        close(proba(&lda, &[v])[1], logistic(6.0 * (v - 3.0)), 1e-12);
        close(proba(&rda, &[v])[1], logistic(6.0 * (v - 3.0)), 1e-12);
    }
}

#[test]
fn rda_with_zero_interpolation_is_qda() {
    let x = cols(&[&[0.0, 1.0, 2.0, 4.0, 6.0, 8.0]]);
    let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let qda = run(ClassifierKind::Rda, &x, &y, &[1.0; 6], &settings(0.0, 0.0, 0.0), 0.0);
    for v in [-2.0, 1.5, 3.0, 7.0] {
        let (a, b) = (normal(v, 1.0, 2.0 / 3.0), normal(v, 6.0, 8.0 / 3.0));
        close(proba(&qda, &[v])[1], b / (a + b), 1e-12);
    }
}

#[test]
fn full_shrinkage_is_diagonal_lda() {
    let x = cols(&[&[0.0, 1.0, 2.0, 4.0, 5.0, 6.0], &[1.0, 2.5, 2.0, 3.0, 4.0, 6.0]]);
    let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let model = run(ClassifierKind::Lda, &x, &y, &[1.0; 6], &settings(1.0, 0.0, 0.0), 0.0);
    let pooled = |j: usize| -> (f64, f64, f64) {
        let v: Vec<f64> = x[j].iter().map(|v| v.unwrap()).collect();
        let (a, b) = (v[..3].iter().sum::<f64>() / 3.0, v[3..].iter().sum::<f64>() / 3.0);
        let ss: f64 = v[..3].iter().map(|u| (u - a).powi(2)).sum::<f64>()
            + v[3..].iter().map(|u| (u - b).powi(2)).sum::<f64>();
        (a, b, ss / 6.0)
    };
    let row = [3.5, 2.0];
    let logit: f64 = (0..2)
        .map(|j| {
            let (a, b, var) = pooled(j);
            (normal(row[j], b, var) / normal(row[j], a, var)).ln()
        })
        .sum();
    close(proba(&model, &row)[1], logistic(logit), 1e-12);
}

#[test]
fn singular_covariance_falls_back_to_diagonal_lda_and_says_so() {
    let x = cols(&[&[0.0, 1.0, 2.0, 4.0, 5.0, 6.0], &[0.0, 2.0, 4.0, 8.0, 10.0, 12.0]]);
    let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let model = run(ClassifierKind::Lda, &x, &y, &[1.0; 6], &settings(0.0, 0.0, 0.0), 0.0);
    assert_eq!(model.fallback_reason.as_deref(), Some("singular covariance; used diagonal LDA"));
    assert!(proba(&model, &[5.0, 10.0])[1] > 0.99);
}

#[test]
fn weights_equal_repeated_rows() {
    let base_x = [&[0.0, 1.0, 2.5, 3.0, 5.0, 6.0, 4.0, 2.0][..], &[1.0, 0.0, 2.0, 1.0, 3.0, 2.0, 5.0, 3.0][..]];
    let y = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let w = [1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 1.0, 2.0];
    let repeat: Vec<usize> = (0..8).flat_map(|i| std::iter::repeat_n(i, w[i] as usize)).collect();
    let x_long = cols(&[
        &repeat.iter().map(|&i| base_x[0][i]).collect::<Vec<_>>(),
        &repeat.iter().map(|&i| base_x[1][i]).collect::<Vec<_>>(),
    ]);
    let y_long: Vec<f64> = repeat.iter().map(|&i| y[i]).collect();
    let ones = vec![1.0; y_long.len()];
    let params = ClassifierParams::default();
    for kind in [
        ClassifierKind::OrdinalLogit,
        ClassifierKind::OrdinalProbit,
        ClassifierKind::Lda,
        ClassifierKind::Rda,
        ClassifierKind::NaiveBayes,
    ] {
        let a = run(kind, &cols(&base_x), &y, &w, &params, 0.5);
        let b = run(kind, &x_long, &y_long, &ones, &params, 0.5);
        for row in [[2.0, 2.0], [4.0, 1.0]] {
            close(proba(&a, &row)[1], proba(&b, &row)[1], 1e-10);
        }
    }
}

/// Deterministic uniforms in (0, 1).
fn uniforms(mut state: u64) -> impl FnMut() -> f64 {
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

#[test]
fn ordinal_recovers_latent_thresholds_and_slope() {
    for (kind, probit) in [(ClassifierKind::OrdinalLogit, false), (ClassifierKind::OrdinalProbit, true)] {
        let mut u = uniforms(7);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for _ in 0..20_000 {
            let value = 4.0 * u() - 2.0;
            let noise = if probit {
                (-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos()
            } else {
                let p = u();
                (p / (1.0 - p)).ln()
            };
            let latent = 1.5 * value + noise;
            x.push(value);
            y.push(if latent < -1.0 { 0.0 } else if latent < 1.5 { 1.0 } else { 2.0 });
        }
        let model = run(kind, &cols(&[&x]), &y, &vec![1.0; y.len()], &Default::default(), 0.0);
        let ClassifierFit::Ordinal { thresholds, coef, converged, .. } = &model.fit else {
            panic!("expected an ordinal fit")
        };
        assert!(converged);
        close(thresholds[0], -1.0, 0.07);
        close(thresholds[1], 1.5, 0.07);
        close(coef[0], 1.5, 0.07);
        close(proba(&model, &[0.3]).iter().sum(), 1.0, 1e-12);
    }
}

#[test]
fn ordinal_needs_support_in_every_class() {
    let x = cols(&[&[0.0, 1.0, 2.0, 3.0, 4.0]]);
    let y = [0.0, 0.0, 1.0, 1.0, 2.0];
    let model = run(ClassifierKind::OrdinalLogit, &x, &y, &[1.0; 5], &Default::default(), 0.5);
    assert_eq!(model.fit, ClassifierFit::Frequencies);
    assert!(model.fallback_reason.unwrap().contains("class index 2 has 1"));
}

#[test]
fn categorical_naive_bayes_matches_the_hand_worked_table() {
    // Level 0: two of three class-0 rows, one of four class-1 rows.
    let x = cols(&[&[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]]);
    let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let params = ClassifierParams { categorical: vec![(0, 2)], ..Default::default() };
    let model = run(ClassifierKind::NaiveBayes, &x, &y, &[1.0; 7], &params, 0.0);
    let (a, b) = (4.0 / 9.0 * 3.0 / 5.0, 5.0 / 9.0 * 2.0 / 6.0);
    close(proba(&model, &[0.0])[0], a / (a + b), 1e-12);
    // A missing value leaves only the smoothed priors.
    close(model.proba(|_| None)[0], 4.0 / 9.0, 1e-12);
}

#[test]
fn mixed_naive_bayes_multiplies_both_marginals_and_skips_missing() {
    let x = cols(&[&[0.0, 1.0, 2.0, 4.0, 5.0, 6.0], &[0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]);
    let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let params = ClassifierParams {
        categorical: vec![(1, 2)],
        bayes_smoothing: 0.0,
        bayes_var_smoothing: 0.0,
        ..Default::default()
    };
    let model = run(ClassifierKind::NaiveBayes, &x, &y, &[1.0; 6], &params, 0.0);
    let (a, b) = (normal(2.5, 1.0, 2.0 / 3.0), normal(2.5, 5.0, 2.0 / 3.0));
    let both = (a / 3.0, b * 2.0 / 3.0);
    close(proba(&model, &[2.5, 1.0])[1], both.1 / (both.0 + both.1), 1e-12);
    close(model.proba(|c| (c == 0).then_some(2.5))[1], b / (a + b), 1e-12);
}

#[test]
fn classifier_leaves_are_not_leaf_kinds_for_regression() {
    let control = mltreelib_core::leaf::LeafControl::new().with_leaf(LeafKind::Classifier(ClassifierKind::Lda));
    assert!(control.validate_solver().unwrap_err().contains("classifier leaf"));
}

#[test]
fn qda_refuses_a_singular_class_covariance() {
    let params = settings(0.0, 0.0, 0.0);
    let one_row = (cols(&[&[0.0, 1.0, 2.0, 5.0]]), vec![0.0, 0.0, 0.0, 1.0]);
    let constant_in_class = (cols(&[&[0.0, 1.0, 2.0, 0.1, 0.1, 0.1]]), vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let collinear = (
        cols(&[&[0.0, 1.0, 2.0, 4.0, 5.0, 7.0], &[0.0, 2.0, 4.0, 8.0, 10.0, 14.0]]),
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    );
    for (x, y) in [one_row, constant_in_class, collinear] {
        let model = run(ClassifierKind::Rda, &x, &y, &vec![1.0; y.len()], &params, 0.0);
        assert_eq!(model.fit, ClassifierFit::Frequencies);
        assert!(model.fallback_reason.unwrap().contains("singular covariance for class"));
    }
}
