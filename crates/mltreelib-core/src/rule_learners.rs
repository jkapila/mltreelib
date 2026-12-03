//! Direct rule learners that need no tree: ZeroR and OneR (Holte 1993).
//!
//! Both return a [`RuleSet`], so printing, prediction and metrics are shared
//! with tree rules. Targets are class labels (equality) or continuous values.
//! Missing values are never imputed: they match no numeric or set condition and
//! OneR gives them their own `is missing` rule.

use crate::rules::{ConditionOp, Rule, RuleCondition, RuleSet};

/// Most frequent value and its count; ties go to the smallest value.
fn majority(ys: &[f64]) -> (f64, usize) {
    let mut v = ys.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let (mut best, mut best_n, mut i) = (f64::NAN, 0usize, 0usize);
    while i < v.len() {
        let mut j = i;
        while j < v.len() && v[j] == v[i] {
            j += 1;
        }
        if j - i > best_n {
            best = v[i];
            best_n = j - i;
        }
        i = j;
    }
    (best, best_n)
}

fn mean(ys: &[f64]) -> f64 {
    ys.iter().sum::<f64>() / ys.len() as f64
}

/// One rule over the rows `ys` it covers, with training statistics.
fn make_rule(id: usize, conditions: Vec<RuleCondition>, ys: &[f64], regression: bool) -> Rule {
    let n = ys.len();
    let mut rule = Rule {
        id,
        conditions,
        prediction: 0.0,
        cover: n,
        errors: None,
        confidence: None,
        mae: None,
        rmse: None,
        leaf_id: id - 1,
        leaf: None,
    };
    if regression {
        let m = mean(ys);
        rule.prediction = m;
        rule.mae = Some(ys.iter().map(|t| (t - m).abs()).sum::<f64>() / n as f64);
        rule.rmse = Some((ys.iter().map(|t| (t - m) * (t - m)).sum::<f64>() / n as f64).sqrt());
    } else {
        let (c, k) = majority(ys);
        rule.prediction = c;
        rule.errors = Some(n - k);
        rule.confidence = Some(k as f64 / n as f64);
    }
    rule
}

fn default_of(ys: &[f64], regression: bool) -> (f64, Option<f64>) {
    if regression {
        (mean(ys), None)
    } else {
        let (c, k) = majority(ys);
        (c, Some(k as f64 / ys.len() as f64))
    }
}

/// ZeroR: one always-true rule predicting the majority class (ties: smallest
/// label) or the mean. The floor every other rule set is compared with.
pub fn zeror(y: &[f64], regression: bool, col_names: Vec<String>) -> RuleSet {
    let (p, c) = default_of(y, regression);
    RuleSet {
        rules: vec![make_rule(1, vec![], y, regression)],
        default_prediction: p,
        default_confidence: c,
        col_names,
    }
}
