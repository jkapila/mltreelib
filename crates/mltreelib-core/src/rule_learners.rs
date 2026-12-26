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

/// Rule for one numeric bucket `k` of `m`, cut at the midpoints in `cuts`.
fn bucket_conditions(col: usize, name: &str, k: usize, cuts: &[f64]) -> Vec<RuleCondition> {
    let cond = |op, threshold| RuleCondition { col, col_name: name.to_string(), op, threshold, grid: None, labels: None };
    let mut c = Vec::new();
    if k > 0 {
        c.push(cond(ConditionOp::GreaterThan, cuts[k - 1]));
    }
    if k < cuts.len() {
        c.push(cond(ConditionOp::LessOrEqual, cuts[k]));
    }
    c
}

/// Rules of OneR on one column: buckets in order, then the missing bucket.
fn oner_column(
    x: &[Vec<Option<f64>>],
    y: &[f64],
    col: usize,
    name: &str,
    categorical: bool,
    min_bucket: usize,
    regression: bool,
) -> Vec<Rule> {
    let get = |i: usize| x[i].get(col).copied().flatten();
    let mut groups: Vec<(Vec<RuleCondition>, Vec<f64>)> = Vec::new();
    let mut idx: Vec<usize> = (0..x.len()).filter(|&i| get(i).is_some()).collect();
    idx.sort_by(|&a, &b| get(a).unwrap().total_cmp(&get(b).unwrap()).then(a.cmp(&b)));
    let sv: Vec<f64> = idx.iter().map(|&i| get(i).unwrap()).collect();
    let sy: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
    let n = sv.len();
    let cond = |op, threshold| RuleCondition { col, col_name: name.to_string(), op, threshold, grid: None, labels: None };

    if categorical {
        let mut s = 0;
        while s < n {
            let mut e = s;
            while e < n && sv[e] == sv[s] {
                e += 1;
            }
            groups.push((vec![cond(ConditionOp::InSet(vec![sv[s]]), sv[s])], sy[s..e].to_vec()));
            s = e;
        }
    } else if n > 0 {
        // Regression extension: buckets of at least max(min_bucket, n / 10) rows.
        let min_rows = if regression { min_bucket.max(n / 10) } else { min_bucket };
        let mut segs: Vec<(usize, usize)> = Vec::new();
        let mut start = 0;
        let mut counts: Vec<(f64, usize)> = Vec::new(); // running class counts of the open bucket
        for i in 0..n {
            match counts.iter_mut().find(|c| c.0 == sy[i]) {
                Some(c) => c.1 += 1,
                None => counts.push((sy[i], 1)),
            }
            if i + 1 < n && sv[i + 1] != sv[i] {
                let close = if regression {
                    i + 1 - start >= min_rows
                } else {
                    let maj = counts.iter().fold((f64::NAN, 0), |b, c| {
                        if c.1 > b.1 || (c.1 == b.1 && c.0 < b.0) { *c } else { b }
                    });
                    maj.1 >= min_bucket && sy[i + 1] != maj.0
                };
                if close {
                    segs.push((start, i + 1));
                    start = i + 1;
                    counts.clear();
                }
            }
        }
        let tail_small = if regression { n - start < min_rows } else { majority(&sy[start..n]).1 < min_bucket };
        match segs.last_mut() {
            Some(last) if tail_small => last.1 = n,
            _ => segs.push((start, n)),
        }
        if !regression {
            // Merge adjacent buckets that predict the same class.
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for sg in segs {
                match merged.last_mut() {
                    Some(p) if majority(&sy[p.0..p.1]).0 == majority(&sy[sg.0..sg.1]).0 => p.1 = sg.1,
                    _ => merged.push(sg),
                }
            }
            segs = merged;
        }
        let cuts: Vec<f64> = segs.windows(2).map(|w| (sv[w[0].1 - 1] + sv[w[0].1]) / 2.0).collect();
        for (k, (s, e)) in segs.iter().enumerate() {
            groups.push((bucket_conditions(col, name, k, &cuts), sy[*s..*e].to_vec()));
        }
    }
    let na: Vec<f64> = (0..x.len()).filter(|&i| get(i).is_none()).map(|i| y[i]).collect();
    if !na.is_empty() {
        groups.push((vec![cond(ConditionOp::IsMissing, f64::NAN)], na));
    }
    groups
        .into_iter()
        .enumerate()
        .map(|(k, (c, ys))| make_rule(k + 1, c, &ys, regression))
        .collect()
}

/// OneR (Holte 1993): the best single-feature rule set by training accuracy
/// (regression extension: lowest squared error, mean per bucket). Ties go to
/// the first feature. `categorical[j]` makes column `j` one rule per value.
/// Returns the rule set and the chosen column index.
pub fn oner(
    x: &[Vec<Option<f64>>],
    y: &[f64],
    col_names: Vec<String>,
    categorical: &[bool],
    min_bucket: usize,
    regression: bool,
) -> (RuleSet, usize) {
    let p = x.first().map_or(0, |r| r.len());
    let score = |rules: &[Rule]| -> f64 {
        if regression {
            -rules.iter().map(|r| r.rmse.unwrap_or(0.0).powi(2) * r.cover as f64).sum::<f64>()
        } else {
            rules.iter().map(|r| (r.cover - r.errors.unwrap_or(0)) as f64).sum()
        }
    };
    let mut best: Option<(f64, usize, Vec<Rule>)> = None;
    for j in 0..p {
        let name = col_names.get(j).cloned().unwrap_or_else(|| format!("x{j}"));
        let rules = oner_column(x, y, j, &name, categorical.get(j).copied().unwrap_or(false), min_bucket, regression);
        let s = score(&rules);
        if best.as_ref().is_none_or(|b| s > b.0) {
            best = Some((s, j, rules));
        }
    }
    let (dp, dc) = default_of(y, regression);
    let (chosen, rules) = best.map_or_else(|| (0, vec![make_rule(1, vec![], y, regression)]), |b| (b.1, b.2));
    (RuleSet { rules, default_prediction: dp, default_confidence: dc, col_names }, chosen)
}
