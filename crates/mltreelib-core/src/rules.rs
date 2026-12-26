//! C4.5 / C5.0 Rule-Set Extraction and Pruning.
//!
//! Transforms hierarchical decision tree branches into flat, modular rule sets:
//! 1. Rule Extraction: Each root-to-leaf path produces an initial rule (conjunction of splits).
//! 2. Path Simplification: Multiple tests on the same feature are combined into tight intervals.
//! 3. Rule Pruning: Preconditions are greedily pruned using Quinlan's pessimistic error
//!    rate upper bounds with confidence factor CF (default 0.25).
//! 4. Rule-Set Inference: Evaluates rules by best rank (confidence, or lowest RMSE), falling back to a default rule.

use crate::family::LeafFamily;
use crate::node_stats::LeafModel;
use std::fmt;

/// Relational operator in a rule condition.
#[derive(Clone, Debug, PartialEq)]
pub enum ConditionOp {
    LessOrEqual,
    GreaterThan,
    InSet(Vec<f64>),
    NotInSet(Vec<f64>),
    IsMissing,
}

impl fmt::Display for ConditionOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LessOrEqual => write!(f, "<="),
            Self::GreaterThan => write!(f, ">"),
            Self::InSet(vals) => write!(f, "in {:?}", vals),
            Self::NotInSet(vals) => write!(f, "not in {:?}", vals),
            Self::IsMissing => write!(f, "is missing"),
        }
    }
}

/// A single atomic predicate in a rule (e.g., `cibil_score <= 650.0`).
#[derive(Clone, Debug, PartialEq)]
pub struct RuleCondition {
    pub col: usize,
    pub col_name: String,
    pub op: ConditionOp,
    pub threshold: f64,
    /// Split-precision grid the tree compares on (`None` = raw values).
    pub grid: Option<f64>,
    /// Printed level names of a set condition; matching uses the codes in `op`.
    pub labels: Option<Vec<String>>,
}

impl RuleCondition {
    /// The value as the tree compares it (rounded to the split-precision grid).
    fn on_grid(&self, v: f64) -> f64 {
        match self.grid {
            Some(p) if p > 0.0 => {
                let q = 1.0 / p;
                (v * q).round() / q
            }
            _ => v,
        }
    }

    fn level_list(&self, vals: &[f64]) -> String {
        match &self.labels {
            Some(labels) => labels.join(", "),
            None => vals.iter().map(f64::to_string).collect::<Vec<_>>().join(", "),
        }
    }

    /// Evaluate whether this condition is satisfied by a feature vector.
    pub fn matches(&self, row: &[Option<f64>]) -> bool {
        let val = row.get(self.col).copied().flatten();
        match (&self.op, val) {
            (ConditionOp::IsMissing, None) => true,
            (ConditionOp::IsMissing, Some(_)) => false,
            (_, None) => false,
            (ConditionOp::LessOrEqual, Some(v)) => self.on_grid(v) <= self.threshold,
            (ConditionOp::GreaterThan, Some(v)) => self.on_grid(v) > self.threshold,
            (ConditionOp::InSet(set), Some(v)) => set.iter().any(|&item| (item - v).abs() < 1e-9),
            (ConditionOp::NotInSet(set), Some(v)) => !set.iter().any(|&item| (item - v).abs() < 1e-9),
        }
    }
}

impl fmt::Display for RuleCondition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.op {
            ConditionOp::IsMissing => write!(f, "{} is missing", self.col_name),
            ConditionOp::InSet(vals) => write!(f, "{} in [{}]", self.col_name, self.level_list(vals)),
            ConditionOp::NotInSet(vals) => write!(f, "{} not in [{}]", self.col_name, self.level_list(vals)),
            ConditionOp::LessOrEqual => write!(f, "{} <= {:.4}", self.col_name, self.threshold),
            ConditionOp::GreaterThan => write!(f, "{} > {:.4}", self.col_name, self.threshold),
        }
    }
}

/// How rule errors are measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleTarget {
    /// Continuous target: report MAE / RMSE on covered rows.
    Regression,
    /// Binary probability target: error = predicted class (p >= 0.5) differs.
    Binary,
    /// Class-index target: error = predicted class differs.
    Class,
}

/// Statistics of one rule (or candidate condition set) on data.
#[derive(Clone, Debug, Default)]
pub struct RuleStats {
    pub cover: usize,
    pub errors: Option<usize>,
    pub mae: Option<f64>,
    pub rmse: Option<f64>,
}

/// Cover and error of `conds` on `(x, y)`, with predictions from `leaf`.
pub fn rule_stats(
    conds: &[RuleCondition],
    leaf: &LeafModel,
    x: &[Vec<Option<f64>>],
    y: &[f64],
    target: RuleTarget,
) -> RuleStats {
    let (mut cover, mut errors, mut sae, mut sse) = (0usize, 0usize, 0.0f64, 0.0f64);
    for (row, &t) in x.iter().zip(y) {
        if !conds.iter().all(|c| c.matches(row)) {
            continue;
        }
        cover += 1;
        let p = leaf.predict(row);
        match target {
            RuleTarget::Regression => {
                sae += (p - t).abs();
                sse += (p - t) * (p - t);
            }
            RuleTarget::Binary => errors += ((p >= 0.5) != (t >= 0.5)) as usize,
            RuleTarget::Class => errors += ((p - t).abs() > 1e-9) as usize,
        }
    }
    let reg = target == RuleTarget::Regression && cover > 0;
    RuleStats {
        cover,
        errors: (target != RuleTarget::Regression).then_some(errors),
        mae: reg.then(|| sae / cover as f64),
        rmse: reg.then(|| (sse / cover as f64).sqrt()),
    }
}

/// A single IF-THEN rule extracted from tree branches.
///
/// `prediction` is the nominal leaf response (mean / probability). The value a
/// rule predicts for a row is `predict_row`: the leaf model applied to that row.
/// `errors`, `confidence`, `mae` and `rmse` are `None` when no data was given
/// (never invented); `mae`/`rmse` apply to regression, `errors`/`confidence`
/// to classification.
#[derive(Clone, Debug)]
pub struct Rule {
    pub id: usize,
    pub conditions: Vec<RuleCondition>,
    pub prediction: f64,
    pub cover: usize,
    pub errors: Option<usize>,
    pub confidence: Option<f64>,
    pub mae: Option<f64>,
    pub rmse: Option<f64>,
    pub leaf_id: usize,
    pub leaf: Option<LeafModel>,
}

impl Rule {
    /// Prediction for a row that matches this rule: the leaf model applied to it.
    pub fn predict_row(&self, row: &[Option<f64>]) -> f64 {
        self.leaf.as_ref().map_or(self.prediction, |l| l.predict(row))
    }

    /// Ordering key when several rules match (higher wins): confidence for
    /// classification, negative RMSE for regression, lowest when unavailable.
    pub fn rank(&self) -> f64 {
        self.confidence.or(self.rmse.map(|r| -r)).unwrap_or(f64::NEG_INFINITY)
    }

    /// Test if all preconditions match a row.
    pub fn matches(&self, row: &[Option<f64>]) -> bool {
        self.conditions.iter().all(|c| c.matches(row))
    }

    /// Simplify conditions on the same column (tighten intervals, remove redundant bounds).
    pub fn simplify_conditions(&mut self) {
        let mut simplified: Vec<RuleCondition> = Vec::new();

        // Group conditions by column
        let mut cols: Vec<usize> = self.conditions.iter().map(|c| c.col).collect();
        cols.sort_unstable();
        cols.dedup();

        for col in cols {
            let col_conds: Vec<&RuleCondition> = self.conditions.iter().filter(|c| c.col == col).collect();
            if col_conds.len() == 1 {
                simplified.push(col_conds[0].clone());
                continue;
            }

            // Find tightest bounds for numeric conditions
            let mut max_gt: Option<f64> = None;
            let mut min_le: Option<f64> = None;
            let mut other_conds: Vec<RuleCondition> = Vec::new();

            for c in col_conds {
                match c.op {
                    ConditionOp::GreaterThan => {
                        max_gt = Some(max_gt.map_or(c.threshold, |v| v.max(c.threshold)));
                    }
                    ConditionOp::LessOrEqual => {
                        min_le = Some(min_le.map_or(c.threshold, |v| v.min(c.threshold)));
                    }
                    _ => other_conds.push(c.clone()),
                }
            }

            let first = self.conditions.iter().find(|c| c.col == col);
            let grid = first.and_then(|c| c.grid);
            let name = first
                .map(|c| c.col_name.clone())
                .unwrap_or_else(|| format!("x{}", col));

            if let Some(gt) = max_gt {
                simplified.push(RuleCondition {
                    col,
                    col_name: name.clone(),
                    op: ConditionOp::GreaterThan,
                    threshold: gt,
                    grid,
                    labels: None,
                });
            }
            if let Some(le) = min_le {
                simplified.push(RuleCondition {
                    col,
                    col_name: name,
                    op: ConditionOp::LessOrEqual,
                    threshold: le,
                    grid,
                    labels: None,
                });
            }
            simplified.extend(other_conds);
        }

        self.conditions = simplified;
    }
}

fn pct(v: Option<f64>) -> String {
    v.map_or("n/a".into(), |c| format!("{:.1}%", c * 100.0))
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let na = |v: Option<f64>| v.map_or("n/a".into(), |x| format!("{x:.4}"));
        let err = self.errors.map_or("n/a".into(), |e| e.to_string());
        writeln!(
            f,
            "Rule {} (cover: {}, errors: {}, confidence: {}, mae: {}, rmse: {}):",
            self.id, self.cover, err, pct(self.confidence), na(self.mae), na(self.rmse)
        )?;
        if self.conditions.is_empty() {
            writeln!(f, "  IF (always true)")?;
        } else {
            for (i, c) in self.conditions.iter().enumerate() {
                if i == 0 {
                    writeln!(f, "  IF {}", c)?;
                } else {
                    writeln!(f, "     AND {}", c)?;
                }
            }
        }
        match &self.leaf {
            Some(LeafModel { family: LeafFamily::Survival, survival: Some(surv), .. }) => {
                if surv.median_reached || surv.survival.iter().any(|&s| s <= 0.5) {
                    write!(f, "  THEN survival median_time = {:.4}", surv.median_time)
                } else {
                    write!(f, "  THEN survival median_time = not reached (S_min={:.4})",
                        surv.survival.last().copied().unwrap_or(1.0))
                }
            }
            // A class code has no mean response.
            Some(l) if l.family != LeafFamily::Softmax && (l.linear.is_some() || l.mars.is_some() || l.knn.is_some()) => {
                write!(f, "  THEN leaf model (mean response {:.4})", self.prediction)
            }
            _ => write!(f, "  THEN prediction = {:.4}", self.prediction),
        }
    }
}

/// An ordered collection of rules with fallback default behavior.
#[derive(Clone, Debug)]
pub struct RuleSet {
    pub rules: Vec<Rule>,
    pub default_prediction: f64,
    pub default_confidence: Option<f64>,
    pub col_names: Vec<String>,
}

impl RuleSet {
    /// Number of active rules.
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Predict a single row. Evaluates matching rules by highest confidence;
    /// falls back to default prediction if no rule fires.
    pub fn predict_row(&self, row: &[Option<f64>]) -> f64 {
        let mut best_rule: Option<&Rule> = None;
        for rule in &self.rules {
            if rule.matches(row) {
                match best_rule {
                    None => best_rule = Some(rule),
                    Some(b) if rule.rank() > b.rank() => best_rule = Some(rule),
                    _ => {}
                }
            }
        }
        best_rule
            .map(|r| r.predict_row(row))
            .unwrap_or(self.default_prediction)
    }

    /// Predict a batch of rows.
    pub fn predict(&self, x: &[Vec<Option<f64>>]) -> Vec<f64> {
        x.iter().map(|row| self.predict_row(row)).collect()
    }

    /// Format the rule set as a human-readable text report.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let default_label = if !self.rules.is_empty()
            && self.rules.iter().all(|r| r.leaf.as_ref().is_some_and(|l| l.family == LeafFamily::Survival))
        {
            "cover-weighted survival fallback"
        } else {
            "prediction"
        };
        out.push_str(&format!(
            "RuleSet ({} rules, default {} = {:.4}, default confidence = {}):\n\n",
            self.rules.len(),
            default_label,
            self.default_prediction,
            pct(self.default_confidence)
        ));
        for rule in &self.rules {
            out.push_str(&format!("{}\n\n", rule));
        }
        out.push_str(&format!(
            "Default Rule:\n  THEN {} = {:.4} (confidence: {})\n",
            default_label,
            self.default_prediction,
            pct(self.default_confidence)
        ));
        out
    }
}

impl fmt::Display for RuleSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_text())
    }
}

/// One rule's row in a [`RuleReport`].
#[derive(Clone, Debug)]
pub struct RuleReportRow {
    pub id: usize,
    pub length: usize,
    pub cover: usize,
    /// Share of all rows the rule covers.
    pub coverage: f64,
    /// Hit rate of the rule's prediction on covered rows (classification), or the
    /// mean outcome of covered rows (regression); `None` when nothing is covered.
    pub precision: Option<f64>,
}

/// Rule-set metrics on data: per rule and overall, plus the ZeroR floor.
#[derive(Clone, Debug)]
pub struct RuleReport {
    pub rows: Vec<RuleReportRow>,
    pub n: usize,
    /// Share of rows matched by at least one rule (the default rule is not counted).
    pub coverage: f64,
    pub mean_length: f64,
    /// Accuracy (classification) or RMSE (regression) of the whole rule set.
    pub score: f64,
    /// The same score for the default (ZeroR) prediction alone.
    pub floor_score: f64,
}

fn rule_miss(p: f64, t: f64, target: RuleTarget) -> bool {
    match target {
        RuleTarget::Binary => (p >= 0.5) != (t >= 0.5),
        _ => (p - t).abs() > 1e-9,
    }
}

impl RuleSet {
    /// Coverage, precision, length and the ZeroR floor on `(x, y)`.
    pub fn report(&self, x: &[Vec<Option<f64>>], y: &[f64], target: RuleTarget) -> RuleReport {
        let n = x.len();
        let reg = target == RuleTarget::Regression;
        let score = |pred: &dyn Fn(&[Option<f64>]) -> f64| {
            let e: f64 = x
                .iter()
                .zip(y)
                .map(|(r, &t)| {
                    let p = pred(r);
                    if reg { (p - t) * (p - t) } else { rule_miss(p, t, target) as u8 as f64 }
                })
                .sum();
            if reg { (e / n as f64).sqrt() } else { 1.0 - e / n as f64 }
        };
        let rows = self
            .rules
            .iter()
            .map(|rule| {
                let (mut cover, mut acc) = (0usize, 0.0f64);
                for (r, &t) in x.iter().zip(y) {
                    if rule.matches(r) {
                        cover += 1;
                        acc += if reg { t } else { !rule_miss(rule.predict_row(r), t, target) as u8 as f64 };
                    }
                }
                RuleReportRow {
                    id: rule.id,
                    length: rule.conditions.len(),
                    cover,
                    coverage: cover as f64 / n as f64,
                    precision: (cover > 0).then(|| acc / cover as f64),
                }
            })
            .collect();
        let covered = x.iter().filter(|r| self.rules.iter().any(|q| q.matches(r))).count();
        let total_len: usize = self.rules.iter().map(|q| q.conditions.len()).sum();
        RuleReport {
            rows,
            n,
            coverage: covered as f64 / n as f64,
            mean_length: total_len as f64 / self.rules.len().max(1) as f64,
            score: score(&|r| self.predict_row(r)),
            floor_score: score(&|_| self.default_prediction),
        }
    }
}

/// Compute Quinlan's pessimistic error upper bound using binomial normal approximation:
/// e = number of errors, n = total cases, z = standard normal deviate corresponding to CF.
pub fn pessimistic_error_bound(errors: usize, n: usize, z: f64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let e = errors as f64;
    let n_f = n as f64;
    let f = e / n_f;
    let z2 = z * z;

    let numerator = f + (z2 / (2.0 * n_f)) + z * ((f * (1.0 - f) / n_f) + (z2 / (4.0 * n_f * n_f))).sqrt();
    let denominator = 1.0 + (z2 / n_f);
    (numerator / denominator).clamp(0.0, 1.0)
}

/// Upper-bound normal deviate for confidence factor CF as in C4.5:
/// z = Phi^-1(1 - CF), so a smaller CF gives a larger z (more pessimistic).
/// CF = 0.25 gives 0.6745. Monotone decreasing in CF.
pub fn cf_to_z(cf: f64) -> f64 {
    crate::family::std_norm_inv_cdf(1.0 - cf)
}
