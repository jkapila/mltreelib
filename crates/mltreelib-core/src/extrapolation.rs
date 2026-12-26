//! Predict-time flag for regression predictions far outside their leaf's targets.
//!
//! The flag never changes a prediction. A row is flagged when a row-dependent
//! leaf model (linear or MARS) scores it and
//! `|prediction - leaf target mean| > leaf target max - min`. A k-NN response
//! is a weighted average of leaf targets, so only its `adjusted` form can flag.

use crate::family::LeafFamily;
use crate::model_tree::ModelTree;
use crate::node_stats::LeafModel;

/// Observed minimum and maximum of one column over a set of training rows.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ColRange {
    pub col: usize,
    #[serde(with = "crate::persistence::float")]
    pub min: f64,
    #[serde(with = "crate::persistence::float")]
    pub max: f64,
}

/// Ranges over `rows` with positive weight; a column with no observed value is left out.
pub(crate) fn column_ranges(
    cols: &[Vec<Option<f64>>],
    w: &[f64],
    rows: impl Iterator<Item = usize> + Clone,
    which: impl IntoIterator<Item = usize>,
) -> Vec<ColRange> {
    which
        .into_iter()
        .filter_map(|col| {
            let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
            for r in rows.clone().filter(|&r| w[r] > 0.0) {
                if let Some(v) = cols[col][r] {
                    min = min.min(v);
                    max = max.max(v);
                }
            }
            (min <= max).then_some(ColRange { col, min, max })
        })
        .collect()
}

impl LeafModel {
    /// Record the training range of every column this leaf's model reads.
    pub(crate) fn record_ranges(&mut self, cols: &[Vec<Option<f64>>], w: &[f64], rows: &[usize]) {
        let mut used: Vec<usize> = self
            .linear
            .iter()
            .chain(self.na_fallback.iter().map(|f| &f.model))
            .flat_map(|m| m.cols.iter().copied())
            .chain(self.mars_cols.iter().flatten().copied())
            .collect();
        // Term columns of an encoded leaf have no range to leave.
        used.retain(|&c| c < cols.len() && self.encoding.as_ref().is_none_or(|e| c < e.width));
        used.sort_unstable();
        used.dedup();
        self.col_ranges = column_ranges(cols, w, rows.iter().copied(), used);
    }

    /// Whether this row's prediction comes from a model of the row on the target scale.
    fn scores_row(&self, row: &[Option<f64>]) -> bool {
        use LeafFamily::*;
        if matches!(
            self.family,
            Binomial | Probit | Softmax | Survival | Aft | Cure | Spline
        ) {
            return false;
        }
        let row = self.design_row(row);
        let get = |j: usize| row.get(j).copied().flatten();
        if self.knn.is_some() {
            true
        } else if let (Some(_), Some(chosen)) = (&self.mars, &self.mars_cols) {
            chosen.iter().all(|&j| get(j).is_some())
        } else {
            self.route_linear(get).is_some()
        }
    }
}

/// Closing line of the warning; a merged message moves it to the end.
pub const UNCHANGED: &str = "\nPredictions are unchanged; check these rows.";

/// Six significant digits, enough to find a row without printing noise.
pub(crate) fn num(v: f64) -> String {
    let short: f64 = format!("{v:.5e}").parse().unwrap_or(v);
    if short != 0.0 && !(1e-4..1e15).contains(&short.abs()) {
        format!("{short:e}")
    } else {
        format!("{short}")
    }
}

impl ModelTree {
    /// Warning text for the predictions `preds` of rows `x`, or `None` when no row is flagged.
    pub fn extrapolation_warning(&self, x: &[Vec<Option<f64>>], preds: &[f64]) -> Option<String> {
        self.extrapolation_warning_at(x, preds, |i| self.leaf_index(&x[i]))
    }

    pub(crate) fn extrapolation_warning_at(
        &self,
        x: &[Vec<Option<f64>>],
        preds: &[f64],
        node_of: impl Fn(usize) -> usize,
    ) -> Option<String> {
        let flagged = self.flagged_rows(x, preds, node_of);
        if flagged.is_empty() {
            return None;
        }
        let mut out = format!(
            "{} of {} predictions are far from their leaf's training targets \
             (distance from the target mean is more than the target range).",
            flagged.len(),
            x.len()
        );
        for &(_, i, node) in flagged.iter().take(3) {
            out.push_str("\n  ");
            out.push_str(&self.flag_text(&x[i], preds[i], i, node));
        }
        out.push_str(UNCHANGED);
        Some(out)
    }

    /// Flagged rows as `(distance in target ranges, row, node)`, farthest first.
    pub(crate) fn flagged_rows(
        &self,
        x: &[Vec<Option<f64>>],
        preds: &[f64],
        node_of: impl Fn(usize) -> usize,
    ) -> Vec<(f64, usize, usize)> {
        let row_dependent =
            |l: &LeafModel| l.linear.is_some() || l.mars.is_some() || l.knn.is_some();
        let mut flagged = Vec::new();
        if !self.leaves().iter().any(|(l, _)| row_dependent(l)) {
            return flagged;
        }
        for (i, (row, &pred)) in x.iter().zip(preds).enumerate() {
            let node = node_of(i);
            let Some(leaf) = self.nodes[node].leaf.as_ref() else {
                continue;
            };
            let stats = &leaf.stats;
            let excess = (pred - stats.mean).abs();
            let range = stats.max - stats.min;
            // Tolerance: a constant-target leaf has range 0 and solver rounding noise.
            let tol = 1e-6 * stats.mean.abs() + 1e-12;
            if excess > range + tol && leaf.scores_row(row) {
                flagged.push((excess / range.max(tol), i, node));
            }
        }
        flagged.sort_by(|a: &(f64, usize, usize), b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        flagged
    }

    /// The two warning lines for one flagged row: the numbers, then the column.
    pub(crate) fn flag_text(&self, row: &[Option<f64>], pred: f64, i: usize, node: usize) -> String {
        let n = &self.nodes[node];
        let leaf = n.leaf.as_ref().expect("flagged nodes hold a leaf");
        format!(
            "row {i}, leaf {}: prediction {}; {} leaf rows with targets {} to {}.\n    {}",
            n.leaf_id.unwrap_or(0),
            num(pred),
            leaf.stats.n,
            num(leaf.stats.min),
            num(leaf.stats.max),
            self.driver_text(leaf, &self.leaf_input(node, row)),
        )
    }

    /// The column that moves the prediction most by lying outside the leaf's range.
    fn driver_text(&self, leaf: &LeafModel, row: &[Option<f64>]) -> String {
        if leaf.col_ranges.is_empty() {
            return "No column explanation is available for this leaf.".into();
        }
        let get = |j: usize| row.get(j).copied().flatten();
        let design = leaf.design_row(row);
        let linear = leaf.route_linear(|j| design.get(j).copied().flatten());
        // (column, value, leaf range, contribution)
        let mut best: Option<(usize, f64, &ColRange, f64)> = None;
        for range in &leaf.col_ranges {
            let Some(value) = get(range.col) else {
                continue;
            };
            let edge = value.clamp(range.min, range.max);
            if edge == value {
                continue;
            }
            let contribution = if leaf.mars.is_some() {
                let mut clamped = row.to_vec();
                clamped[range.col] = Some(edge);
                leaf.predict(row) - leaf.predict(&clamped)
            } else {
                linear.map_or(0.0, |m| {
                    m.cols
                        .iter()
                        .zip(&m.coef)
                        .find(|(&j, _)| j == range.col)
                        .map_or(0.0, |(_, c)| c * (value - edge))
                })
            };
            if contribution != 0.0 && best.is_none_or(|b| contribution.abs() > b.3.abs()) {
                best = Some((range.col, value, range, contribution));
            }
        }
        let Some((col, value, range, contribution)) = best else {
            return "No single column: no column the model uses is outside the leaf's range."
                .into();
        };
        let whole = self
            .col_ranges
            .iter()
            .find(|r| r.col == col)
            .map_or_else(String::new, |r| {
                format!(", all training data {} to {}", num(r.min), num(r.max))
            });
        let scale = if leaf.mars.is_none() && leaf.family.inverse_link(0.5) != 0.5 {
            " on the link scale"
        } else {
            ""
        };
        format!(
            "Column '{}' = {}; the leaf saw {} to {}{whole}. The part past the leaf's range contributes {}{scale}.",
            self.col_names[col],
            num(value),
            num(range.min),
            num(range.max),
            num(contribution),
        )
    }

    /// Whether any reachable split is oblique (SPORF).
    pub fn has_oblique_splits(&self) -> bool {
        let seen = self.reachable();
        self.nodes
            .iter()
            .zip(seen)
            .any(|(n, seen)| seen && n.split.as_ref().is_some_and(|s| s.oblique.is_some()))
    }
}
