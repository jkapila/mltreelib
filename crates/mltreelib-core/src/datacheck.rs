//! Leaf data checks: report input values that do not belong in their leaf.
//!
//! The check reads data and never changes it. A numeric value is far when
//! `|value - leaf median| / scale > data_check_k`, with
//! `scale = max(IQR, (q90 - q10) / 2, training IQR / 10)` over the leaf's rows;
//! a leaf whose IQR is 0 borrows the nearest ancestor's IQR, then the training
//! standard deviation. Quantiles are linear (numpy type 7) and unweighted over
//! the training rows with positive weight. `input_limit` is the one setting that
//! changes a prediction, and only when the user sets it.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::extrapolation::num;
use crate::model_tree::ModelTree;
use crate::node_stats::LeafModel;
use crate::split::ColType;

/// What a prediction does with a far value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DataCheck {
    /// One warning per call (default).
    #[default]
    Warn,
    /// Prediction refuses the rows; fitting still only warns.
    Error,
    Off,
}

impl DataCheck {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "warn" => Ok(Self::Warn),
            "error" => Ok(Self::Error),
            "off" => Ok(Self::Off),
            other => Err(format!("data_check must be 'warn', 'error' or 'off', got '{other}'")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Warn => "warn",
            Self::Error => "error",
            Self::Off => "off",
        }
    }
}

pub fn default_check_k() -> f64 {
    10.0
}

/// Fewest repeats, smallest share of repeats and share of far values the column check reports.
const REPEAT_COUNT: usize = 20;
const REPEAT_SHARE: f64 = 0.001;
const FAR_SHARE: f64 = 0.05;

/// What one leaf normally sees in one numeric column.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ColSpan {
    pub col: usize,
    /// The leaf's line or path reads the column.
    pub used: bool,
    #[serde(with = "crate::persistence::float")]
    pub median: f64,
    /// 10% and 90% quantiles.
    #[serde(with = "crate::persistence::float")]
    pub low: f64,
    #[serde(with = "crate::persistence::float")]
    pub high: f64,
    /// Zero when the column never varied in training: nothing is scored.
    #[serde(with = "crate::persistence::float")]
    pub scale: f64,
}

/// The category codes one leaf saw.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LevelSet {
    pub col: usize,
    pub used: bool,
    #[serde(with = "crate::persistence::float")]
    pub levels: Vec<f64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LeafSpan {
    pub cols: Vec<ColSpan>,
    pub levels: Vec<LevelSet>,
}

/// One column of the training data with a repeated, or a large share of, far values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pattern {
    pub col: usize,
    /// The repeated value; `None` reports the share of far values.
    #[serde(with = "crate::persistence::float")]
    pub value: Option<f64>,
    /// Rows holding the value, or all far rows.
    pub count: usize,
    pub n: usize,
    #[serde(with = "crate::persistence::float")]
    pub low: f64,
    #[serde(with = "crate::persistence::float")]
    pub high: f64,
}

/// Training statistics saved with a tree. Absent in older snapshots.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DataProfile {
    /// Indexed by node; `Some` for leaves.
    pub leaves: Vec<Option<LeafSpan>>,
    pub patterns: Vec<Pattern>,
}

/// One cell that does not fit its leaf, or a level the leaf never saw.
#[derive(Clone, Debug, PartialEq)]
pub struct DataRecord {
    pub row: usize,
    pub col: usize,
    pub leaf: usize,
    /// The value, or the category code of an unseen level.
    pub value: f64,
    pub median: f64,
    pub low: f64,
    pub high: f64,
    /// Distance from the median in scales (infinite for an unseen level).
    pub score: f64,
    pub unseen: bool,
    /// The name of a level the whole model never saw; it predicts as missing.
    pub level: Option<String>,
    /// The forest member whose leaf the numbers come from.
    pub member: Option<usize>,
}

/// Linear (type 7) quantile of sorted, non-empty values.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let at = q * (sorted.len() - 1) as f64;
    let below = at.floor() as usize;
    let above = (below + 1).min(sorted.len() - 1);
    sorted[below] + (sorted[above] - sorted[below]) * (at - below as f64)
}

/// Sorted finite values of `col` over `rows`.
fn values(cols: &[Vec<Option<f64>>], col: usize, rows: &[usize]) -> Vec<f64> {
    let mut out: Vec<f64> =
        rows.iter().filter_map(|&r| cols[col][r]).filter(|v| v.is_finite()).collect();
    out.sort_unstable_by(f64::total_cmp);
    out
}

fn iqr(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        0.0
    } else {
        quantile(sorted, 0.75) - quantile(sorted, 0.25)
    }
}

/// Standard deviation over sorted values, so row order cannot change it.
fn std_dev(sorted: &[f64]) -> f64 {
    let n = sorted.len() as f64;
    if n == 0.0 || sorted[0] == sorted[sorted.len() - 1] {
        return 0.0;
    }
    let mean = sorted.iter().sum::<f64>() / n;
    (sorted.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt()
}

/// The column check of one column, from its sorted training values.
fn pattern_of(col: usize, v: &[f64], k: f64) -> Option<Pattern> {
    if v.is_empty() {
        return None;
    }
    let (median, spread) = (quantile(v, 0.5), iqr(v));
    let scale = if spread > 0.0 { spread } else { std_dev(v) };
    if scale <= 0.0 {
        return None;
    }
    let far: Vec<f64> = v.iter().copied().filter(|x| (x - median).abs() / scale > k).collect();
    // Longest run of one value among the sorted far values.
    let mut top: Option<(usize, f64)> = None;
    for run in far.chunk_by(|a, b| a == b) {
        if top.is_none_or(|(n, _)| run.len() > n) {
            top = Some((run.len(), run[0]));
        }
    }
    let (value, count) = match top {
        Some((n, value)) if n >= REPEAT_COUNT && n as f64 >= REPEAT_SHARE * v.len() as f64 => {
            (Some(value), n)
        }
        _ if !far.is_empty() && far.len() as f64 >= FAR_SHARE * v.len() as f64 => (None, far.len()),
        _ => return None,
    };
    let (low, high) = (quantile(v, 0.1), quantile(v, 0.9));
    Some(Pattern { col, value, count, n: v.len(), low, high })
}

fn worst_first(mut out: Vec<Pattern>) -> Vec<Pattern> {
    let share = |p: &Pattern| p.count as f64 / p.n as f64;
    out.sort_by(|a, b| share(b).total_cmp(&share(a)).then(a.col.cmp(&b.col)));
    out
}

/// Column check over the training columns `used`, most affected first.
pub fn column_patterns(
    cols: &[Vec<Option<f64>>],
    w: &[f64],
    used: &BTreeSet<usize>,
    k: f64,
) -> Vec<Pattern> {
    let rows: Vec<usize> = (0..w.len()).filter(|&r| w[r] > 0.0).collect();
    let found: Vec<Option<Pattern>> = used
        .par_iter()
        .map(|&col| pattern_of(col, &values(cols, col, &rows), k))
        .collect();
    worst_first(found.into_iter().flatten().collect())
}

/// `push` over every row, in row order.
fn collect_rows(
    x: &[Vec<Option<f64>>],
    push: impl Fn(&mut Vec<DataRecord>, usize, &[Option<f64>]) + Sync,
) -> Vec<DataRecord> {
    x.par_iter()
        .enumerate()
        .with_min_len(1024)
        .fold(Vec::new, |mut out, (i, row)| {
            push(&mut out, i, row);
            out
        })
        .flatten_iter()
        .collect()
}

/// Columns a leaf model reads; `None` when it may read any.
fn line_columns(leaf: &LeafModel) -> Option<BTreeSet<usize>> {
    if leaf.classifier.is_some()
        || leaf.softmax.is_some()
        || leaf.heteroscedastic.is_some()
        || leaf.causal.is_some()
        || leaf.aft.is_some()
        || leaf.cure.is_some()
        || leaf.spline.is_some()
    {
        return None;
    }
    let mut used: BTreeSet<usize> = leaf
        .linear
        .iter()
        .chain(leaf.na_fallback.iter().map(|f| &f.model))
        .flat_map(|m| m.cols.iter().copied())
        .chain(leaf.mars_cols.iter().flatten().copied())
        .collect();
    if leaf.knn.is_some() {
        match &leaf.knn_cols {
            Some(c) => used.extend(c.iter().copied()),
            None => return None,
        }
    }
    used.extend(leaf.encoding.iter().flat_map(|e| e.columns.iter().map(|c| c.col)));
    Some(used)
}

impl ModelTree {
    fn is_categorical(&self, col: usize) -> bool {
        self.params.dtypes.get(col) == Some(&ColType::Categorical)
    }

    /// Record what every leaf normally sees, from the training columns.
    /// Each column is sorted once and its values dealt to the leaves in order.
    pub(crate) fn record_data_profile(&mut self, cols: &[Vec<Option<f64>>], w: &[f64]) {
        let d = cols.len();
        let rows: Vec<usize> = (0..w.len()).filter(|&r| w[r] > 0.0).collect();
        let leaf_of: Vec<usize> = rows
            .par_iter()
            .map_init(
                || vec![None; d],
                |row, &r| {
                    for (cell, col) in row.iter_mut().zip(cols) {
                        *cell = col[r];
                    }
                    self.leaf_index(row)
                },
            )
            .collect();
        // Parents and path columns of every reachable node.
        let mut parent = vec![usize::MAX; self.nodes.len()];
        let mut path: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); self.nodes.len()];
        let mut order = vec![self.root];
        let mut i = 0;
        while i < order.len() {
            let node = order[i];
            i += 1;
            let n = &self.nodes[node];
            if let (Some(sp), Some(l), Some(r)) = (&n.split, n.left, n.right) {
                let mut seen = path[node].clone();
                match sp.oblique {
                    Some(o) => seen.extend(self.oblique_parts[o].cols.iter().copied()),
                    None => {
                        seen.insert(sp.col);
                    }
                }
                for child in [l, r] {
                    parent[child] = node;
                    path[child] = seen.clone();
                    order.push(child);
                }
            }
        }
        let leaf_nodes: Vec<usize> =
            order.iter().copied().filter(|&n| self.nodes[n].leaf.is_some()).collect();
        let mut slot = vec![0; self.nodes.len()];
        for (at, &node) in leaf_nodes.iter().enumerate() {
            slot[node] = at;
        }
        let lines: Vec<Option<BTreeSet<usize>>> = leaf_nodes
            .iter()
            .map(|&n| line_columns(self.nodes[n].leaf.as_ref().expect("leaf node")))
            .collect();
        let used = |at: usize, j: usize| {
            path[leaf_nodes[at]].contains(&j) || lines[at].as_ref().is_none_or(|l| l.contains(&j))
        };
        let k = self.params.data_check_k;

        // Per column: the leaves' spans or levels, and the column check.
        type PerColumn = (Vec<Option<ColSpan>>, Vec<Vec<f64>>, Option<Pattern>);
        let per_column: Vec<PerColumn> = (0..d)
            .into_par_iter()
            .map(|j| {
                let mut sorted: Vec<(f64, usize)> = rows
                    .iter()
                    .zip(&leaf_of)
                    .filter_map(|(&r, &leaf)| Some((cols[j][r].filter(|v| v.is_finite())?, leaf)))
                    .collect();
                sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut dealt: Vec<Vec<f64>> = vec![Vec::new(); leaf_nodes.len()];
                for &(v, leaf) in &sorted {
                    dealt[slot[leaf]].push(v);
                }
                if self.is_categorical(j) {
                    for levels in &mut dealt {
                        levels.dedup();
                    }
                    return (Vec::new(), dealt, None);
                }
                let whole: Vec<f64> = sorted.iter().map(|&(v, _)| v).collect();
                let (whole_iqr, whole_sd) = (iqr(&whole), std_dev(&whole));
                let mut ancestors: HashMap<usize, f64> = HashMap::new();
                let spans = leaf_nodes
                    .iter()
                    .zip(&dealt)
                    .enumerate()
                    .map(|(at, (&node, v))| {
                        if v.is_empty() {
                            return None;
                        }
                        let (low, high) = (quantile(v, 0.1), quantile(v, 0.9));
                        let mut base = iqr(v);
                        let mut up = parent[node];
                        while base <= 0.0 && up != usize::MAX {
                            base = *ancestors.entry(up).or_insert_with(|| {
                                let below = |&&(_, leaf): &&(f64, usize)| {
                                    let mut n = leaf;
                                    while n != usize::MAX && n != up {
                                        n = parent[n];
                                    }
                                    n == up
                                };
                                iqr(&sorted.iter().filter(below).map(|&(v, _)| v).collect::<Vec<_>>())
                            });
                            up = parent[up];
                        }
                        if base <= 0.0 {
                            base = whole_sd;
                        }
                        Some(ColSpan {
                            col: j,
                            used: used(at, j),
                            median: quantile(v, 0.5),
                            low,
                            high,
                            scale: base.max((high - low) / 2.0).max(whole_iqr / 10.0),
                        })
                    })
                    .collect();
                let read = (0..leaf_nodes.len()).any(|at| used(at, j));
                (spans, Vec::new(), if read { pattern_of(j, &whole, k) } else { None })
            })
            .collect();

        let mut leaves: Vec<Option<LeafSpan>> = vec![None; self.nodes.len()];
        for (at, &node) in leaf_nodes.iter().enumerate() {
            let mut span = LeafSpan::default();
            for (j, (spans, levels, _)) in per_column.iter().enumerate() {
                if self.is_categorical(j) {
                    let levels = levels[at].clone();
                    span.levels.push(LevelSet { col: j, used: used(at, j), levels });
                } else if let Some(c) = spans[at] {
                    span.cols.push(c);
                }
            }
            leaves[node] = Some(span);
        }
        let patterns = worst_first(per_column.into_iter().filter_map(|c| c.2).collect());
        self.data_profile = Some(DataProfile { leaves, patterns });
    }

    /// Whether any leaf's line or path reads the numeric column.
    pub(crate) fn reads_column(&self, col: usize) -> bool {
        self.data_profile.iter().flat_map(|p| p.leaves.iter().flatten()).any(|s| {
            s.cols.iter().any(|c| c.col == col && c.used)
        })
    }

    pub(crate) fn predict_checked_member(
        &self,
        x: &[Vec<Option<f64>>],
    ) -> (Vec<f64>, Vec<usize>, Vec<(f64, usize, usize)>) {
        let (preds, nodes): (Vec<f64>, Vec<usize>) = self.predict_routed(x).unzip();
        let flagged = self.flagged_rows(x, &preds, |i| nodes[i]);
        (preds, nodes, flagged)
    }

    /// False for snapshots saved before the check existed.
    pub fn has_data_profile(&self) -> bool {
        self.data_profile.is_some()
    }

    fn span(&self, node: usize) -> Option<&LeafSpan> {
        self.data_profile.as_ref()?.leaves.get(node)?.as_ref()
    }

    pub(crate) fn uses_column(&self, node: usize, col: usize) -> bool {
        self.span(node).is_some_and(|s| {
            s.cols.iter().any(|c| c.col == col && c.used)
                || s.levels.iter().any(|c| c.col == col && c.used)
        })
    }

    /// The record of a categorical level the model never saw, if the leaf's
    /// line or path reads the column (or with `all_columns`). `row` is the
    /// coded row, where that cell is missing.
    pub fn new_level_record(
        &self,
        i: usize,
        col: usize,
        level: String,
        row: &[Option<f64>],
        all_columns: bool,
    ) -> Option<DataRecord> {
        let node = self.leaf_index(row);
        if !(all_columns || self.uses_column(node, col)) {
            return None;
        }
        Some(DataRecord {
            row: i,
            col,
            leaf: self.nodes[node].leaf_id.unwrap_or(0),
            value: f64::NAN,
            median: f64::NAN,
            low: f64::NAN,
            high: f64::NAN,
            score: f64::INFINITY,
            unseen: true,
            level: Some(level),
            member: None,
        })
    }

    /// Cells of one row farther than `k` scales from the median of leaf `node`,
    /// and, with `unseen`, levels that leaf never saw.
    #[allow(clippy::too_many_arguments)]
    fn push_records(
        &self,
        out: &mut Vec<DataRecord>,
        i: usize,
        row: &[Option<f64>],
        node: usize,
        k: f64,
        all_columns: bool,
        unseen: bool,
    ) {
        let Some(span) = self.span(node) else {
            return;
        };
        let leaf = self.nodes[node].leaf_id.unwrap_or(0);
        for c in &span.cols {
            let Some(value) = row.get(c.col).copied().flatten() else {
                continue;
            };
            let score = (value - c.median).abs() / c.scale;
            if (c.used || all_columns) && c.scale > 0.0 && score > k {
                out.push(DataRecord {
                    row: i,
                    col: c.col,
                    leaf,
                    value,
                    median: c.median,
                    low: c.low,
                    high: c.high,
                    score,
                    unseen: false,
                    level: None,
                    member: None,
                });
            }
        }
        for c in span.levels.iter().filter(|c| unseen && (c.used || all_columns)) {
            let Some(value) = row.get(c.col).copied().flatten() else {
                continue;
            };
            if value.is_finite() && c.levels.binary_search_by(|l| l.total_cmp(&value)).is_err() {
                out.push(DataRecord {
                    row: i,
                    col: c.col,
                    leaf,
                    value,
                    median: f64::NAN,
                    low: f64::NAN,
                    high: f64::NAN,
                    score: f64::INFINITY,
                    unseen: true,
                    level: None,
                    member: None,
                });
            }
        }
    }

    pub(crate) fn data_records_at(
        &self,
        x: &[Vec<Option<f64>>],
        node_of: impl Fn(usize) -> usize + Sync,
        all_columns: bool,
    ) -> Vec<DataRecord> {
        let k = self.params.data_check_k;
        collect_rows(x, |out, i, row| self.push_records(out, i, row, node_of(i), k, all_columns, true))
    }

    /// Every far cell and unseen level of `x`, by row then column. Empty for
    /// snapshots without statistics.
    pub fn data_records(&self, x: &[Vec<Option<f64>>], all_columns: bool) -> Vec<DataRecord> {
        let mut out = self.data_records_at(x, |i| self.leaf_index(&x[i]), all_columns);
        out.sort_by_key(|r| (r.row, r.col));
        out
    }

    /// Cells that `input_limit` holds, among the columns each leaf uses.
    pub(crate) fn limited_records_at(
        &self,
        x: &[Vec<Option<f64>>],
        node_of: impl Fn(usize) -> usize + Sync,
    ) -> Vec<DataRecord> {
        let Some(limit) = self.params.input_limit else {
            return Vec::new();
        };
        collect_rows(x, |out, i, row| self.push_records(out, i, row, node_of(i), limit, false, false))
    }

    /// The row as the model of leaf `node` reads it: unchanged unless
    /// `input_limit` holds a value. Routing always uses the original row.
    pub(crate) fn leaf_input<'a>(&self, node: usize, row: &'a [Option<f64>]) -> Cow<'a, [Option<f64>]> {
        let (Some(limit), Some(span)) = (self.params.input_limit, self.span(node)) else {
            return Cow::Borrowed(row);
        };
        let mut out = Cow::Borrowed(row);
        for c in span.cols.iter().filter(|c| c.used && c.scale > 0.0) {
            if let Some(v) = row.get(c.col).copied().flatten() {
                let reach = limit * c.scale;
                let held = v.clamp(c.median - reach, c.median + reach);
                if held != v {
                    out.to_mut()[c.col] = Some(held);
                }
            }
        }
        out
    }

    /// Columns reported by the check at fit.
    pub fn data_patterns(&self) -> &[Pattern] {
        self.data_profile.as_ref().map_or(&[], |p| &p.patterns)
    }
}

/// One prediction call: its values and what it has to report.
pub struct Checked {
    pub preds: Vec<f64>,
    /// The leaf extrapolation warning, if any row is flagged.
    pub extrapolation: Option<String>,
    pub records: Vec<DataRecord>,
    pub limited: Vec<DataRecord>,
}

/// The name of a category code; bindings also know levels first seen at predict time.
pub type LevelName<'a> = dyn Fn(usize, f64) -> String + 'a;

/// Everything one message needs.
pub struct Findings<'a> {
    pub records: &'a [DataRecord],
    pub limited: &'a [DataRecord],
    pub patterns: &'a [Pattern],
    pub n_rows: usize,
    pub k: f64,
    pub limit: Option<f64>,
}

impl Findings<'_> {
    /// The warning lines, or `None` when there is nothing to say.
    pub fn text(&self, names: &[String], level: &LevelName<'_>, training: bool) -> Option<String> {
        let rows = if training { "training rows" } else { "rows" };
        let mut out = Vec::new();
        // Worst cell of every row with a far value, and the row's number of far cells.
        let mut far: BTreeMap<usize, (&DataRecord, usize)> = BTreeMap::new();
        for r in self.records.iter().filter(|r| !r.unseen) {
            let entry = far.entry(r.row).or_insert((r, 0));
            entry.1 += 1;
            if r.score > entry.0.score {
                entry.0 = r;
            }
        }
        if !far.is_empty() {
            out.push(format!(
                "{} of {} {rows} have a value that does not fit its leaf (more than {} scales from \
                 the leaf's median).",
                far.len(),
                self.n_rows,
                num(self.k),
            ));
            let mut worst: Vec<_> = far.values().collect();
            worst.sort_by(|a, b| b.0.score.total_cmp(&a.0.score).then(a.0.row.cmp(&b.0.row)));
            for (r, cells) in worst.into_iter().take(3) {
                let more = match cells - 1 {
                    0 => String::new(),
                    n => format!(" ({n} more in this row)"),
                };
                let leaf = match r.member {
                    Some(m) => format!("member {m} leaf {}", r.leaf),
                    None => format!("leaf {}", r.leaf),
                };
                out.push(format!(
                    "  row {}, {leaf}: '{}' = {}; 8 in 10 leaf rows have {} to {}{more}.",
                    r.row,
                    names[r.col],
                    num(r.value),
                    num(r.low),
                    num(r.high),
                ));
            }
        }
        let unseen: Vec<_> = self.records.iter().filter(|r| r.unseen).collect();
        if let Some(first) = unseen.iter().min_by_key(|r| (r.row, r.col)) {
            let n: BTreeSet<usize> = unseen.iter().map(|r| r.row).collect();
            out.push(format!(
                "{} of {} {rows} have a level their leaf never saw, for example row {}: '{}' = '{}'.",
                n.len(),
                self.n_rows,
                first.row,
                names[first.col],
                first.level.clone().unwrap_or_else(|| level(first.col, first.value)),
            ));
        }
        if !self.patterns.is_empty() {
            out.push("Columns to look at:".into());
            for p in self.patterns.iter().take(5) {
                let seen = match p.value {
                    Some(v) => format!("{} appears {} times in '{}'", num(v), p.count, names[p.col]),
                    None => format!(
                        "{:.1}% of '{}' is far from the rest",
                        100.0 * p.count as f64 / p.n as f64,
                        names[p.col]
                    ),
                };
                out.push(format!("  {seen}; most values are {} to {}.", num(p.low), num(p.high)));
            }
            if self.patterns.len() > 5 {
                out.push(format!("  and {} more columns.", self.patterns.len() - 5));
            }
        }
        if let Some(limit) = self.limit.filter(|_| !self.limited.is_empty()) {
            let n: BTreeSet<usize> = self.limited.iter().map(|r| r.row).collect();
            out.push(format!(
                "{} of {} rows had a value held at the input limit ({} scales from the leaf's \
                 median); their predictions use the held value.",
                n.len(),
                self.n_rows,
                num(limit),
            ));
        }
        (!out.is_empty()).then(|| out.join("\n"))
    }
}
