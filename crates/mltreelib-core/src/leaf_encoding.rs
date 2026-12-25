//! How a leaf model reads categorical columns (`leaf_encoding`).
//!
//! A level code is an identity, never a quantity. Each leaf learns its own
//! encoding from its own training rows: the leaf model is fitted on a compact
//! design where every categorical column is replaced by term columns, and the
//! same table expands a row at predict time. Terms get column indices past the
//! data width, so `LinearModel::cols` keeps naming numeric columns by their
//! original index. The tree still splits on the original column.
//!
//! A level the leaf did not see (and a missing value) has no term values: the
//! row is handled by `leaf_na_policy`, never scored as the baseline.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::encode::{CountEncoder, MEstimatorEncoder, SumEncoder, TargetEncoder, WoEEncoder};
use crate::leaf::{fit_leaf_model_unchecked, LeafControl, LeafNaNote, LeafNaPolicy, LeafSolver};
use crate::node_stats::{LeafModel, LinearModel};

/// Most terms one column gets in a leaf; the rarest levels past it pool into `other`.
pub const MAX_LEAF_LEVELS: usize = 50;
/// Smoothing of `leaf_encoding="target"`, in rows.
const TARGET_SMOOTHING: f64 = 10.0;
/// Prior weight of `leaf_encoding="m_estimate"`, in rows.
const M_ESTIMATE: f64 = 1.0;
/// Additive prior of `leaf_encoding="woe"`.
const WOE_PRIOR: f64 = 0.5;

/// How linear, MARS and k-NN leaves encode categorical columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LeafEncoding {
    /// Treatment contrasts: one level is the baseline, every other level has
    /// its own coefficient relative to it.
    #[default]
    Contrast,
    /// One indicator per level (needs a penalty next to the intercept).
    OneHot,
    /// Sum (deviation) coding; the baseline level is coded -1.
    Sum,
    Target,
    MEstimate,
    Count,
    /// Weight of evidence, binary targets only.
    Woe,
}

impl LeafEncoding {
    pub const NAMES: [(&'static str, LeafEncoding); 7] = [
        ("contrast", LeafEncoding::Contrast),
        ("one_hot", LeafEncoding::OneHot),
        ("sum", LeafEncoding::Sum),
        ("target", LeafEncoding::Target),
        ("m_estimate", LeafEncoding::MEstimate),
        ("count", LeafEncoding::Count),
        ("woe", LeafEncoding::Woe),
    ];

    pub fn parse(name: &str) -> Result<Self, String> {
        Self::NAMES.iter().find(|(n, _)| *n == name).map(|&(_, e)| e).ok_or_else(|| {
            let valid: Vec<&str> = Self::NAMES.iter().map(|&(n, _)| n).collect();
            format!("unknown leaf_encoding '{name}', expected one of: {}", valid.join(", "))
        })
    }

    pub fn name(self) -> &'static str {
        Self::NAMES.iter().find(|&&(_, e)| e == self).map_or("contrast", |&(n, _)| n)
    }

    /// The encoder reads the target, so its column has no valid standard error.
    pub fn uses_target(self) -> bool {
        matches!(self, Self::Target | Self::MEstimate | Self::Woe)
    }

    /// One indicator-like term per level, so terms of two leaves can be compared.
    fn per_level(self) -> bool {
        matches!(self, Self::Contrast | Self::OneHot | Self::Sum)
    }
}

/// What a term column stands for.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TermLevel {
    Level(#[serde(with = "crate::persistence::float")] f64),
    /// Rare levels pooled together (see [`MAX_LEAF_LEVELS`]).
    Other,
    /// Missing values as their own level (`leaf_na_policy="indicator"`).
    Missing,
    /// The one numeric column of a count or target-based encoder.
    Value,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CatTerm {
    pub col: usize,
    pub level: TermLevel,
}

/// The encoding table of one categorical column in one leaf.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CatColumn {
    pub col: usize,
    /// Level codes the leaf saw, ascending.
    #[serde(with = "crate::persistence::float")]
    pub levels: Vec<f64>,
    /// Term values of each level, parallel to `levels`.
    #[serde(with = "crate::persistence::float")]
    pub values: Vec<Vec<f64>>,
    /// Term values of a missing cell; `None` leaves it missing.
    #[serde(with = "crate::persistence::float")]
    pub missing: Option<Vec<f64>>,
    /// Most frequent level (contrast and sum coding), ties to the lowest code.
    #[serde(with = "crate::persistence::float")]
    pub baseline: Option<f64>,
    /// Levels without an observation in one of the two uplift arms.
    #[serde(default, with = "crate::persistence::float")]
    pub one_arm: Vec<f64>,
}

impl CatColumn {
    fn row(&self, value: Option<f64>) -> Option<&Vec<f64>> {
        match value {
            Some(v) => self.levels.binary_search_by(|l| l.total_cmp(&v)).ok().map(|i| &self.values[i]),
            None => self.missing.as_ref(),
        }
    }

    fn n_terms(&self) -> usize {
        self.values.first().map_or(0, Vec::len)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeafCatEncoding {
    pub scheme: LeafEncoding,
    /// Data columns; term `i` has column index `width + i`.
    pub width: usize,
    pub columns: Vec<CatColumn>,
    pub terms: Vec<CatTerm>,
}

impl LeafCatEncoding {
    /// The row with its term columns appended.
    pub fn expand(&self, row: impl Fn(usize) -> Option<f64>) -> Vec<Option<f64>> {
        let mut out: Vec<Option<f64>> = (0..self.width).map(&row).collect();
        for column in &self.columns {
            match column.row(row(column.col)) {
                Some(values) => out.extend(values.iter().map(|&v| Some(v))),
                None => out.extend(std::iter::repeat_n(None, column.n_terms())),
            }
        }
        out
    }

    /// The uplift of this row rests on a level one arm never saw.
    pub(crate) fn one_arm(&self, row: &[Option<f64>]) -> bool {
        self.columns.iter().any(|c| {
            row.get(c.col).copied().flatten().is_some_and(|v| c.one_arm.contains(&v))
        })
    }

    /// Column names extended with one name per term, `colour[blue]`.
    pub fn names(&self, names: &[String], levels: &[Option<BTreeMap<String, f64>>]) -> Vec<String> {
        let mut out = names.to_vec();
        out.resize(self.width, String::new());
        for term in &self.terms {
            let column = names.get(term.col).map_or("?", String::as_str);
            out.push(match term.level {
                TermLevel::Level(v) => format!("{column}[{}]", level_name(levels, term.col, v)),
                TermLevel::Other => format!("{column}[other]"),
                TermLevel::Missing => format!("{column}[missing]"),
                TermLevel::Value => format!("{column}~{}", self.scheme.name()),
            });
        }
        out
    }

    /// `colour=red` for every column coded against a baseline.
    pub fn baselines(&self, names: &[String], levels: &[Option<BTreeMap<String, f64>>]) -> Vec<String> {
        self.columns
            .iter()
            .filter_map(|c| {
                let name = names.get(c.col).map_or("?", String::as_str);
                c.baseline.map(|v| format!("{name}={}", level_name(levels, c.col, v)))
            })
            .collect()
    }

    /// Coefficients of `parent` rewritten in this leaf's terms, so that
    /// shrinkage compares effects of the same level whatever the baselines are.
    pub(crate) fn translate(&self, model: &LinearModel, own: &LinearModel, parent: Option<&Self>) -> LinearModel {
        let mut out = own.clone();
        out.na_coef = if own.na_coef.is_empty() { Vec::new() } else { vec![0.0; own.cols.len()] };
        let coef_of = |col: usize| model.cols.iter().position(|&c| c == col).map_or(0.0, |i| model.coef[i]);
        for (k, &col) in own.cols.iter().enumerate() {
            if col < self.width {
                out.coef[k] = coef_of(col);
                if let (Some(slot), Some(i)) = (out.na_coef.get_mut(k), model.cols.iter().position(|&c| c == col)) {
                    *slot = model.na_coef.get(i).copied().unwrap_or(0.0);
                }
            } else {
                out.coef[k] = 0.0;
            }
        }
        out.intercept = model.intercept;
        let Some(parent) = parent else { return out };
        for column in &self.columns {
            let Some(theirs) = parent.columns.iter().find(|c| c.col == column.col) else { continue };
            let first_of = |encoding: &Self| encoding.terms.iter().position(|t| t.col == column.col);
            let (Some(first), Some(their_first)) = (first_of(self), first_of(parent)) else { continue };
            if !self.scheme.per_level() {
                if let Some(k) = own.cols.iter().position(|&c| c == self.width + first) {
                    out.coef[k] = coef_of(parent.width + their_first);
                }
                continue;
            }
            // The parent's effect of one level on the link scale.
            let effect = |v: f64| -> f64 {
                theirs.row(Some(v)).map_or(0.0, |values| {
                    values.iter().enumerate().map(|(t, x)| x * coef_of(parent.width + their_first + t)).sum()
                })
            };
            let origin = match (self.scheme, column.baseline) {
                (LeafEncoding::Contrast, Some(b)) => effect(b),
                (LeafEncoding::Sum, _) => {
                    column.levels.iter().map(|&v| effect(v)).sum::<f64>() / column.levels.len() as f64
                }
                _ => 0.0,
            };
            out.intercept += origin;
            for t in 0..column.n_terms() {
                let target = column.values.iter().position(|row| row[t] == 1.0);
                if let (Some(i), Some(k)) = (target, own.cols.iter().position(|&c| c == self.width + first + t)) {
                    out.coef[k] = effect(column.levels[i]) - origin;
                }
            }
        }
        out
    }
}

fn level_name(levels: &[Option<BTreeMap<String, f64>>], col: usize, code: f64) -> String {
    levels
        .get(col)
        .and_then(Option::as_ref)
        .and_then(|vocab| vocab.iter().find(|&(_, &v)| v == code))
        .map_or_else(|| format!("{code}"), |(name, _)| name.clone())
}

/// Learn one column's table from the leaf rows. Returns the table and its terms.
fn encode_column(
    col: usize,
    cells: &[Option<f64>],
    y: &[f64],
    w: &[f64],
    scheme: LeafEncoding,
    indicator: bool,
) -> (CatColumn, Vec<TermLevel>) {
    // Support per level, keyed so that iteration is by code.
    let mut support: BTreeMap<u64, (f64, f64, usize)> = BTreeMap::new();
    let mut any_missing = false;
    for (cell, &weight) in cells.iter().zip(w) {
        match cell {
            Some(v) if weight > 0.0 => {
                let v = v + 0.0;
                let bits = v.to_bits() as i64;
                let order = (bits ^ (((bits >> 63) as u64) >> 1) as i64) as u64 ^ (1 << 63);
                let e = support.entry(order).or_insert((v, 0.0, 0));
                e.1 += weight;
                e.2 += 1;
            }
            Some(_) => {}
            None => any_missing = true,
        }
    }
    let seen: Vec<(f64, f64, usize)> = support.into_values().collect();
    // Most support first, ties to the lowest code.
    let mut ranked: Vec<usize> = (0..seen.len()).collect();
    ranked.sort_by(|&a, &b| seen[b].1.total_cmp(&seen[a].1).then(a.cmp(&b)));
    // Past the cap, the rarest levels share one term.
    let mut own = vec![true; seen.len()];
    if seen.len() > MAX_LEAF_LEVELS {
        for &i in &ranked[MAX_LEAF_LEVELS - 1..] {
            own[i] = false;
        }
    }
    // Groups in term order: each kept level, then the pool, then missing.
    let mut groups: Vec<(TermLevel, f64)> = (0..seen.len())
        .filter(|&i| own[i])
        .map(|i| (TermLevel::Level(seen[i].0), seen[i].1))
        .collect();
    let pool: f64 = (0..seen.len()).filter(|&i| !own[i]).map(|i| seen[i].1).sum();
    if pool > 0.0 {
        groups.push((TermLevel::Other, pool));
    }
    let group_of: Vec<usize> = {
        let mut next = 0;
        own.iter()
            .map(|&o| {
                if o {
                    next += 1;
                    next - 1
                } else {
                    groups.len() - 1
                }
            })
            .collect()
    };
    let missing_group = (indicator && any_missing && !groups.is_empty()).then(|| {
        groups.push((TermLevel::Missing, 0.0));
        groups.len() - 1
    });
    // The baseline is a single level, never the pool or the missing group.
    let real = own.iter().filter(|&&o| o).count();
    let baseline = (0..real).max_by(|&a, &b| groups[a].1.total_cmp(&groups[b].1).then(b.cmp(&a)));
    let k = groups.len();
    let indicator_row = |g: usize, skip: Option<usize>| -> Vec<f64> {
        (0..k).filter(|&t| Some(t) != skip).map(|t| f64::from(u8::from(t == g))).collect()
    };
    let non_baseline = |skip: Option<usize>| -> Vec<TermLevel> {
        (0..k).filter(|&t| Some(t) != skip).map(|t| groups[t].0).collect()
    };
    let (table, terms, baseline): (Vec<Vec<f64>>, Vec<TermLevel>, Option<usize>) = if k < 2 {
        (vec![Vec::new(); k], Vec::new(), None)
    } else {
        match scheme {
            LeafEncoding::Contrast => {
                ((0..k).map(|g| indicator_row(g, baseline)).collect(), non_baseline(baseline), baseline)
            }
            LeafEncoding::OneHot => ((0..k).map(|g| indicator_row(g, None)).collect(), non_baseline(None), None),
            LeafEncoding::Sum => {
                // SumEncoder codes the last level it sees as -1: feed the baseline last.
                let base = baseline.expect("two or more groups");
                let order: Vec<Option<String>> =
                    (0..k).filter(|&g| g != base).chain([base]).map(|g| Some(g.to_string())).collect();
                let mut encoder = SumEncoder::new();
                encoder.fit(&order);
                let names: Vec<Option<String>> = (0..k).map(|g| Some(g.to_string())).collect();
                let table = encoder.transform(&names).expect("fitted");
                (table.into_iter().map(|r| r.expect("observed level")).collect(), non_baseline(baseline), baseline)
            }
            _ => {
                let group = |cell: &Option<f64>| -> Option<usize> {
                    match cell {
                        Some(v) => seen.iter().position(|s| s.0 == *v).map(|i| group_of[i]),
                        None => missing_group,
                    }
                };
                let (mut values, mut targets, mut weights) = (Vec::new(), Vec::new(), Vec::new());
                for ((cell, &target), &weight) in cells.iter().zip(y).zip(w) {
                    if weight > 0.0 {
                        values.push(group(cell).map(|g| g.to_string()));
                        targets.push(Some(target));
                        weights.push(weight);
                    }
                }
                let names: Vec<Option<String>> = (0..k).map(|g| Some(g.to_string())).collect();
                let encoded: Vec<f64> = match scheme {
                    LeafEncoding::Target => {
                        let mut e = TargetEncoder::new(TARGET_SMOOTHING).expect("valid smoothing");
                        e.fit_weighted(&values, &targets, Some(&weights)).expect("observed targets");
                        e.transform(&names).expect("fitted").into_iter().flatten().collect()
                    }
                    LeafEncoding::MEstimate => {
                        let mut e = MEstimatorEncoder::new(M_ESTIMATE).expect("valid m");
                        e.fit_weighted(&values, &targets, Some(&weights)).expect("observed targets");
                        e.transform(&names).expect("fitted").into_iter().flatten().collect()
                    }
                    LeafEncoding::Count => {
                        let mut e = CountEncoder::new(false);
                        e.fit_weighted(&values, Some(&weights));
                        e.transform(&names).expect("fitted").into_iter().flatten().collect()
                    }
                    _ => {
                        let mut e = WoEEncoder::new(WOE_PRIOR).expect("valid prior");
                        e.fit_weighted(&values, &targets, 2, Some(&weights)).expect("binary targets");
                        e.transform(&names).expect("fitted").into_iter().flatten().map(|r| r[1]).collect()
                    }
                };
                (encoded.into_iter().map(|v| vec![v]).collect(), vec![TermLevel::Value], None)
            }
        }
    };
    let column = CatColumn {
        col,
        levels: seen.iter().map(|s| s.0).collect(),
        values: (0..seen.len()).map(|i| table[group_of[i]].clone()).collect(),
        missing: missing_group.filter(|_| k >= 2).map(|g| table[g].clone()),
        baseline: baseline.and_then(|b| match groups[b].0 {
            TermLevel::Level(v) => Some(v),
            _ => None,
        }),
        one_arm: Vec::new(),
    };
    (column, terms)
}

/// Contrast columns of the whole training set for the exhaustive split scan,
/// which scores thresholds from one running Gram matrix: the data columns, the
/// term columns, and for each data column the design columns that stand for it.
pub(crate) type ScanDesign = (Vec<Vec<Option<f64>>>, Vec<Vec<usize>>);

pub(crate) fn scan_design(
    cols: &[Vec<Option<f64>>],
    y: &[f64],
    w: &[f64],
    categorical: &[(usize, usize)],
) -> ScanDesign {
    let mut design = cols.to_vec();
    let mut of: Vec<Vec<usize>> = (0..cols.len()).map(|c| vec![c]).collect();
    for &(c, _) in categorical {
        let (column, terms) = encode_column(c, &cols[c], y, w, LeafEncoding::Contrast, false);
        of[c].clear();
        for t in 0..terms.len() {
            of[c].push(design.len());
            design.push(cols[c].iter().map(|&cell| column.row(cell).map(|values| values[t])).collect());
        }
    }
    (design, of)
}

/// Fit a linear, MARS or k-NN leaf whose columns include categorical ones;
/// `None` when none is categorical.
pub(crate) fn fit_encoded(
    cols: &[Vec<Option<f64>>],
    y: &[f64],
    w: &[f64],
    rows: &[usize],
    chosen: &[usize],
    control: &LeafControl,
) -> Option<LeafModel> {
    let categorical = |c: usize| control.classifier.categorical.iter().any(|&(j, _)| j == c);
    if !chosen.iter().any(|&c| categorical(c)) {
        return None;
    }
    let width = cols.len();
    // k-NN measures distance: every level must be as far from every other.
    let scheme = match (control.leaf, control.leaf_encoding) {
        (crate::leaf::LeafKind::Knn, LeafEncoding::Contrast | LeafEncoding::Sum) => LeafEncoding::OneHot,
        (_, scheme) => scheme,
    };
    let indicator = control.leaf_na_policy == LeafNaPolicy::Indicator;
    let pick = |values: &[f64]| -> Vec<f64> { rows.iter().map(|&r| values[r]).collect() };
    let (ys, ws) = (pick(y), pick(w));
    let mut encoding = LeafCatEncoding { scheme, width, columns: Vec::new(), terms: Vec::new() };
    let mut design: Vec<Vec<Option<f64>>> = Vec::new();
    // Data (or term) column index of each design column, and its position in `chosen`.
    let mut source: Vec<usize> = Vec::new();
    let mut origin: Vec<usize> = Vec::new();
    for (position, &c) in chosen.iter().enumerate() {
        let cells: Vec<Option<f64>> = rows.iter().map(|&r| cols[c][r]).collect();
        if !categorical(c) {
            design.push(cells);
            source.push(c);
            origin.push(position);
            continue;
        }
        // MARS places no knot on a column with so few distinct values, and level
        // codes are not numbers: MARS leaves leave categorical columns out.
        if control.leaf == crate::leaf::LeafKind::Mars {
            continue;
        }
        let (mut column, terms) = encode_column(c, &cells, &ys, &ws, scheme, indicator);
        if let Some(treatments) = &control.treatments {
            column.one_arm = column
                .levels
                .iter()
                .copied()
                .filter(|&level| {
                    let arm = |treated: bool| {
                        rows.iter().zip(&cells).any(|(&r, cell)| {
                            *cell == Some(level) && w[r] > 0.0 && (treatments.get(r).copied().unwrap_or(0.0) > 0.0) == treated
                        })
                    };
                    !(arm(true) && arm(false))
                })
                .collect();
        }
        for (t, level) in terms.into_iter().enumerate() {
            design.push(cells.iter().map(|&cell| column.row(cell).map(|values| values[t])).collect());
            source.push(width + encoding.terms.len());
            origin.push(position);
            encoding.terms.push(CatTerm { col: c, level });
        }
        encoding.columns.push(column);
    }

    let m = design.len();
    let mut inner = control.clone();
    inner.classifier.categorical = Vec::new();
    inner.leaf_features = Some((0..m).collect());
    inner.events = control.events.as_ref().map(|v| pick(v));
    inner.treatments = control.treatments.as_ref().map(|v| pick(v));
    // Constraints name data columns; the design has its own positions.
    let monotone: Vec<i8> = control.effective_leaf_monotone().to_vec();
    inner.leaf_monotone = source
        .iter()
        .map(|&s| monotone.get(s).copied().unwrap_or(0))
        .collect();
    inner.monotone = Vec::new();
    // Indicator-like terms keep their 0/1 scale, so the penalty acts on the
    // contrast itself and shrinks a rarely seen level the most. Scaling them to
    // unit variance would shrink it the least.
    // k-NN reads this as "keep tied neighbours".
    inner.raw_cols = if scheme.per_level() || control.leaf == crate::leaf::LeafKind::Knn {
        (0..m).filter(|&d| source[d] >= width).collect()
    } else {
        Vec::new()
    };
    if let Some(groups) = &mut inner.groups {
        for group in groups.iter_mut() {
            if group.kind == crate::solver::groups::GroupKind::CoefficientGroup {
                // Members are design positions (0 = intercept) over `chosen`.
                group.members = origin
                    .iter()
                    .enumerate()
                    .filter(|&(_, &position)| group.members.contains(&(position + 1)))
                    .map(|(d, _)| d + 1)
                    .collect();
            }
        }
    }
    // Term columns push a design past the column count at which "auto" turns
    // iterative; the direct solver stays exact and faster on indicator columns.
    // Tobit keeps the "auto" rule: the direct solve measured slower for it.
    if control.solver == LeafSolver::Auto
        && control.family != crate::family::LeafFamily::Tobit
        && control.group_l2 == 0.0
        && control.groups.as_ref().is_none_or(Vec::is_empty)
    {
        inner.solver = LeafSolver::Irls;
    }
    let local: Vec<usize> = (0..rows.len()).collect();
    let active: Vec<usize> = (0..m).collect();
    let mut leaf = fit_leaf_model_unchecked(&design, &ys, &ws, &local, &[], &active, &inner);
    remap(&mut leaf, &source, &encoding);
    if scheme.uses_target() {
        blank_inference(&mut leaf, width);
    }
    leaf.encoding = Some(Box::new(encoding));
    Some(leaf)
}

/// Rewrite the fitted model's column indices from design positions to data and term columns.
fn remap(leaf: &mut LeafModel, source: &[usize], encoding: &LeafCatEncoding) {
    let map = |cols: &mut Vec<usize>| cols.iter_mut().for_each(|c| *c = source[*c]);
    let linear = |m: &mut LinearModel| {
        m.cols.iter_mut().for_each(|c| *c = source[*c]);
        if let Some(summary) = &mut m.summary {
            summary.coefficients.iter_mut().for_each(|c| c.col_idx = c.col_idx.map(|i| source[i]));
        }
    };
    leaf.linear.iter_mut().for_each(&linear);
    leaf.na_fallback.iter_mut().for_each(|f| linear(&mut f.model));
    leaf.causal.iter_mut().flat_map(|c| c.tau_linear.iter_mut()).for_each(&linear);
    leaf.softmax.iter_mut().flat_map(|s| s.linear_models.iter_mut().flatten()).for_each(&linear);
    leaf.heteroscedastic.iter_mut().flat_map(|h| h.scale_linear.iter_mut()).for_each(&linear);
    if let Some(m) = &mut leaf.aft {
        map(&mut m.cols);
    }
    if let Some(m) = leaf.cure.as_mut().and_then(|c| c.aft.as_mut()) {
        map(&mut m.cols);
    }
    if let Some(m) = &mut leaf.spline {
        map(&mut m.cols);
    }
    if let Some(c) = &mut leaf.mars_cols {
        map(c);
    }
    if let Some(c) = &mut leaf.knn_cols {
        map(c);
    }
    if let Some(k) = &mut leaf.knn {
        map(&mut k.chosen_cols);
    }
    // One warning per data column, not per term.
    let mut notes: Vec<LeafNaNote> = Vec::new();
    for mut note in std::mem::take(&mut leaf.na_notes) {
        note.col = note.col.map(|c| {
            let c = source[c];
            if c < encoding.width { c } else { encoding.terms[c - encoding.width].col }
        });
        if !notes.iter().any(|n| n.col == note.col) {
            notes.push(note);
        }
    }
    leaf.na_notes = notes;
}

/// A term built from the target has no valid standard error, t or p value.
fn blank_inference(leaf: &mut LeafModel, width: usize) {
    let softmax = leaf.softmax.as_mut().and_then(|s| s.linear_models.as_mut());
    for model in leaf.linear.iter_mut().chain(softmax.into_iter().flatten()) {
        let Some(summary) = &mut model.summary else { continue };
        for c in summary.coefficients.iter_mut().filter(|c| c.col_idx.is_some_and(|i| i >= width)) {
            (c.std_err, c.t_value, c.p_value) = (f64::NAN, f64::NAN, f64::NAN);
        }
    }
}
