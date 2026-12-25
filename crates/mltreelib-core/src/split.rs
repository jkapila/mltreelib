//! The split search: per-column candidate scans (mean-leaf rpart-style
//! running sums, linear-leaf LightGBM-style grouped Gram accumulators,
//! categorical level partitions) and the admissibility knobs they honor
//! (monotone, interaction groups, balance). Loop-shape references live on
//! [`crate::model_tree`]'s module doc.

use std::collections::HashMap;
use std::time::Instant;

use rayon::prelude::*;

use crate::gate::SplitTest;
use crate::criteria::{beats, gain_of, GainFn, LogRankWeight};
use crate::leaf::{LeafCols, LeafKind};
use crate::model_tree::{Grower, NodeProfile, Split};
use crate::node_stats::{design_row, fit_linear, solve_normal_sum, Gram, SideTrack, SolveScratch};

/// Oblique hyperplane linear combination projection for SPORF (Tomita et al. 2020).
/// Defines Z = sum_{k=0}^{d-1} weights[k] * X_{cols[k]}.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ObliqueProjection {
    pub cols: Vec<usize>,
    #[serde(with = "crate::persistence::float")]
    pub weights: Vec<f64>,
}

/// Below this much work (rows x columns) the scan stays single-threaded —
/// thread overhead would lose.
const PAR_MIN_WORK: usize = 20_000;
/// Total rows across level buckets (categorical scan bookkeeping).
fn levels_total(levels: &[(f64, Vec<(f64, f64)>)]) -> usize {
    levels.iter().map(|(_, rows)| rows.len()).sum()
}

/// Class slots for the histogram scans. Dense integer labels avoid hashing.
enum ClassIndex {
    Direct(usize),
    Mapped(HashMap<u64, usize>),
}

impl ClassIndex {
    fn for_node(gain: &GainFn, labels: &[f64], rows: &[usize]) -> Option<Self> {
        if !uses_class_histogram(gain) {
            return None;
        }
        let mut width = 1;
        for &row in rows {
            let label = labels[row];
            if !(0.0..256.0).contains(&label) || label.fract() != 0.0 {
                // Assign slots in row order so repeated fits accumulate in the same order.
                let mut slots = HashMap::new();
                for &row in rows {
                    let next = slots.len();
                    slots.entry(Self::key(labels[row])).or_insert(next);
                }
                return Some(Self::Mapped(slots));
            }
            width = width.max(label as usize + 1);
        }
        Some(Self::Direct(width))
    }

    fn key(label: f64) -> u64 {
        if label == 0.0 {
            0
        } else {
            label.to_bits()
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Direct(width) => *width,
            Self::Mapped(slots) => slots.len(),
        }
    }

    fn slot(&self, label: f64) -> usize {
        match self {
            Self::Direct(_) => label as usize,
            Self::Mapped(slots) => slots[&Self::key(label)],
        }
    }
}

pub(crate) fn uses_class_histogram(gain: &GainFn) -> bool {
    matches!(gain, GainFn::Gini | GainFn::Entropy | GainFn::GainRatio | GainFn::Twoing)
}

pub fn uses_histogram_split(gain: &GainFn) -> bool {
    uses_class_histogram(gain)
        || matches!(
            gain,
            GainFn::Sse
                | GainFn::Deviance
                | GainFn::FriedmanMse
                | GainFn::Sdr
                | GainFn::AbsoluteError
                | GainFn::Huber
                | GainFn::Poisson
        )
}

/// Fit shared numeric cut points on structure rows only, preserving ties.
///
/// Uses cardinality-adaptive bin allocation:
/// - Low-cardinality (|unique| <= max_bins): exact unique values as edges with zero
///   quantile estimation and candidate thresholds matching the raw scan.
/// - High-cardinality (|unique| > max_bins): quantile-based bin cuts, enforcing min_bin_rows.
pub fn histogram_cuts(
    cols: &[Vec<Option<f64>>],
    rows: &[usize],
    params: &crate::model_tree::ModelTreeParams,
) -> Vec<Vec<f64>> {
    histogram_cuts_for_active(
        cols,
        rows,
        params,
        &(0..cols.len()).collect::<Vec<_>>(),
        false,
    )
}

pub(crate) fn histogram_cuts_for_active(
    cols: &[Vec<Option<f64>>],
    rows: &[usize],
    params: &crate::model_tree::ModelTreeParams,
    active: &[usize],
    filter_scans: bool,
) -> Vec<Vec<f64>> {
    let max_bins = params.max_bins.max(2);
    let min_bin_rows = params.min_bin_rows.max(1);
    let build = |(j, col): (usize, &Vec<Option<f64>>)| {
        if (filter_scans
            && (!active.contains(&j)
                || params
                    .split_cols
                    .as_ref()
                    .is_some_and(|sc| !sc.contains(&j))
                || !uses_histogram_split(&params.gain)))
            || params.dtypes.get(j) == Some(&ColType::Categorical)
        {
            return Vec::new();
        }
        let grid = grid_of(&params.dtypes, params.split_precision, j);
        let inverse = grid.filter(|&step| step > 0.0).map(|step| 1.0 / step);
        let mut raw_values: Vec<f64> = rows
            .iter()
            .filter_map(|&row| col[row])
            .map(|value| round_for_scan(value, inverse))
            .collect();
        if raw_values.is_empty() {
            return Vec::new();
        }
        raw_values.sort_unstable_by(f64::total_cmp);
        let n_unique = 1 + raw_values
            .windows(2)
            .filter(|pair| pair[0] != pair[1])
            .count();
        if n_unique <= 1 {
            return Vec::new();
        }

        if n_unique <= max_bins {
            // Low-cardinality exact: midpoints between adjacent unique values
            raw_values.dedup();
            (1..n_unique)
                .map(|bin| {
                    let (lo, hi) = (raw_values[bin - 1], raw_values[bin]);
                    if grid.is_some() {
                        lo
                    } else {
                        let midpoint = lo.midpoint(hi);
                        if midpoint < hi {
                            midpoint
                        } else {
                            lo
                        }
                    }
                })
                .collect()
        } else {
            // High-cardinality continuous: quantiles up to max_bins
            let n_rows = raw_values.len();
            let effective_bins = max_bins.min((n_rows / min_bin_rows).max(2));
            let mut q_cuts: Vec<f64> = (1..effective_bins)
                .map(|bin| {
                    let boundary = bin * n_rows / effective_bins;
                    let (lo, hi) = (raw_values[boundary - 1], raw_values[boundary]);
                    if grid.is_some() {
                        lo
                    } else {
                        let midpoint = lo.midpoint(hi);
                        if midpoint < hi {
                            midpoint
                        } else {
                            lo
                        }
                    }
                })
                .collect();
            q_cuts.dedup();
            q_cuts
        }
    };
    if rows.len() * cols.len() >= PAR_MIN_WORK {
        cols.par_iter().enumerate().map(build).collect()
    } else {
        cols.iter().enumerate().map(build).collect()
    }
}

fn round_for_scan(value: f64, inverse: Option<f64>) -> f64 {
    match inverse {
        Some(inverse) => (value * inverse).round() / inverse,
        None => value,
    }
}

#[derive(Clone)]
pub(crate) enum BinCodes {
    Empty,
    Small(Vec<u16>),
    Wide(Vec<usize>),
}

pub(crate) fn histogram_codes(
    cols: &[Vec<Option<f64>>],
    cuts: &[Vec<f64>],
    active: &[usize],
    params: &crate::model_tree::ModelTreeParams,
) -> Vec<BinCodes> {
    // AbsoluteError, Huber and Poisson use target values in their grouped scoring.
    if params.extratrees
        || params.protected_col.is_some()
        || !matches!(
            params.gain,
            GainFn::Sse | GainFn::Deviance | GainFn::FriedmanMse | GainFn::Sdr
        )
    {
        return vec![BinCodes::Empty; cols.len()];
    }
    let build = |(j, col): (usize, &Vec<Option<f64>>)| {
        if !active.contains(&j)
            || params
                .split_cols
                .as_ref()
                .is_some_and(|sc| !sc.contains(&j))
            || cuts[j].is_empty()
        {
            return BinCodes::Empty;
        }
        let inverse = grid_of(&params.dtypes, params.split_precision, j)
            .filter(|&step| step > 0.0)
            .map(|step| 1.0 / step);
        let code = |v: &Option<f64>| {
            v.map(|v| cuts[j].partition_point(|cut| *cut < round_for_scan(v, inverse)))
        };
        if cuts[j].len() < u16::MAX as usize {
            BinCodes::Small(
                col.iter()
                    .map(|v| code(v).map_or(u16::MAX, |c| c as u16))
                    .collect(),
            )
        } else {
            BinCodes::Wide(col.iter().map(|v| code(v).unwrap_or(usize::MAX)).collect())
        }
    };
    if cols.first().map_or(0, Vec::len) * cols.len() >= PAR_MIN_WORK {
        cols.par_iter().enumerate().map(build).collect()
    } else {
        cols.iter().enumerate().map(build).collect()
    }
}
/// Stable-move the levels with at least `floor` rows to the front and return
/// their count. Only they can be on the left side of a split.
fn eligible_first<T>(levels: &mut [T], floor: usize, rows: impl Fn(&T) -> usize) -> usize {
    levels.sort_by_key(|l| rows(l) < floor);
    levels.iter().filter(|l| rows(l) >= floor).count()
}

/// Column-independent parent statistics for one node's scan — valid
/// under the `all` leaf-column policy, where the design class does not
/// depend on which column is being scanned.
struct ParentPre {
    parent_sse: f64,
    mean_row: Vec<f64>,
}

/// Per-column data handler — exactly three kinds, the split loop's whole
/// world. Values are `f64` at the core boundary; for categorical columns a
/// distinct value IS a level (identity, never order). Missing (`None`/NA)
/// is a first-class state: a surrogate split routes it when present, else
/// `missing_left` — or it can be carried as a level of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ColType {
    /// Integer handler: scan unique values small → big; the cut is exact
    /// (`v < a`) — no precision grid.
    Integer,
    /// Float handler: scan unique values small → big on the
    /// `split_precision` grid (the precision parameter).
    Float,
    /// Categorical/level handler: scan levels largest frequency → smallest
    /// (`cat_order`); the cut is set membership (`v in {a,b,c}`).
    Categorical,
}

/// Precision grid of column `j`: the integer handler scans exact unique
/// values (no grid); the float handler uses the `split_precision`
/// parameter.
pub(crate) fn grid_of(
    dtypes: &[ColType],
    split_precision: Option<f64>,
    j: usize,
) -> Option<f64> {
    match dtypes.get(j) {
        Some(ColType::Integer) => None,
        _ => split_precision,
    }
}

/// Order in which a categorical column's levels are visited when building
/// the candidate partitions.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CatOrder {
    /// Most frequent level first (counted at the node).
    FrequencyDesc,
    /// Highest target mean first (CART-style ordering).
    TargetMean,
    /// Explicit level order (codes); levels not listed are appended after,
    /// by descending frequency.
    Explicit(#[serde(with = "crate::persistence::float")] Vec<f64>),
}

/// Which candidate partitions a categorical column contributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CatSearch {
    /// Cumulative sweep along the order: {top-1}|rest, {top-2}|rest, ...
    /// `k-1` candidates. Default.
    Cumulative,
    /// Each level alone vs the rest, visited in order; stops early at
    /// `gain >= min_gain` on the first acceptable level.
    SingleVsRest,
    /// The union of both candidate sets; best gain wins.
    Both,
}

/// Split evaluation strategy: fast scalar variance reduction (M5/Cubist style, default)
/// vs historical exhaustive candidate-level multivariate regression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SplitEval {
    /// Fast scalar variance/deviance reduction (O(1) per threshold, M5/Cubist oracle).
    Fast,
    /// Classification scan on at most 256 bins per numeric feature.
    Histogram,
    /// Exhaustive candidate-level linear Gram regression (historical research mode).
    Exhaustive,
}

/// Treated and control running sums of a causal child (`swg`: doubly robust scores).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ArmSums {
    n_t: usize,
    n_c: usize,
    sw_t: f64,
    swy_t: f64,
    sw_c: f64,
    swy_c: f64,
    ev_t: usize,
    ev_c: usize,
    swg: f64,
}

impl ArmSums {
    fn add(&mut self, o: &Self) {
        self.n_t += o.n_t;
        self.n_c += o.n_c;
        self.sw_t += o.sw_t;
        self.swy_t += o.swy_t;
        self.sw_c += o.sw_c;
        self.swy_c += o.swy_c;
        self.ev_t += o.ev_t;
        self.ev_c += o.ev_c;
        self.swg += o.swg;
    }

    fn plus(&self, o: &Self) -> Self {
        let mut out = *self;
        out.add(o);
        out
    }

    fn minus(&self, o: &Self) -> Self {
        Self {
            n_t: self.n_t - o.n_t,
            n_c: self.n_c - o.n_c,
            sw_t: self.sw_t - o.sw_t,
            swy_t: self.swy_t - o.swy_t,
            sw_c: self.sw_c - o.sw_c,
            swy_c: self.swy_c - o.swy_c,
            ev_t: self.ev_t - o.ev_t,
            ev_c: self.ev_c - o.ev_c,
            swg: self.swg - o.swg,
        }
    }

    fn effect(&self, scored: bool) -> f64 {
        if scored {
            self.swg / (self.sw_t + self.sw_c)
        } else {
            self.swy_t / self.sw_t - self.swy_c / self.sw_c
        }
    }
}

/// Work of one column scan, merged into the node profile.
#[derive(Clone, Copy, Debug, Default)]
struct ScanStats {
    searched: Option<crate::uplift::Searched>,
    group_ns: u64,
    scan_ns: u64,
    candidates: usize,
    realized_bins: usize,
}

/// Reusable per-thread scratch buffers to eliminate heap allocation during column scans.
#[derive(Clone, Debug, Default)]
pub(crate) struct SplitScratch {
    bin_moments: Vec<BinMoments>,
    pub pairs: Vec<(f64, f64, f64, f64)>,
    binned_pairs: Vec<(f64, f64, f64, f64)>,
    pub bin_offsets: Vec<usize>,
    pub occupied_bins: usize,
    pub pairs_yw: Vec<(f64, f64)>,
    pub missing_yws: Vec<(f64, f64)>,
    pub level_moments: Vec<(f64, usize, f64, f64, f64, f64, f64, f64, f64, f64)>, // (level, n, sw, swy, swy2, sw_prot, s1_y1, s0_y1, s1_y0, s0_y0)
    pub pairs_causal: Vec<(f64, usize)>, // (value, row)
    pub(crate) level_causal: Vec<(f64, ArmSums)>,
    pub pairs_survival: Vec<(f64, f64, f64, f64)>,      // (v, y, w, event)
    pub level_survival: Vec<(f64, usize, f64, f64, f64)>, // (level, n, sw, s_events, s_resid)
    pub h_parent: Vec<f64>,
    pub h_left: Vec<f64>,
    pub h_miss: Vec<f64>,
    pub h_cand_left: Vec<f64>,
    pub h_cand_right: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct BinMoments {
    n: usize,
    sw: f64,
    sy: f64,
    sy2: f64,
}

impl SplitScratch {
    /// Group equal bin IDs in linear time without sorting individual values.
    fn group_bins(&mut self, num_bins: usize) {
        if num_bins == 0 {
            return;
        }
        self.bin_offsets.clear();
        self.bin_offsets.resize(num_bins, 0);
        for &(bin, ..) in &self.pairs {
            let b = bin as usize;
            if b < num_bins {
                self.bin_offsets[b] += 1;
            }
        }
        self.occupied_bins = self.bin_offsets.iter().filter(|&&n| n > 0).count();
        let mut next = 0;
        for offset in &mut self.bin_offsets {
            next += std::mem::replace(offset, next);
        }
        self.binned_pairs.resize(self.pairs.len(), (0.0, 0.0, 0.0, 0.0));
        for &pair in &self.pairs {
            let b = pair.0 as usize;
            if b < num_bins {
                let offset = &mut self.bin_offsets[b];
                self.binned_pairs[*offset] = pair;
                *offset += 1;
            }
        }
        std::mem::swap(&mut self.pairs, &mut self.binned_pairs);
    }
}

impl<'a> Grower<'a> {
    /// Interaction constraint (LightGBM-style): a path may only use columns
    /// from one interaction group; ungrouped columns never interact.
    pub(crate) fn interact_ok(&self, path: &[usize], j: usize) -> bool {
        let g = &self.params.interaction_groups;
        if g.is_empty() {
            return true;
        }
        let group_of = |c: usize| g.iter().position(|grp| grp.contains(&c));
        match group_of(j) {
            None => path.iter().all(|&p| group_of(p).is_none()),
            Some(gj) => path.iter().all(|&p| group_of(p) == Some(gj)),
        }
    }

    /// Monotone check: a split on constrained column j must order the
    /// children's (weighted) target means in the constraint's direction.
    fn mono_ok(&self, j: usize, mean_l: f64, mean_r: f64) -> bool {
        let m = if !self.params.tree_monotone.is_empty() {
            self.params.tree_monotone.get(j).copied().unwrap_or(0)
        } else if !self.params.monotone.is_empty() {
            self.params.monotone.get(j).copied().unwrap_or(0)
        } else {
            0
        };
        m == 0 || (mean_l - mean_r) * (m as f64) <= 0.0
    }

    /// Parent fit score (the gain's origin) and the node's mean design row
    /// (the monotone gate's evaluation point) for one scan design.
    /// Computed once per node by `best_split` when the design is
    /// column-independent (`leaf_cols = all`), once per column otherwise.
    fn parent_stats(&self, rows: &[usize], chosen: &[usize], dim: usize) -> (f64, Vec<f64>) {
        let mut pgram = Gram::new(dim);
        let mut prow = vec![0.0; dim];
        for &r in rows {
            design_row(&mut prow, self.scan_cols(), r, chosen, true);
            pgram.add_row(&prow, self.y[r], self.w[r]);
        }
        let mut scratch = SolveScratch::new(dim);
        let parent_sse = solve_normal_sum(
            &pgram,
            None,
            dim,
            self.params.l1,
            self.params.l2,
            &mut scratch,
            None,
        );
        // Monotone columns with linear leaves need one more gate per
        // candidate: the children's fitted outputs must be ordered AT the
        // threshold (their intercepts meet there - child means alone don't
        // order linear responses). The eval point holds other columns at
        // the node's mean design row.
        let mut mean_row = vec![0.0; dim];
        for &r in rows {
            design_row(&mut prow, self.scan_cols(), r, chosen, true);
            for (m, v) in mean_row.iter_mut().zip(&prow) {
                *m += *v;
            }
        }
        let inv_n = 1.0 / rows.len().max(1) as f64;
        for v in mean_row.iter_mut() {
            *v *= inv_n;
        }
        (parent_sse, mean_row)
    }

    /// The columns a linear leaf's Gram scan reads: level codes are replaced
    /// by contrast columns.
    fn scan_cols(&self) -> &[Vec<Option<f64>>] {
        self.scan_design.as_ref().map_or(self.cols, |d| &d.0)
    }

    fn scan_chosen(&self, path: &[usize]) -> Vec<usize> {
        let chosen = self.chosen_cols(path);
        match &self.scan_design {
            Some((_, of)) => chosen.iter().flat_map(|&c| of[c].iter().copied()).collect(),
            None => chosen,
        }
    }

    /// Columns the split search may use at this node: active, allowed by the
    /// interaction groups and `split_cols`, then the per-node `col_sample` draw.
    /// Every split search calls it once per node.
    pub(crate) fn node_cols(&mut self, path: &[usize]) -> Vec<usize> {
        let mut cols: Vec<usize> = self
            .active
            .iter()
            .copied()
            .filter(|&j| self.interact_ok(path, j))
            .filter(|&j| {
                self.params
                    .split_cols
                    .as_ref()
                    .map(|sc| sc.contains(&j))
                    .unwrap_or(true)
            })
            .collect();
        // Per-node random column subset (random-forest spirit): a seeded
        // xorshift draw, deterministic across runs and threads.
        if let Some(frac) = self.params.col_sample {
            let k = ((cols.len() as f64) * frac).round().max(1.0) as usize;
            if k < cols.len() {
                let mut rng = self.params.seed
                    ^ self.rng_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                match &self.params.col_weights {
                    Some(cw) => {
                        let mut weighted_cols: Vec<(f64, usize)> = cols
                            .iter()
                            .map(|&j| {
                                let w = cw.get(j).copied().unwrap_or(1.0).max(1e-6);
                                rng ^= rng << 13;
                                rng ^= rng >> 7;
                                rng ^= rng << 17;
                                let u = ((rng >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
                                let key = u.powf(1.0 / w);
                                (key, j)
                            })
                            .collect();
                        weighted_cols.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                        cols = weighted_cols.into_iter().take(k).map(|(_, j)| j).collect();
                        cols.sort_unstable();
                    }
                    None => {
                        for i in 0..k {
                            rng ^= rng << 13;
                            rng ^= rng >> 7;
                            rng ^= rng << 17;
                            let j = i + (rng as usize) % (cols.len() - i);
                            cols.swap(i, j);
                        }
                        cols.truncate(k);
                        cols.sort_unstable(); // deterministic scan order
                    }
                }
            }
        }
        self.rng_counter += 1;
        cols
    }

    /// Best split across columns. Columns scan in parallel above a work
    /// threshold; the winner is chosen deterministically (gain, then
    /// scan order: lowest column index, lowest threshold, missing_left
    /// first) — never by thread completion order.
    pub(crate) fn best_split(
        &mut self,
        rows: &[usize],
        path: &[usize],
        prof: &mut NodeProfile,
    ) -> Option<(Split, Vec<usize>, Vec<usize>)> {
        if rows.len() < self.min_split() {
            return None;
        }

        let (mut node_sw, mut node_swy, mut node_swy2) = (0.0, 0.0, 0.0);
        for &r in rows {
            let (y, w) = (self.y[r], self.w[r]);
            node_sw += w;
            node_swy += w * y;
            node_swy2 += w * y * y;
        }
        let node_moments = (node_sw, node_swy, node_swy2);

        let mut child_path = path.to_vec();
        let mut candidates: Vec<(usize, Option<(f64, Split, Option<Vec<f64>>)>, ScanStats)> =
            Vec::new();
        let work = rows.len() * self.cols.len();
        let cols = self.node_cols(path);

        // Parent score + mean design row are column-independent under the
        // `all` leaf-column policy: hoisted from per-column to per-node (exhaustive mode only).
        let parent_pre: Option<ParentPre> = match self.params.split_eval {
            SplitEval::Exhaustive => match self.params.leaf_cols {
                LeafCols::All
                    if self.params.leaf_family == crate::family::LeafFamily::Gaussian
                        && self.params.leaf == LeafKind::Linear =>
                {
                    let chosen = self.scan_chosen(path);
                    let dim = 1 + 2 * chosen.len();
                    let (parent_sse, mean_row) = self.parent_stats(rows, &chosen, dim);
                    Some(ParentPre { parent_sse, mean_row })
                }
                LeafCols::All
                    if self.params.leaf_family != crate::family::LeafFamily::Gaussian
                        && self.params.leaf == LeafKind::Linear
                        && matches!(self.params.gain, GainFn::Sse | GainFn::Deviance) =>
                {
                    let leaf = self.make_leaf_for_scan(rows, path);
                    Some(ParentPre {
                        parent_sse: self.fitted_family_score(rows, &leaf),
                        mean_row: Vec::new(),
                    })
                }
                _ => None,
            },
            SplitEval::Fast | SplitEval::Histogram => None,
        };

        let mut scratch = SplitScratch::default();
        if work >= PAR_MIN_WORK {
            use rayon::prelude::*;
            let mut out: Vec<(usize, Option<(f64, Split, Option<Vec<f64>>)>, ScanStats)> = cols
                .par_iter()
                .map_init(
                    SplitScratch::default,
                    |sc, &j| {
                        let cp = if self.params.split_eval == SplitEval::Exhaustive {
                            let mut p = path.to_vec();
                            p.push(j);
                            p
                        } else {
                            Vec::new()
                        };
                        let (found, st) = self.scan_column(
                            rows,
                            j,
                            &cp,
                            parent_pre.as_ref(),
                            sc,
                            node_moments,
                        );
                        (j, found, st)
                    },
                )
                .collect();
            out.sort_by_key(|(j, _, _)| *j); // deterministic order
            candidates = out;
        } else {
            for &j in &cols {
                let cp = if self.params.split_eval == SplitEval::Exhaustive {
                    child_path.push(j);
                    child_path.clone()
                } else {
                    Vec::new()
                };
                let (found, st) = self.scan_column(
                    rows,
                    j,
                    &cp,
                    parent_pre.as_ref(),
                    &mut scratch,
                    node_moments,
                );
                if self.params.split_eval == SplitEval::Exhaustive {
                    child_path.pop();
                }
                candidates.push((j, found, st));
            }
        }

        let mut best: Option<(f64, Split, Option<Vec<f64>>, usize, f64)> = None;
        for (j, found, st) in candidates {
            prof.cols += 1;
            prof.group_ns += st.group_ns;
            prof.scan_ns += st.scan_ns;
            prof.candidates += st.candidates;
            prof.searched.extend(st.searched);
            prof.scan_paths.push(self.scan_path(j).to_string());
            if st.realized_bins > 0 {
                prof.realized_bins.push((j, st.realized_bins));
            }
            if let Some((mut gain, sp, part)) = found {
                if let Some(cw) = &self.params.col_weights {
                    if let Some(&w) = cw.get(j) {
                        gain *= w;
                    }
                }
                let better = match &best {
                    None => true,
                    Some((g, _, _, bj, bt)) => {
                        beats(gain, *g)
                            || (!beats(*g, gain) && (j, sp.threshold) < (*bj, *bt))
                    }
                };
                if better {
                    best = Some((gain, sp, part, j, sp.threshold));
                }
            }
        }

        best.map(|(_, mut s, part, ..)| {
            if let Some(p) = part {
                s.cat = Some(self.cat_parts.len());
                self.cat_parts.push(p);
            }
            let (lv, rv) = self.partition_rows(rows, &s);
            (s, lv, rv)
        })
    }

    /// Return the path that actually evaluates a candidate column.
    ///
    /// This is deliberately based on the dispatched scan, not on the split
    /// that survives tree growth. A rejected candidate still contributes.
    fn scan_path(&self, j: usize) -> &'static str {
        if self.col_type(j) == ColType::Categorical {
            "categorical_partition"
        } else if self.params.split_eval == SplitEval::Exhaustive {
            "exhaustive"
        } else if self.params.split_eval == SplitEval::Histogram
            && uses_histogram_split(&self.params.gain)
        {
            "histogram"
        } else {
            "raw"
        }
    }

    /// SPORF: Sparse Projection Oblique Randomer Forest split search (Tomita et al. 2020).
    /// Generates random linear combinations of `sporf_d` features: Z = sum_{k=0}^{d-1} w_k * X_{cols[k]}
    /// with random signs w_k in {-1, +1}, evaluates 1D cutpoint scans on Z, and returns the best
    /// oblique hyperplane partition if its gain exceeds the threshold.
    pub(crate) fn sporf_split(
        &mut self,
        rows: &[usize],
        path: &[usize],
        prof: &mut NodeProfile,
    ) -> Option<(Split, Vec<usize>, Vec<usize>)> {
        if rows.len() < self.min_split() {
            return None;
        }
        let d = self.params.sporf_d;
        let num_cols: Vec<usize> = self.active
            .iter()
            .copied()
            .filter(|&j| self.interact_ok(path, j))
            .filter(|&j| matches!(self.col_type(j), ColType::Float | ColType::Integer))
            .collect();

        if num_cols.len() < d {
            return None;
        }

        let num_projections = self.params.sporf_projections.max(1);
        let min_leaf = self.min_child(rows.len());
        let mut best_gain = self.params.min_gain;
        let mut best_split: Option<Split> = None;
        let mut best_proj: Option<ObliqueProjection> = None;

        for _ in 0..num_projections {
            prof.candidates += 1;
            // Deterministic pseudo-random selection of d columns and signs
            let mut sampled_cols = Vec::with_capacity(d);
            let mut sampled_weights = Vec::with_capacity(d);
            let mut available = num_cols.clone();
            for _ in 0..d {
                self.rng_counter = self.rng_counter.wrapping_add(1);
                let mut rng = self.params.seed
                    .wrapping_add(self.rng_counter.wrapping_mul(6364136223846793005))
                    ^ 0xA076_1D64_78BD_642F;
                rng ^= rng >> 33;
                rng = rng.wrapping_mul(0xff51afd7ed558ccd);
                rng ^= rng >> 33;
                let idx = (rng as usize) % available.len();
                let col = available.swap_remove(idx);
                let sign = if (rng >> 7) & 1 == 0 { 1.0 } else { -1.0 };
                sampled_cols.push(col);
                sampled_weights.push(sign);
            }

            // Project rows: z_r = sum_{k=0}^{d-1} w_k * X_{cols[k], r}
            let mut vals: Vec<(f64, usize)> = Vec::with_capacity(rows.len());
            for (local_idx, &r) in rows.iter().enumerate() {
                let mut z = 0.0;
                let mut ok = true;
                for (&c, &w) in sampled_cols.iter().zip(sampled_weights.iter()) {
                    match self.cols[c][r] {
                        Some(v) => z += w * v,
                        None => { ok = false; break; }
                    }
                }
                if ok {
                    vals.push((z, local_idx));
                }
            }

            if vals.len() < 2 * min_leaf {
                continue;
            }

            vals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            let mut w_l = 0.0;
            let mut wy_l = 0.0;
            let mut wy2_l = 0.0;
            let (mut total_w, mut total_wy, mut total_wy2) = (0.0, 0.0, 0.0);
            for &(_, local_idx) in &vals {
                let r = rows[local_idx];
                let (y, wt) = (self.y[r], self.w[r]);
                total_w += wt;
                total_wy += wt * y;
                total_wy2 += wt * y * y;
            }

            let parent_sse = total_wy2 - (total_wy * total_wy) / total_w.max(1e-12);

            for m in 0..(vals.len() - 1) {
                let (z_curr, local_idx) = vals[m];
                let r = rows[local_idx];
                let (y, wt) = (self.y[r], self.w[r]);
                w_l += wt;
                wy_l += wt * y;
                wy2_l += wt * y * y;

                let z_next = vals[m + 1].0;
                let n_l = m + 1;
                let n_r = vals.len() - n_l;

                if z_curr < z_next && n_l >= min_leaf && n_r >= min_leaf {
                    let w_r = total_w - w_l;
                    let wy_r = total_wy - wy_l;
                    let wy2_r = total_wy2 - wy2_l;

                    let sse_l = wy2_l - (wy_l * wy_l) / w_l;
                    let sse_r = wy2_r - (wy_r * wy_r) / w_r;
                    let mut gain = parent_sse - sse_l - sse_r;

                    if self.params.imbalance_penalty > 0.0 {
                        gain -= self.params.imbalance_penalty * (1.0 / n_l as f64 + 1.0 / n_r as f64);
                    }

                    if gain > best_gain {
                        best_gain = gain;
                        let threshold = (z_curr + z_next) / 2.0;
                        best_split = Some(Split {
                            col: sampled_cols[0],
                            threshold,
                            missing_left: true,
                            gain,
                            cat: None,
                            sur: None,
                            oblique: None,
                        });
                        best_proj = Some(ObliqueProjection {
                            cols: sampled_cols.clone(),
                            weights: sampled_weights.clone(),
                        });
                    }
                }
            }
        }

        if let (Some(mut sp), Some(proj)) = (best_split, best_proj) {
            let ob_idx = self.oblique_parts.len();
            self.oblique_parts.push(proj);
            sp.oblique = Some(ob_idx);
            let (lv, rv) = self.partition_rows(rows, &sp);
            Some((sp, lv, rv))
        } else {
            None
        }
    }

    /// Route `rows` through a split (missing values follow
    /// `missing_left`). Shared by the structure partition and the honesty
    /// estimation partition.
    pub(crate) fn partition_rows(&self, rows: &[usize], sp: &Split) -> (Vec<usize>, Vec<usize>) {
        let (mut lv, mut rv) = (Vec::new(), Vec::new());
        for &r in rows {
            let go_left = if let Some(ob_idx) = sp.oblique {
                let proj = &self.oblique_parts[ob_idx];
                let mut sum = 0.0;
                let mut has_na = false;
                for (&c, &w) in proj.cols.iter().zip(proj.weights.iter()) {
                    match self.cols[c][r] {
                        Some(v) => sum += w * v,
                        None => { has_na = true; break; }
                    }
                }
                if has_na {
                    sp.missing_left
                } else {
                    sum <= sp.threshold
                }
            } else {
                match self.cols[sp.col][r] {
                    Some(v) => self.goes_left(sp, v),
                    None => sp.missing_left,
                }
            };
            if go_left {
                lv.push(r);
            } else {
                rv.push(r);
            }
        }
        (lv, rv)
    }

    /// Dispatch one column's scan to the dtype/leaf-kind-specific loop.
    /// The hit carries an optional categorical partition (registered by
    /// `best_split` into `cat_parts`).
    fn scan_column(
        &self,
        rows: &[usize],
        j: usize,
        path: &[usize],
        pre: Option<&ParentPre>,
        scratch: &mut SplitScratch,
        node_moments: (f64, f64, f64),
    ) -> (Option<(f64, Split, Option<Vec<f64>>)>, ScanStats) {
        scratch.occupied_bins = 0;
        let (hit, mut stats) = self.scan_column_impl(rows, j, path, pre, scratch, node_moments);
        stats.realized_bins = if self.scan_path(j) == "histogram" {
            scratch.occupied_bins
        } else {
            0
        };
        (hit, stats)
    }

    fn scan_column_impl(
        &self,
        rows: &[usize],
        j: usize,
        path: &[usize],
        pre: Option<&ParentPre>,
        scratch: &mut SplitScratch,
        node_moments: (f64, f64, f64),
    ) -> (Option<(f64, Split, Option<Vec<f64>>)>, ScanStats) {
        if matches!(self.params.gain, GainFn::Causal) {
            return if self.col_type(j) == ColType::Categorical {
                self.scan_column_categorical_causal(rows, j, scratch)
            } else {
                let (hit, st) = self.scan_column_causal(rows, j, scratch);
                (hit.map(|(g, s)| (g, s, None)), st)
            };
        }
        if matches!(
            self.params.gain,
            GainFn::Martingale
                | GainFn::LogRank
                | GainFn::LogRankWeighted { .. }
                | GainFn::GrayTest { .. }
                | GainFn::SurvivalBrier
                | GainFn::PseudoValue
                | GainFn::Rmst
                | GainFn::AftDeviance
        ) {
            return if self.col_type(j) == ColType::Categorical {
                self.scan_column_categorical_survival(rows, j, scratch)
            } else {
                let (hit, st) = self.scan_column_survival(rows, j, scratch);
                (hit.map(|(g, s)| (g, s, None)), st)
            };
        }
        let (hit, st) = match self.params.split_eval {
            SplitEval::Exhaustive => {
                if self.params.leaf_family != crate::family::LeafFamily::Gaussian
                    && self.params.leaf == LeafKind::Linear
                {
                    return self.scan_column_family(rows, j, path, pre);
                }
                if self.col_type(j) == ColType::Categorical {
                    return self.scan_column_categorical(rows, j, scratch);
                }
                match self.params.leaf {
                    LeafKind::Linear => self.scan_column_linear(rows, j, path, pre),
                    _ => self.scan_column_mean(rows, j, scratch, node_moments),
                }
            }
            SplitEval::Fast | SplitEval::Histogram => {
                if self.col_type(j) == ColType::Categorical {
                    return self.scan_column_categorical(rows, j, scratch);
                }
                self.scan_column_mean(rows, j, scratch, node_moments)
            }
        };
        (hit.map(|(g, s)| (g, s, None)), st)
    }

    /// Column type for the split search: `params.dtypes` when set, else
    /// float.
    pub(crate) fn col_type(&self, j: usize) -> ColType {
        self.params.dtypes.get(j).copied().unwrap_or(ColType::Float)
    }

    /// Precision grid for a column's scan: integer handlers scan exact
    /// unique values (no grid); float handlers use `split_precision`.
    pub(crate) fn grid_for(&self, j: usize) -> Option<f64> {
        grid_of(&self.params.dtypes, self.params.split_precision, j)
    }

    /// Minimum node rows to attempt a split (ctree `minsplit`); defaults to
    /// the historical `2 * min_rows` gate.
    pub(crate) fn min_split(&self) -> usize {
        self.params.minsplit.unwrap_or(2 * self.params.min_rows)
    }

    /// Minimum rows per child: the `minbucket` floor and the `minprob`
    /// share of the node (ctree trio).
    pub(crate) fn min_child(&self, node_rows: usize) -> usize {
        let floor = self.params.minbucket.unwrap_or(self.params.min_rows).max(1);
        let share = (self.params.minprob * node_rows as f64).ceil() as usize;
        floor.max(share)
    }

    /// Weighted target mean of every row in the node, missing level or not.
    fn node_target_mean(&self, rows: &[usize]) -> f64 {
        let (sw, swy) = rows.iter().fold((0.0, 0.0), |(sw, swy), &r| (sw + self.w[r], swy + self.w[r] * self.y[r]));
        if sw > 0.0 { swy / sw } else { 0.0 }
    }

    /// `cat_order="target_mean"` sort key: the level mean pulled to the node mean.
    fn level_score(&self, sw: f64, swy: f64, node_mean: f64) -> f64 {
        let m = self.params.cat_smooth;
        if sw + m <= 0.0 { 0.0 } else { (swy + m * node_mean) / (sw + m) }
    }

    /// Categorical scan — binary level partitions per `cat_order` /
    /// `cat_search`. Levels are distinct non-missing values; missing rows
    /// are scored in both directions. Monotone constraints are ignored
    /// here (they shape numeric trends). Gain ranking for `LeafKind::Linear`
    /// columns also uses `params.gain` on the y-slices (partition quality),
    /// independent of the leaf fit.
    fn scan_column_categorical(
        &self,
        rows: &[usize],
        j: usize,
        scratch: &mut SplitScratch,
    ) -> (Option<(f64, Split, Option<Vec<f64>>)>, ScanStats) {
        let mut st = ScanStats::default();
        let t0 = Instant::now();

        let is_standard_gain = matches!(
            self.params.gain,
            GainFn::Sse | GainFn::Deviance | GainFn::FriedmanMse | GainFn::Sdr
        );
        if is_standard_gain {
            let prot_col_opt = self.params.protected_col;
            let mut by_level: std::collections::HashMap<u64, (usize, f64, f64, f64, f64, f64, f64, f64, f64)> =
                std::collections::HashMap::new();
            let (mut mn, mut msw, mut mswy, mut mswy2, mut msw_prot) = (0usize, 0.0, 0.0, 0.0, 0.0);
            let (mut msw_s1_y1, mut msw_s0_y1, mut msw_s1_y0, mut msw_s0_y0) = (0.0, 0.0, 0.0, 0.0);
            for &r in rows {
                let (y, w) = (self.y[r], self.w[r]);
                let p_wt = if let Some(pc) = prot_col_opt {
                    if self.cols[pc][r].unwrap_or(0.0) >= 0.5 { w } else { 0.0 }
                } else {
                    0.0
                };
                let is_prot = p_wt > 0.0;
                let is_y1 = y >= 0.5;
                let s1_y1 = if is_prot && is_y1 { w } else { 0.0 };
                let s0_y1 = if !is_prot && is_y1 { w } else { 0.0 };
                let s1_y0 = if is_prot && !is_y1 { w } else { 0.0 };
                let s0_y0 = if !is_prot && !is_y1 { w } else { 0.0 };

                match self.cols[j][r] {
                    Some(v) => {
                        let e = by_level.entry(v.to_bits()).or_insert((0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
                        e.0 += 1;
                        e.1 += w;
                        e.2 += w * y;
                        e.3 += w * y * y;
                        e.4 += p_wt;
                        e.5 += s1_y1;
                        e.6 += s0_y1;
                        e.7 += s1_y0;
                        e.8 += s0_y0;
                    }
                    None => {
                        mn += 1;
                        msw += w;
                        mswy += w * y;
                        mswy2 += w * y * y;
                        msw_prot += p_wt;
                        msw_s1_y1 += s1_y1;
                        msw_s0_y1 += s0_y1;
                        msw_s1_y0 += s1_y0;
                        msw_s0_y0 += s0_y0;
                    }
                }
            }
            // A level seen only on zero-weight rows is not there.
            by_level.retain(|_, e| e.1 > 0.0);
            if by_level.len() < 2 {
                st.group_ns = t0.elapsed().as_nanos() as u64;
                return (None, st);
            }
            scratch.level_moments.clear();
            for (b, (n, sw, swy, swy2, sw_prot, s1_y1, s0_y1, s1_y0, s0_y0)) in by_level {
                scratch.level_moments.push((f64::from_bits(b), n, sw, swy, swy2, sw_prot, s1_y1, s0_y1, s1_y0, s0_y0));
            }

            // Level order (deterministic: ties by level code ascending).
            match &self.params.cat_order {
                CatOrder::FrequencyDesc => {
                    scratch.level_moments.sort_by(|a, b| {
                        b.2.total_cmp(&a.2)
                            .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                    });
                }
                CatOrder::TargetMean => {
                    let mu = self.node_target_mean(rows);
                    let wmean = |sw: f64, swy: f64| self.level_score(sw, swy, mu);
                    scratch.level_moments.sort_by(|a, b| {
                        wmean(b.2, b.3)
                            .partial_cmp(&wmean(a.2, a.3))
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                    });
                }
                CatOrder::Explicit(order) => {
                    let rank = |v: f64| {
                        order.iter().position(|o| *o == v).unwrap_or(usize::MAX)
                    };
                    scratch.level_moments.sort_by(|a, b| {
                        rank(a.0)
                            .cmp(&rank(b.0))
                            .then(b.2.total_cmp(&a.2))
                            .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                    });
                }
            }
            let ke = eligible_first(&mut scratch.level_moments, self.params.level_floor(), |l| l.1);
            st.group_ns += t0.elapsed().as_nanos() as u64;
            let t1 = Instant::now();

            let k = scratch.level_moments.len();
            let m = self.min_child(rows.len()) as f64;
            let (mut tn, mut tsw, mut tswy, mut tswy2, mut tsw_prot) = (0usize, 0.0, 0.0, 0.0, 0.0);
            let (mut tsw_s1_y1, mut tsw_s0_y1, mut tsw_s1_y0, mut tsw_s0_y0) = (0.0, 0.0, 0.0, 0.0);
            for &(_, n, sw, swy, swy2, sw_prot, s1_y1, s0_y1, s1_y0, s0_y0) in scratch.level_moments.iter() {
                tn += n;
                tsw += sw;
                tswy += swy;
                tswy2 += swy2;
                tsw_prot += sw_prot;
                tsw_s1_y1 += s1_y1;
                tsw_s0_y1 += s0_y1;
                tsw_s1_y0 += s1_y0;
                tsw_s0_y0 += s0_y0;
            }
            let total_w = tsw + msw;

            fn sse(sw: f64, swy: f64, swy2: f64) -> f64 {
                if sw <= 0.0 { 0.0 } else { swy2 - swy * swy / sw }
            }
            let parent_sse = sse(tsw, tswy, tswy2) + sse(msw, mswy, mswy2);

            let mut best: Option<(f64, Vec<usize>, bool)> = None;

            let mut eval_split = |left_indices: &[usize], ln: usize, lsw: f64, lswy: f64, lswy2: f64, lsw_prot: f64, ls1_y1: f64, ls0_y1: f64, ls1_y0: f64, ls0_y0: f64, best: &mut Option<(f64, Vec<usize>, bool)>| -> bool {
                let rn = tn - ln;
                let (rsw, rswy, rswy2) = (tsw - lsw, tswy - lswy, tswy2 - lswy2);
                if (ln as f64) < m || (rn as f64) < m {
                    return false;
                }
                st.candidates += 1;
                let mut candidate_hit = false;
                for missing_left in [true, false] {
                    let (aln, alsw, alswy, alswy2, alsw_prot) = if missing_left {
                        (ln + mn, lsw + msw, lswy + mswy, lswy2 + mswy2, lsw_prot + msw_prot)
                    } else {
                        (ln, lsw, lswy, lswy2, lsw_prot)
                    };
                    let (arn, arsw, arswy, arswy2, arsw_prot) = if missing_left {
                        (rn, rsw, rswy, rswy2, tsw_prot - lsw_prot)
                    } else {
                        (rn + mn, rsw + msw, rswy + mswy, rswy2 + mswy2, tsw_prot + msw_prot - lsw_prot)
                    };
                    if (aln as f64) < m || (arn as f64) < m {
                        continue;
                    }
                    if self.params.alpha > 0.0
                        && (alsw < self.params.alpha * total_w || arsw < self.params.alpha * total_w)
                    {
                        continue;
                    }
                    let gain = match self.params.gain {
                        GainFn::Deviance if self.params.leaf_family != crate::family::LeafFamily::Gaussian => {
                            self.constant_family_cost(tsw + msw, tswy + mswy)
                                - self.constant_family_cost(alsw, alswy)
                                - self.constant_family_cost(arsw, arswy)
                        }
                        GainFn::Sse | GainFn::Deviance => {
                            parent_sse - (sse(alsw, alswy, alswy2) + sse(arsw, arswy, arswy2))
                        }
                        GainFn::FriedmanMse => {
                            if alsw > 0.0 && arsw > 0.0 && total_w > 0.0 {
                                let mean_l = alswy / alsw;
                                let mean_r = arswy / arsw;
                                (alsw * arsw / total_w) * (mean_l - mean_r).powi(2)
                            } else {
                                0.0
                            }
                        }
                        GainFn::Sdr => {
                            let sd_parent = (parent_sse / total_w.max(1e-12)).max(0.0).sqrt();
                            let sd_l = if alsw > 0.0 { (sse(alsw, alswy, alswy2) / alsw).max(0.0).sqrt() } else { 0.0 };
                            let sd_r = if arsw > 0.0 { (sse(arsw, arswy, arswy2) / arsw).max(0.0).sqrt() } else { 0.0 };
                            sd_parent - (alsw / total_w) * sd_l - (arsw / total_w) * sd_r
                        }
                        _ => unreachable!(),
                    };
                    let gain = if self.params.imbalance_penalty > 0.0 {
                        gain - self.params.imbalance_penalty * (1.0 / aln as f64 + 1.0 / arn as f64)
                    } else {
                        gain
                    };
                    let gain = if self.params.fairness_penalty > 0.0 && self.params.protected_col.is_some() {
                        let disparity = match self.params.fairness_metric {
                            crate::model_tree::FairnessMetric::DemographicParity => {
                                let p_l = if alsw > 0.0 { alsw_prot / alsw } else { 0.0 };
                                let p_r = if arsw > 0.0 { arsw_prot / arsw } else { 0.0 };
                                (p_l - p_r).abs()
                            }
                            crate::model_tree::FairnessMetric::EqualizedOdds => {
                                let (alsw_s1_y1, alsw_s0_y1, alsw_s1_y0, alsw_s0_y0) = if missing_left {
                                    (ls1_y1 + msw_s1_y1, ls0_y1 + msw_s0_y1, ls1_y0 + msw_s1_y0, ls0_y0 + msw_s0_y0)
                                } else {
                                    (ls1_y1, ls0_y1, ls1_y0, ls0_y0)
                                };
                                let tot_s1_y1 = tsw_s1_y1 + msw_s1_y1;
                                let tot_s0_y1 = tsw_s0_y1 + msw_s0_y1;
                                let tot_s1_y0 = tsw_s1_y0 + msw_s1_y0;
                                let tot_s0_y0 = tsw_s0_y0 + msw_s0_y0;

                                let diff_tpr = if tot_s1_y1 > 0.0 && tot_s0_y1 > 0.0 {
                                    let tpr_1 = alsw_s1_y1 / tot_s1_y1;
                                    let tpr_0 = alsw_s0_y1 / tot_s0_y1;
                                    Some((tpr_1 - tpr_0).abs())
                                } else {
                                    None
                                };

                                let diff_fpr = if tot_s1_y0 > 0.0 && tot_s0_y0 > 0.0 {
                                    let fpr_1 = alsw_s1_y0 / tot_s1_y0;
                                    let fpr_0 = alsw_s0_y0 / tot_s0_y0;
                                    Some((fpr_1 - fpr_0).abs())
                                } else {
                                    None
                                };

                                match (diff_tpr, diff_fpr) {
                                    (Some(dt), Some(df)) => 0.5 * (dt + df),
                                    (Some(dt), None) => dt,
                                    (None, Some(df)) => df,
                                    (None, None) => 0.0,
                                }
                            }
                        };
                        (gain - self.params.fairness_penalty * parent_sse * disparity).max(0.0)
                    } else {
                        gain
                    };
                    if gain <= self.params.min_gain {
                        continue;
                    }
                    candidate_hit = true;
                    if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                        *best = Some((gain, left_indices.to_vec(), missing_left));
                    }
                }
                candidate_hit
            };

            match self.params.cat_search {
                CatSearch::Cumulative => {
                    let (mut ln, mut lsw, mut lswy, mut lswy2, mut lsw_prot) = (0usize, 0.0, 0.0, 0.0, 0.0);
                    let (mut ls1_y1, mut ls0_y1, mut ls1_y0, mut ls0_y0) = (0.0, 0.0, 0.0, 0.0);
                    let mut left_indices = Vec::with_capacity(k);
                    for i in 1..=ke.min(k - 1) {
                        let (_, cn, csw, cswy, cswy2, csw_prot, cs1_y1, cs0_y1, cs1_y0, cs0_y0) = scratch.level_moments[i - 1];
                        ln += cn;
                        lsw += csw;
                        lswy += cswy;
                        lswy2 += cswy2;
                        lsw_prot += csw_prot;
                        ls1_y1 += cs1_y1;
                        ls0_y1 += cs0_y1;
                        ls1_y0 += cs1_y0;
                        ls0_y0 += cs0_y0;
                        left_indices.push(i - 1);
                        eval_split(&left_indices, ln, lsw, lswy, lswy2, lsw_prot, ls1_y1, ls0_y1, ls1_y0, ls0_y0, &mut best);
                    }
                }
                CatSearch::SingleVsRest => {
                    for i in 0..ke {
                        let (_, ln, lsw, lswy, lswy2, lsw_prot, s1_y1, s0_y1, s1_y0, s0_y0) = scratch.level_moments[i];
                        let hit = eval_split(&[i], ln, lsw, lswy, lswy2, lsw_prot, s1_y1, s0_y1, s1_y0, s0_y0, &mut best);
                        if hit {
                            break;
                        }
                    }
                }
                CatSearch::Both => {
                    let (mut ln, mut lsw, mut lswy, mut lswy2, mut lsw_prot) = (0usize, 0.0, 0.0, 0.0, 0.0);
                    let (mut ls1_y1, mut ls0_y1, mut ls1_y0, mut ls0_y0) = (0.0, 0.0, 0.0, 0.0);
                    let mut left_indices = Vec::with_capacity(k);
                    for i in 1..=ke.min(k - 1) {
                        let (_, cn, csw, cswy, cswy2, csw_prot, cs1_y1, cs0_y1, cs1_y0, cs0_y0) = scratch.level_moments[i - 1];
                        ln += cn;
                        lsw += csw;
                        lswy += cswy;
                        lswy2 += cswy2;
                        lsw_prot += csw_prot;
                        ls1_y1 += cs1_y1;
                        ls0_y1 += cs0_y1;
                        ls1_y0 += cs1_y0;
                        ls0_y0 += cs0_y0;
                        left_indices.push(i - 1);
                        eval_split(&left_indices, ln, lsw, lswy, lswy2, lsw_prot, ls1_y1, ls0_y1, ls1_y0, ls0_y0, &mut best);
                    }
                    for i in 0..ke {
                        let (_, ln, lsw, lswy, lswy2, lsw_prot, s1_y1, s0_y1, s1_y0, s0_y0) = scratch.level_moments[i];
                        eval_split(&[i], ln, lsw, lswy, lswy2, lsw_prot, s1_y1, s0_y1, s1_y0, s0_y0, &mut best);
                    }
                }
            }

            st.scan_ns += t1.elapsed().as_nanos() as u64;
            return (
                best.map(|(gain, left_indices, missing_left)| {
                    let left_levels: Vec<f64> = left_indices.iter().map(|&li| scratch.level_moments[li].0).collect();
                    (
                        gain,
                        Split {
                            col: j,
                            threshold: 0.0,
                            missing_left,
                            gain,
                            cat: None,
                            sur: None,
                            oblique: None,
                        },
                        Some(left_levels),
                    )
                }),
                st,
            );
        }

        if let Some(classes) = ClassIndex::for_node(&self.params.gain, self.y, rows) {
            let nc = classes.len();
            let mut by_level: std::collections::HashMap<u64, (usize, f64, f64, Vec<f64>)> =
                std::collections::HashMap::new();
            let mut miss_h = vec![0.0; nc];
            let (mut mn, mut msw) = (0usize, 0.0);
            for &r in rows {
                let (y, w) = (self.y[r], self.w[r]);
                let c = classes.slot(y);
                match self.cols[j][r] {
                    Some(v) => {
                        let e = by_level.entry(v.to_bits()).or_insert_with(|| (0, 0.0, 0.0, vec![0.0; nc]));
                        e.0 += 1;
                        e.1 += w;
                        e.2 += w * y;
                        e.3[c] += w;
                    }
                    None => {
                        mn += 1;
                        msw += w;
                        miss_h[c] += w;
                    }
                }
            }
            by_level.retain(|_, e| e.1 > 0.0);
            if by_level.len() < 2 {
                st.group_ns = t0.elapsed().as_nanos() as u64;
                return (None, st);
            }
            let mut levels: Vec<(f64, usize, f64, f64, Vec<f64>)> = by_level
                .into_iter()
                .map(|(b, (n, sw, swy, h))| (f64::from_bits(b), n, sw, swy, h))
                .collect();

            match &self.params.cat_order {
                CatOrder::FrequencyDesc => {
                    levels.sort_by(|a, b| {
                        b.2.total_cmp(&a.2)
                            .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                    });
                }
                CatOrder::TargetMean => {
                    let mu = self.node_target_mean(rows);
                    let wmean = |sw: f64, swy: f64| self.level_score(sw, swy, mu);
                    levels.sort_by(|a, b| {
                        wmean(b.2, b.3)
                            .partial_cmp(&wmean(a.2, a.3))
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                    });
                }
                CatOrder::Explicit(order) => {
                    let rank = |v: f64| order.iter().position(|o| *o == v).unwrap_or(usize::MAX);
                    levels.sort_by(|a, b| {
                        rank(a.0)
                            .cmp(&rank(b.0))
                            .then(b.2.total_cmp(&a.2))
                            .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                    });
                }
            }

            let ke = eligible_first(&mut levels, self.params.level_floor(), |l| l.1);
            st.group_ns += t0.elapsed().as_nanos() as u64;
            let t1 = Instant::now();
            let k = levels.len();
            let m = self.min_child(rows.len()) as f64;
            let mut h_parent = vec![0.0; nc];
            for c in 0..nc { h_parent[c] += miss_h[c]; }
            for (_, _, _, _, h) in &levels {
                for c in 0..nc { h_parent[c] += h[c]; }
            }
            let total_w: f64 = h_parent.iter().sum();
            let total_n = mn + levels.iter().map(|level| level.1).sum::<usize>();

            let mut best: Option<(f64, Vec<f64>, bool)> = None;
            let mut h_l = vec![0.0; nc];
            let mut h_r = vec![0.0; nc];
            let mut evaluate =
                |left: std::ops::Range<usize>, ln: usize, lsw: f64, h_left_pure: &[f64]| {
                    let rn = total_n - mn - ln;
                    let rsw = total_w - msw - lsw;
                    if (ln as f64) < m || (rn as f64) < m {
                        return;
                    }
                    st.candidates += 1;
                    for missing_left in [true, false] {
                        let (aln, alsw) = if missing_left {
                            (ln + mn, lsw + msw)
                        } else {
                            (ln, lsw)
                        };
                        let (arn, arsw) = if missing_left {
                            (rn, rsw)
                        } else {
                            (rn + mn, rsw + msw)
                        };
                        if (aln as f64) < m || (arn as f64) < m {
                            continue;
                        }
                        if self.params.alpha > 0.0
                            && (alsw < self.params.alpha * total_w
                                || arsw < self.params.alpha * total_w)
                        {
                            continue;
                        }
                        for c in 0..nc {
                            h_l[c] = h_left_pure[c] + if missing_left { miss_h[c] } else { 0.0 };
                            h_r[c] = h_parent[c] - h_l[c];
                        }

                        let gain = crate::stats::histogram_multiclass_gain(
                            &self.params.gain,
                            &h_parent,
                            total_w,
                            &h_l,
                            alsw,
                            &h_r,
                            arsw,
                        );
                        let gain = if self.params.imbalance_penalty > 0.0 {
                            gain - self.params.imbalance_penalty
                                * (1.0 / aln as f64 + 1.0 / arn as f64)
                        } else {
                            gain
                        };
                        if gain <= self.params.min_gain {
                            continue;
                        }
                        if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                            let left_levels =
                                levels[left.clone()].iter().map(|level| level.0).collect();
                            best = Some((gain, left_levels, missing_left));
                        }
                        if matches!(self.params.cat_search, CatSearch::SingleVsRest) {
                            break;
                        }
                    }
                };
            if matches!(
                self.params.cat_search,
                CatSearch::Cumulative | CatSearch::Both
            ) {
                let mut left_counts = vec![0.0; nc];
                let mut ln = 0;
                let mut lsw = 0.0;
                for (i, (_, count, weight, _, histogram)) in levels[..ke.min(k - 1)].iter().enumerate() {
                    ln += count;
                    lsw += weight;
                    for (total, mass) in left_counts.iter_mut().zip(histogram) {
                        *total += mass;
                    }
                    evaluate(0..i + 1, ln, lsw, &left_counts);
                }
            }
            if matches!(
                self.params.cat_search,
                CatSearch::SingleVsRest | CatSearch::Both
            ) {
                for (i, (_, count, weight, _, histogram)) in levels[..ke].iter().enumerate() {
                    evaluate(i..i + 1, *count, *weight, histogram);
                }
            }

            st.scan_ns += t1.elapsed().as_nanos() as u64;
            return (
                best.map(|(gain, left_levels, missing_left)| {
                    (
                        gain,
                        Split {
                            col: j,
                            threshold: 0.0,
                            missing_left,
                            gain,
                            cat: None,
                            sur: None,
                            oblique: None,
                        },
                        Some(left_levels),
                    )
                }),
                st,
            );
        }

        let mut missing_yws: Vec<(f64, f64)> = Vec::new();
        let mut by_level: std::collections::HashMap<u64, Vec<(f64, f64)>> =
            std::collections::HashMap::new();
        for &r in rows {
            let (y, w) = (self.y[r], self.w[r]);
            match self.cols[j][r] {
                Some(v) => {
                    by_level.entry(v.to_bits()).or_default().push((y, w));
                }
                None => missing_yws.push((y, w)),
            }
        }
        let mut levels: Vec<(f64, Vec<(f64, f64)>)> = by_level
            .into_iter()
            .map(|(b, ys)| (f64::from_bits(b), ys))
            .filter(|(_, ys)| ys.iter().any(|&(_, w)| w > 0.0))
            .collect();
        if levels.len() < 2 {
            st.group_ns = t0.elapsed().as_nanos() as u64;
            return (None, st);
        }
        // Level order (deterministic: ties by level code ascending).
        let weight = |p: &[(f64, f64)]| p.iter().map(|&(_, w)| w).sum::<f64>();
        match &self.params.cat_order {
            CatOrder::FrequencyDesc => {
                levels.sort_by(|a, b| {
                    weight(&b.1)
                        .total_cmp(&weight(&a.1))
                        .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                });
            }
            CatOrder::TargetMean => {
                let mu = self.node_target_mean(rows);
                let wmean = |p: &[(f64, f64)]| {
                    let sw: f64 = p.iter().map(|&(_, w)| w).sum();
                    self.level_score(sw, p.iter().map(|&(y, w)| w * y).sum(), mu)
                };
                levels.sort_by(|a, b| {
                    wmean(&b.1)
                        .partial_cmp(&wmean(&a.1))
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                });
            }
            CatOrder::Explicit(order) => {
                let rank = |v: f64| {
                    order
                        .iter()
                        .position(|o| *o == v)
                        .unwrap_or(usize::MAX)
                };
                levels.sort_by(|a, b| {
                    rank(a.0)
                        .cmp(&rank(b.0))
                        .then(weight(&b.1).total_cmp(&weight(&a.1)))
                        .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                });
            }
        }
        let ke = eligible_first(&mut levels, self.params.level_floor(), |l| l.1.len());
        st.group_ns += t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();

        let k = levels.len();
        let m = self.min_child(rows.len()) as f64;
        let mut candidates: Vec<Vec<usize>> = Vec::new();
        match self.params.cat_search {
            CatSearch::Cumulative => {
                for i in 1..=ke.min(k - 1) {
                    candidates.push((0..i).collect());
                }
            }
            CatSearch::SingleVsRest => {
                for i in 0..ke {
                    candidates.push(vec![i]);
                }
            }
            CatSearch::Both => {
                for i in 1..=ke.min(k - 1) {
                    candidates.push((0..i).collect());
                }
                for i in 0..ke {
                    candidates.push(vec![i]);
                }
            }
        }

        let wsum = |p: &[(f64, f64)]| p.iter().map(|&(_, w)| w).sum::<f64>();
        let total_w: f64 = wsum(&missing_yws) + levels.iter().map(|(_, r)| wsum(r)).sum::<f64>();
        let mut best: Option<(f64, Vec<f64>, bool)> = None;
        for left_idx in candidates.iter() {
            let in_left: std::collections::HashSet<usize> = left_idx.iter().copied().collect();
            let mut ln = 0usize;
            let mut left_yws: Vec<(f64, f64)> = Vec::new();
            let mut right_yws: Vec<(f64, f64)> = Vec::new();
            for (li, (_, ys)) in levels.iter().enumerate() {
                if in_left.contains(&li) {
                    ln += ys.len();
                    left_yws.extend_from_slice(ys);
                } else {
                    right_yws.extend_from_slice(ys);
                }
            }
            let rn = levels_total(&levels) - ln;
            if (ln as f64) < m || (rn as f64) < m {
                continue;
            }
            st.candidates += 1;
            for missing_left in [true, false] {
                let (aln, arn) = if missing_left {
                    (ln + missing_yws.len(), rn)
                } else {
                    (ln, rn + missing_yws.len())
                };
                if (aln as f64) < m || (arn as f64) < m {
                    continue;
                }
                let mut ls = left_yws.clone();
                let mut rs = right_yws.clone();
                if missing_left {
                    ls.extend_from_slice(&missing_yws);
                } else {
                    rs.extend_from_slice(&missing_yws);
                }
                if self.params.alpha > 0.0
                    && (wsum(&ls) < self.params.alpha * total_w
                        || wsum(&rs) < self.params.alpha * total_w)
                {
                    continue;
                }
                let gain = self.partition_gain(&ls, &rs);
                let gain = if self.params.imbalance_penalty > 0.0 {
                    gain - self.params.imbalance_penalty * (1.0 / aln as f64 + 1.0 / arn as f64)
                } else {
                    gain
                };
                if gain <= self.params.min_gain {
                    continue;
                }
                if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                    let left_levels: Vec<f64> =
                        left_idx.iter().map(|&li| levels[li].0).collect();
                    best = Some((gain, left_levels, missing_left));
                }
                if matches!(self.params.cat_search, CatSearch::SingleVsRest) {
                    break;
                }
            }
        }

        st.scan_ns += t1.elapsed().as_nanos() as u64;
        (
            best.map(|(gain, left_levels, missing_left)| {
                (
                    gain,
                    Split {
                        col: j,
                        threshold: 0.0,
                        missing_left,
                        gain,
                        cat: None,
                        sur: None,
                        oblique: None,
                    },
                    Some(left_levels),
                )
            }),
            st,
        )
    }

    fn scan_column_bins(
        &self,
        rows: &[usize],
        j: usize,
        scratch: &mut SplitScratch,
        node: (f64, f64, f64),
        codes: &BinCodes,
        cuts: &[f64],
    ) -> (Option<(f64, Split)>, ScanStats) {
        let mut st = ScanStats::default();
        let start = Instant::now();
        scratch.bin_moments.clear();
        scratch
            .bin_moments
            .resize(cuts.len() + 2, BinMoments::default());
        let mut total = BinMoments::default();
        for &r in rows {
            let code = match codes {
                BinCodes::Small(c) => {
                    if c[r] == u16::MAX {
                        usize::MAX
                    } else {
                        c[r] as usize
                    }
                }
                BinCodes::Wide(c) => c[r],
                BinCodes::Empty => unreachable!(),
            };
            let w = self.w[r];
            let y = self.y[r];
            let bin = &mut scratch.bin_moments[if code == usize::MAX {
                cuts.len() + 1
            } else {
                code
            }];
            bin.n += 1;
            bin.sw += w;
            bin.sy += w * y;
            bin.sy2 += w * y * y;
            if code == usize::MAX {
                continue;
            }
            total.n += 1;
            total.sw += w;
            total.sy += w * y;
            total.sy2 += w * y * y;
        }
        if total.n < 2 {
            return (None, st);
        }
        let missing = BinMoments {
            n: rows.len() - total.n,
            sw: if rows.len() == total.n {
                0.0
            } else {
                (node.0 - total.sw).max(0.0)
            },
            sy: if rows.len() == total.n {
                0.0
            } else {
                node.1 - total.sy
            },
            sy2: if rows.len() == total.n {
                0.0
            } else {
                (node.2 - total.sy2).max(0.0)
            },
        };
        scratch.occupied_bins = scratch.bin_moments.iter().filter(|b| b.n > 0).count();
        let sse = |sw: f64, sy: f64, sy2: f64| {
            if sw <= 0.0 {
                0.0
            } else {
                sy2 - sy * sy / sw
            }
        };
        let parent_sse =
            sse(total.sw, total.sy, total.sy2) + sse(missing.sw, missing.sy, missing.sy2);
        let total_w = total.sw + missing.sw;
        let min_child = self.min_child(rows.len()) as f64;
        st.group_ns = start.elapsed().as_nanos() as u64;
        let start = Instant::now();
        let mut left = BinMoments::default();
        let mut best: Option<(f64, Split)> = None;
        for (index, bin) in scratch.bin_moments[..cuts.len() + 1].iter().enumerate() {
            if bin.n == 0 {
                continue;
            }
            left.n += bin.n;
            left.sw += bin.sw;
            left.sy += bin.sy;
            left.sy2 += bin.sy2;
            if left.n == total.n {
                break;
            }
            st.candidates += 1;
            for missing_left in [true, false] {
                let (ln, lw, ly, ly2) = if missing_left {
                    (
                        left.n + missing.n,
                        left.sw + missing.sw,
                        left.sy + missing.sy,
                        left.sy2 + missing.sy2,
                    )
                } else {
                    (left.n, left.sw, left.sy, left.sy2)
                };
                let (rn, rw, ry, ry2) = if missing_left {
                    (
                        total.n - left.n,
                        total.sw - left.sw,
                        total.sy - left.sy,
                        total.sy2 - left.sy2,
                    )
                } else {
                    (
                        total.n - left.n + missing.n,
                        total.sw - left.sw + missing.sw,
                        total.sy - left.sy + missing.sy,
                        total.sy2 - left.sy2 + missing.sy2,
                    )
                };
                if (ln as f64) < min_child || (rn as f64) < min_child {
                    continue;
                }
                if self.params.alpha > 0.0
                    && (lw < self.params.alpha * total_w || rw < self.params.alpha * total_w)
                {
                    continue;
                }
                if !self.mono_ok(j, ly / lw.max(1e-300), ry / rw.max(1e-300)) {
                    continue;
                }
                let gain = match self.params.gain {
                    GainFn::Deviance
                        if self.params.leaf_family != crate::family::LeafFamily::Gaussian =>
                    {
                        self.constant_family_cost(total_w, total.sy + missing.sy)
                            - self.constant_family_cost(lw, ly)
                            - self.constant_family_cost(rw, ry)
                    }
                    GainFn::Sse | GainFn::Deviance => {
                        parent_sse - (sse(lw, ly, ly2) + sse(rw, ry, ry2))
                    }
                    GainFn::FriedmanMse => {
                        if lw > 0.0 && rw > 0.0 && total_w > 0.0 {
                            (lw * rw / total_w) * (ly / lw - ry / rw).powi(2)
                        } else {
                            0.0
                        }
                    }
                    GainFn::Sdr => {
                        let sd = (parent_sse / total_w.max(1e-12)).max(0.0).sqrt();
                        let sl = if lw > 0.0 {
                            (sse(lw, ly, ly2) / lw).max(0.0).sqrt()
                        } else {
                            0.0
                        };
                        let sr = if rw > 0.0 {
                            (sse(rw, ry, ry2) / rw).max(0.0).sqrt()
                        } else {
                            0.0
                        };
                        sd - (lw / total_w) * sl - (rw / total_w) * sr
                    }
                    _ => unreachable!(),
                };
                let gain = if self.params.imbalance_penalty > 0.0 {
                    gain - self.params.imbalance_penalty * (1.0 / ln as f64 + 1.0 / rn as f64)
                } else {
                    gain
                };
                if gain <= self.params.min_gain {
                    continue;
                }
                if best.as_ref().map(|(g, _)| beats(gain, *g)).unwrap_or(true) {
                    best = Some((
                        gain,
                        Split {
                            col: j,
                            threshold: cuts[index],
                            missing_left,
                            gain,
                            cat: None,
                            sur: None,
                            oblique: None,
                        },
                    ));
                }
            }
        }
        st.scan_ns = start.elapsed().as_nanos() as u64;
        (best, st)
    }

    /// Mean-leaf scan — rpart's `anova.c` shape: weighted running sums per
    /// side, O(1) per value, split only where the value changes.
    fn scan_column_mean(
        &self,
        rows: &[usize],
        j: usize,
        scratch: &mut SplitScratch,
        node_moments: (f64, f64, f64),
    ) -> (Option<(f64, Split)>, ScanStats) {
        if let (Some(codes), Some(cuts)) = (&self.histogram_codes, &self.histogram_cuts) {
            if !matches!(codes[j], BinCodes::Empty) {
                return self.scan_column_bins(rows, j, scratch, node_moments, &codes[j], &cuts[j]);
            }
        }
        let mut st = ScanStats::default();
        let m = self.min_child(rows.len()) as f64;
        let t0 = Instant::now();

        scratch.pairs.clear();
        let grid = self.grid_for(j);
        let q = grid.filter(|&p| p > 0.0).map(|p| 1.0 / p);
        // A histogram request is an optimization, not a license to change
        // unsupported criteria into approximate scans. Keep the exact raw
        // candidate scan for criteria without a binned implementation.
        let cuts = self
            .histogram_cuts
            .as_ref()
            .filter(|_| uses_histogram_split(&self.params.gain))
            .map(|cols| &cols[j]);
        let prot_col_opt = self.params.protected_col;

        let mut tn = 0usize;
        let (mut tsw, mut tswy, mut tswy2, mut tsw_prot) = (0.0, 0.0, 0.0, 0.0);
        let (mut tsw_s1_y1, mut tsw_s0_y1, mut tsw_s1_y0, mut tsw_s0_y0) = (0.0, 0.0, 0.0, 0.0);

        for &r in rows {
            if let Some(v_raw) = self.cols[j][r] {
                let v = round_for_scan(v_raw, q);
                let v = cuts.map_or(v, |cuts| cuts.partition_point(|cut| *cut < v) as f64);
                let (y, w) = (self.y[r], self.w[r]);
                let p = if let Some(pc) = prot_col_opt {
                    if self.cols[pc][r].unwrap_or(0.0) >= 0.5 { 1.0 } else { 0.0 }
                } else {
                    0.0
                };
                let is_prot = p >= 0.5;
                let is_y1 = y >= 0.5;
                if is_prot && is_y1 {
                    tsw_s1_y1 += w;
                } else if !is_prot && is_y1 {
                    tsw_s0_y1 += w;
                } else if is_prot && !is_y1 {
                    tsw_s1_y0 += w;
                } else {
                    tsw_s0_y0 += w;
                }
                scratch.pairs.push((v, y, w, p));
                tn += 1;
                tsw += w;
                tswy += w * y;
                tswy2 += w * y * y;
                tsw_prot += w * p;
            }
        }

        let n_pairs = scratch.pairs.len();
        if n_pairs < 2 {
            return (None, st);
        }

        if let Some(cuts) = cuts {
            scratch.group_bins(cuts.len() + 1);
        } else {
            scratch
                .pairs
                .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).expect("NaN in predictors"));
        }

        let (node_sw, node_swy, node_swy2) = node_moments;
        let mn = rows.len().saturating_sub(tn);
        if cuts.is_some() && mn > 0 {
            // Missing values use a distinct diagnostic bin.
            scratch.occupied_bins += 1;
        }
        let (msw, mswy, mswy2) = if mn == 0 {
            (0.0, 0.0, 0.0)
        } else {
            (
                (node_sw - tsw).max(0.0),
                node_swy - tswy,
                (node_swy2 - tswy2).max(0.0),
            )
        };
        let mut msw_prot = 0.0;
        let (mut msw_s1_y1, mut msw_s0_y1, mut msw_s1_y0, mut msw_s0_y0) = (0.0, 0.0, 0.0, 0.0);
        if let Some(pc) = prot_col_opt {
            if mn > 0 {
                for &r in rows {
                    if self.cols[j][r].is_none() {
                        let is_prot = self.cols[pc][r].unwrap_or(0.0) >= 0.5;
                        let is_y1 = self.y[r] >= 0.5;
                        let w = self.w[r];
                        if is_prot {
                            msw_prot += w;
                        }
                        if is_prot && is_y1 {
                            msw_s1_y1 += w;
                        } else if !is_prot && is_y1 {
                            msw_s0_y1 += w;
                        } else if is_prot && !is_y1 {
                            msw_s1_y0 += w;
                        } else {
                            msw_s0_y0 += w;
                        }
                    }
                }
            }
        }

        let classes = ClassIndex::for_node(&self.params.gain, self.y, rows);
        if let Some(classes) = &classes {
            let nc = classes.len();
            scratch.h_parent.clear();
            scratch.h_parent.resize(nc, 0.0);
            for &(_, y, w, _) in &scratch.pairs {
                scratch.h_parent[classes.slot(y)] += w;
            }
            scratch.h_miss.clear();
            scratch.h_miss.resize(nc, 0.0);
            if mn > 0 {
                for &r in rows {
                    if self.cols[j][r].is_none() {
                        let class = classes.slot(self.y[r]);
                        scratch.h_miss[class] += self.w[r];
                        scratch.h_parent[class] += self.w[r];
                    }
                }
            }
            scratch.h_left.clear();
            scratch.h_left.resize(nc, 0.0);
            scratch.h_cand_left.clear();
            scratch.h_cand_left.resize(nc, 0.0);
            scratch.h_cand_right.clear();
            scratch.h_cand_right.resize(nc, 0.0);
        } else {
            let is_custom_gain = !matches!(
                self.params.gain,
                GainFn::Sse | GainFn::Deviance | GainFn::FriedmanMse | GainFn::Sdr
            );
            if is_custom_gain {
                scratch.pairs_yw.clear();
                scratch.pairs_yw.extend(scratch.pairs.iter().map(|&(_, y, w, _)| (y, w)));
                scratch.missing_yws.clear();
                if mn > 0 {
                    for &r in rows {
                        if self.cols[j][r].is_none() {
                            scratch.missing_yws.push((self.y[r], self.w[r]));
                        }
                    }
                }
            }
        }

        fn sse(sw: f64, swy: f64, swy2: f64) -> f64 {
            if sw <= 0.0 {
                0.0
            } else {
                swy2 - swy * swy / sw
            }
        }
        let parent_sse = sse(tsw, tswy, tswy2) + sse(msw, mswy, mswy2);
        st.group_ns += t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();

        let min_v = scratch.pairs.first().unwrap().0;
        let max_v = scratch.pairs.last().unwrap().0;
        if self.params.extratrees && (max_v - min_v).abs() < 1e-12 {
            st.scan_ns += t1.elapsed().as_nanos() as u64;
            return (None, st);
        }
        let extratrees_cut = if self.params.extratrees {
            let mut state = self.params.seed
                .wrapping_add((rows.len() as u64).wrapping_mul(0x517cc1b727220a95))
                .wrapping_add((j as u64).wrapping_mul(0x9e3779b97f4a7c15))
                .wrapping_add((rows.first().copied().unwrap_or(0) as u64).wrapping_mul(0x85ebca6b));
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let rand_u = (state.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / ((1u64 << 53) as f64);
            Some(min_v + (0.05 + 0.90 * rand_u) * (max_v - min_v))
        } else {
            None
        };

        let mut ln = 0usize;
        let (mut lsw, mut lswy, mut lswy2, mut lsw_prot) = (0.0, 0.0, 0.0, 0.0);
        let (mut lsw_s1_y1, mut lsw_s0_y1, mut lsw_s1_y0, mut lsw_s0_y0) = (0.0, 0.0, 0.0, 0.0);
        let mut best: Option<(f64, Split)> = None;
        let total_w = tsw + msw;

        for k in 0..n_pairs {
            let (v, y, w, p) = scratch.pairs[k];
            ln += 1;
            lsw += w;
            lswy += w * y;
            lswy2 += w * y * y;
            lsw_prot += w * p;
            let is_prot = p >= 0.5;
            let is_y1 = y >= 0.5;
            if is_prot && is_y1 {
                lsw_s1_y1 += w;
            } else if !is_prot && is_y1 {
                lsw_s0_y1 += w;
            } else if is_prot && !is_y1 {
                lsw_s1_y0 += w;
            } else {
                lsw_s0_y0 += w;
            }
            if let Some(classes) = &classes {
                scratch.h_left[classes.slot(y)] += w;
            }
            let is_boundary = if let Some(et_cut) = extratrees_cut {
                scratch.pairs[k].0 <= et_cut && (k + 1 == n_pairs || scratch.pairs[k + 1].0 > et_cut)
            } else {
                k + 1 < n_pairs && scratch.pairs[k + 1].0 != v
            };
            if !is_boundary {
                continue;
            }
            let threshold = if let Some(cuts) = cuts {
                if cuts.is_empty() {
                    continue;
                }
                let idx = (v as usize).min(cuts.len() - 1);
                cuts[idx]
            } else if let Some(et_cut) = extratrees_cut {
                et_cut
            } else {
                match grid {
                    Some(_) => v,
                    None => (v + scratch.pairs[k + 1].0) / 2.0,
                }
            };
            let rn = tn - ln;
            let (rsw, rswy, rswy2) = (tsw - lsw, tswy - lswy, tswy2 - lswy2);
            st.candidates += 1;
            for missing_left in [true, false] {
                let (aln, alsw, alswy, alswy2, alsw_prot) = if missing_left {
                    (ln + mn, lsw + msw, lswy + mswy, lswy2 + mswy2, lsw_prot + msw_prot)
                } else {
                    (ln, lsw, lswy, lswy2, lsw_prot)
                };
                let (arn, arsw, arswy, arswy2, arsw_prot) = if missing_left {
                    (rn, rsw, rswy, rswy2, tsw_prot - lsw_prot)
                } else {
                    (rn + mn, rsw + msw, rswy + mswy, rswy2 + mswy2, tsw_prot + msw_prot - lsw_prot)
                };
                if (aln as f64) < m || (arn as f64) < m {
                    continue;
                }
                if self.params.alpha > 0.0 && (alsw < self.params.alpha * total_w
                    || arsw < self.params.alpha * total_w)
                {
                    continue;
                }
                if !self.mono_ok(j, alswy / alsw.max(1e-300), arswy / arsw.max(1e-300)) {
                    continue;
                }
                let gain = if let Some(classes) = &classes {
                    let nc = classes.len();
                    if missing_left {
                        for c in 0..nc {
                            let left_c = scratch.h_left[c] + scratch.h_miss[c];
                            scratch.h_cand_left[c] = left_c;
                            scratch.h_cand_right[c] = scratch.h_parent[c] - left_c;
                        }
                    } else {
                        for c in 0..nc {
                            let left_c = scratch.h_left[c];
                            scratch.h_cand_left[c] = left_c;
                            scratch.h_cand_right[c] = scratch.h_parent[c] - left_c;
                        }
                    }
                    crate::stats::histogram_multiclass_gain(
                        &self.params.gain,
                        &scratch.h_parent,
                        total_w,
                        &scratch.h_cand_left,
                        alsw,
                        &scratch.h_cand_right,
                        arsw,
                    )
                } else {
                    match self.params.gain {
                        GainFn::Deviance if self.params.leaf_family != crate::family::LeafFamily::Gaussian => {
                            self.constant_family_cost(tsw + msw, tswy + mswy)
                                - self.constant_family_cost(alsw, alswy)
                                - self.constant_family_cost(arsw, arswy)
                        }
                        GainFn::Sse | GainFn::Deviance => {
                            parent_sse - (sse(alsw, alswy, alswy2) + sse(arsw, arswy, arswy2))
                        }
                        GainFn::FriedmanMse => {
                            if alsw > 0.0 && arsw > 0.0 && total_w > 0.0 {
                                let mean_l = alswy / alsw;
                                let mean_r = arswy / arsw;
                                (alsw * arsw / total_w) * (mean_l - mean_r).powi(2)
                            } else {
                                0.0
                            }
                        }
                        GainFn::Sdr => {
                            let sd_parent = (parent_sse / total_w.max(1e-12)).max(0.0).sqrt();
                            let sd_l = if alsw > 0.0 { (sse(alsw, alswy, alswy2) / alsw).max(0.0).sqrt() } else { 0.0 };
                            let sd_r = if arsw > 0.0 { (sse(arsw, arswy, arswy2) / arsw).max(0.0).sqrt() } else { 0.0 };
                            sd_parent - (alsw / total_w) * sd_l - (arsw / total_w) * sd_r
                        }
                        ref gfn => {
                            let yws_sorted = &scratch.pairs_yw;
                            if scratch.missing_yws.is_empty() {
                                gain_of(gfn, &yws_sorted[..k + 1], &yws_sorted[k + 1..])
                            } else {
                                let mut ls: Vec<(f64, f64)> = yws_sorted[..k + 1].to_vec();
                                let mut rs: Vec<(f64, f64)> = yws_sorted[k + 1..].to_vec();
                                if missing_left {
                                    ls.extend_from_slice(&scratch.missing_yws);
                                } else {
                                    rs.extend_from_slice(&scratch.missing_yws);
                                }
                                gain_of(gfn, &ls, &rs)
                            }
                        }
                    }
                };
                let gain = if self.params.imbalance_penalty > 0.0 {
                    gain - self.params.imbalance_penalty * (1.0 / aln as f64 + 1.0 / arn as f64)
                } else {
                    gain
                };
                let gain = if self.params.fairness_penalty > 0.0 && self.params.protected_col.is_some() {
                    let disparity = match self.params.fairness_metric {
                        crate::model_tree::FairnessMetric::DemographicParity => {
                            let p_l = if alsw > 0.0 { alsw_prot / alsw } else { 0.0 };
                            let p_r = if arsw > 0.0 { arsw_prot / arsw } else { 0.0 };
                            (p_l - p_r).abs()
                        }
                        crate::model_tree::FairnessMetric::EqualizedOdds => {
                            let (alsw_s1_y1, alsw_s0_y1, alsw_s1_y0, alsw_s0_y0) = if missing_left {
                                (lsw_s1_y1 + msw_s1_y1, lsw_s0_y1 + msw_s0_y1, lsw_s1_y0 + msw_s1_y0, lsw_s0_y0 + msw_s0_y0)
                            } else {
                                (lsw_s1_y1, lsw_s0_y1, lsw_s1_y0, lsw_s0_y0)
                            };
                            let tot_s1_y1 = tsw_s1_y1 + msw_s1_y1;
                            let tot_s0_y1 = tsw_s0_y1 + msw_s0_y1;
                            let tot_s1_y0 = tsw_s1_y0 + msw_s1_y0;
                            let tot_s0_y0 = tsw_s0_y0 + msw_s0_y0;

                            let diff_tpr = if tot_s1_y1 > 0.0 && tot_s0_y1 > 0.0 {
                                let tpr_1 = alsw_s1_y1 / tot_s1_y1;
                                let tpr_0 = alsw_s0_y1 / tot_s0_y1;
                                Some((tpr_1 - tpr_0).abs())
                            } else {
                                None
                            };

                            let diff_fpr = if tot_s1_y0 > 0.0 && tot_s0_y0 > 0.0 {
                                let fpr_1 = alsw_s1_y0 / tot_s1_y0;
                                let fpr_0 = alsw_s0_y0 / tot_s0_y0;
                                Some((fpr_1 - fpr_0).abs())
                            } else {
                                None
                            };

                            match (diff_tpr, diff_fpr) {
                                (Some(dt), Some(df)) => 0.5 * (dt + df),
                                (Some(dt), None) => dt,
                                (None, Some(df)) => df,
                                (None, None) => 0.0,
                            }
                        }
                    };
                    let scale = parent_sse.max(1e-12);
                    (gain - self.params.fairness_penalty * scale * disparity).max(0.0)
                } else {
                    gain
                };
                if gain <= self.params.min_gain {
                    continue;
                }
                if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                    best = Some((
                        gain,
                        Split {
                            col: j,
                            threshold,
                            missing_left,
                            gain,
                            cat: None,
                            sur: None,
                            oblique: None,
                        },
                    ));
                }
            }
            if extratrees_cut.is_some() {
                break;
            }
        }

        st.scan_ns += t1.elapsed().as_nanos() as u64;
        (best, st)
    }

    /// The running sums one row adds to a causal child. `None`: the row has no
    /// doubly robust score (outside the overlap limits) and is left out.
    fn arm_row(&self, treat: &[f64], r: usize, center: f64) -> Option<ArmSums> {
        let w = self.w[r];
        let mut out = ArmSums::default();
        if let Some(scores) = &self.params.effect_scores {
            if scores[r].is_nan() {
                return None;
            }
            out.swg = w * scores[r];
        }
        let event = usize::from(self.params.effect_event == Some(self.y[r]));
        let wy = w * (self.y[r] - center);
        if treat.get(r).copied().unwrap_or(0.0) > 0.0 {
            (out.n_t, out.sw_t, out.swy_t, out.ev_t) = (1, w, wy, event);
        } else {
            (out.n_c, out.sw_c, out.swy_c, out.ev_c) = (1, w, wy, event);
        }
        Some(out)
    }

    /// Weighted mean outcome of a node: sums are taken around it, so the outcome's
    /// origin and unit cannot decide a tie.
    fn node_center(&self, rows: &[usize]) -> f64 {
        let (mut sw, mut swy) = (0.0, 0.0);
        for &r in rows {
            sw += self.w[r];
            swy += self.w[r] * self.y[r];
        }
        if sw > 0.0 { swy / sw } else { 0.0 }
    }

    /// May a causal child hold these rows?
    fn causal_child(&self, s: &ArmSums, min_rows: usize, total_w: f64) -> bool {
        let tested = self.params.split_test == SplitTest::Effect;
        let floor = self.params.min_arm_rows.max(if tested { 2 } else { 1 });
        if s.n_t + s.n_c < min_rows || s.n_t < floor || s.n_c < floor || s.sw_t <= 0.0 || s.sw_c <= 0.0 {
            return false;
        }
        if self.params.alpha > 0.0 && s.sw_t + s.sw_c < self.params.alpha * total_w {
            return false;
        }
        let k = self.params.min_arm_events;
        self.params.effect_event.is_none()
            || k == 0
            || (s.ev_t >= k && s.n_t - s.ev_t >= k && s.ev_c >= k && s.n_c - s.ev_c >= k)
    }

    fn causal_gain(&self, l: &ArmSums, r: &ArmSums) -> f64 {
        let scored = self.params.effect_scores.is_some();
        let (wl, wr) = (l.sw_t + l.sw_c, r.sw_t + r.sw_c);
        let mut gain = (wl * wr / (wl + wr)) * (l.effect(scored) - r.effect(scored)).powi(2);
        if self.params.imbalance_penalty > 0.0 {
            gain -= self.params.imbalance_penalty
                * (1.0 / (l.n_t + l.n_c) as f64 + 1.0 / (r.n_t + r.n_c) as f64);
        }
        gain
    }

    /// Fast O(1) causal split scan maximizing treatment effect divergence between partitions.
    fn scan_column_causal(
        &self,
        rows: &[usize],
        j: usize,
        scratch: &mut SplitScratch,
    ) -> (Option<(f64, Split)>, ScanStats) {
        let mut st = ScanStats::default();
        let Some(treat) = self.treatments else {
            return (None, st);
        };
        let t0 = Instant::now();

        scratch.pairs_causal.clear();
        let grid = self.grid_for(j);
        let q = grid.filter(|&p| p > 0.0).map(|p| 1.0 / p);
        let center = self.node_center(rows);
        let (mut total, mut missing) = (ArmSums::default(), ArmSums::default());
        for &r in rows {
            let Some(row) = self.arm_row(treat, r, center) else { continue };
            total.add(&row);
            match self.cols[j][r] {
                Some(v_raw) => {
                    let v = match q {
                        Some(inv) => (v_raw * inv).round() / inv,
                        None => v_raw,
                    };
                    scratch.pairs_causal.push((v, r));
                }
                None => missing.add(&row),
            }
        }

        let n_pairs = scratch.pairs_causal.len();
        if n_pairs < 2 {
            return (None, st);
        }
        let m = self.min_child(total.n_t + total.n_c);
        let total_w = total.sw_t + total.sw_c;
        let directions = if missing.n_t + missing.n_c > 0 { 2 } else { 1 };
        let mut searched = crate::uplift::Searched { cuts: 0, directions, ordered: true };
        scratch.pairs_causal.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).expect("NaN in predictors"));

        st.group_ns += t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();

        let mut left = ArmSums::default();
        let mut best: Option<(f64, Split)> = None;
        for k in 0..n_pairs {
            let (v, r) = scratch.pairs_causal[k];
            if let Some(row) = self.arm_row(treat, r, center) {
                left.add(&row);
            }
            if k + 1 >= n_pairs || scratch.pairs_causal[k + 1].0 == v {
                continue;
            }
            let threshold = match grid {
                Some(_) => v,
                None => (v + scratch.pairs_causal[k + 1].0) / 2.0,
            };
            let right = total.minus(&left).minus(&missing);
            st.candidates += 1;

            for missing_left in [true, false] {
                let (l, r) = if missing_left {
                    (left.plus(&missing), right)
                } else {
                    (left, right.plus(&missing))
                };
                if !self.causal_child(&l, m, total_w) || !self.causal_child(&r, m, total_w) {
                    continue;
                }
                if missing_left || directions == 2 {
                    searched.cuts += 1;
                }
                let gain = self.causal_gain(&l, &r);
                if gain <= self.params.min_gain {
                    continue;
                }
                if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                    best = Some((
                        gain,
                        Split { col: j, threshold, missing_left, gain, cat: None, sur: None, oblique: None },
                    ));
                }
            }
        }

        st.searched = Some(searched);
        st.scan_ns += t1.elapsed().as_nanos() as u64;
        (best, st)
    }

    /// Fast O(1) categorical causal split scan maximizing treatment effect divergence.
    fn scan_column_categorical_causal(
        &self,
        rows: &[usize],
        j: usize,
        scratch: &mut SplitScratch,
    ) -> (Option<(f64, Split, Option<Vec<f64>>)>, ScanStats) {
        let mut st = ScanStats::default();
        let Some(treat) = self.treatments else {
            return (None, st);
        };
        let t0 = Instant::now();

        let center = self.node_center(rows);
        let mut by_level: std::collections::HashMap<u64, ArmSums> = std::collections::HashMap::new();
        let (mut total, mut missing) = (ArmSums::default(), ArmSums::default());
        for &r in rows {
            let Some(row) = self.arm_row(treat, r, center) else { continue };
            total.add(&row);
            match self.cols[j][r] {
                Some(v) => by_level.entry(v.to_bits()).or_default().add(&row),
                None => missing.add(&row),
            }
        }
        if by_level.len() < 2 {
            st.group_ns = t0.elapsed().as_nanos() as u64;
            return (None, st);
        }

        scratch.level_causal.clear();
        scratch.level_causal.extend(by_level.into_iter().map(|(b, s)| (f64::from_bits(b), s)));
        // Frequency order; ties go by the rows' own sums, so level names (and so
        // codes) decide only between levels with identical sums.
        scratch.level_causal.sort_by(|a, b| {
            let (x, y) = (&a.1, &b.1);
            (y.n_t + y.n_c)
                .cmp(&(x.n_t + x.n_c))
                .then(y.n_t.cmp(&x.n_t))
                .then((y.swy_t + y.swy_c).total_cmp(&(x.swy_t + x.swy_c)))
                .then(y.swy_t.total_cmp(&x.swy_t))
                .then(a.0.total_cmp(&b.0))
        });

        let ke = eligible_first(&mut scratch.level_causal, self.params.level_floor(), |l| l.1.n_t + l.1.n_c);
        st.group_ns += t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();

        let k = scratch.level_causal.len();
        let m = self.min_child(total.n_t + total.n_c);
        let total_w = total.sw_t + total.sw_c;
        let directions = if missing.n_t + missing.n_c > 0 { 2 } else { 1 };
        let mut searched = crate::uplift::Searched {
            cuts: 0,
            directions,
            ordered: matches!(self.params.cat_search, CatSearch::Cumulative),
        };
        let mut best: Option<(f64, Vec<usize>, bool)> = None;

        let mut eval_split = |left_indices: &[usize], best: &mut Option<(f64, Vec<usize>, bool)>| {
            let mut left = ArmSums::default();
            for &idx in left_indices {
                left.add(&scratch.level_causal[idx].1);
            }
            let right = total.minus(&left).minus(&missing);
            st.candidates += 1;
            for missing_left in [true, false] {
                let (l, r) = if missing_left {
                    (left.plus(&missing), right)
                } else {
                    (left, right.plus(&missing))
                };
                if !self.causal_child(&l, m, total_w) || !self.causal_child(&r, m, total_w) {
                    continue;
                }
                if missing_left || directions == 2 {
                    searched.cuts += 1;
                }
                let gain = self.causal_gain(&l, &r);
                if gain <= self.params.min_gain {
                    continue;
                }
                if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                    *best = Some((gain, left_indices.to_vec(), missing_left));
                }
            }
        };

        if matches!(self.params.cat_search, CatSearch::Cumulative | CatSearch::Both) {
            for i in 1..=ke.min(k - 1) {
                let left_idx: Vec<usize> = (0..i).collect();
                eval_split(&left_idx, &mut best);
            }
        }
        if matches!(self.params.cat_search, CatSearch::SingleVsRest | CatSearch::Both) {
            for i in 0..ke {
                eval_split(&[i], &mut best);
            }
        }

        st.searched = Some(searched);
        st.scan_ns += t1.elapsed().as_nanos() as u64;
        let Some((gain, left_indices, missing_left)) = best else {
            return (None, st);
        };
        let left_levels: Vec<f64> = left_indices.iter().map(|&idx| scratch.level_causal[idx].0).collect();
        let split = Split { col: j, threshold: 0.0, missing_left, gain, cat: None, sur: None, oblique: None };
        (Some((gain, split, Some(left_levels))), st)
    }

    /// Fast survival split scan supporting Martingale residuals, exact Two-Sample Log-Rank,
    /// Tarone-Ware, Peto-Prentice, Gray's test for competing risks, and proper IPCW Brier score.
    fn scan_column_survival(
        &self,
        rows: &[usize],
        j: usize,
        scratch: &mut SplitScratch,
    ) -> (Option<(f64, Split)>, ScanStats) {
        let mut st = ScanStats::default();
        let m = self.min_child(rows.len()) as f64;
        let t0 = Instant::now();

        scratch.pairs_survival.clear();
        let grid = self.grid_for(j);
        let q = grid.filter(|&p| p > 0.0).map(|p| 1.0 / p);

        // Extract (v, duration, weight, event_indicator)
        for &r in rows {
            if let Some(v_raw) = self.cols[j][r] {
                let v = match q {
                    Some(inv) => (v_raw * inv).round() / inv,
                    None => v_raw,
                };
                let (time, w) = (self.y[r], self.w[r]);
                let ev = self.events.and_then(|evs| evs.get(r)).copied().unwrap_or(1.0);
                scratch.pairs_survival.push((v, time, w, ev));
            }
        }

        let n_pairs = scratch.pairs_survival.len();
        if n_pairs < 2 {
            return (None, st);
        }

        scratch.pairs_survival.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).expect("NaN in predictors"));

        // Extract missing values
        let mut missing_rows: Vec<(f64, f64, f64)> = Vec::new(); // (time, weight, event)
        if rows.len() > n_pairs {
            for &r in rows {
                if self.cols[j][r].is_none() {
                    let ev = self.events.and_then(|evs| evs.get(r)).copied().unwrap_or(1.0);
                    missing_rows.push((self.y[r], self.w[r], ev));
                }
            }
        }

        let total_w: f64 = scratch.pairs_survival.iter().map(|p| p.2).sum::<f64>()
            + missing_rows.iter().map(|p| p.1).sum::<f64>();

        st.group_ns += t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();
        let mut best: Option<(f64, Split)> = None;

        // Gain branching:
        match self.params.gain {
            GainFn::Martingale => {
                // Compute Nelson-Aalen cumulative hazard of parent node
                let mut distinct_event_times: Vec<f64> = rows.iter().filter_map(|&r| {
                    let e = self.events.and_then(|evs| evs.get(r)).copied().unwrap_or(1.0);
                    if e >= 1.0 && self.y[r] >= 0.0 { Some(self.y[r]) } else { None }
                }).collect();
                distinct_event_times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                distinct_event_times.dedup();

                let mut cum_h = Vec::with_capacity(distinct_event_times.len());
                let mut cur_h = 0.0;
                for &tj in &distinct_event_times {
                    let mut dj = 0.0;
                    let mut yj = 0.0;
                    for &r in rows {
                        let ti = self.y[r];
                        let wi = self.w[r];
                        let ei = self.events.and_then(|evs| evs.get(r)).copied().unwrap_or(1.0);
                        if ti >= tj {
                            yj += wi;
                            if (ti - tj).abs() < 1e-9 && ei >= 1.0 {
                                dj += wi;
                            }
                        }
                    }
                    if yj > 0.0 {
                        cur_h += dj / yj;
                    }
                    cum_h.push(cur_h);
                }

                let get_hazard = |t: f64| -> f64 {
                    if distinct_event_times.is_empty() || t < distinct_event_times[0] {
                        0.0
                    } else {
                        match distinct_event_times.binary_search_by(|st| st.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal)) {
                            Ok(exact) => cum_h[exact],
                            Err(ins) => cum_h[ins.saturating_sub(1)],
                        }
                    }
                };

                // Compute martingale residuals for all pairs and missing
                let residuals: Vec<f64> = scratch.pairs_survival.iter().map(|&(_, t, _, e)| {
                    let h = get_hazard(t);
                    if e >= 1.0 { 1.0 - h } else { -h }
                }).collect();

                let missing_res: Vec<(f64, f64)> = missing_rows.iter().map(|&(t, w, e)| {
                    let h = get_hazard(t);
                    let m = if e >= 1.0 { 1.0 - h } else { -h };
                    (w, m)
                }).collect();

                let (mn, mut msw, mut msw_m) = (missing_res.len(), 0.0, 0.0);
                for &(w, m) in &missing_res {
                    msw += w;
                    msw_m += w * m;
                }

                let (tn, mut tsw, mut tsw_m) = (n_pairs, 0.0, 0.0);
                for k in 0..n_pairs {
                    let w = scratch.pairs_survival[k].2;
                    let m = residuals[k];
                    tsw += w;
                    tsw_m += w * m;
                }

                let (mut ln, mut lsw, mut lsw_m) = (0usize, 0.0, 0.0);
                for k in 0..n_pairs {
                    let (v, _, w, _) = scratch.pairs_survival[k];
                    let m_res = residuals[k];
                    ln += 1;
                    lsw += w;
                    lsw_m += w * m_res;

                    let is_boundary = k + 1 < n_pairs && scratch.pairs_survival[k + 1].0 != v;
                    if !is_boundary {
                        continue;
                    }
                    let threshold = match grid {
                        Some(_) => v,
                        None => (v + scratch.pairs_survival[k + 1].0) / 2.0,
                    };
                    let rn = tn - ln;
                    let rsw = tsw - lsw;
                    let rsw_m = tsw_m - lsw_m;
                    st.candidates += 1;

                    for missing_left in [true, false] {
                        let (aln, alsw, alsw_m) = if missing_left {
                            (ln + mn, lsw + msw, lsw_m + msw_m)
                        } else {
                            (ln, lsw, lsw_m)
                        };
                        let (arn, arsw, arsw_m) = if missing_left {
                            (rn, rsw, rsw_m)
                        } else {
                            (rn + mn, rsw + msw, rsw_m + msw_m)
                        };
                        if (aln as f64) < m || (arn as f64) < m || alsw <= 0.0 || arsw <= 0.0 {
                            continue;
                        }
                        if self.params.alpha > 0.0 && (alsw < self.params.alpha * total_w || arsw < self.params.alpha * total_w) {
                            continue;
                        }
                        let mut gain = (alsw_m * alsw_m / alsw) + (arsw_m * arsw_m / arsw) - ((alsw_m + arsw_m).powi(2) / (alsw + arsw));
                        if self.params.imbalance_penalty > 0.0 {
                            gain -= self.params.imbalance_penalty * (1.0 / aln as f64 + 1.0 / arn as f64);
                        }
                        if gain <= self.params.min_gain {
                            continue;
                        }
                        if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                            best = Some((
                                gain,
                                Split {
                                    col: j,
                                    threshold,
                                    missing_left,
                                    gain,
                                    cat: None,
                                    sur: None,
                                    oblique: None,
                                },
                            ));
                        }
                    }
                }
            }
            _ => {
                // Exact Two-Sample Log-Rank, Tarone-Ware, Peto-Prentice, or Gray's test
                let is_gray = matches!(self.params.gain, GainFn::GrayTest { .. });
                let target_cause = if let GainFn::GrayTest { cause } = self.params.gain {
                    cause as f64
                } else {
                    1.0
                };

                let mut distinct_event_times: Vec<f64> = rows.iter().filter_map(|&r| {
                    let e = self.events.and_then(|evs| evs.get(r)).copied().unwrap_or(1.0);
                    let is_event = if is_gray {
                        (e - target_cause).abs() < 1e-6
                    } else {
                        e >= 1.0
                    };
                    if is_event && self.y[r] >= 0.0 { Some(self.y[r]) } else { None }
                }).collect();
                distinct_event_times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                distinct_event_times.dedup();

                if distinct_event_times.is_empty() {
                    return (None, st);
                }

                // Compute node totals at each event time
                let mut dj_vec = Vec::with_capacity(distinct_event_times.len());
                let mut yj_vec = Vec::with_capacity(distinct_event_times.len());
                let mut s_vec = Vec::with_capacity(distinct_event_times.len());
                let mut cur_s = 1.0;

                for &tj in &distinct_event_times {
                    let mut dj = 0.0;
                    let mut yj = 0.0;
                    for &r in rows {
                        let ti = self.y[r];
                        let wi = self.w[r];
                        let ei = self.events.and_then(|evs| evs.get(r)).copied().unwrap_or(1.0);
                        let at_risk = if is_gray {
                            ti >= tj || ((ei - target_cause).abs() >= 1e-6 && ei > 0.0)
                        } else {
                            ti >= tj
                        };
                        if at_risk {
                            yj += wi;
                        }
                        let is_event = if is_gray {
                            (ei - target_cause).abs() < 1e-6
                        } else {
                            ei >= 1.0
                        };
                        if (ti - tj).abs() < 1e-9 && is_event {
                            dj += wi;
                        }
                    }
                    dj_vec.push(dj);
                    yj_vec.push(yj);
                    if yj > 0.0 {
                        cur_s *= (1.0 - dj / yj).clamp(0.0, 1.0);
                    }
                    s_vec.push(cur_s);
                }

                let weight_type = match self.params.gain {
                    GainFn::LogRankWeighted { scheme } => scheme,
                    _ => LogRankWeight::Standard,
                };

                // Candidate sweep
                for k in 0..n_pairs {
                    let v = scratch.pairs_survival[k].0;
                    let is_boundary = k + 1 < n_pairs && scratch.pairs_survival[k + 1].0 != v;
                    if !is_boundary {
                        continue;
                    }
                    let threshold = match grid {
                        Some(_) => v,
                        None => (v + scratch.pairs_survival[k + 1].0) / 2.0,
                    };
                    st.candidates += 1;

                    for missing_left in [true, false] {
                        let mut l_count = 0usize;
                        let mut r_count = 0usize;
                        let mut l_w = 0.0;
                        let mut r_w = 0.0;

                        // Evaluate Left vs Right across distinct event times
                        let mut u_stat = 0.0;
                        let mut v_stat = 0.0;
                        let mut rmst_l = 0.0;
                        let mut rmst_r = 0.0;
                        let mut s_l = 1.0;
                        let mut s_r = 1.0;
                        let mut prev_t = 0.0;

                        for (idx, &tj) in distinct_event_times.iter().enumerate() {
                            let dj = dj_vec[idx];
                            let yj = yj_vec[idx];
                            let mut d_l = 0.0;
                            let mut y_l = 0.0;

                            for &(vi, ti, wi, ei) in &scratch.pairs_survival {
                                let in_l = vi <= threshold;
                                if idx == 0 {
                                    if in_l { l_count += 1; l_w += wi; } else { r_count += 1; r_w += wi; }
                                }
                                let at_risk = if is_gray {
                                    ti >= tj || ((ei - target_cause).abs() >= 1e-6 && ei > 0.0)
                                } else {
                                    ti >= tj
                                };
                                if in_l && at_risk {
                                    y_l += wi;
                                }
                                let is_event = if is_gray {
                                    (ei - target_cause).abs() < 1e-6
                                } else {
                                    ei >= 1.0
                                };
                                if in_l && (ti - tj).abs() < 1e-9 && is_event {
                                    d_l += wi;
                                }
                            }
                            for &(ti, wi, ei) in &missing_rows {
                                let in_l = missing_left;
                                if idx == 0 {
                                    if in_l { l_count += 1; l_w += wi; } else { r_count += 1; r_w += wi; }
                                }
                                let at_risk = if is_gray {
                                    ti >= tj || ((ei - target_cause).abs() >= 1e-6 && ei > 0.0)
                                } else {
                                    ti >= tj
                                };
                                if in_l && at_risk {
                                    y_l += wi;
                                }
                                let is_event = if is_gray {
                                    (ei - target_cause).abs() < 1e-6
                                } else {
                                    ei >= 1.0
                                };
                                if in_l && (ti - tj).abs() < 1e-9 && is_event {
                                    d_l += wi;
                                }
                            }

                            let dt = tj - prev_t;
                            rmst_l += s_l * dt;
                            rmst_r += s_r * dt;
                            prev_t = tj;

                            let y_r = (yj - y_l).max(0.0);
                            let d_r = (dj - d_l).max(0.0);
                            if y_l > 0.0 {
                                s_l *= (1.0 - d_l / y_l).clamp(0.0, 1.0);
                            }
                            if y_r > 0.0 {
                                s_r *= (1.0 - d_r / y_r).clamp(0.0, 1.0);
                            }

                            if yj > 1.0 && dj > 0.0 {
                                let e_l = dj * (y_l / yj);
                                let v_l = (y_l * (yj - y_l) * dj * (yj - dj)) / (yj * yj * (yj - 1.0));
                                let w_t = match weight_type {
                                    LogRankWeight::Standard => 1.0,
                                    LogRankWeight::TaroneWare => yj.sqrt(),
                                    LogRankWeight::PetoPrentice => s_vec[idx],
                                };
                                u_stat += w_t * (d_l - e_l);
                                v_stat += w_t * w_t * v_l;
                            }
                        }

                        if (l_count as f64) < m || (r_count as f64) < m || l_w <= 0.0 || r_w <= 0.0 {
                            continue;
                        }
                        if self.params.alpha > 0.0 && (l_w < self.params.alpha * total_w || r_w < self.params.alpha * total_w) {
                            continue;
                        }

                        let mut gain = match self.params.gain {
                            GainFn::Rmst => {
                                (l_w * r_w / (l_w + r_w)) * (rmst_l - rmst_r).powi(2)
                            }
                            GainFn::PseudoValue | GainFn::AftDeviance => {
                                let l_mean = if l_w > 0.0 { u_stat / l_w } else { 0.0 };
                                let r_mean = if r_w > 0.0 { -u_stat / r_w } else { 0.0 };
                                (l_w * r_w / (l_w + r_w)) * (l_mean - r_mean).powi(2)
                            }
                            _ => {
                                if v_stat > 1e-9 {
                                    (u_stat * u_stat) / v_stat
                                } else {
                                    0.0
                                }
                            }
                        };
                        if self.params.imbalance_penalty > 0.0 {
                            gain -= self.params.imbalance_penalty * (1.0 / l_count as f64 + 1.0 / r_count as f64);
                        }
                        if gain <= self.params.min_gain {
                            continue;
                        }
                        if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                            best = Some((
                                gain,
                                Split {
                                    col: j,
                                    threshold,
                                    missing_left,
                                    gain,
                                    cat: None,
                                    sur: None,
                                    oblique: None,
                                },
                            ));
                        }
                    }
                }
            }
        }

        st.scan_ns += t1.elapsed().as_nanos() as u64;
        (best, st)
    }

    /// Fast survival categorical split scan supporting Martingale residuals and exact Log-Rank tests.
    fn scan_column_categorical_survival(
        &self,
        rows: &[usize],
        j: usize,
        scratch: &mut SplitScratch,
    ) -> (Option<(f64, Split, Option<Vec<f64>>)>, ScanStats) {
        let mut st = ScanStats::default();
        let t0 = Instant::now();

        let mut distinct_event_times: Vec<f64> = rows.iter().filter_map(|&r| {
            let e = self.events.and_then(|evs| evs.get(r)).copied().unwrap_or(1.0);
            if e >= 1.0 && self.y[r] >= 0.0 { Some(self.y[r]) } else { None }
        }).collect();
        distinct_event_times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        distinct_event_times.dedup();

        let mut cum_h = Vec::with_capacity(distinct_event_times.len());
        let mut cur_h = 0.0;
        for &tj in &distinct_event_times {
            let mut dj = 0.0;
            let mut yj = 0.0;
            for &r in rows {
                let ti = self.y[r];
                let wi = self.w[r];
                let ei = self.events.and_then(|evs| evs.get(r)).copied().unwrap_or(1.0);
                if ti >= tj {
                    yj += wi;
                    if (ti - tj).abs() < 1e-9 && ei >= 1.0 {
                        dj += wi;
                    }
                }
            }
            if yj > 0.0 {
                cur_h += dj / yj;
            }
            cum_h.push(cur_h);
        }

        let get_hazard = |t: f64| -> f64 {
            if distinct_event_times.is_empty() || t < distinct_event_times[0] {
                0.0
            } else {
                match distinct_event_times.binary_search_by(|st| st.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal)) {
                    Ok(exact) => cum_h[exact],
                    Err(ins) => cum_h[ins.saturating_sub(1)],
                }
            }
        };

        let mut by_level: std::collections::HashMap<u64, (usize, f64, f64, f64)> =
            std::collections::HashMap::new();
        let (mut mn, mut msw, mut msw_m) = (0usize, 0.0, 0.0);

        for &r in rows {
            let wi = self.w[r];
            let ti = self.y[r];
            let ei = self.events.and_then(|evs| evs.get(r)).copied().unwrap_or(1.0);
            let h = get_hazard(ti);
            let mi = if ei >= 1.0 { 1.0 - h } else { -h };

            match self.cols[j][r] {
                Some(v) => {
                    let entry = by_level.entry(v.to_bits()).or_insert((0, 0.0, 0.0, 0.0));
                    entry.0 += 1;
                    entry.1 += wi;
                    entry.2 += wi * mi;
                    entry.3 += wi * ei;
                }
                None => {
                    mn += 1;
                    msw += wi;
                    msw_m += wi * mi;
                }
            }
        }

        if by_level.len() < 2 {
            st.group_ns = t0.elapsed().as_nanos() as u64;
            return (None, st);
        }

        scratch.level_survival.clear();
        for (b, (n, sw, sw_m, s_ev)) in by_level {
            scratch.level_survival.push((f64::from_bits(b), n, sw, s_ev, sw_m));
        }

        scratch.level_survival.sort_by(|a, b| {
            let mean_a = if a.2 > 0.0 { a.4 / a.2 } else { 0.0 };
            let mean_b = if b.2 > 0.0 { b.4 / b.2 } else { 0.0 };
            mean_b.partial_cmp(&mean_a).unwrap_or(std::cmp::Ordering::Equal).then(a.0.total_cmp(&b.0))
        });

        let ke = eligible_first(&mut scratch.level_survival, self.params.level_floor(), |l| l.1);
        st.group_ns += t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();

        let k = scratch.level_survival.len();
        let m = self.min_child(rows.len()) as f64;
        let (mut tsw, mut tsw_m) = (0.0, 0.0);
        for &(_, _, sw, _, sw_m) in scratch.level_survival.iter() {
            tsw += sw;
            tsw_m += sw_m;
        }
        let total_w = tsw + msw;

        let mut best: Option<(f64, Vec<usize>, bool)> = None;

        let mut eval_split = |left_indices: &[usize], best: &mut Option<(f64, Vec<usize>, bool)>| {
            let mut lsw = 0.0;
            let mut lsw_m = 0.0;
            let mut ln = 0usize;
            for &idx in left_indices {
                let (_, n, sw, _, sw_m) = scratch.level_survival[idx];
                ln += n;
                lsw += sw;
                lsw_m += sw_m;
            }
            let rn = rows.len().saturating_sub(ln + mn);
            if (ln as f64) < m || (rn as f64) < m {
                return;
            }
            let rsw = tsw - lsw;
            let rsw_m = tsw_m - lsw_m;
            st.candidates += 1;

            for missing_left in [true, false] {
                let (aln, alsw, alsw_m) = if missing_left {
                    (ln + mn, lsw + msw, lsw_m + msw_m)
                } else {
                    (ln, lsw, lsw_m)
                };
                let (arn, arsw, arsw_m) = if missing_left {
                    (rn, rsw, rsw_m)
                } else {
                    (rn + mn, rsw + msw, rsw_m + msw_m)
                };
                if (aln as f64) < m || (arn as f64) < m || alsw <= 0.0 || arsw <= 0.0 {
                    continue;
                }
                if self.params.alpha > 0.0 && (alsw < self.params.alpha * total_w || arsw < self.params.alpha * total_w) {
                    continue;
                }
                let mut gain = (alsw_m * alsw_m / alsw) + (arsw_m * arsw_m / arsw) - ((alsw_m + arsw_m).powi(2) / (alsw + arsw));
                if self.params.imbalance_penalty > 0.0 {
                    gain -= self.params.imbalance_penalty * (1.0 / aln as f64 + 1.0 / arn as f64);
                }
                if gain <= self.params.min_gain {
                    continue;
                }
                if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                    *best = Some((gain, left_indices.to_vec(), missing_left));
                }
            }
        };

        let top = if k <= 12 { k } else { 32.min(k) };
        for i in 1..top.min(ke + 1) {
            eval_split(&(0..i).collect::<Vec<_>>(), &mut best);
        }

        st.scan_ns += t1.elapsed().as_nanos() as u64;
        let Some((gain, left_indices, missing_left)) = best else {
            return (None, st);
        };
        let left_levels: Vec<f64> = left_indices.iter().map(|&idx| scratch.level_survival[idx].0).collect();
        let split = Split {
            col: j,
            threshold: 0.0,
            missing_left,
            gain,
            cat: None,
            sur: None,
            oblique: None,
        };
        (Some((gain, split, Some(left_levels))), st)
    }

    /// Linear-leaf scan — LightGBM's histogram shape: one weighted Gram per
    /// distinct value, running left/right aggregates, per-candidate solve on
    /// preallocated scratch (no allocation in the loop).
    fn scan_column_linear(
        &self,
        rows: &[usize],
        j: usize,
        path: &[usize],
        pre: Option<&ParentPre>,
    ) -> (Option<(f64, Split)>, ScanStats) {
        let mut st = ScanStats::default();
        let m = self.min_child(rows.len());
        let t0 = Instant::now();

        let chosen = self.scan_chosen(path);
        let dim = 1 + 2 * chosen.len();
        let mut row_buf = vec![0.0; dim];

        let mut pairs: Vec<(f64, usize)> = rows
            .iter()
            .filter_map(|&r| self.cols[j][r].map(|v| (v, r)))
            .collect();
        if pairs.len() < 2 {
            return (None, st);
        }
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("NaN in predictors"));
        // split_precision grid (see scan_column_mean).
        if let Some(p) = self.grid_for(j) {
            if p > 0.0 {
                let q = 1.0 / p;
                for t in pairs.iter_mut() {
                    t.0 = (t.0 * q).round() / q;
                }
            }
        }

        // Groups carry their row range into `pairs` too: the Grams move
        // across the cut in whole groups (exact historical arithmetic)
        // while the maintained factors follow the same rows one rank-1
        // step at a time.
        let mut groups: Vec<(f64, Gram, usize, usize)> = Vec::new();
        for (idx, &(v, r)) in pairs.iter().enumerate() {
            design_row(&mut row_buf, self.scan_cols(), r, &chosen, true);
            match groups.last_mut() {
                Some((gv, g, _, e)) if *gv == v => {
                    g.add_row(&row_buf, self.y[r], self.w[r]);
                    *e = idx + 1;
                }
                _ => {
                    let mut g = Gram::new(dim);
                    g.add_row(&row_buf, self.y[r], self.w[r]);
                    groups.push((v, g, idx, idx + 1));
                }
            }
        }
        let mut miss = Gram::new(dim);
        for &r in rows {
            if self.cols[j][r].is_none() {
                design_row(&mut row_buf, self.scan_cols(), r, &chosen, true);
                miss.add_row(&row_buf, self.y[r], self.w[r]);
            }
        }

        // Parent score + the node's mean design row (the monotone gate's
        // evaluation point): column-independent under the `all` leaf
        // policy and hoisted to one call per node by `best_split`.
        let (parent_sse, mut mean_row) = match pre {
            Some(p) => (p.parent_sse, p.mean_row.clone()),
            None => self.parent_stats(rows, &chosen, dim),
        };
        let mut scratch = SolveScratch::new(dim);
        let jslot = 1 + chosen.iter().position(|&c| c == j).unwrap();
        let mut gbuf0 = Gram::new(dim);
        let mut gbuf1 = Gram::new(dim);
        st.group_ns += t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();

        let mut total = Gram::new(dim);
        for (_, g, ..) in &groups {
            total.add(g);
        }
        let total_ws = total.ws;
        let has_miss = miss.n > 0;
        let miss_extra = if has_miss { Some(miss.clone()) } else { None };
        let mut left = SideTrack::new(Gram::new(dim), miss_extra.clone(), self.params.l2);
        let mut right = SideTrack::new(total, miss_extra, self.params.l2);
        let mut best: Option<(f64, Split)> = None;

        for gi in 0..groups.len() {
            let (v, g, start, end) = &groups[gi];
            // A group wider than ~dim/3 rows is cheaper to re-factor than
            // to fold row by row (rank-1 cost is linear in the group, the
            // refactor is not): drop the maintained factors there and let
            // solves take the exact path until a finer group re-materializes
            // them. Smaller groups fold in one rank-1 step per row.
            let fine = (*end - *start) * 3 <= dim;
            if fine {
                left.ensure();
                right.ensure();
            } else {
                left.drop_factors();
                right.drop_factors();
            }
            left.gram.add(g);
            right.gram.sub(g);
            if fine {
                for &(_, r) in &pairs[*start..*end] {
                    design_row(&mut row_buf, self.scan_cols(), r, &chosen, true);
                    let w = self.w[r];
                    left.move_row(&row_buf, w, 1);
                    right.move_row(&row_buf, w, -1);
                }
            }
            if gi + 1 >= groups.len() || left.gram.n < m || right.gram.n < m {
                continue;
            }
            let threshold = match self.grid_for(j) {
                Some(_) => *v,
                None => (v + groups[gi + 1].0) / 2.0,
            };
            st.candidates += 1;
            // With no missing rows both routing variants are identical and
            // the first-found tie-break keeps `missing_left = true`, so the
            // false variant is exactly redundant.
            let variants: &[bool] = if has_miss { &[true, false] } else { &[true] };
            for &missing_left in variants {
                let left_n = left.gram.n + if missing_left { miss.n } else { 0 };
                let right_n = right.gram.n + if missing_left { 0 } else { miss.n };
                if left_n < m || right_n < m {
                    continue;
                }
                let (wl, wr) = if missing_left {
                    (left.gram.ws + miss.ws, right.gram.ws)
                } else {
                    (left.gram.ws, right.gram.ws + miss.ws)
                };
                // grf-style alpha: each child carries at least alpha of the
                // node's total weight.
                if self.params.alpha > 0.0
                    && (wl < self.params.alpha * total_ws || wr < self.params.alpha * total_ws)
                {
                    continue;
                }
                let (ml, mr) = if missing_left {
                    (
                        (left.gram.wy + miss.wy) / wl.max(1e-300),
                        right.gram.wy / wr.max(1e-300),
                    )
                } else {
                    (
                        left.gram.wy / wl.max(1e-300),
                        (right.gram.wy + miss.wy) / wr.max(1e-300),
                    )
                };
                if !self.mono_ok(j, ml, mr) {
                    continue;
                }
                if self.params.monotone.get(j).copied().unwrap_or(0) != 0 {
                    gbuf0.clone_from(&left.gram);
                    gbuf1.clone_from(&right.gram);
                    if missing_left {
                        gbuf0.add(&miss);
                    } else {
                        gbuf1.add(&miss);
                    }
                    let ml_mod = fit_linear(
                        &gbuf0,
                        &chosen,
                        true,
                        &self.params.monotone,
                        self.params.l1,
                        self.params.l2,
                    );
                    let mr_mod = fit_linear(
                        &gbuf1,
                        &chosen,
                        true,
                        &self.params.monotone,
                        self.params.l1,
                        self.params.l2,
                    );
                    mean_row[jslot] = threshold;
                    let fl = ml_mod.eval_design(&mean_row);
                    let fr = mr_mod.eval_design(&mean_row);
                    if (fl - fr) * self.params.monotone[j] as f64 > 1e-9 {
                        continue;
                    }
                }
                let (sl, sr) = if missing_left {
                    (
                        left.sse(true, self.params.l1, &mut scratch),
                        right.sse(false, self.params.l1, &mut scratch),
                    )
                } else {
                    (
                        left.sse(false, self.params.l1, &mut scratch),
                        right.sse(true, self.params.l1, &mut scratch),
                    )
                };
                let gain = parent_sse - (sl + sr);
                let gain = if self.params.imbalance_penalty > 0.0 {
                    gain - self.params.imbalance_penalty
                        * (1.0 / left_n as f64 + 1.0 / right_n as f64)
                } else {
                    gain
                };
                if gain <= self.params.min_gain {
                    continue;
                }
                if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                    best = Some((
                        gain,
                        Split {
                            col: j,
                            threshold,
                            missing_left,
                            gain,
                            cat: None,
                            sur: None,
                            oblique: None,
                        },
                    ));
                }
            }
        }
        st.scan_ns += t1.elapsed().as_nanos() as u64;
        (best, st)
    }

    fn fitted_family_score(&self, rows: &[usize], leaf: &crate::node_stats::LeafModel) -> f64 {
        if matches!(self.params.gain, GainFn::Deviance) {
            self.leaf_deviance(rows, leaf)
        } else {
            rows.iter().map(|&r| {
                self.w[r] * (self.y[r] - leaf.predict_columns(self.cols, r)).powi(2)
            }).sum()
        }
    }

    /// Constant-family likelihood cost without the saturated-target term,
    /// which cancels between parent and children. O(1) per numeric cut.
    fn constant_family_cost(&self, sw: f64, sy: f64) -> f64 {
        use crate::family::LeafFamily;
        if sw <= 0.0 { return 0.0; }
        let xlog = |mass: f64, mean: f64| {
            if mass <= 0.0 { 0.0 } else { mass * mean.ln() }
        };
        let mean = sy / sw;
        match self.params.leaf_family {
            LeafFamily::Binomial | LeafFamily::Probit => -2.0 * (
                xlog(sy, mean) + xlog((sw - sy).max(0.0), 1.0 - mean)
            ),
            LeafFamily::Poisson => 2.0 * (sy - xlog(sy, mean)),
            LeafFamily::Gamma => -2.0 * sw * mean.max(1e-12).ln(),
            LeafFamily::Tweedie => {
                let p = self.params.tweedie_p;
                let m = mean.max(1e-12);
                -2.0 * (sy * m.powf(1.0 - p) / (1.0 - p) - sw * m.powf(2.0 - p) / (2.0 - p))
            }
            LeafFamily::Tobit => 0.0,
            LeafFamily::NegativeBinomial => {
                let alpha = 0.1;
                let inv_a = 1.0 / alpha;
                2.0 * (sy - xlog(sy, mean) + (sy + sw * inv_a) * (1.0 + alpha * mean).ln())
            }
            LeafFamily::Beta => -2.0 * (
                xlog(sy, mean) + xlog((sw - sy).max(0.0), 1.0 - mean)
            ),
            LeafFamily::Gaussian | LeafFamily::Softmax | LeafFamily::Survival | LeafFamily::Heteroscedastic | LeafFamily::Aft | LeafFamily::Cure | LeafFamily::Spline | LeafFamily::Quantile | LeafFamily::Huber | LeafFamily::Expectile => {
                unreachable!("Gaussian, Softmax, Survival, Aft, Cure, Spline, Quantile, Huber, and Expectile use SSE/custom scans")
            }
        }
    }

    fn partition_gain(&self, left: &[(f64, f64)], right: &[(f64, f64)]) -> f64 {
        if matches!(self.params.gain, GainFn::Deviance)
            && self.params.leaf_family != crate::family::LeafFamily::Gaussian
        {
            let sums = |rs: &[(f64, f64)]| rs.iter().fold(
                (0.0, 0.0), |(sw, sy), &(y, w)| (sw + w, sy + w * y));
            let (wl, yl) = sums(left);
            let (wr, yr) = sums(right);
            self.constant_family_cost(wl + wr, yl + yr)
                - self.constant_family_cost(wl, yl) - self.constant_family_cost(wr, yr)
        } else {
            gain_of(&self.params.gain, left, right)
        }
    }
    /// Distributional candidates refit the two child GLMs. Unlike Gaussian
    /// least squares, their Hessians depend on the current fitted means:
    /// one moving Gram cannot represent every IRLS iteration.
    fn scan_column_family(
        &self,
        rows: &[usize],
        j: usize,
        path: &[usize],
        pre: Option<&ParentPre>,
    ) -> (Option<(f64, Split, Option<Vec<f64>>)>, ScanStats) {
        let mut st = ScanStats::default();
        let t0 = Instant::now();
        let categorical = self.col_type(j) == ColType::Categorical;
        let grid = self.grid_for(j).filter(|p| *p > 0.0);
        let mut observed: Vec<(f64, usize)> = rows.iter().filter_map(|&r| {
            self.cols[j][r].map(|v| {
                let v = if categorical { v } else {
                    grid.map(|p| { let q = 1.0 / p; (v * q).round() / q }).unwrap_or(v)
                };
                (v, r)
            })
        }).collect();
        observed.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut groups: Vec<(f64, Vec<usize>)> = Vec::new();
        for (v, r) in observed {
            match groups.last_mut() {
                Some((last, rs)) if *last == v => rs.push(r),
                _ => groups.push((v, vec![r])),
            }
        }
        if categorical {
            groups.retain(|(_, rs)| rs.iter().any(|&r| self.w[r] > 0.0));
        }
        if groups.len() < 2 {
            return (None, st);
        }
        if categorical {
            let weight = |rs: &[usize]| rs.iter().map(|&r| self.w[r]).sum::<f64>();
            let mu = self.node_target_mean(rows);
            let target_mean = |rs: &[usize]| {
                let sw: f64 = rs.iter().map(|&r| self.w[r]).sum();
                self.level_score(sw, rs.iter().map(|&r| self.w[r] * self.y[r]).sum(), mu)
            };
            match &self.params.cat_order {
                CatOrder::FrequencyDesc => groups.sort_by(|a, b| {
                    weight(&b.1).total_cmp(&weight(&a.1)).then(a.0.total_cmp(&b.0))
                }),
                CatOrder::TargetMean => groups.sort_by(|a, b| {
                    target_mean(&b.1).total_cmp(&target_mean(&a.1))
                        .then(a.0.total_cmp(&b.0))
                }),
                CatOrder::Explicit(order) => groups.sort_by(|a, b| {
                    let rank = |v| order.iter().position(|&o| o == v).unwrap_or(usize::MAX);
                    rank(a.0).cmp(&rank(b.0))
                        .then(weight(&b.1).total_cmp(&weight(&a.1))).then(a.0.total_cmp(&b.0))
                }),
            }
        }
        let ke = if categorical {
            eligible_first(&mut groups, self.params.level_floor(), |g| g.1.len())
        } else {
            groups.len()
        };
        let missing: Vec<usize> = rows.iter().copied()
            .filter(|&r| self.cols[j][r].is_none()).collect();
        let m = self.min_child(rows.len());
        let total_w: f64 = rows.iter().map(|&r| self.w[r]).sum();
        let fitted_score = matches!(self.params.gain, GainFn::Deviance | GainFn::Sse);
        let score = |rs: &[usize], leaf: &crate::node_stats::LeafModel| {
            self.fitted_family_score(rs, leaf)
        };
        let parent_score = if !fitted_score { 0.0 } else if let Some(p) = pre {
            p.parent_sse
        } else {
            score(rows, &self.make_leaf_for_scan(rows, path))
        };
        let mut left = Vec::with_capacity(rows.len());
        let mut right = Vec::with_capacity(rows.len());
        let mut ls = Vec::with_capacity(rows.len());
        let mut rs = Vec::with_capacity(rows.len());
        let mut boundary: Vec<Option<f64>> = self.cols.iter().map(|col| {
            let mut sw = 0.0;
            let mut sum = 0.0;
            for &r in rows {
                if let Some(v) = col[r] { sw += self.w[r]; sum += self.w[r] * v; }
            }
            (sw > 0.0).then(|| sum / sw)
        }).collect();
        st.group_ns = t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();
        let mut best: Option<(f64, Split, Option<Vec<f64>>)> = None;
        let k = groups.len();
        let cumulative = !categorical || !matches!(self.params.cat_search, CatSearch::SingleVsRest);
        let singles = categorical && !matches!(self.params.cat_search, CatSearch::Cumulative);
        let n_cumulative = if cumulative { ke.min(k - 1) } else { 0 };
        for ci in 0..n_cumulative + if singles { ke } else { 0 } {
            let single = ci >= n_cumulative;
            let cut = if single { ci - n_cumulative } else { ci };
            let in_left = |gi: usize| if single { gi == cut } else { gi <= cut };
            let threshold = if categorical { 0.0 } else {
                if grid.is_some() { groups[cut].0 }
                else { groups[cut].0 / 2.0 + groups[cut + 1].0 / 2.0 }
            };
            st.candidates += 1;
            let variants: &[bool] = if missing.is_empty() { &[true] } else { &[true, false] };
            for &missing_left in variants {
                left.clear();
                right.clear();
                for (gi, (_, gr)) in groups.iter().enumerate() {
                    if in_left(gi) { left.extend_from_slice(gr); }
                    else { right.extend_from_slice(gr); }
                }
                if missing_left { left.extend_from_slice(&missing); }
                else { right.extend_from_slice(&missing); }
                if left.len() < m || right.len() < m { continue; }
                let sw = |r: &[usize]| r.iter().map(|&i| self.w[i]).sum::<f64>();
                let (wl, wr) = (sw(&left), sw(&right));
                if wl < self.params.alpha * total_w || wr < self.params.alpha * total_w {
                    continue;
                }
                let mean = |r: &[usize], w: f64| {
                    r.iter().map(|&i| self.w[i] * self.y[i]).sum::<f64>() / w
                };
                if !categorical && !self.mono_ok(j, mean(&left, wl), mean(&right, wr)) {
                    continue;
                }
                let constrained = !categorical && self.params.monotone.get(j)
                    .copied().unwrap_or(0) != 0;
                let fits = (fitted_score || constrained).then(|| (
                    self.make_leaf_for_scan(&left, path),
                    self.make_leaf_for_scan(&right, path),
                ));
                if constrained {
                    boundary[j] = Some(threshold);
                    let (l, r) = fits.as_ref().unwrap();
                    if (l.predict(&boundary) - r.predict(&boundary))
                        * self.params.monotone[j] as f64 > 1e-9 { continue; }
                }
                let gain = if fitted_score {
                    let (l, r) = fits.as_ref().unwrap();
                    parent_score - score(&left, l) - score(&right, r)
                } else {
                    ls.clear();
                    rs.clear();
                    ls.extend(left.iter().map(|&i| (self.y[i], self.w[i])));
                    rs.extend(right.iter().map(|&i| (self.y[i], self.w[i])));
                    gain_of(&self.params.gain, &ls, &rs)
                };
                let gain = gain - self.params.imbalance_penalty
                    * (1.0 / left.len() as f64 + 1.0 / right.len() as f64);
                if !gain.is_finite() || gain <= self.params.min_gain { continue; }
                if best.as_ref().map(|(g, ..)| beats(gain, *g)).unwrap_or(true) {
                    let part = categorical.then(|| groups.iter().enumerate()
                        .filter(|(gi, _)| in_left(*gi)).map(|(_, g)| g.0).collect());
                    best = Some((gain, Split { col: j, threshold, missing_left,
                        gain, cat: None, sur: None, oblique: None }, part));
                }
            }
            if categorical && matches!(self.params.cat_search, CatSearch::SingleVsRest)
                && best.is_some() { break; }
        }
        st.scan_ns = t1.elapsed().as_nanos() as u64;
        (best, st)
    }

}
