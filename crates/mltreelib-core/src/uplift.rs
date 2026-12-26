//! Uplift (causal) trees: the defaults, the effect-difference split test, the leaf
//! effect with its standard error, doubly robust scores and the fit warnings (Spec 43).

use crate::criteria::GainFn;
use crate::family::LeafFamily;
use crate::gate::SplitTest;
use crate::leaf::LeafKind;
use crate::model_tree::{ModelTree, ModelTreeParams};
use crate::prune::PruneCost;
use crate::split::ColType;
use crate::stats::{chi2_sf, f_sf};

/// Default floors of a causal split: treated and control rows per child, and for a
/// 0/1 outcome events and non-events per arm per child.
pub const MIN_ARM_ROWS: usize = 20;
pub const MIN_ARM_EVENTS: usize = 5;
const FOLDS: usize = 5;
const WARN_ALPHA: f64 = 0.01;

/// What a causal fit keeps for its report and warnings.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UpliftInfo {
    /// Effect of all rows used, and its standard error.
    #[serde(with = "crate::persistence::float")]
    pub effect: f64,
    #[serde(with = "crate::persistence::float")]
    pub effect_se: f64,
    /// Sample weights differ: the standard errors are the weighted sandwich form.
    pub weighted: bool,
    /// The root was tested and stayed a leaf: `Some(false)` = no cut had enough rows.
    pub no_split: Option<bool>,
    /// Columns that treatment is related to (empty when it looks random).
    pub related: Vec<String>,
    /// Doubly robust correction: rows left out of the effect, and the limits used.
    pub dropped: Option<usize>,
    pub rows: usize,
}

/// Treated and control estimate of one set of rows.
#[derive(Clone, Copy, Debug, Default)]
pub struct Estimate {
    pub effect: f64,
    pub se: Option<f64>,
    pub df: Option<f64>,
    pub n_treated: usize,
    pub n_control: usize,
    pub w_treated: f64,
    pub w_control: f64,
    pub mean_treated: f64,
    pub mean_control: f64,
}

/// Weighted mean, its sandwich variance `sum w^2 e^2 / (sum w)^2 * m / (m - 1)` and the
/// effective rows `m = (sum w)^2 / sum w^2`. Equal weights give `s^2 / n`.
fn mean_var(values: impl Iterator<Item = (f64, f64)> + Clone) -> (usize, f64, f64, f64, f64) {
    let (mut n, mut sw, mut sw2, mut swy) = (0usize, 0.0, 0.0, 0.0);
    for (y, w) in values.clone().filter(|v| v.1 > 0.0) {
        n += 1;
        sw += w;
        sw2 += w * w;
        swy += w * y;
    }
    if n == 0 {
        return (0, 0.0, 0.0, f64::NAN, 0.0);
    }
    let mean = swy / sw;
    let m = sw * sw / sw2;
    let ss: f64 = values.filter(|v| v.1 > 0.0).map(|(y, w)| (w * (y - mean)).powi(2)).sum();
    let var = if m > 1.0 { ss / (sw * sw) * m / (m - 1.0) } else { f64::NAN };
    (n, sw, mean, var, m)
}

/// The effect of `rows`: treated minus control mean, or with `scores` the mean
/// doubly robust score of the rows kept (a NaN score leaves the row out).
pub fn estimate(
    y: &[f64],
    w: &[f64],
    treat: &[f64],
    scores: Option<&[f64]>,
    rows: &[usize],
) -> Estimate {
    let kept = |r: &&usize| scores.is_none_or(|g| !g[**r].is_nan());
    let treated = |r: usize| treat.get(r).copied().unwrap_or(0.0) > 0.0;
    let arm = |a: bool| {
        mean_var(rows.iter().filter(kept).filter(move |&&r| treated(r) == a).map(|&r| (y[r], w[r])))
    };
    let (nt, wt, mt, vt, et) = arm(true);
    let (nc, wc, mc, vc, ec) = arm(false);
    let mut out = Estimate {
        n_treated: nt,
        n_control: nc,
        w_treated: wt,
        w_control: wc,
        mean_treated: if nt > 0 { mt } else { 0.0 },
        mean_control: if nc > 0 { mc } else { 0.0 },
        ..Default::default()
    };
    let (effect, var, df) = match scores {
        Some(g) => {
            let (_, _, mean, var, m) = mean_var(rows.iter().filter(kept).map(|&r| (g[r], w[r])));
            (mean, var, m - 1.0)
        }
        None if nt > 0 && nc > 0 => {
            let var = vt + vc;
            let df = var * var / (vt * vt / (et - 1.0) + vc * vc / (ec - 1.0));
            (mt - mc, var, df)
        }
        None => (f64::NAN, f64::NAN, f64::NAN),
    };
    out.effect = if effect.is_finite() { effect } else { 0.0 };
    out.se = (effect.is_finite() && var.is_finite()).then(|| var.sqrt());
    out.df = out.se.map(|_| if df.is_finite() { df.max(1.0) } else { 1.0 });
    out
}

/// Two-sided 95% quantile of Student's t.
pub fn t95(df: f64) -> f64 {
    let df = df.clamp(1.0, 1e9) as u32;
    let (mut lo, mut hi) = (1.9, 13.0);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if f_sf(mid * mid, 1, df) > 0.05 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// z of the difference in effect between two children. `None`: a child has no
/// standard error. Exact fits (zero error) are infinitely significant when the
/// effects differ by more than rounding.
pub(crate) fn difference_z(left: &Estimate, right: &Estimate, scale: f64) -> Option<f64> {
    let (sl, sr) = (left.se?, right.se?);
    let diff = (left.effect - right.effect).abs();
    if diff <= 1e-9 * scale {
        return Some(0.0);
    }
    let se = (sl * sl + sr * sr).sqrt();
    Some(if se <= 1e-9 * scale { f64::INFINITY } else { diff / se })
}

/// What one column searched: admissible cuts (each missing direction counts), the
/// missing directions, and whether the cuts are ordered (nested).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Searched {
    pub cuts: usize,
    pub directions: usize,
    pub ordered: bool,
}

/// p-value of the chosen cut after the search: per column the smaller of Bonferroni
/// over its cuts and the Miller-Siegmund approximation (ordered cuts trimmed at
/// `eps`), then Bonferroni over columns.
pub fn search_p(z: f64, searched: &[Searched], eps: f64) -> f64 {
    if z.is_infinite() {
        return 0.0;
    }
    let raw = chi2_sf(z * z, 1.0);
    let ms = if z > 1.0 && eps > 0.0 && eps < 0.5 {
        let phi = (-z * z / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
        phi * (z - 1.0 / z) * ((1.0 - eps) / eps).powi(2).ln() + 4.0 * phi / z
    } else {
        1.0
    };
    let total: f64 = searched
        .iter()
        .filter(|s| s.cuts > 0)
        .map(|s| {
            let bonferroni = (s.cuts as f64 * raw).min(1.0);
            if s.ordered {
                bonferroni.min((ms * s.directions as f64).max(raw))
            } else {
                bonferroni
            }
        })
        .sum();
    total.min(1.0)
}

impl crate::model_tree::Grower<'_> {
    /// The effect test on the chosen split of a node.
    pub(crate) fn effect_gate(
        &self,
        rows: &[usize],
        lrows: &[usize],
        rrows: &[usize],
        prof: &crate::model_tree::NodeProfile,
    ) -> crate::gate::GateNote {
        let treat = self.treatments.unwrap_or(&[]);
        let scores = self.params.effect_scores.as_deref();
        let at = |r: &[usize]| estimate(self.y, self.w, treat, scores, r);
        let (l, r) = (at(lrows), at(rrows));
        let kept = l.n_treated + l.n_control + r.n_treated + r.n_control;
        let values: Vec<f64> =
            rows.iter().map(|&i| scores.map_or(self.y[i], |g| g[i])).filter(|v| v.is_finite()).collect();
        let n = values.len().max(1) as f64;
        let mean = values.iter().sum::<f64>() / n;
        let scale = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
        let z = difference_z(&l, &r, scale);
        let eps = self.min_child(kept) as f64 / kept.max(1) as f64;
        let p = z.map_or(1.0, |z| search_p(z, &prof.searched, eps));
        crate::gate::GateNote {
            f: z.unwrap_or(0.0),
            p,
            alpha: self.params.split_alpha,
            passed: p < self.params.split_alpha,
            test_name: "effect",
            var_p_values: Vec::new(),
        }
    }
}

impl ModelTreeParams {
    /// Set the causal defaults for every option in none of `set` (the option names
    /// the caller chose): the effect test, average leaves, no pruning and the floors
    /// per arm. Does nothing unless `gain` is causal.
    pub fn apply_causal_defaults(&mut self, set: &[&str]) {
        if !matches!(self.gain, GainFn::Causal) {
            return;
        }
        let unset = |name: &str| !set.contains(&name);
        if unset("split_test") {
            self.split_test = SplitTest::Effect;
        }
        if unset("leaf") && unset("control") && unset("leaf_control") {
            self.leaf = LeafKind::Mean;
        }
        if unset("prune") && unset("cp") && unset("cp_alpha") {
            self.prune = PruneCost::None;
        }
        if unset("min_arm_rows") {
            self.min_arm_rows = MIN_ARM_ROWS;
        }
        if unset("min_arm_events") {
            self.min_arm_events = MIN_ARM_EVENTS;
        }
    }

    /// Refuse options whose result would be arbitrary.
    pub(crate) fn check_uplift(&self) -> Result<(), String> {
        let causal = matches!(self.gain, GainFn::Causal);
        if !causal {
            if self.split_test == SplitTest::Effect {
                return Err("split_test='effect' tests a treatment effect: it needs gain='causal'".into());
            }
            if self.doubly_robust || self.propensity.is_some() {
                return Err("correction and propensity need gain='causal' and a treatment".into());
            }
            return Ok(());
        }
        if matches!(self.split_test, SplitTest::Chow | SplitTest::Mob | SplitTest::Ctree) {
            return Err(format!(
                "split_test='{}' is not currently implemented for causal trees: it does not test the \
                 difference in treatment effect. Use split_test='effect' (the default) or 'none'",
                format!("{:?}", self.split_test).to_lowercase()
            ));
        }
        if self.split_test == SplitTest::Effect {
            if self.bonferroni {
                return Err("bonferroni=True applies to split_test='chow'; 'effect' already corrects for the search".into());
            }
            if self.sporf_d >= 2 {
                return Err("oblique splits (sporf_d) are not currently implemented with split_test='effect'".into());
            }
        }
        if (self.doubly_robust || self.propensity.is_some()) && self.leaf != LeafKind::Mean {
            return Err("correction is not currently implemented for this leaf: use leaf='mean'".into());
        }
        let [lo, hi] = self.overlap_limits;
        if !((0.0..1.0).contains(&lo) && hi > lo && hi <= 1.0) {
            return Err("overlap_limits must be 0 <= low < high <= 1".into());
        }
        Ok(())
    }
}

fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..n).rev() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        order.swap(i, (rng as usize) % (i + 1));
    }
    order
}

/// Rows of column-major `cols`.
fn rows_of(cols: &[Vec<Option<f64>>], rows: &[usize]) -> Vec<Vec<Option<f64>>> {
    rows.iter().map(|&r| cols.iter().map(|c| c[r]).collect()).collect()
}

fn nuisance(
    cols: &[Vec<Option<f64>>],
    y: &[f64],
    w: &[f64],
    train: &[usize],
    test: &[usize],
    params: ModelTreeParams,
) -> Result<Vec<f64>, String> {
    let yt: Vec<Option<f64>> = train.iter().map(|&r| Some(y[r])).collect();
    let wt: Vec<f64> = train.iter().map(|&r| w[r]).collect();
    let tree = ModelTree::fit_weighted(&rows_of(cols, train), &yt, &wt, params)?;
    Ok(tree.predict(&rows_of(cols, test)))
}

fn propensity_params(dtypes: &[ColType]) -> ModelTreeParams {
    ModelTreeParams {
        max_depth: Some(0),
        leaf: LeafKind::Linear,
        leaf_family: LeafFamily::Binomial,
        dtypes: dtypes.to_vec(),
        ..Default::default()
    }
}

/// Doubly robust score of every row, from models fitted on the other folds (seeded,
/// stratified by arm). NaN marks a row outside the overlap limits.
pub(crate) fn scores(
    cols: &[Vec<Option<f64>>],
    y: &[f64],
    w: &[f64],
    treat: &[f64],
    params: &ModelTreeParams,
) -> Result<Vec<f64>, String> {
    let n = y.len();
    let mut fold = vec![0usize; n];
    let mut seen = [0usize; 2];
    for r in shuffled(n, params.seed) {
        let a = usize::from(treat[r] > 0.0);
        fold[r] = seen[a] % FOLDS;
        seen[a] += 1;
    }
    if seen[0] < 2 * FOLDS || seen[1] < 2 * FOLDS {
        return Err(format!("the correction needs at least {} treated and control rows", 2 * FOLDS));
    }
    let outcome = ModelTreeParams { max_depth: Some(3), dtypes: params.dtypes.clone(), ..Default::default() };
    let binary: Vec<f64> = treat.iter().map(|&t| f64::from(t > 0.0)).collect();
    let mut out = vec![f64::NAN; n];
    for k in 0..FOLDS {
        let (test, train): (Vec<usize>, Vec<usize>) = (0..n).partition(|&r| fold[r] == k);
        let e = match &params.propensity {
            Some(p) => test.iter().map(|&r| p[r]).collect(),
            None => nuisance(cols, &binary, w, &train, &test, propensity_params(&params.dtypes))?,
        };
        let arm = |a: bool| {
            let part: Vec<usize> = train.iter().copied().filter(|&r| (treat[r] > 0.0) == a).collect();
            nuisance(cols, y, w, &part, &test, outcome.clone())
        };
        let (mu1, mu0) = (arm(true)?, arm(false)?);
        let [lo, hi] = params.overlap_limits;
        for (i, &r) in test.iter().enumerate() {
            let p = e[i];
            if !(p >= lo && p <= hi && p > 0.0 && p < 1.0) {
                continue;
            }
            let residual = if treat[r] > 0.0 { (y[r] - mu1[i]) / p } else { -(y[r] - mu0[i]) / (1.0 - p) };
            out[r] = mu1[i] - mu0[i] + residual;
        }
    }
    if out.iter().all(|v| v.is_nan()) {
        return Err("no row has a treatment probability inside overlap_limits".into());
    }
    Ok(out)
}

/// Best cut of one column against treatment itself: the p-value after the search
/// (numeric cuts and missing-or-not), or Pearson's test over the levels.
fn column_p(col: &[Option<f64>], treat: &[f64], categorical: bool) -> f64 {
    let n = col.len();
    let share = treat.iter().filter(|&&t| t > 0.0).count() as f64 / n as f64;
    let var = share * (1.0 - share);
    let floor = MIN_ARM_ROWS.max((0.02 * n as f64).ceil() as usize);
    let mut pairs: Vec<(f64, f64)> = col
        .iter()
        .zip(treat)
        .filter_map(|(v, &t)| v.map(|v| (v, f64::from(t > 0.0))))
        .collect();
    let missing = n - pairs.len();
    let mut p = 1.0f64;
    let gap = |a: f64, na: usize, b: f64, nb: usize| {
        (a / na as f64 - b / nb as f64).abs() / (var * (1.0 / na as f64 + 1.0 / nb as f64)).sqrt()
    };
    let treated_missing = col.iter().zip(treat).filter(|(v, t)| v.is_none() && **t > 0.0).count() as f64;
    let treated: f64 = pairs.iter().map(|x| x.1).sum();
    if missing >= floor && pairs.len() >= floor {
        p = p.min(chi2_sf(gap(treated_missing, missing, treated, pairs.len()).powi(2), 1.0));
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    if categorical {
        let (mut stat, mut levels, mut start) = (0.0, 0usize, 0usize);
        for i in 1..=pairs.len() {
            if i == pairs.len() || pairs[i].0 != pairs[start].0 {
                let k = (i - start) as f64;
                let t: f64 = pairs[start..i].iter().map(|x| x.1).sum();
                stat += (t - k * treated / pairs.len() as f64).powi(2) / (k * var);
                levels += 1;
                start = i;
            }
        }
        if levels > 1 {
            p = p.min(chi2_sf(stat, (levels - 1) as f64));
        }
        return p;
    }
    let (mut left, mut cuts, mut best) = (0.0, 0usize, 0.0f64);
    let total = pairs.len();
    for i in 0..total.saturating_sub(1) {
        left += pairs[i].1;
        if pairs[i].0 == pairs[i + 1].0 || i + 1 < floor || total - i - 1 < floor {
            continue;
        }
        cuts += 1;
        best = best.max(gap(left, i + 1, treated - left, total - i - 1));
    }
    if cuts > 0 {
        let searched = [Searched { cuts, directions: 1, ordered: true }];
        p = p.min(search_p(best, &searched, floor as f64 / total as f64));
    }
    p
}

/// Columns that treatment is related to: a logistic model of treatment on all
/// columns (likelihood ratio test) or a cut of one column (Bonferroni over the
/// columns), each at level 0.01. Sample weights are not used: the question is who
/// got treated among these rows, and unequal weights would inflate the tests.
pub(crate) fn related_columns(
    cols: &[Vec<Option<f64>>],
    names: &[String],
    treat: &[f64],
    dtypes: &[ColType],
) -> Vec<String> {
    let n = treat.len();
    let w = &vec![1.0; n];
    let treated = treat.iter().filter(|&&t| t > 0.0).count();
    if treated < MIN_ARM_ROWS || n - treated < MIN_ARM_ROWS {
        return Vec::new();
    }
    let each: Vec<f64> = cols
        .iter()
        .enumerate()
        .map(|(j, c)| column_p(c, treat, dtypes.get(j) == Some(&ColType::Categorical)))
        .collect();
    let mut order: Vec<usize> = (0..cols.len()).collect();
    order.sort_by(|&a, &b| each[a].total_cmp(&each[b]).then(a.cmp(&b)));
    let all: Vec<usize> = (0..n).collect();
    let binary: Vec<f64> = treat.iter().map(|&t| f64::from(t > 0.0)).collect();
    let joint = || -> Option<f64> {
        let yt: Vec<Option<f64>> = binary.iter().map(|&v| Some(v)).collect();
        let x = rows_of(cols, &all);
        let tree = ModelTree::fit_weighted(&x, &yt, w, propensity_params(dtypes)).ok()?;
        let fitted = tree.predict(&x);
        let terms = tree.leaf_entries().first()?.0.linear.as_ref().map(|m| m.coef.len() + m.na_coef.iter().filter(|c| **c != 0.0).count())?;
        let share = binary.iter().sum::<f64>() / n as f64;
        let ll = |p: f64, t: f64| {
            let p = p.clamp(1e-12, 1.0 - 1e-12);
            t * p.ln() + (1.0 - t) * (1.0 - p).ln()
        };
        let lr: f64 = (0..n).map(|r| 2.0 * (ll(fitted[r], binary[r]) - ll(share, binary[r]))).sum();
        (terms > 0 && lr > 0.0).then(|| chi2_sf(lr, terms as f64))
    };
    let level = WARN_ALPHA / cols.len().max(1) as f64;
    let single = order.iter().any(|&j| each[j] < level);
    if !single && joint().is_none_or(|p| p >= WARN_ALPHA) {
        return Vec::new();
    }
    let shown = order.iter().take_while(|&&j| each[j] < level).count().clamp(1, 3);
    order[..shown].iter().map(|&j| names[j].clone()).collect()
}

/// What a fitted causal tree reports besides its leaves.
pub(crate) fn describe(
    tree: &ModelTree,
    cols: &[Vec<Option<f64>>],
    y: &[f64],
    w: &[f64],
) -> Option<UpliftInfo> {
    let params = &tree.params;
    let treat = params.treatments.as_deref().filter(|_| matches!(params.gain, GainFn::Causal))?;
    let scores = params.effect_scores.as_deref();
    let all: Vec<usize> = (0..y.len()).collect();
    let e = estimate(y, w, treat, scores, &all);
    let searched = params.max_depth != Some(0) && params.split_test == SplitTest::Effect;
    let no_split = (searched && tree.n_leaves() == 1)
        .then(|| tree.profiles.iter().any(|p| p.gate.is_some()));
    // With the correction on, the advice to turn it on has nothing left to say.
    let related = if scores.is_some() {
        Vec::new()
    } else {
        related_columns(cols, &tree.col_names, treat, &params.dtypes)
    };
    Some(UpliftInfo {
        effect: e.effect,
        effect_se: e.se.unwrap_or(f64::NAN),
        weighted: w.iter().any(|&v| v != w[0]),
        no_split,
        related,
        dropped: scores.map(|g| g.iter().filter(|v| v.is_nan()).count()),
        rows: y.len(),
    })
}

/// The warnings of a causal fit, one per kind.
pub fn uplift_warnings(tree: &ModelTree) -> Vec<String> {
    let Some(info) = &tree.uplift else { return Vec::new() };
    let mut out = Vec::new();
    let mut few = Vec::new();
    for (leaf, _, id, _) in tree.leaf_entries() {
        let Some(c) = &leaf.causal else { continue };
        if c.n_treated < MIN_ARM_ROWS || c.n_control < MIN_ARM_ROWS || c.few_events {
            few.push(format!("leaf {id}: {} treated, {} control", c.n_treated, c.n_control));
        }
    }
    if !few.is_empty() {
        let more = few.len().saturating_sub(5);
        few.truncate(5);
        let tail = if more > 0 { format!(" and {more} more") } else { String::new() };
        out.push(format!(
            "too few rows to trust the effect (fewer than {MIN_ARM_ROWS} treated or control, or than {MIN_ARM_EVENTS} events or non-events in an arm): {}{tail}",
            few.join("; ")
        ));
    }
    if !info.related.is_empty() {
        out.push(format!(
            "treatment is related to {}: the effects can be biased. If these columns explain who was treated, \
             fit with correction='doubly_robust' or pass propensity= to fit",
            info.related.join(", ")
        ));
    }
    if let Some(tested) = info.no_split {
        let why = if tested {
            "no reliable difference in effect was found".to_string()
        } else {
            "no split had enough treated and control rows on both sides to be tested".to_string()
        };
        let se = if info.effect_se.is_finite() { format!(" (standard error {:.4})", info.effect_se) } else { String::new() };
        out.push(format!("{why}; the tree is one leaf. Overall effect {:.4}{se}", info.effect));
    }
    if let Some(dropped) = info.dropped.filter(|&d| d > 0) {
        let [lo, hi] = tree.params.overlap_limits;
        out.push(format!(
            "{dropped} of {} rows have a treatment probability outside [{lo}, {hi}] and are left out of the effect \
             estimate; the effect describes the remaining rows",
            info.rows
        ));
    }
    out
}
