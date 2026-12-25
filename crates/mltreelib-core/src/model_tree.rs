//! Model tree skeleton: the tree's vocabulary (params, splits, node
//! profiles) and the growth walk. The machinery is modules by its function
//! in the tree: [`crate::criteria`] (split quality), [`crate::split`] (the
//! candidate scan), [`crate::leaf`] (leaf models), [`crate::prune`] (cost
//! pruning), [`crate::gate`] (significance stopping), [`crate::text_print`]
//! (rendering). Node models and numerics live in [`crate::node_stats`];
//! column screening lives in [`crate::preselect`]. Every function does one
//! job.
//!
//! Split scanning follows the reference loop shapes:
//! - mean leaves: rpart's running-sum scan (`rpart/src/anova.c`) — O(1) per
//!   value, split only where the value changes;
//! - linear leaves: LightGBM's grouped accumulators
//!   (`src/treelearner/feature_histogram.cpp`) over per-value Gram groups
//!   — with the per-candidate solves of that reference
//!   (`src/treelearner/linear_tree_learner.cpp`) replaced by maintained
//!   Cholesky factors: rows crossing the cut fold into the factors one
//!   rank-1 step at a time and candidates are scored by triangular solves
//!   (issue #7). Groups wider than ~dim/3 rows drop the factors instead —
//!   a re-factor is cheaper than the fold — and any solve without a live
//!   factor is exactly the historical solve.
//! - Everything is row-weighted; missing values are scored in both default
//!   directions (LightGBM's `default_left` shape) and the gain picks.
//!
//! The column scan is rayon-parallel above a work threshold (Level-1
//! parallelism) with a **deterministic** tie-break: first-found wins
//! (lowest column index, then lowest threshold), independent of thread
//! completion order.

use std::time::Instant;

use crate::criteria::GainFn;
use crate::family::LeafFamily;
use crate::gate::{GateNote, SplitTest};
use crate::datacheck::{Checked, DataRecord};
use crate::extrapolation::column_ranges;
use crate::leaf::{fit_leaf_model, LeafCols, LeafKind};
pub use crate::leaf::{LeafControl, LeafNaPolicy, LeafSolver};
use crate::node_stats::{FrameStats, LeafModel};
use crate::preselect;
use crate::prune::PruneCost;
use crate::split::{CatOrder, CatSearch, ColType};

pub use crate::node_stats::{LeafModel as NodeModel, LeafStats as NodeStats, LinearModel};
pub use crate::split::SplitEval;

fn default_max_bins() -> usize {
    256
}

fn default_min_bin_rows() -> usize {
    1
}

fn default_tau() -> f64 {
    0.5
}

fn default_huber_delta() -> f64 {
    1.345
}

fn default_true() -> bool {
    true
}

fn default_expectile_tau() -> f64 {
    0.5
}

/// Target handling policy selected at the model boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ModelTask {
    /// Infer the task from the target representation.
    #[default]
    Auto,
    /// Fit a numeric regression target.
    Regression,
    /// Encode nominal labels and fit binomial or softmax leaves.
    Classification,
}

/// Final leaves only: a linear model the solver could not finish is dropped,
/// so the leaf predicts its constant, and every constant leaf says why.
fn is_zero(v: &usize) -> bool {
    *v == 0
}

fn default_overlap() -> [f64; 2] {
    [0.05, 0.95]
}

fn is_default_overlap(v: &[f64; 2]) -> bool {
    *v == default_overlap()
}

fn settle_constant_leaves(nodes: &mut [Node], params: &ModelTreeParams) {
    use crate::node_stats::ConstantReason;
    use crate::leaf::LeafSolverDiagnostic as Diagnostic;
    use LeafFamily as F;
    let linear_family = matches!(
        params.leaf_family,
        F::Gaussian | F::Binomial | F::Probit | F::Poisson | F::Gamma | F::Tweedie | F::Tobit
            | F::Quantile | F::Huber | F::Expectile | F::NegativeBinomial | F::Beta
    );
    if params.leaf != LeafKind::Linear || !linear_family {
        return;
    }
    for leaf in nodes.iter_mut().filter_map(|n| n.leaf.as_mut()) {
        let broken = leaf.linear.as_ref().is_some_and(|m| {
            !m.intercept.is_finite() || m.coef.iter().chain(&m.na_coef).any(|c| !c.is_finite())
        });
        if broken {
            leaf.linear = None;
            leaf.center = leaf.center.filter(|c| c.is_finite()).or(Some(leaf.stats.mean));
        }
        if leaf.linear.is_none() && leaf.constant_reason.is_none() {
            leaf.constant_reason = Some(match &leaf.solver_used {
                Diagnostic::Failed { reason, .. } | Diagnostic::Rejected { reason, .. } => {
                    ConstantReason::SolverFailed(reason.clone())
                }
                _ if leaf.stats.std == 0.0 => ConstantReason::OneValue,
                _ => ConstantReason::SolverFailed("no linear model was returned".into()),
            });
        }
    }
}

/// Strength and class shares where softmax leaves are smoothed, from the rows
/// that estimate the leaves. Classifier leaves are not.
fn class_smoother(params: &ModelTreeParams, y: &[f64], w: &[f64], rows: &[usize]) -> Option<(f64, Vec<f64>)> {
    let classes = params.n_classes.unwrap_or(0);
    if params.leaf_family != LeafFamily::Softmax || matches!(params.leaf, LeafKind::Classifier(_)) {
        return None;
    }
    let m = params.class_smooth.unwrap_or(if classes >= 3 { 1.0 } else { 0.0 });
    let mut shares = vec![0.0; classes];
    for &r in rows {
        if let Some(share) = shares.get_mut(y[r] as usize) {
            *share += w[r];
        }
    }
    let total: f64 = shares.iter().sum();
    if m == 0.0 || total <= 0.0 {
        return None;
    }
    shares.iter_mut().for_each(|share| *share /= total);
    Some((m, shares))
}

fn smooth_leaf(leaf: &mut LeafModel, smoother: &Option<(f64, Vec<f64>)>, w: &[f64], rows: &[usize]) {
    if let Some((m, shares)) = smoother {
        leaf.smooth_classes(rows.iter().map(|&r| w[r]).sum(), *m, shares);
    }
}

/// One message for a fit: how many leaves predict a constant instead of their
/// model, and why. Leaf ids are listed for a single tree.
pub fn constant_leaf_warning(trees: &[&ModelTree]) -> Option<String> {
    let (mut total, mut ids, mut groups) = (0usize, Vec::new(), Vec::<(String, usize)>::new());
    for tree in trees {
        for (leaf, _, id, _) in tree.leaf_entries() {
            total += 1;
            let Some(reason) = leaf.constant_reason() else { continue };
            ids.push(id);
            let group = reason.group();
            match groups.iter_mut().find(|g| g.0 == group) {
                Some(g) => g.1 += 1,
                None => groups.push((group, 1)),
            }
        }
    }
    if ids.is_empty() {
        return None;
    }
    let (instead, model) = match trees[0].params.leaf {
        LeafKind::Mars => ("their mean", "a MARS model".to_string()),
        LeafKind::Knn => ("their mean", "a k-NN model".to_string()),
        LeafKind::Classifier(kind) => ("class frequencies", format!("a {} model", kind.name())),
        _ if trees[0].params.leaf_family == LeafFamily::Aft => ("their Kaplan-Meier curve", "an AFT model".to_string()),
        _ => ("their mean", "a linear model".to_string()),
    };
    let counts: Vec<String> = groups.iter().map(|(g, n)| format!("{n} {g}")).collect();
    let mut message = format!(
        "{} of {total} leaves predict {instead} instead of {model}: {}",
        ids.len(),
        counts.join(", ")
    );
    if let [_] = trees {
        const SHOWN: usize = 10;
        let mut shown = ids.iter().take(SHOWN).map(ToString::to_string).collect::<Vec<_>>().join(", ");
        if ids.len() > SHOWN {
            shown.push_str(&format!(" and {} more", ids.len() - SHOWN));
        }
        message.push_str(&format!(" (leaves {shown})"));
    } else {
        message.push_str(&format!(" (across {} trees)", trees.len()));
    }
    Some(message)
}

/// A class label that can round-trip through the Python binding and model JSON.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ClassValue {
    String(String),
    Integer(i64),
    Boolean(bool),
    Float(#[serde(with = "crate::persistence::float")] f64),
}

/// Growth and leaf parameters.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ModelTreeParams {
    /// Target handling policy. The Python boundary performs representation-aware encoding.
    #[serde(default)]
    pub task: ModelTask,
    /// Maximum tree depth (0 = a single leaf).
    pub max_depth: Option<usize>,
    /// Minimum rows per child side at a split (and per leaf).
    pub min_rows: usize,
    /// Minimum SSE reduction a split must achieve (noise floor as much as a
    /// tuning knob).
    #[serde(with = "crate::persistence::float")]
    pub min_gain: f64,
    /// Leaf column policy.
    pub leaf_cols: LeafCols,
    /// Leaf model kind.
    pub leaf: LeafKind,
    /// Distribution fitted by each leaf; Gaussian preserves least squares.
    /// Binomial (logit) and Poisson (log) support mean and linear shapes.
    pub leaf_family: LeafFamily,
    /// Leaf model optimization solver: Auto (default), Irls, Lbfgs, or Ccd.
    pub leaf_solver: LeafSolver,
    /// Ridge penalty on leaf coefficients (intercept unpenalized).
    #[serde(with = "crate::persistence::float")]
    pub l2: f64,
    /// Lasso penalty on leaf coefficients (intercept unpenalized). With
    /// `l2` this is the elastic net. 0 = off.
    #[serde(with = "crate::persistence::float")]
    pub l1: f64,
    /// Per-column monotone direction for tree splits: -1 / 0 / +1. A split on
    /// a constrained column must order children's target means accordingly.
    pub tree_monotone: Vec<i8>,
    /// Per-column monotone direction for leaf linear coefficients: -1 / 0 / +1.
    pub leaf_monotone: Vec<i8>,
    /// Legacy combined monotone direction (defaults both tree_monotone and leaf_monotone).
    pub monotone: Vec<i8>,
    /// Interaction groups: features that may interact with each other
    /// (LightGBM-style). Empty = unconstrained. Groups are disjoint; a
    /// path may only use columns from one group.
    pub interaction_groups: Vec<Vec<usize>>,
    /// Per-column importance / priority weights for the split search:
    /// candidate split gains on column j are multiplied by `col_weights[j]`.
    /// Also weights column selection during random `col_sample`. None = uniform 1.0.
    #[serde(with = "crate::persistence::float")]
    pub col_weights: Option<Vec<f64>>,
    /// Pre-selection: keep only columns whose winnowing-style relevance
    /// (|weighted correlation with y|) reaches this value. `None` = off.
    /// Dropped columns cannot split or enter leaves.
    #[serde(with = "crate::persistence::float")]
    pub min_relevance: Option<f64>,
    /// Per-column type for the split search (indexed like `x`'s columns).
    /// Empty = all numeric. Categorical columns contribute level-partition
    /// candidates instead of thresholds — no encoding on the growth path.
    pub dtypes: Vec<ColType>,
    /// Split-quality criterion (higher gain = better split).
    pub gain: GainFn,
    /// Candidate-threshold grid for numeric columns: values are rounded to
    /// this grid before the scan (0.1 = loop over tenths), thresholds are
    /// grid values. `None` = exact unique-value scan. Prediction always
    /// compares raw values.
    #[serde(with = "crate::persistence::float")]
    pub split_precision: Option<f64>,
    /// Order categorical levels are visited in.
    pub cat_order: CatOrder,
    /// Which candidate partitions categorical columns contribute.
    pub cat_search: CatSearch,
    /// Rows a level needs in the node to be eligible for the left side; the
    /// others go right. `None` = 10 under `CatOrder::TargetMean`, else off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_level_rows: Option<usize>,
    /// `CatOrder::TargetMean` orders levels by `(sum_y + m * node_mean) / (n + m)`.
    /// Absent in older snapshots, which did not smooth.
    #[serde(default, with = "crate::persistence::float")]
    pub cat_smooth: f64,
    /// Keep each leaf's t-digest (see `ModelTree::quantile` — any tau
    /// post-fit). `false` drops the digest after fit (leaner leaves);
    /// quantile queries then return NaN.
    pub leaf_digest: bool,
    /// Training log verbosity: 0 = silent, 1 = per depth level, 2 = per
    /// node. Populates `Tree::trace` (candidate counts, dtype search,
    /// precision grid, gain taken, timings).
    pub verbose: u8,
    /// Minimum child weight fraction of the node's total weight (grf's
    /// `alpha`): a split's children must each carry at least this share.
    /// 0.0 = off (the `min_rows` count gate alone).
    #[serde(with = "crate::persistence::float")]
    pub alpha: f64,
    /// grf-style imbalance penalty subtracted from the gain:
    /// `imbalance_penalty * (1/n_left + 1/n_right)`. 0.0 = off.
    #[serde(with = "crate::persistence::float")]
    pub imbalance_penalty: f64,
    /// Per-node random column subset (random-forest spirit): fraction of
    /// the active columns considered at each node's scan. `None` = all.
    #[serde(with = "crate::persistence::float")]
    pub col_sample: Option<f64>,
    /// Seed for the per-node column subset (deterministic given the seed).
    pub seed: u64,
    /// Optional post-growth pruning cost (MDL/BIC).
    pub prune: PruneCost,
    /// Split significance gate (statistical stopping) — see [`SplitTest`].
    pub split_test: SplitTest,
    /// Causal trees: fewest treated and fewest control rows in a child (0 = one).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub min_arm_rows: usize,
    /// Causal trees, 0/1 outcome: fewest events and non-events per arm in a child.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub min_arm_events: usize,
    /// Causal trees: correct the effect for treatment that was not random
    /// (cross-fitted doubly robust scores).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub doubly_robust: bool,
    /// Known treatment probability per row; implies the correction.
    #[serde(skip)]
    pub propensity: Option<Vec<f64>>,
    /// Treatment probabilities outside these limits are left out of the effect.
    #[serde(default = "default_overlap", skip_serializing_if = "is_default_overlap")]
    pub overlap_limits: [f64; 2],
    /// Doubly robust score per training row (NaN = outside the limits).
    #[serde(skip)]
    pub effect_scores: Option<Vec<f64>>,
    /// The larger value of a two-valued outcome (causal event floor).
    #[serde(skip)]
    pub effect_event: Option<f64>,
    /// Significance level for `split_test` (right-tail p threshold).
    #[serde(with = "crate::persistence::float")]
    pub split_alpha: f64,
    /// Bonferroni correction: divide `split_alpha` by the number of
    /// candidate splits evaluated at the node (selection multiplicity —
    /// the best-of-many is biased without it).
    pub bonferroni: bool,
    /// Columns eligible for the split search (original indices). `None` =
    /// every pre-selected column. Restricts *splitting only* — leaves still
    /// see all active columns unless `leaf_cols` restricts them.
    pub split_cols: Option<Vec<usize>>,
    /// Honesty (grf's sample-splitting fairness): a seeded partition of the
    /// rows — structure rows drive the split search, gate and pruning;
    /// estimation rows fit the leaf models. Leaf estimates are then honest
    /// (independent of the structure that selected the split). Off by
    /// default. A node whose estimation rows fall under `min_rows` falls
    /// back to its structure rows (training log notes it).
    pub honesty: bool,
    /// Share of rows assigned to the *structure* sample under `honesty`
    /// (grf's `honesty.fraction`).
    #[serde(with = "crate::persistence::float")]
    pub honesty_fraction: f64,
    /// NA surrogate splits (rpart's `maxsurrogate`): store up to this many
    /// backup splits per node that mimic the primary partition, to route
    /// prediction rows missing the split column. 0 = off (the per-split
    /// `missing_left` alone).
    pub maxsurrogate: usize,
    /// Cost-complexity penalty per leaf (`prune="cp"`; rpart `cp` / sklearn
    /// `ccp_alpha` semantics): a subtree collapses into its parent leaf
    /// when the children's deviance reduction does not earn `cp_alpha`.
    #[serde(with = "crate::persistence::float")]
    pub cp_alpha: f64,
    /// Scale-free cost-complexity (`prune="cp"`, rpart `cp`): when set,
    /// the per-leaf penalty is `cp` times the root node's cost (its
    /// weighted SSE, or its deviance for a non-Gaussian family), so the
    /// same value means the same pruning strength whatever the units of
    /// the target. Overrides `cp_alpha`. `None` keeps the absolute `cp_alpha`.
    #[serde(default, with = "crate::persistence::float")]
    pub cp: Option<f64>,
    /// Leaf cap (sklearn `max_leaf_nodes` / LightGBM `num_leaves`): stop
    /// splitting once this many leaves exist (depth-first budget, exact
    /// bound). `None` = unlimited (bounded by `max_depth` when set).
    pub max_leaf_nodes: Option<usize>,
    /// ctree trio — minimum rows for a node to attempt a split
    /// (`minsplit`); `None` falls back to `min_rows`.
    pub minsplit: Option<usize>,
    /// ctree trio — minimum rows per leaf (`minbucket`); `None` falls back
    /// to `min_rows`.
    pub minbucket: Option<usize>,
    /// ctree trio — minimum weight fraction of the node per leaf
    /// (`minprob`). 0.0 = off.
    #[serde(with = "crate::persistence::float")]
    pub minprob: f64,
    /// Exclusive feature bundling (LightGBM EFB): before the scan, bundle
    /// mutually-exclusive zero-heavy numeric columns into one (disjoint
    /// value ranges) to cut the scan's column count. `false` = off.
    /// Preselection strategy family (`winnow` / `efb` / `winnowefb` /
    /// `boruta`) — see [`crate::preselect::Preselect`]. The winnow
    /// threshold is `min_relevance`.
    pub preselect: crate::preselect::Preselect,
    /// Purity gate: a node whose weighted target variation is at
    /// most this stays a leaf (its signal is exhausted). `None` = off.
    #[serde(with = "crate::persistence::float")]
    pub purity_gate: Option<f64>,
    /// Metric evaluated by the purity gate: "sd" (weighted standard deviation)
    /// or "cv" (coefficient of variation: w_sd / |w_mean|).
    pub purity_gate_metric: PurityMetric,
    /// Tail quantile threshold for extrema protection (e.g. 0.05). If set,
    /// nodes containing targets in the lower (<= tau) or upper (>= 1 - tau)
    /// quantiles bypass the purity gate so extrema are always trained.
    #[serde(with = "crate::persistence::float")]
    pub tail_quantile: Option<f64>,
    /// Power parameter for Tweedie deviance (default 1.5, with 1 < p < 2).
    #[serde(with = "crate::persistence::float")]
    pub tweedie_p: f64,
    /// Censoring threshold for Tobit response (default 0.0).
    #[serde(with = "crate::persistence::float")]
    pub tobit_threshold: f64,
    /// Split evaluation strategy (fast scalar variance reduction vs exhaustive linear scan).
    pub split_eval: SplitEval,
    /// Upfront pre-sorting of numeric columns. Default `false` (in-place cache-local PDQsort in SplitScratch).
    pub presort: bool,
    /// Optional event indicators for survival outcome pairs (T, E).
    #[serde(with = "crate::persistence::float")]
    pub events: Option<Vec<f64>>,
    /// Optional treatment indicators (1=treated, 0=control) for causal outcome pairs (Y, W/T).
    #[serde(with = "crate::persistence::float")]
    pub treatments: Option<Vec<f64>>,
    /// Whether group columns are eligible for tree building (default true). If false, group columns are dropped.
    pub train_groups: bool,
    /// Whether row ID columns are eligible for tree building (default false). If false, ID columns are dropped.
    pub train_ids: bool,
    /// Number of distinct classes for softmax targets.
    pub n_classes: Option<usize>,
    /// Maximum number of distinct integer classes supported by fast histogram binning (default 256).
    pub max_classes: usize,
    /// Maximum number of histogram bins per numeric feature for binned split evaluation (default 256).
    #[serde(default = "default_max_bins")]
    pub max_bins: usize,
    /// Minimum observations per quantile bin for continuous features (default 1).
    #[serde(default = "default_min_bin_rows")]
    pub min_bin_rows: usize,
    /// Target quantile tau in (0, 1) for quantile leaves and models (default 0.5).
    #[serde(default = "default_tau")]
    pub tau: f64,
    /// Huber tuning constant delta > 0 for Huber regression leaves (default 1.345).
    #[serde(default = "default_huber_delta")]
    pub huber_delta: f64,
    /// Target expectile tau in (0, 1) for expectile regression leaves (default 0.5).
    #[serde(default = "default_expectile_tau")]
    pub expectile_tau: f64,
    /// Enforce non-negative coefficients (slopes >= 0) via Lawson-Hanson NNLS (default false).
    #[serde(default)]
    pub non_negative: bool,
    /// Enforce non-negative intercept in addition to slopes in NNLS (default false).
    #[serde(default)]
    pub non_negative_intercept: bool,
    /// Fixed negative binomial dispersion parameter alpha >= 0 (None = estimate from data).
    #[serde(default)]
    pub nb_alpha: Option<f64>,
    /// Fixed beta regression precision parameter phi > 0 (None = estimate from data).
    #[serde(default)]
    pub beta_phi: Option<f64>,
    /// Maximum degree of interaction for MARS leaves (default 1).
    pub mars_degree: usize,
    /// Maximum number of terms for MARS leaves (default 10).
    pub mars_terms: usize,
    /// GCV penalty for MARS leaves (default 2.0).
    #[serde(with = "crate::persistence::float")]
    pub mars_penalty: f64,
    /// Number of nearest neighbors to query at leaf KNN inference (default 5).
    pub knn_k: usize,
    /// Secondary neighborhood size for precomputing neighbor reliability / compactness (default 5).
    pub knn_k_validity: usize,
    /// KNN weighting variant: Uniform, Distance, Exponential, Dual, Double (DW-KNN).
    pub knn_variant: crate::knn::KnnVariant,
    /// Distance metric for leaf KNN (Euclidean, Manhattan, Chebyshev, Gower, etc.).
    pub knn_metric: crate::knn::DistanceMetric,
    /// Decay scale gamma for exponential / double weighting (None => auto-scale by median distance).
    #[serde(with = "crate::persistence::float")]
    pub knn_gamma: Option<f64>,
    /// Power parameter p for inverse distance / Minkowski metric (default 2.0).
    #[serde(with = "crate::persistence::float")]
    pub knn_p: f64,
    /// Adaptive hierarchical leaf shrinkage penalty lambda (default 0.0 = off).
    /// Shrinks leaf models toward their parent node: beta_shrunk = beta_parent + (N / (N + lambda)) * (beta_leaf - beta_parent).
    #[serde(with = "crate::persistence::float")]
    pub shrinkage: f64,
    /// Missing value strategy at leaf level: DropFallback (default), ImputeLocal, or Indicator.
    pub leaf_na_policy: LeafNaPolicy,
    /// Pull of softmax leaf probabilities toward the training class shares;
    /// `None` is 1 for three or more classes, 0 turns it off.
    #[serde(default)]
    pub class_smooth: Option<f64>,
    /// How linear, MARS and k-NN leaves encode categorical columns.
    #[serde(default)]
    pub leaf_encoding: crate::leaf_encoding::LeafEncoding,
    /// What a prediction does with a value that does not fit its leaf.
    #[serde(default)]
    pub data_check: crate::datacheck::DataCheck,
    /// Distance from the leaf median, in scales, beyond which a value is reported.
    #[serde(default = "crate::datacheck::default_check_k", with = "crate::persistence::float")]
    pub data_check_k: f64,
    /// Hold a leaf model's inputs within this many scales of the leaf median (None = off).
    #[serde(default, with = "crate::persistence::float")]
    pub input_limit: Option<f64>,
    /// Settings of the classifier leaves.
    #[serde(default)]
    pub classifier: crate::leaf_classical::ClassifierParams,
    /// Optional multi-dimensional vector targets Y in R^D (e.g. embeddings,
    /// distributions, multi-output regression).
    #[serde(with = "crate::persistence::float")]
    pub target_vectors: Option<Vec<Vec<f64>>>,
    /// Penalty for demographic parity disparity across protected attribute (default 0.0 = off).
    #[serde(with = "crate::persistence::float")]
    pub fairness_penalty: f64,
    /// Column index of the protected attribute for fairness constraints (None = off).
    pub protected_col: Option<usize>,
    /// Fairness metric to penalize: DemographicParity (default) or EqualizedOdds.
    pub fairness_metric: FairnessMetric,
    /// SPORF: number of features to combine in sparse oblique projections (Tomita et al. 2020).
    /// 0 = off (standard axis-aligned splits); 2 or 3 = sparse random combinations.
    pub sporf_d: usize,
    /// SPORF: number of random linear projection hyperplanes to evaluate per node. Default 10.
    pub sporf_projections: usize,
    /// Extremely Randomized Trees (Geurts et al. 2006): evaluate a single uniform random cutpoint per feature.
    pub extratrees: bool,
    /// EBM FAST: prioritize or screen bivariate interaction pairs (Lou et al. 2013).
    pub ebm_fast: bool,
    /// AFT parametric distribution (Weibull, LogNormal, LogLogistic).
    pub aft_dist: crate::node_stats::AftDist,
    /// Cure fraction for mixture cure rate leaves.
    #[serde(with = "crate::persistence::float")]
    pub cure_fraction: Option<f64>,
    /// Number of interior spline knots for Royston-Parmar leaves (default 3).
    pub spline_knots: usize,
    /// Coefficient group definitions for Group Lasso and Sparse-Group Lasso leaves.
    pub groups: Option<Vec<crate::solver::groups::GroupSpec>>,
    /// Group L2 penalty multiplier for Group Lasso and Sparse-Group Lasso (default 0.0).
    #[serde(with = "crate::persistence::float")]
    pub group_l2: f64,
    /// Standardize linear leaf columns internally (see `LeafControl::standardize`).
    #[serde(default = "default_true")]
    pub standardize: bool,
}

/// Fairness criterion evaluated when fairness_penalty > 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FairnessMetric {
    /// Demographic Parity: equalizes acceptance/routing rate across groups |P(L|S=1) - P(L|S=0)|.
    #[default]
    DemographicParity,
    /// Equalized Odds: equalizes True Positive Rate and False Positive Rate across groups: 0.5*(|TPR_1 - TPR_0| + |FPR_1 - FPR_0|).
    EqualizedOdds,
}

/// Metric evaluated by the leaf purity gate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PurityMetric {
    /// Weighted standard deviation (absolute scale).
    #[default]
    Sd,
    /// Coefficient of variation (scale-invariant: w_sd / |w_mean|).
    Cv,
}

impl ModelTreeParams {
    /// Resolved `min_level_rows`.
    pub(crate) fn level_floor(&self) -> usize {
        let auto = if self.cat_order == CatOrder::TargetMean { 10 } else { 0 };
        self.min_level_rows.unwrap_or(auto)
    }

    /// Refuse the category settings where a splitter or target cannot honour them.
    fn check_categories(&mut self, y: &[f64]) -> Result<(), String> {
        if !(self.cat_smooth >= 0.0 && self.cat_smooth.is_finite()) {
            return Err("cat_smooth must be a finite number >= 0".to_string());
        }
        if !self.dtypes.contains(&ColType::Categorical) {
            return Ok(());
        }
        // These splitters partition levels with their own rule.
        let own = if self.split_test == SplitTest::Mob || matches!(self.gain, GainFn::Mob) {
            Some("split_test='mob'")
        } else if self.split_test == SplitTest::Ctree || matches!(self.gain, GainFn::Ctree) {
            Some("split_test='ctree'")
        } else if self.target_vectors.is_some()
            && matches!(self.gain, GainFn::Wasserstein2 | GainFn::EnergyDistance | GainFn::Mmd { .. })
        {
            Some("vector-target split gains")
        } else {
            None
        };
        if let Some(own) = own.filter(|_| self.min_level_rows.is_some_and(|m| m > 0)) {
            return Err(format!("min_level_rows is not currently implemented for {own}"));
        }
        if self.cat_order != CatOrder::TargetMean {
            return Ok(());
        }
        // Record the minimum this fit applies, so config() and report() show it.
        // A snapshot without the field was grown without one.
        if own.is_none() && self.min_level_rows.is_none() {
            self.min_level_rows = Some(self.level_floor());
        }
        let survival = matches!(self.leaf_family, LeafFamily::Survival | LeafFamily::Aft | LeafFamily::Cure)
            || self.events.is_some()
            || matches!(
                self.gain,
                GainFn::Martingale
                    | GainFn::LogRank
                    | GainFn::LogRankWeighted { .. }
                    | GainFn::GrayTest { .. }
                    | GainFn::SurvivalBrier
                    | GainFn::PseudoValue
                    | GainFn::Rmst
                    | GainFn::AftDeviance
            );
        // Class codes of an ordinal leaf are ordered, so their mean is too.
        let nominal = match self.leaf {
            LeafKind::Classifier(k) => !k.is_ordinal(),
            _ => {
                self.task == ModelTask::Classification
                    || self.leaf_family == LeafFamily::Softmax
                    || matches!(self.leaf, LeafKind::Prob | LeafKind::Odds | LeafKind::LogOdds)
                    || matches!(self.gain, GainFn::Hellinger)
                    || crate::split::uses_class_histogram(&self.gain)
            }
        };
        let mut classes: Vec<u64> = Vec::new();
        if nominal {
            for v in y {
                if !classes.contains(&v.to_bits()) {
                    classes.push(v.to_bits());
                    if classes.len() > 2 {
                        break;
                    }
                }
            }
        }
        let kind = if matches!(self.gain, GainFn::Causal) {
            "causal targets"
        } else if survival {
            "survival targets"
        } else if self.target_vectors.is_some() {
            "vector targets"
        } else if classes.len() > 2 {
            "more than two classes"
        } else {
            return Ok(());
        };
        Err(format!("cat_order='target_mean' is not currently implemented for {kind}"))
    }
}

impl Default for ModelTreeParams {
    fn default() -> Self {
        Self {
            task: ModelTask::Auto,
            // Defaults rebaked 2026-10-30 (candidate C, the robust
            // winner of the 18-dataset sweep: C 10 - coarse-NEW 4 - old 3).
            // Scale-aware leaves (min_rows floor + minprob share), fine
            // grid, cost-complexity pruning -- see examples/default_bake.py
            // for the evidence tables.
            max_depth: Some(6),
            min_rows: 15,
            // Noise floor as much as a tuning knob: fitted-leaf gains below
            // this are numerical, not structural.
            min_gain: 1e-9,
            leaf_cols: LeafCols::All,
            leaf: LeafKind::Linear,
            leaf_family: LeafFamily::Gaussian,
            leaf_solver: LeafSolver::Auto,
            l2: 0.5,
            l1: 0.0,
            tree_monotone: Vec::new(),
            leaf_monotone: Vec::new(),
            monotone: Vec::new(),
            interaction_groups: Vec::new(),
            col_weights: None,
            min_relevance: None,
            dtypes: Vec::new(),
            gain: GainFn::Sse,
            split_precision: Some(0.001),
            cat_order: CatOrder::FrequencyDesc,
            cat_search: CatSearch::Cumulative,
            min_level_rows: None,
            cat_smooth: 10.0,
            leaf_digest: true,
            verbose: 0,
            alpha: 0.0,
            imbalance_penalty: 0.0,
            col_sample: None,
            seed: 42,
            prune: PruneCost::Cp,
            split_test: SplitTest::None,
            min_arm_rows: 0,
            min_arm_events: 0,
            doubly_robust: false,
            propensity: None,
            overlap_limits: default_overlap(),
            effect_scores: None,
            effect_event: None,
            split_alpha: 0.05,
            bonferroni: false,
            split_cols: None,
            honesty: false,
            honesty_fraction: 0.5,
            maxsurrogate: 0,
            cp_alpha: 5.0,
            cp: None,
            max_leaf_nodes: None,
            minsplit: None,
            minbucket: None,
            minprob: 0.02,
            preselect: crate::preselect::Preselect::None,
            purity_gate: None,
            purity_gate_metric: PurityMetric::Sd,
            tail_quantile: None,
            tweedie_p: 1.5,
            tobit_threshold: 0.0,
            split_eval: SplitEval::Fast,
            presort: false,
            events: None,
            treatments: None,
            train_groups: true,
            train_ids: false,
            n_classes: None,
            max_classes: 256,
            max_bins: 256,
            min_bin_rows: 1,
            tau: 0.5,
            huber_delta: 1.345,
            expectile_tau: 0.5,
            non_negative: false,
            non_negative_intercept: false,
            nb_alpha: None,
            beta_phi: None,
            mars_degree: 1,
            mars_terms: 10,
            mars_penalty: 2.0,
            knn_k: 5,
            knn_k_validity: 5,
            knn_variant: crate::knn::KnnVariant::Uniform,
            knn_metric: crate::knn::DistanceMetric::Euclidean,
            knn_gamma: None,
            knn_p: 2.0,
            shrinkage: 0.0,
            leaf_na_policy: LeafNaPolicy::DropFallback,
            class_smooth: None,
            leaf_encoding: Default::default(),
            data_check: Default::default(),
            data_check_k: crate::datacheck::default_check_k(),
            input_limit: None,
            classifier: Default::default(),
            target_vectors: None,
            fairness_penalty: 0.0,
            protected_col: None,
            fairness_metric: FairnessMetric::DemographicParity,
            sporf_d: 0,
            sporf_projections: 10,
            extratrees: false,
            ebm_fast: false,
            aft_dist: crate::node_stats::AftDist::Weibull,
            cure_fraction: None,
            spline_knots: 3,
            groups: None,
            group_l2: 0.0,
            standardize: true,
        }
    }
}

/// One binary split: values `<= threshold` go left (numeric), or
/// `left_levels` membership goes left (categorical, `cat = Some(i)` indexes
/// `Tree::cat_parts`).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Split {
    pub col: usize,
    #[serde(with = "crate::persistence::float")]
    pub threshold: f64,
    pub missing_left: bool,
    /// Goodness of split (parent SSE - children SSE) — the raw material of
    /// feature importance.
    #[serde(with = "crate::persistence::float")]
    pub gain: f64,
    /// Categorical partition handle: `Some(i)` = `Tree::cat_parts[i]` lists
    /// the level codes routed left. `None` = threshold split.
    pub cat: Option<usize>,
    /// Surrogate-split handle: `Some(i)` = `Tree::sur_parts[i]` lists the
    /// backup splits that route rows missing the split column.
    pub sur: Option<usize>,
    /// SPORF oblique projection handle: `Some(i)` = `Tree::oblique_parts[i]` lists
    /// linear combination weights Z = sum_k w_k * X_k.
    pub oblique: Option<usize>,
}

/// A prediction decomposed along its decision path (DALEX-style break-down).
#[derive(Clone, Debug)]
pub struct BreakDown {
    /// Training-target mean — the starting level.
    pub baseline: f64,
    /// `(column, contribution)` in decision-path order.
    pub steps: Vec<(usize, f64)>,
    /// Within-leaf model adjustment (identically 0 for mean leaves).
    pub residual: f64,
    pub prediction: f64,
}

/// Exact TreeSHAP feature attributions for a single prediction.
#[derive(Clone, Debug)]
pub struct Shapley {
    /// Expected value across the training data (base value).
    pub base_value: f64,
    /// `(column, attribution)` for all features. Efficiency: base_value + Σ values == prediction.
    pub values: Vec<(usize, f64)>,
    pub prediction: f64,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct Node {
    pub(crate) split: Option<Split>,
    pub(crate) left: Option<usize>,
    pub(crate) right: Option<usize>,
    pub(crate) leaf_id: Option<usize>,
    pub(crate) leaf: Option<LeafModel>,
    pub(crate) n: usize,
    pub(crate) stats: FrameStats,
}

/// Per-node timing breakdown — the debug-on-every-level instrumentation.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct NodeProfile {
    pub depth: usize,
    pub rows: usize,
    pub cols: usize,
    pub candidates: usize,
    /// Scan paths executed for candidate columns at this node.
    #[serde(default)]
    pub scan_paths: Vec<String>,
    /// Realized non-empty histogram bins by column for this node.
    #[serde(default)]
    pub realized_bins: Vec<(usize, usize)>,
    // Wall-clock timings are diagnostics only: kept in memory, never written
    // to a saved model, so serialised trees are byte-identical across runs.
    #[serde(skip_serializing, default)]
    pub group_ns: u64,
    #[serde(skip_serializing, default)]
    pub scan_ns: u64,
    #[serde(skip_serializing, default)]
    pub leaf_ns: u64,
    /// Gate result on the node's chosen split (`split_test`).
    pub gate: Option<GateNote>,
    /// Causal scans: what each column searched.
    #[serde(skip)]
    pub(crate) searched: Vec<crate::uplift::Searched>,
}

/// Timing totals per depth level.
#[derive(Clone, Debug, Default)]
pub struct DepthProfile {
    pub depth: usize,
    pub nodes: usize,
    pub rows: usize,
    pub cols: usize,
    pub candidates: usize,
    pub group_ns: u64,
    pub scan_ns: u64,
    pub leaf_ns: u64,
}

/// Compact training sample memory for Cubist's signature k-NN neighbor adjustment.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TrainingMemory {
    #[serde(with = "crate::persistence::float")]
    pub x: Vec<Vec<Option<f64>>>,
    #[serde(with = "crate::persistence::float")]
    pub y: Vec<f64>,
    #[serde(with = "crate::persistence::float")]
    pub base_preds: Vec<f64>,
    #[serde(with = "crate::persistence::float")]
    pub col_stds: Vec<f64>,
}

/// A fitted model tree.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ModelTree {
    pub col_names: Vec<String>,
    /// Optional string-to-code vocabulary attached by the language bindings.
    pub category_levels: Vec<Option<std::collections::BTreeMap<String, f64>>>,
    /// Categorical columns fitted on booleans, so 0 and 1 print as False and True.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bool_columns: Vec<usize>,
    /// Optional sorted string class labels when fitted on string targets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_labels: Option<Vec<String>>,
    /// Optional typed class labels for Python restoration. `class_labels` remains
    /// the string-only compatibility field used by summaries and old models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_values: Option<Vec<ClassValue>>,
    pub params: ModelTreeParams,
    /// Columns that survived pre-selection (original indices).
    pub active_cols: Vec<usize>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) root: usize,
    pub(crate) profiles: Vec<NodeProfile>,
    /// Categorical partitions referenced by `Split::cat`.
    #[serde(with = "crate::persistence::float")]
    pub(crate) cat_parts: Vec<Vec<f64>>,
    /// Surrogate splits referenced by `Split::sur` (aligned by handle).
    pub(crate) sur_parts: Vec<Vec<crate::surrogate::Surrogate>>,
    /// SPORF oblique projections referenced by `Split::oblique`.
    pub(crate) oblique_parts: Vec<crate::split::ObliqueProjection>,
    /// EBM FAST screened bivariate interactions.
    pub fast_interactions: Vec<crate::fast_interaction::FastInteraction>,
    /// Training log (populated when `params.verbose > 0`).
    pub trace: Vec<String>,
    /// Training memory for nearest-neighbor adjustments.
    pub training_memory: Option<TrainingMemory>,
    /// Training range of every column (empty in older snapshots).
    #[serde(default)]
    pub(crate) col_ranges: Vec<crate::extrapolation::ColRange>,
    /// What each leaf normally sees (absent in older snapshots).
    #[serde(default)]
    pub(crate) data_profile: Option<crate::datacheck::DataProfile>,
    /// Causal trees: what the report and warnings need.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uplift: Option<crate::uplift::UpliftInfo>,
}

impl ModelTree {
    /// Grid-aware left test shared by fit partitioning, prediction and
    /// break_down: numeric values compare on the `split_precision` grid
    /// (raw when unset); categorical splits test partition membership.
    fn goes_left(&self, sp: &Split, v: f64) -> bool {
        if let Some(i) = sp.cat {
            return self.cat_parts[i].contains(&v);
        }
        match crate::split::grid_of(&self.params.dtypes, self.params.split_precision, sp.col) {
            Some(p) if p > 0.0 => {
                let q = 1.0 / p;
                (v * q).round() / q <= sp.threshold
            }
            _ => v <= sp.threshold,
        }
    }
}

impl ModelTree {
    /// Fit on row-major data (`None` = missing). Column names default to
    /// `x0`, `x1`…
    pub fn fit(
        x: &[Vec<Option<f64>>],
        y: &[Option<f64>],
        params: ModelTreeParams,
    ) -> Result<Self, String> {
        let d = x.first().map(|r| r.len()).unwrap_or(0);
        let names: Vec<String> = (0..d).map(|j| format!("x{j}")).collect();
        Self::fit_named(names, x, y, params)
    }

    /// Fit with explicit column names.
    pub fn fit_named(
        col_names: Vec<String>,
        x: &[Vec<Option<f64>>],
        y: &[Option<f64>],
        params: ModelTreeParams,
    ) -> Result<Self, String> {
        let n = y.len();
        Self::fit_weighted_named(col_names, x, y, &vec![1.0; n], params)
    }

    /// Fit with sample weights (row weightage). Zero-weight rows are
    /// ignored entirely; negative weights are an error.
    pub fn fit_weighted(
        x: &[Vec<Option<f64>>],
        y: &[Option<f64>],
        w: &[f64],
        params: ModelTreeParams,
    ) -> Result<Self, String> {
        let d = x.first().map(|r| r.len()).unwrap_or(0);
        let names: Vec<String> = (0..d).map(|j| format!("x{j}")).collect();
        Self::fit_weighted_named(names, x, y, w, params)
    }

    /// Weighted fit with explicit column names.
    pub fn fit_weighted_named(
        col_names: Vec<String>,
        x: &[Vec<Option<f64>>],
        y: &[Option<f64>],
        w: &[f64],
        params: ModelTreeParams,
    ) -> Result<Self, String> {
        let mut params = params;
        if let Some(groups) = params.groups.as_mut() {
            crate::solver::groups::resolve_group_names(groups, &col_names)
                .map_err(|error| error.to_string())?;
        }
        crate::solver::check_group_solver(
            params.leaf_solver,
            params.groups.as_deref(),
            params.group_l2,
        )?;
        LeafControl::from(&params).validate_design(0)?;
        params.check_uplift()?;
        let n_all = y.len();
        if params.propensity.as_ref().is_some_and(|p| p.len() != n_all || p.iter().any(|v| !(0.0..=1.0).contains(v))) {
            return Err("propensity needs one probability in [0, 1] per row".to_string());
        }
        if x.len() != n_all || w.len() != n_all {
            return Err("x, y and w length mismatch".to_string());
        }
        let d = col_names.len();
        if let Some(groups) = &params.groups {
            crate::solver::groups::validate_groups(groups, d + 1, true, Some(n_all))
                .map_err(|error| error.to_string())?;
        }
        if d == 0 {
            return Err("no predictor columns".to_string());
        }
        for r in x {
            if r.len() != d {
                return Err("row width != number of column names".to_string());
            }
        }
        if !(params.data_check_k > 0.0 && params.data_check_k.is_finite()) {
            return Err("data_check_k must be a positive finite number".to_string());
        }
        if params.input_limit.is_some_and(|l| !(l >= 0.0 && l.is_finite())) {
            return Err("input_limit must be a finite number >= 0, or None".to_string());
        }
        if params.min_rows == 0 {
            return Err("min_rows must be >= 1".to_string());
        }
        if params.max_bins < 2 {
            return Err("max_bins must be >= 2".to_string());
        }
        if let GainFn::FairConstrained { ref base_gain, lambda, protected_col } = params.gain {
            params.fairness_penalty = lambda;
            params.protected_col = Some(protected_col);
            params.gain = *base_gain.clone();
        }
        if params.leaf_family == LeafFamily::Survival && matches!(params.gain, GainFn::Deviance) {
            return Err("gain=\"deviance\" is not supported for leaf_family=\"survival\"; use gain=\"logrank\" or the default gain".into());
        }
        if params.prune == PruneCost::Mdl
            && (params.task == ModelTask::Regression
                || (!matches!(params.leaf_family, LeafFamily::Binomial | LeafFamily::Probit | LeafFamily::Softmax)
                    && !(params.leaf_family == LeafFamily::Gaussian
                        && (crate::split::uses_class_histogram(&params.gain)
                            || matches!(params.gain, GainFn::Hellinger)
                            || matches!(params.leaf, LeafKind::Prob | LeafKind::Odds | LeafKind::LogOdds)))))
        {
            return Err("prune=\"mdl\" supports classification targets only; use prune=\"bic\", \"cp\", or \"none\" for regression".into());
        }
        // Histogram mode is an optimization request. Unsupported criteria
        // use the exact raw scan, while ExtraTrees keeps its own random-cut
        // semantics and remains incompatible with histogram cuts.
        if params.tree_monotone.is_empty() && !params.monotone.is_empty() {
            params.tree_monotone = params.monotone.clone();
        }
        if params.leaf_monotone.is_empty() && !params.monotone.is_empty() {
            params.leaf_monotone = params.monotone.clone();
        }
        if params.tree_monotone.iter().any(|&m| !(-1..=1).contains(&m)) {
            return Err("tree_monotone entries must be -1, 0 or 1".to_string());
        }
        if !params.tree_monotone.is_empty() && params.tree_monotone.len() != d {
            return Err("tree_monotone must have one entry per column".to_string());
        }
        if params.leaf_monotone.iter().any(|&m| !(-1..=1).contains(&m)) {
            return Err("leaf_monotone entries must be -1, 0 or 1".to_string());
        }
        if !params.leaf_monotone.is_empty() && params.leaf_monotone.len() != d {
            return Err("leaf_monotone must have one entry per column".to_string());
        }
        if let Some(cw) = &params.col_weights {
            if cw.len() != d {
                return Err("col_weights must have one entry per column".to_string());
            }
            if cw.iter().any(|&w| w < 0.0 || !w.is_finite()) {
                return Err("col_weights entries must be non-negative finite floats".to_string());
            }
        }
        if let Some(sc) = &params.split_cols {
            if sc.iter().any(|&j| j >= d) {
                return Err("split_cols entries must be valid column indices".to_string());
            }
        }
        if params.cp_alpha < 0.0 {
            return Err("cp_alpha must be >= 0".to_string());
        }
        if let Some(c) = params.cp {
            if !c.is_finite() || c < 0.0 {
                return Err("cp must be a finite value >= 0".to_string());
            }
        }
        if params.huber_delta <= 0.0 || !params.huber_delta.is_finite() {
            return Err("huber_delta must be positive and finite".to_string());
        }
        if params.expectile_tau <= 0.0 || params.expectile_tau >= 1.0 || !params.expectile_tau.is_finite() {
            return Err("expectile_tau must be in (0, 1)".to_string());
        }
        if let Some(alpha) = params.nb_alpha {
            if alpha < 0.0 || !alpha.is_finite() {
                return Err("nb_alpha must be non-negative and finite".to_string());
            }
        }
        if let Some(phi) = params.beta_phi {
            if phi <= 0.0 || !phi.is_finite() {
                return Err("beta_phi must be strictly positive and finite".to_string());
            }
        }
        if params.leaf_family == LeafFamily::Quantile {
            if !matches!(
                params.leaf,
                LeafKind::Linear | LeafKind::Mean | LeafKind::Quantile(_)
            ) {
                return Err("quantile family supports linear, mean, or quantile leaves".into());
            }
        } else if params.leaf_family == LeafFamily::Huber {
            if !matches!(
                params.leaf,
                LeafKind::Linear | LeafKind::Mean | LeafKind::Huber
            ) {
                return Err("huber family supports linear, mean, or huber leaves".into());
            }
        } else if params.leaf_family == LeafFamily::Expectile {
            if !matches!(
                params.leaf,
                LeafKind::Linear | LeafKind::Mean | LeafKind::Expectile(_)
            ) {
                return Err("expectile family supports linear, mean, or expectile leaves".into());
            }
        } else if params.leaf_family == LeafFamily::NegativeBinomial {
            if !matches!(params.leaf, LeafKind::Linear | LeafKind::Mean) {
                return Err("negative binomial family supports linear or mean leaves".into());
            }
        } else if params.leaf_family == LeafFamily::Beta {
            if !matches!(params.leaf, LeafKind::Linear | LeafKind::Mean) {
                return Err("beta family supports linear or mean leaves".into());
            }
        } else if params.leaf_family != LeafFamily::Gaussian {
            if !matches!(
                params.leaf,
                LeafKind::Mean
                    | LeafKind::Linear
                    | LeafKind::Mars
                    | LeafKind::Knn
                    | LeafKind::Prob
                    | LeafKind::Odds
                    | LeafKind::LogOdds
                    | LeafKind::Classifier(_)
            ) {
                return Err("non-gaussian families support mean, linear, mars, prob, odds, or log_odds leaves".into());
            }
            if params.split_test == SplitTest::Chow {
                return Err("split_test='chow' requires the gaussian family".into());
            }
        }

        // Column-major; rows with missing targets or zero weight drop
        // (no signal to learn / explicitly absent).
        let mut cols: Vec<Vec<Option<f64>>> = vec![Vec::with_capacity(n_all); d];
        let mut yv: Vec<f64> = Vec::with_capacity(n_all);
        let mut wv: Vec<f64> = Vec::with_capacity(n_all);
        let mut kept_rows: Vec<usize> = Vec::with_capacity(n_all);
        for (r, row) in x.iter().enumerate() {
            if w[r] < 0.0 {
                return Err("weights must be non-negative".to_string());
            }
            let Some(t) = y[r] else { continue };
            if t.is_nan() || (t.is_infinite() && params.leaf_family == LeafFamily::Gaussian) {
                continue;
            }
            if w[r] == 0.0 {
                continue;
            }
            if params.leaf_family != LeafFamily::Gaussian {
                if !t.is_finite() || !w[r].is_finite() {
                    return Err("distributional targets and weights must be finite".into());
                }
                match params.leaf_family {
                    LeafFamily::Binomial | LeafFamily::Probit if t != 0.0 && t != 1.0 => {
                        return Err("binomial and probit targets must be 0 or 1".into());
                    }
                    LeafFamily::Poisson | LeafFamily::Tweedie | LeafFamily::NegativeBinomial if t < 0.0 => {
                        return Err("poisson, tweedie, and negative binomial targets must be non-negative".into());
                    }
                    LeafFamily::Gamma if t <= 0.0 => {
                        return Err("gamma targets must be strictly positive".into());
                    }
                    LeafFamily::Beta if t <= 0.0 || t >= 1.0 => {
                        return Err("beta targets must be strictly inside (0, 1)".into());
                    }
                    LeafFamily::Softmax if t < 0.0 || t.fract() != 0.0 => {
                        return Err("softmax targets must be non-negative integers (0, 1, 2, ...)".into());
                    }
                    LeafFamily::Survival if t < 0.0 => {
                        return Err("survival durations must be non-negative".into());
                    }
                    _ => {}
                }
            }
            for j in 0..d {
                let value = match row[j] {
                    Some(v) if v.is_nan() => None,
                    Some(v) if !v.is_finite() && params.leaf_family != LeafFamily::Gaussian => {
                        return Err("distributional predictors must be finite or missing".into());
                    }
                    value => value,
                };
                cols[j].push(value);
            }
            yv.push(t);
            wv.push(w[r]);
            kept_rows.push(r);
        }
        if yv.is_empty() {
            return Err("no rows with an observed target and positive weight".to_string());
        }
        params.check_categories(&yv)?;
        if kept_rows.len() < n_all {
            if let Some(ref tr) = params.treatments {
                params.treatments = Some(
                    kept_rows
                        .iter()
                        .filter_map(|&r| tr.get(r).copied())
                        .collect(),
                );
            }
            if let Some(ref p) = params.propensity {
                params.propensity = Some(kept_rows.iter().filter_map(|&r| p.get(r).copied()).collect());
            }
            if let Some(ref ev) = params.events {
                params.events = Some(
                    kept_rows
                        .iter()
                        .filter_map(|&r| ev.get(r).copied())
                        .collect(),
                );
            }
            if let Some(ref tv) = params.target_vectors {
                params.target_vectors = Some(
                    kept_rows
                        .iter()
                        .filter_map(|&r| tv.get(r).cloned())
                        .collect(),
                );
            }
        }

        if matches!(params.gain, GainFn::Causal) {
            if let Some(treat) = &params.treatments {
                if treat.len() != yv.len() {
                    return Err("treatment needs one value per row".to_string());
                }
                let treated = treat.iter().filter(|&&t| t > 0.0).count();
                if treated == 0 || treated == treat.len() {
                    return Err("gain='causal' needs both treated and control rows".to_string());
                }
                let lo = yv.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = yv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                params.effect_event = (hi > lo && yv.iter().all(|&v| v == lo || v == hi)).then_some(hi);
                if params.doubly_robust || params.propensity.is_some() {
                    params.effect_scores = Some(crate::uplift::scores(&cols, &yv, &wv, treat, &params)?);
                }
            }
        }

        let dtypes = &params.dtypes;
        params.classifier.set_categories(&cols, |c| dtypes.get(c) == Some(&crate::split::ColType::Categorical));
        LeafControl::from(&params).validate_leaf_encoding()?;
        if params.leaf_family == LeafFamily::Softmax && params.n_classes.is_none() {
            let max_c = yv.iter().map(|&y| y as usize).max().unwrap_or(1);
            params.n_classes = Some(max_c + 1);
        }

        // Only the exhaustive linear scan scores a softmax leaf's deviance.
        if params.leaf_family == LeafFamily::Softmax
            && matches!(params.gain, GainFn::Deviance)
            && !(params.leaf == LeafKind::Linear && params.split_eval == SplitEval::Exhaustive)
        {
            return Err("gain='deviance' with three or more classes is not currently implemented".into());
        }

        crate::leaf::check_class_smooth_applies(params.class_smooth, params.leaf_family, params.leaf)?;

        // Pre-selection family: which columns enter the split search
        // (`min_relevance` implies winnow when the family is unset).
        let active_cols: Vec<usize> = match params.preselect {
            crate::preselect::Preselect::None if params.min_relevance.is_none() => {
                (0..d).collect()
            }
            crate::preselect::Preselect::None | crate::preselect::Preselect::Winnow => {
                let thr = params.min_relevance.unwrap_or(0.0);
                let kept = preselect::select_columns(&cols, &yv, &wv, thr);
                if kept.is_empty() {
                    vec![0]
                } else {
                    kept
                }
            }
            crate::preselect::Preselect::Boruta => {
                let kept = preselect::boruta(
                    &cols,
                    &yv,
                    &wv,
                    params.seed,
                    params.min_relevance.unwrap_or(0.0),
                );
                if kept.is_empty() {
                    vec![0]
                } else {
                    kept
                }
            }
            crate::preselect::Preselect::ShadowMax => {
                let kept = preselect::shadowmax(
                    &cols,
                    &yv,
                    &wv,
                    params.seed,
                    5,
                    params.min_relevance.unwrap_or(0.0),
                );
                if kept.is_empty() {
                    vec![0]
                } else {
                    kept
                }
            }
            crate::preselect::Preselect::Variance => {
                let kept = preselect::variance(&cols, &yv, &wv, params.min_relevance.unwrap_or(0.0));
                if kept.is_empty() {
                    vec![0]
                } else {
                    kept
                }
            }
            crate::preselect::Preselect::MutualInfo => {
                let kept = preselect::mutual_info(&cols, &yv, &wv, params.min_relevance.unwrap_or(0.0));
                if kept.is_empty() {
                    vec![0]
                } else {
                    kept
                }
            }
            crate::preselect::Preselect::UniTree => {
                let (kept, _r2) = preselect::uni_tree_r2(
                    &cols,
                    &yv,
                    &wv,
                    params.min_relevance.unwrap_or(0.0),
                    params.seed,
                );
                if kept.is_empty() {
                    vec![0]
                } else {
                    kept
                }
            }
        };
        // Shrinking a monotone vector would break indices; keep it aligned.

        // Honesty (grf's sample-splitting fairness): a seeded partition of
        // the rows — structure rows drive the split search, gate and
        // pruning; estimation rows fit the leaf models. Default off (the
        // estimation set then IS the structure set).
        let all_rows: Vec<usize> = (0..yv.len()).collect();
        let (rows, est_rows): (Vec<usize>, Vec<usize>) = if params.honesty {
            let n = all_rows.len();
            let k = (((n as f64) * params.honesty_fraction).round() as usize)
                .clamp(1, n.max(2) - 1);
            let mut idx = all_rows;
            let mut rng = params.seed ^ 0xD1B5_4A32_D192_ED03;
            for i in (1..n).rev() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let j = (rng as usize) % (i + 1);
                idx.swap(i, j);
            }
            let (mut s, mut e) = (idx[..k].to_vec(), idx[k..].to_vec());
            s.sort_unstable();
            e.sort_unstable();
            (s, e)
        } else {
            (all_rows.clone(), all_rows)
        };
        let tail_bounds = if let Some(tau) = params.tail_quantile {
            if tau > 0.0 && tau < 0.5 && !yv.is_empty() {
                let mut sorted_y: Vec<f64> = yv.clone();
                sorted_y.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let idx_low = ((sorted_y.len() as f64) * tau).floor() as usize;
                let idx_high = ((sorted_y.len() as f64) * (1.0 - tau)).floor() as usize;
                let y_low = sorted_y[idx_low.min(sorted_y.len() - 1)];
                let y_high = sorted_y[idx_high.min(sorted_y.len() - 1)];
                Some((y_low, y_high))
            } else {
                None
            }
        } else {
            None
        };
        // A classifier leaf must be estimable on the whole training set; deeper
        // leaves that cannot fit it fall back to their class frequencies.
        if let LeafKind::Classifier(kind) = params.leaf {
            let mut control = LeafControl::from(&params);
            control.leaf_cols = crate::leaf::LeafCols::All;
            let all: Vec<usize> = (0..yv.len()).collect();
            let leaf = crate::leaf::fit_leaf_model(&cols, &yv, &wv, &all, &[], &active_cols, &control)?;
            if let Some(model) = leaf.classifier {
                if model.fit == crate::leaf_classical::ClassifierFit::Frequencies {
                    let reason = model.fallback_reason.unwrap_or_default();
                    return Err(format!("leaf='{}' cannot be fitted on the training data: {reason}", kind.name()));
                }
            }
        }

        let fast_interactions = if params.ebm_fast {
            let detected = crate::fast_interaction::fast_interaction_screen(&cols, &yv, &wv, &col_names, 5, params.min_rows);
            if let Some(top) = detected.first() {
                if params.interaction_groups.is_empty() {
                    params.interaction_groups = vec![vec![top.col1, top.col2]];
                }
            }
            detected
        } else {
            Vec::new()
        };
        let start_time = Instant::now();
        let histogram_cuts = (params.split_eval == SplitEval::Histogram)
            .then(|| crate::split::histogram_cuts_for_active(&cols, &rows, &params, &active_cols, true));
        let histogram_codes = histogram_cuts.as_ref().map(|cuts| {
            crate::split::histogram_codes(&cols, cuts, &active_cols, &params)
        });
        let scan_design = (params.split_eval == SplitEval::Exhaustive
            && params.leaf == LeafKind::Linear
            && params.leaf_family == LeafFamily::Gaussian
            && !params.classifier.categorical.is_empty())
        .then(|| crate::leaf_encoding::scan_design(&cols, &yv, &wv, &params.classifier.categorical));
        let smoother = class_smoother(&params, &yv, &wv, &est_rows);
        let mut grower = Grower {
            smoother,
            scan_design,
            cols: &cols,
            col_names: &col_names,
            y: &yv,
            w: &wv,
            histogram_cuts,
            histogram_codes,
            treatments: params.treatments.as_deref(),
            target_vectors: params.target_vectors.as_deref(),
            events: params.events.as_deref(),
            params: &params,
            active: &active_cols,
            nodes: Vec::new(),
            profiles: Vec::new(),
            cat_parts: Vec::new(),
            sur_parts: Vec::new(),
            oblique_parts: Vec::new(),
            fast_interactions,
            trace: Vec::new(),
            costs: Vec::new(),
            cp_penalty: params.cp_alpha,
            rng_counter: 0,
            tail_bounds,
            max_depth_seen: 0,
        };
        if let Some(c) = params.cp {
            grower.cp_penalty = c * grower.root_prune_cost(&rows);
        }
        if params.verbose > 0 {
            grower.log(
                1,
                &format!(
                    "[ModelTree] fit start: rows={} cols={} max_depth={} min_rows={} leaf={:?} family={:?} gain={:?}",
                    rows.len(),
                    active_cols.len(),
                    params.max_depth.map_or_else(|| "None".to_string(), |depth| depth.to_string()),
                    params.min_rows,
                    params.leaf,
                    params.leaf_family,
                    params.gain
                ),
            );
            grower.log(
                1,
                &format!(
                    "scan: gain={:?} split_precision={:?} cat_search={:?} ({:?}) leaf={:?} leaf_digest={}",
                    params.gain,
                    params.split_precision,
                    params.cat_search,
                    params.cat_order,
                    params.leaf,
                    params.leaf_digest
                ),
            );
        }

        let cap = params.max_leaf_nodes.unwrap_or(usize::MAX);
        let (root, _) = grower.grow_iterative(&rows, &est_rows, cap);
        // Destructure to release the borrows on params/active_cols before
        // moving them into the tree.
        let Grower {
            mut nodes,
            profiles,
            cat_parts,
            sur_parts,
            oblique_parts,
            fast_interactions,
            mut trace,
            ..
        } = grower;
        let control = LeafControl::from(&params);
        let mut stack = vec![(root, Vec::new())];
        while let Some((i, mut path)) = stack.pop() {
            let node = &nodes[i];
            if let (Some(split), Some(left), Some(right)) = (&node.split, node.left, node.right) {
                path.push(split.col);
                stack.push((left, path.clone()));
                stack.push((right, path));
            } else {
                let chosen = crate::leaf::chosen_cols_policy(control.leaf_cols,
                    control.leaf_features.as_deref(), &active_cols, &path);
                control.validate_design(chosen.len())?;
            }
        }
        if params.leaf_family != LeafFamily::Gaussian {
            let mut stack = vec![root];
            while let Some(i) = stack.pop() {
                let node = &nodes[i];
                if let (Some(l), Some(r)) = (node.left, node.right) {
                    stack.push(l);
                    stack.push(r);
                } else if let Some(leaf) = &node.leaf {
                    let valid = leaf.center.map(|c| c.is_finite()).unwrap_or(true)
                        && leaf.linear.as_ref().map(|m| {
                            m.intercept.is_finite()
                                && m.coef.iter().chain(&m.na_coef).all(|c| c.is_finite())
                        }).unwrap_or(true);
                    if !valid {
                        return Err("distributional leaf fit failed to converge to finite coefficients".into());
                    }
                }
            }
        }
        settle_constant_leaves(&mut nodes, &params);
        if params.verbose > 0 {
            // Per-depth summary from the node profiles.
            let mut by_depth: std::collections::BTreeMap<usize, (usize, usize, usize, u64)> =
                std::collections::BTreeMap::new();
            for p in &profiles {
                let e = by_depth.entry(p.depth).or_insert((0, 0, 0, 0));
                e.0 += 1;
                e.1 += p.rows;
                e.2 += p.candidates;
                e.3 += p.scan_ns / 1_000_000;
            }
            for (d, (nodes, rows, candidates, scan_ms)) in &by_depth {
                let depth_summary = format!(
                    "[ModelTree] depth {d}: nodes={nodes} rows={rows} candidates={candidates} scan_ms={scan_ms}"
                );
                println!("{}", depth_summary);
                trace.push(depth_summary);
            }
            let elapsed_ms = start_time.elapsed().as_millis();
            let n_leaves = nodes.iter().filter(|n| n.split.is_none()).count();
            let max_d = profiles.iter().map(|p| p.depth).max().unwrap_or(0);
            let finish_msg = format!(
                "[ModelTree] fit complete: total_nodes={} leaves={} max_depth={} elapsed_ms={}",
                nodes.len(),
                n_leaves,
                max_d,
                elapsed_ms
            );
            println!("{}", finish_msg);
            trace.push(finish_msg);
        }
        let mut tree = Self {
            col_names,
            category_levels: Vec::new(),
            bool_columns: Vec::new(),
            class_labels: None,
            class_values: None,
            params,
            active_cols,
            nodes,
            root,
            profiles,
            cat_parts,
            sur_parts,
            oblique_parts,
            fast_interactions,
            trace,
            training_memory: None,
            col_ranges: column_ranges(&cols, &wv, 0..yv.len(), 0..d),
            data_profile: None,
            uplift: None,
        };
        tree.assign_leaf_ids();
        tree.record_data_profile(&cols, &wv);
        tree.uplift = crate::uplift::describe(&tree, &cols, &yv, &wv);

        let n_train = yv.len();
        let mut col_stds = vec![1.0; d];
        for j in 0..d {
            let mut sum = 0.0;
            let mut sum_sq = 0.0;
            let mut count = 0.0;
            for &val_opt in &cols[j] {
                if let Some(v) = val_opt {
                    if v.is_finite() {
                        sum += v;
                        sum_sq += v * v;
                        count += 1.0;
                    }
                }
            }
            if count > 1.0 {
                let mean = sum / count;
                let var = (sum_sq - count * mean * mean) / (count - 1.0);
                if var > 1e-12 {
                    col_stds[j] = var.sqrt();
                }
            }
        }

        let mut train_rows = vec![vec![None; d]; n_train];
        for j in 0..d {
            for i in 0..n_train {
                train_rows[i][j] = cols[j][i];
            }
        }
        let base_preds = tree.predict(&train_rows);
        tree.training_memory = Some(TrainingMemory {
            x: train_rows,
            y: yv,
            base_preds,
            col_stds,
        });

        tree.refresh_convergence_log();
        Ok(tree)
    }

    /// Retrain all leaf models on new or existing data without altering tree topology or splits.
    ///
    /// Rows are routed through the existing split decision graph down to their assigned leaves.
    /// Each leaf's model is refitted according to the specified `control` parameters.
    pub fn retrain(
        &mut self,
        x: &[Vec<Option<f64>>],
        y: &[Option<f64>],
        control: LeafControl,
    ) -> Result<Vec<usize>, String> {
        let n = y.len();
        self.retrain_weighted(x, y, &vec![1.0; n], control)
    }

    /// Retrain all leaf models with explicit data column names.
    pub fn retrain_named(
        &mut self,
        data_col_names: &[String],
        x: &[Vec<Option<f64>>],
        y: &[Option<f64>],
        control: LeafControl,
    ) -> Result<Vec<usize>, String> {
        let n = y.len();
        self.retrain_weighted_named(data_col_names, x, y, &vec![1.0; n], control)
    }

    /// Retrain all leaf models with sample weights.
    pub fn retrain_weighted(
        &mut self,
        x: &[Vec<Option<f64>>],
        y: &[Option<f64>],
        w: &[f64],
        control: LeafControl,
    ) -> Result<Vec<usize>, String> {
        self.retrain_weighted_named(&self.col_names.clone(), x, y, w, control)
    }

    /// Check whether a column index is used in any split or surrogate in the reachable tree.
    pub fn is_split_column(&self, col: usize) -> bool {
        let reachable = self.reachable();
        for (i, node) in self.nodes.iter().enumerate() {
            if reachable[i] {
                if let Some(sp) = &node.split {
                    if sp.col == col {
                        return true;
                    }
                    if let Some(si) = sp.sur {
                        if self.sur_parts[si].iter().any(|s| s.col == col) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Retrain all leaf models with explicit data column names.
    ///
    /// Validates that all split columns are present in `data_col_names`.
    /// Leaf models fit on `control.leaf_features` if provided, or `control.leaf_cols`.
    pub fn retrain_weighted_named(
        &mut self,
        data_col_names: &[String],
        x: &[Vec<Option<f64>>],
        y: &[Option<f64>],
        w: &[f64],
        control: LeafControl,
    ) -> Result<Vec<usize>, String> {
        if matches!(self.params.gain, GainFn::Causal) {
            return Err("retrain is not currently implemented for causal trees: it would reuse the fit's treatment column; fit a new model".into());
        }
        crate::solver::check_group_solver(
            control.solver,
            control.groups.as_deref(),
            control.group_l2,
        )?;
        control.validate_design(0)?;
        let n_all = y.len();
        if x.len() != n_all || w.len() != n_all {
            return Err("x, y and w length mismatch".to_string());
        }
        let d = data_col_names.len();
        if let Some(groups) = &control.groups {
            crate::solver::groups::validate_groups(groups, d + 1, true, Some(n_all))
                .map_err(|error| error.to_string())?;
        }
        for r in x {
            if r.len() != d {
                return Err("row width != number of data column names".to_string());
            }
        }
        if control.l1 < 0.0 || control.l2 < 0.0 {
            return Err("penalties l1 and l2 must be non-negative".to_string());
        }
        if control.huber_delta <= 0.0 || !control.huber_delta.is_finite() {
            return Err("huber_delta must be positive and finite".to_string());
        }
        if control.family == LeafFamily::Quantile {
            if !matches!(
                control.leaf,
                LeafKind::Linear | LeafKind::Mean | LeafKind::Quantile(_)
            ) {
                return Err("quantile family supports linear, mean, or quantile leaves".into());
            }
        } else if control.family == LeafFamily::Huber {
            if !matches!(
                control.leaf,
                LeafKind::Linear | LeafKind::Mean | LeafKind::Huber
            ) {
                return Err("huber family supports linear, mean, or huber leaves".into());
            }
        } else if control.family == LeafFamily::Expectile {
            if !matches!(
                control.leaf,
                LeafKind::Linear | LeafKind::Mean | LeafKind::Expectile(_)
            ) {
                return Err("expectile family supports linear, mean, or expectile leaves".into());
            }
        } else if control.family == LeafFamily::NegativeBinomial {
            if !matches!(control.leaf, LeafKind::Linear | LeafKind::Mean) {
                return Err("negative binomial family supports linear or mean leaves".into());
            }
        } else if control.family == LeafFamily::Beta {
            if !matches!(control.leaf, LeafKind::Linear | LeafKind::Mean) {
                return Err("beta family supports linear or mean leaves".into());
            }
        } else if control.family != LeafFamily::Gaussian
            && !matches!(
                control.leaf,
                LeafKind::Mean
                    | LeafKind::Linear
                    | LeafKind::Mars
                    | LeafKind::Knn
                    | LeafKind::Prob
                    | LeafKind::Odds
                    | LeafKind::LogOdds
                    | LeafKind::Classifier(_)
            ) {
                return Err("non-gaussian families support mean, linear, mars, prob, odds, or log_odds leaves".into());
            }

        // Validate that all split columns exist in data_col_names
        let mut col_map = vec![usize::MAX; self.col_names.len()];
        for (j, name) in self.col_names.iter().enumerate() {
            if let Some(pos) = data_col_names.iter().position(|c| c == name) {
                col_map[j] = pos;
            } else if self.is_split_column(j) {
                return Err(format!("required split column '{name}' missing from retrain data"));
            }
        }

        // Validate leaf_features if provided
        if let Some(ref feats) = control.leaf_features {
            for &f in feats {
                if f >= d {
                    return Err(format!("leaf_features column index {f} out of bounds for width {d}"));
                }
            }
            if let Some(groups) = &control.groups {
                crate::solver::groups::validate_group_selection(groups, feats)?;
            }
        }

        // 1. Filter rows and transpose to column vectors
        let mut cols: Vec<Vec<Option<f64>>> = vec![Vec::with_capacity(n_all); d];
        let mut yv: Vec<f64> = Vec::with_capacity(n_all);
        let mut wv: Vec<f64> = Vec::with_capacity(n_all);
        let mut leaf_assignments: Vec<usize> = Vec::with_capacity(n_all);
        let mut kept: Vec<usize> = Vec::with_capacity(n_all);

        for (r, row) in x.iter().enumerate() {
            if w[r] < 0.0 {
                return Err("weights must be non-negative".to_string());
            }
            let Some(t) = y[r] else { continue };
            if t.is_nan() || (t.is_infinite() && control.family == LeafFamily::Gaussian) {
                continue;
            }
            if w[r] == 0.0 {
                continue;
            }
            if control.family != LeafFamily::Gaussian {
                if !t.is_finite() || !w[r].is_finite() {
                    return Err("distributional targets and weights must be finite".into());
                }
                match control.family {
                    LeafFamily::Binomial | LeafFamily::Probit if t != 0.0 && t != 1.0 => {
                        return Err("binomial and probit targets must be 0 or 1".into());
                    }
                    LeafFamily::Poisson | LeafFamily::Tweedie | LeafFamily::NegativeBinomial if t < 0.0 => {
                        return Err("poisson, tweedie, and negative binomial targets must be non-negative".into());
                    }
                    LeafFamily::Gamma if t <= 0.0 => {
                        return Err("gamma targets must be strictly positive".into());
                    }
                    LeafFamily::Beta if t <= 0.0 || t >= 1.0 => {
                        return Err("beta targets must be strictly inside (0, 1)".into());
                    }
                    LeafFamily::Softmax if t < 0.0 || t.fract() != 0.0 => {
                        return Err("softmax targets must be non-negative integers (0, 1, 2, ...)".into());
                    }
                    LeafFamily::Survival if t < 0.0 => {
                        return Err("survival durations must be non-negative".into());
                    }
                    _ => {}
                }
            }
            for j in 0..d {
                let value = match row[j] {
                    Some(v) if v.is_nan() => None,
                    Some(v) if !v.is_finite() && control.family != LeafFamily::Gaussian => {
                        return Err("distributional predictors must be finite or missing".into());
                    }
                    value => value,
                };
                cols[j].push(value);
            }
            yv.push(t);
            wv.push(w[r]);

            let leaf_idx = self.leaf_index_mapped(row, &col_map);
            leaf_assignments.push(leaf_idx);
            kept.push(r);
        }

        let mut control = control.clone();
        // Per-row inputs follow the rows that were kept, as in fit.
        let survival = matches!(control.family, LeafFamily::Survival | LeafFamily::Aft);
        for (name, values) in [
            ("event", if survival { control.events.as_mut() } else { None }),
            ("treatment", control.treatments.as_mut()),
            ("effect score", control.effect_scores.as_mut()),
        ] {
            let Some(values) = values else { continue };
            if values.len() != n_all {
                return Err(format!(
                    "{name} needs one value per row: got {} for {n_all} rows",
                    values.len()
                ));
            }
            *values = kept.iter().map(|&r| values[r]).collect();
        }
        control.classifier.set_categories(&cols, |c| {
            col_map.iter().position(|&m| m == c).is_some_and(|j| {
                self.params.dtypes.get(j) == Some(&crate::split::ColType::Categorical)
            })
        });
        if control.family == LeafFamily::Softmax && control.n_classes.is_none() {
            let max_c = yv.iter().map(|&y| y as usize).max().unwrap_or(1);
            control.n_classes = Some(max_c + 1);
        }
        control.validate_leaf_encoding()?;
        crate::leaf::check_class_smooth_applies(control.class_smooth, control.family, control.leaf)?;

        // Group valid row indices by leaf node index
        let mut leaf_rows_map: std::collections::HashMap<usize, Vec<usize>> =
            std::collections::HashMap::new();
        for (i, &leaf_idx) in leaf_assignments.iter().enumerate() {
            leaf_rows_map.entry(leaf_idx).or_default().push(i);
        }

        // 2. Precompute root-to-node split paths (mapped to data column indices)
        let mut node_paths = vec![Vec::new(); self.nodes.len()];
        fn walk_mapped_paths(
            nodes: &[Node],
            i: usize,
            cur: &mut Vec<usize>,
            node_paths: &mut [Vec<usize>],
            col_map: &[usize],
        ) {
            node_paths[i] = cur.clone();
            let n = &nodes[i];
            if let (Some(sp), Some(l), Some(r)) = (&n.split, n.left, n.right) {
                let mapped = col_map[sp.col];
                if mapped != usize::MAX {
                    cur.push(mapped);
                }
                walk_mapped_paths(nodes, l, cur, node_paths, col_map);
                walk_mapped_paths(nodes, r, cur, node_paths, col_map);
                if mapped != usize::MAX {
                    cur.pop();
                }
            }
        }
        walk_mapped_paths(&self.nodes, self.root, &mut Vec::new(), &mut node_paths, &col_map);

        let active_cols: Vec<usize> = (0..d).collect();

        // Reject unsupported selected designs before changing any existing leaf.
        let reachable = self.reachable();
        for (i, path) in node_paths.iter().enumerate() {
            if reachable[i] && self.nodes[i].leaf.is_some() && leaf_rows_map.contains_key(&i) {
                let chosen = crate::leaf::chosen_cols_policy(control.leaf_cols,
                    control.leaf_features.as_deref(), &active_cols, path);
                control.validate_design(chosen.len())?;
            }
        }

        // A leaf without new rows can only keep its model if it is of the new kind.
        let empty: Vec<usize> = (0..self.nodes.len())
            .filter(|&i| reachable[i] && self.nodes[i].leaf.is_some() && !leaf_rows_map.contains_key(&i))
            .map(|i| self.nodes[i].leaf_id.unwrap_or(0))
            .collect();
        if !empty.is_empty() && (control.leaf, control.family) != (self.params.leaf, self.params.leaf_family) {
            return Err(format!(
                "no rows for leaves {empty:?}, so they cannot take the new leaf kind or family; \
                 nothing was changed. Pass rows that reach every leaf"
            ));
        }

        let mut refit = self.params.clone();
        refit.apply_leaf_control(control.clone());
        refit.n_classes = control.n_classes.or(refit.n_classes);
        let smoother = class_smoother(&refit, &yv, &wv, &(0..yv.len()).collect::<Vec<_>>());
        // 3. For each active leaf in the tree, refit its LeafModel
        for i in 0..self.nodes.len() {
            if !reachable[i] || self.nodes[i].leaf.is_none() {
                continue;
            }
            if let Some(rows) = leaf_rows_map.get(&i) {
                let path = &node_paths[i];
                let mut leaf_model = fit_leaf_model(
                    &cols,
                    &yv,
                    &wv,
                    rows,
                    path,
                    &active_cols,
                    &control,
                )?;
                // Validate finiteness for distributional leaf models
                if control.family != LeafFamily::Gaussian {
                    let valid = leaf_model.center.map(|c| c.is_finite()).unwrap_or(true)
                        && leaf_model.linear.as_ref().map(|m| {
                            m.intercept.is_finite()
                                && m.coef.iter().chain(&m.na_coef).all(|c| c.is_finite())
                        }).unwrap_or(true);
                    if !valid {
                        leaf_model.linear = None;
                        if leaf_model.center.is_none() || !leaf_model.center.unwrap().is_finite() {
                            leaf_model.center = Some(self.nodes[i].stats.mean);
                        }
                    }
                }
                smooth_leaf(&mut leaf_model, &smoother, &wv, rows);
                for note in &leaf_model.na_notes {
                    self.trace.push(format!(
                        "[warning] leaf (n={}): {}",
                        rows.len(),
                        note.text(data_col_names)
                    ));
                }
                self.nodes[i].stats = FrameStats::from_ty(&yv, &wv, rows);
                self.nodes[i].n = rows.len();
                self.nodes[i].leaf = Some(leaf_model);
            }
        }

        // 4. Remap split columns in tree and update col_names
        for node in self.nodes.iter_mut() {
            if let Some(sp) = &mut node.split {
                sp.col = col_map[sp.col];
            }
        }
        for sur_list in self.sur_parts.iter_mut() {
            for s in sur_list.iter_mut() {
                if col_map[s.col] != usize::MAX {
                    s.col = col_map[s.col];
                }
            }
        }
        self.col_names = data_col_names.to_vec();
        self.active_cols = active_cols;
        self.col_ranges = column_ranges(&cols, &wv, 0..yv.len(), 0..data_col_names.len());

        if !control.monotone.is_empty() {
            self.params.monotone.clone_from(&control.monotone);
        }
        self.params.n_classes = control.n_classes.or(self.params.n_classes);
        self.params.apply_leaf_control(control);
        // After the line above: what counts as a fallback depends on the new leaf.
        settle_constant_leaves(&mut self.nodes, &self.params);
        self.record_data_profile(&cols, &wv);

        let d_new = data_col_names.len();
        let n_new = yv.len();
        let mut col_stds = vec![1.0; d_new];
        for j in 0..d_new {
            let mut sum = 0.0;
            let mut sum_sq = 0.0;
            let mut count = 0.0;
            for &val_opt in &cols[j] {
                if let Some(v) = val_opt {
                    if v.is_finite() {
                        sum += v;
                        sum_sq += v * v;
                        count += 1.0;
                    }
                }
            }
            if count > 1.0 {
                let mean = sum / count;
                let var = (sum_sq - count * mean * mean) / (count - 1.0);
                if var > 1e-12 {
                    col_stds[j] = var.sqrt();
                }
            }
        }
        let mut train_rows = vec![vec![None; d_new]; n_new];
        for j in 0..d_new {
            for i in 0..n_new {
                train_rows[i][j] = cols[j][i];
            }
        }
        let base_preds = self.predict(&train_rows);
        self.training_memory = Some(TrainingMemory {
            x: train_rows,
            y: yv,
            base_preds,
            col_stds,
        });

        self.refresh_convergence_log();
        Ok(empty)
    }

    /// Grid-aware test for surrogate split.
    fn goes_left_surrogate(&self, s: &crate::surrogate::Surrogate, v: f64) -> bool {
        match crate::split::grid_of(&self.params.dtypes, self.params.split_precision, s.col) {
            Some(p) if p > 0.0 => {
                let q = 1.0 / p;
                (v * q).round() / q <= s.threshold
            }
            _ => v <= s.threshold,
        }
    }

    /// Walk tree using column mapping from tree indices to row indices.
    pub fn leaf_index_mapped(&self, row: &[Option<f64>], col_map: &[usize]) -> usize {
        let mut node = self.root;
        while let (Some(sp), Some(l), Some(r)) = (
            &self.nodes[node].split,
            self.nodes[node].left,
            self.nodes[node].right,
        ) {
            let go_left = if let Some(ob_idx) = sp.oblique {
                let proj = &self.oblique_parts[ob_idx];
                let mut sum = 0.0;
                let mut has_na = false;
                for (&c, &w) in proj.cols.iter().zip(proj.weights.iter()) {
                    let mapped_c = col_map[c];
                    match row.get(mapped_c).and_then(|v| *v) {
                        Some(v) => sum += w * v,
                        None => { has_na = true; break; }
                    }
                }
                if has_na {
                    self.surrogate_left_mapped(row, sp, col_map)
                } else {
                    sum <= sp.threshold
                }
            } else {
                let mapped_col = col_map[sp.col];
                match row.get(mapped_col).and_then(|v| *v) {
                    Some(v) => self.goes_left(sp, v),
                    None => self.surrogate_left_mapped(row, sp, col_map),
                }
            };
            node = if go_left { l } else { r };
        }
        node
    }

    /// Return integer leaf ID for a row mapped by col_map.
    pub fn leaf_id_mapped(&self, row: &[Option<f64>], col_map: &[usize]) -> usize {
        let node_idx = self.leaf_index_mapped(row, col_map);
        self.nodes[node_idx].leaf_id.unwrap_or(0)
    }

    /// Return row indices grouped by leaf_id: leaf_id -> [row_indices] with mapped columns.
    pub fn leaf_samples_mapped(
        &self,
        x: &[Vec<Option<f64>>],
        col_map: &[usize],
    ) -> std::collections::BTreeMap<usize, Vec<usize>> {
        let mut map = std::collections::BTreeMap::new();
        for (i, row) in x.iter().enumerate() {
            let leaf_id = self.leaf_id_mapped(row, col_map);
            map.entry(leaf_id).or_insert_with(Vec::new).push(i);
        }
        map
    }

    fn surrogate_left_mapped(&self, row: &[Option<f64>], sp: &Split, col_map: &[usize]) -> bool {
        if let Some(si) = sp.sur {
            for s in &self.sur_parts[si] {
                let mapped_col = col_map[s.col];
                if mapped_col != usize::MAX {
                    if let Some(v) = row.get(mapped_col).and_then(|v| *v) {
                        let left = self.goes_left_surrogate(s, v);
                        return if s.flip { !left } else { left };
                    }
                }
            }
        }
        sp.missing_left
    }

    /// Route a row missing the split column: the first observed surrogate
    /// decides (mirrored when `flip`), else the split's `missing_left`.
    /// Surrogate comparisons share the grid convention with `goes_left`.
    fn surrogate_left(&self, row: &[Option<f64>], sp: &Split) -> bool {
        if let Some(si) = sp.sur {
            for s in &self.sur_parts[si] {
                if let Some(v) = row.get(s.col).and_then(|v| *v) {
                    let left = self.goes_left_surrogate(s, v);
                    return if s.flip { !left } else { left };
                }
            }
        }
        sp.missing_left
    }

    /// Root-reachable membership per node index. After cost pruning the
    /// arena keeps the orphaned subtree nodes; introspection walks the
    /// live tree only (arena order preserved).
    pub(crate) fn reachable(&self) -> Vec<bool> {
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![self.root];
        while let Some(i) = stack.pop() {
            if seen[i] {
                continue;
            }
            seen[i] = true;
            if let (Some(l), Some(r)) = (self.nodes[i].left, self.nodes[i].right) {
                stack.push(l);
                stack.push(r);
            }
        }
        seen
    }

    /// Leaf node index a row lands in (shared walk with `predict`).
    pub(crate) fn leaf_index(&self, row: &[Option<f64>]) -> usize {
        let mut node = self.root;
        while let (Some(sp), Some(l), Some(r)) = (
            &self.nodes[node].split,
            self.nodes[node].left,
            self.nodes[node].right,
        ) {
            let go_left = if let Some(ob_idx) = sp.oblique {
                let proj = &self.oblique_parts[ob_idx];
                let mut sum = 0.0;
                let mut has_na = false;
                for (&c, &w) in proj.cols.iter().zip(proj.weights.iter()) {
                    match row.get(c).and_then(|v| *v) {
                        Some(v) => sum += w * v,
                        None => { has_na = true; break; }
                    }
                }
                if has_na {
                    self.surrogate_left(row, sp)
                } else {
                    sum <= sp.threshold
                }
            } else {
                match row.get(sp.col).and_then(|v| *v) {
                    Some(v) => self.goes_left(sp, v),
                    None => self.surrogate_left(row, sp),
                }
            };
            node = if go_left { l } else { r };
        }
        node
    }

    /// Conditional quantile prediction: `tau` in [0, 1], one value per row.
    /// Reads each leaf's t-digest (see `LeafStats::digest`), so ANY tau is
    /// answerable post-fit without a refit. Returns NaN when the leaf's
    /// digest was dropped (`leaf_digest = false`) or is empty.
    pub fn quantile(&self, x: &[Vec<Option<f64>>], tau: f64) -> Vec<f64> {
        x.iter()
            .map(|row| {
                let idx = self.leaf_index(row);
                let leaf = self.nodes[idx]
                    .leaf
                    .as_ref()
                    .expect("tree invariant: leaf holds a model");
                leaf.stats.quantile(tau).unwrap_or(f64::NAN)
            })
            .collect()
    }

    /// Predict for row-major `x`. NAs never block a prediction.
    pub fn predict(&self, x: &[Vec<Option<f64>>]) -> Vec<f64> {
        self.predict_routed(x).map(|(pred, _)| pred).collect()
    }

    /// Each row's prediction with the node that scored it.
    pub(crate) fn predict_routed<'a>(
        &'a self,
        x: &'a [Vec<Option<f64>>],
    ) -> impl Iterator<Item = (f64, usize)> + 'a {
        x.iter().map(|row| {
            let idx = self.leaf_index(row);
            let leaf = self.nodes[idx]
                .leaf
                .as_ref()
                .expect("tree invariant: leaf holds a model");
            (leaf.predict(&self.leaf_input(idx, row)), idx)
        })
    }

    /// `predict` plus the extrapolation warning text, routing each row once.
    pub fn predict_checked(&self, x: &[Vec<Option<f64>>]) -> (Vec<f64>, Option<String>) {
        let out = self.predict_reported(x, false);
        (out.preds, out.extrapolation)
    }

    /// `predict_checked` with the held values and, with `check`, the far values
    /// and unseen levels.
    pub fn predict_reported(&self, x: &[Vec<Option<f64>>], check: bool) -> Checked {
        let (preds, nodes): (Vec<f64>, Vec<usize>) = self.predict_routed(x).unzip();
        Checked {
            extrapolation: self.extrapolation_warning_at(x, &preds, |i| nodes[i]),
            records: if check { self.data_records_at(x, |i| nodes[i], false) } else { Vec::new() },
            limited: self.limited_records_at(x, |i| nodes[i]),
            preds,
        }
    }

    /// The records of `predict_checked` for methods that return something other
    /// than `predict`'s response: `(far and unseen, limited)`.
    pub fn check_rows(&self, x: &[Vec<Option<f64>>], check: bool) -> (Vec<DataRecord>, Vec<DataRecord>) {
        if !check && self.params.input_limit.is_none() {
            return Default::default();
        }
        let nodes: Vec<usize> = x.iter().map(|row| self.leaf_index(row)).collect();
        (
            if check { self.data_records_at(x, |i| nodes[i], false) } else { Vec::new() },
            self.limited_records_at(x, |i| nodes[i]),
        )
    }

    /// Predict multi-dimensional vector targets for row-major `x` (when trained on vector targets).
    pub fn predict_vector(&self, x: &[Vec<Option<f64>>]) -> Option<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(x.len());
        for row in x {
            let node = &self.nodes[self.leaf_index(row)];
            let leaf = node.leaf.as_ref()?;
            let v = leaf.vector_mean.as_ref()?;
            out.push(v.clone());
        }
        Some(out)
    }

    /// One P(class 1) per row for binary families (Binomial, Probit).
    pub fn predict_proba(&self, x: &[Vec<Option<f64>>]) -> Result<Vec<f64>, String> {
        if self.params.leaf_family != LeafFamily::Binomial && self.params.leaf_family != LeafFamily::Probit {
            return Err("predict_proba requires leaf_family='binomial' or 'probit'".into());
        }
        Ok(self.predict(x))
    }

    /// Full class probability distribution per row (supports Softmax, Binomial, Probit).
    pub fn predict_proba_matrix(&self, x: &[Vec<Option<f64>>]) -> Result<Vec<Vec<f64>>, String> {
        if !matches!(self.params.leaf_family, LeafFamily::Softmax | LeafFamily::Binomial | LeafFamily::Probit) {
            return Err("predict_proba_matrix requires leaf_family='softmax', 'binomial' or 'probit'".into());
        }
        Ok(x.iter()
            .map(|row| {
                let idx = self.leaf_index(row);
                self.nodes[idx].leaf
                    .as_ref()
                    .expect("tree invariant: leaf holds a model")
                    .predict_proba_row(&self.leaf_input(idx, row))
            })
            .collect())
    }

    /// Survival step probabilities S(t) across a given time grid.
    pub fn predict_survival(&self, x: &[Vec<Option<f64>>], times: &[f64]) -> Result<Vec<Vec<f64>>, String> {
        if !matches!(self.params.leaf_family, LeafFamily::Survival | LeafFamily::Aft | LeafFamily::Cure | LeafFamily::Spline) {
            return Err("predict_survival requires leaf_family in ['survival', 'aft', 'cure', 'spline']".into());
        }
        Ok(x.iter()
            .map(|row| {
                let idx = self.leaf_index(row);
                let leaf = self.nodes[idx].leaf.as_ref().expect("tree invariant: leaf holds a model");
                leaf.predict_survival_row_with_x(times, leaf.survival_x(&self.leaf_input(idx, row)).as_deref())
            })
            .collect())
    }

    /// Cumulative hazard Lambda(t) across a given time grid.
    pub fn predict_hazard(&self, x: &[Vec<Option<f64>>], times: &[f64]) -> Result<Vec<Vec<f64>>, String> {
        if !matches!(self.params.leaf_family, LeafFamily::Survival | LeafFamily::Aft | LeafFamily::Cure | LeafFamily::Spline) {
            return Err("predict_hazard requires leaf_family in ['survival', 'aft', 'cure', 'spline']".into());
        }
        Ok(x.iter()
            .map(|row| {
                let idx = self.leaf_index(row);
                let leaf = self.nodes[idx].leaf.as_ref().expect("tree invariant: leaf holds a model");
                leaf.predict_hazard_row_with_x(times, leaf.survival_x(&self.leaf_input(idx, row)).as_deref())
            })
            .collect())
    }

    /// Cause-specific Cumulative Incidence Function F_j(t) across a given time grid for competing risks.
    pub fn predict_cif(&self, x: &[Vec<Option<f64>>], times: &[f64], cause: usize) -> Result<Vec<Vec<f64>>, String> {
        if !matches!(self.params.leaf_family, LeafFamily::Survival | LeafFamily::Aft | LeafFamily::Cure | LeafFamily::Spline) {
            return Err("predict_cif requires leaf_family in ['survival', 'aft', 'cure', 'spline']".into());
        }
        Ok(x.iter()
            .map(|row| {
                let node = &self.nodes[self.leaf_index(row)];
                node.leaf
                    .as_ref()
                    .expect("tree invariant: leaf holds a model")
                    .predict_cif_row(times, cause)
            })
            .collect())
    }

    /// Prognostic risk score or predicted median survival time per row.
    pub fn predict_risk(&self, x: &[Vec<Option<f64>>]) -> Result<Vec<f64>, String> {
        if !matches!(self.params.leaf_family, LeafFamily::Survival | LeafFamily::Aft | LeafFamily::Cure | LeafFamily::Spline) {
            return Err("predict_risk requires leaf_family in ['survival', 'aft', 'cure', 'spline']".into());
        }
        Ok(x.iter()
            .map(|row| {
                let idx = self.leaf_index(row);
                let leaf_model = self.nodes[idx].leaf.as_ref().expect("tree invariant: leaf holds a model");
                let row = self.leaf_input(idx, row);
                if let Some((aft, x)) = leaf_model.aft.as_ref().zip(leaf_model.survival_x(&row)).filter(|(a, x)| a.observes(x)) {
                    -aft.predict_median(&x)
                } else if let Some(cure) = &leaf_model.cure {
                    -(1.0 - cure.cure_rate)
                } else if let Some(surv) = &leaf_model.survival {
                    -surv.median_time
                } else {
                    -leaf_model.stats.mean
                }
            })
            .collect())
    }

    /// Individual treatment effect (CATE / uplift) tau = E[Y|T=1, X] - E[Y|T=0, X] per row.
    pub fn predict_uplift(&self, x: &[Vec<Option<f64>>]) -> Result<Vec<f64>, String> {
        Ok(x.iter()
            .map(|row| {
                let idx = self.leaf_index(row);
                self.nodes[idx].leaf
                    .as_ref()
                    .expect("tree invariant: leaf holds a model")
                    .predict_uplift_row(&self.leaf_input(idx, row))
            })
            .collect())
    }

    /// Predict location mu and dispersion sigma (mean, std) per row for heteroscedastic leaves.
    pub fn predict_dist(&self, x: &[Vec<Option<f64>>]) -> Result<Vec<(f64, f64)>, String> {
        Ok(x.iter()
            .map(|row| {
                let idx = self.leaf_index(row);
                self.nodes[idx].leaf
                    .as_ref()
                    .expect("tree invariant: leaf holds a model")
                    .predict_dist_row(&self.leaf_input(idx, row))
            })
            .collect())
    }

    /// Hard binary class labels (0 or 1) per row by thresholding binomial or probit probabilities.
    /// Default threshold is 0.5. Requires `leaf_family='binomial'` or `'probit'`.
    pub fn predict_label(&self, x: &[Vec<Option<f64>>], threshold: f64) -> Result<Vec<usize>, String> {
        if matches!(self.params.leaf, LeafKind::Classifier(_)) && self.params.leaf_family == LeafFamily::Softmax {
            // The most probable class; `threshold` only applies to two classes.
            return Ok(self.predict(x).into_iter().map(|c| c as usize).collect());
        }
        if self.params.leaf_family != LeafFamily::Binomial && self.params.leaf_family != LeafFamily::Probit {
            return Err("predict_label requires leaf_family='binomial' or 'probit'".into());
        }
        if threshold <= 0.0 || threshold >= 1.0 || threshold.is_nan() {
            return Err("threshold must be in (0, 1)".into());
        }
        let probs = self.predict(x);
        Ok(probs.into_iter()
            .map(|p| if p >= threshold { 1 } else { 0 })
            .collect())
    }

    /// Prediction interval `(lower, upper)` per row at the requested coverage level
    /// (e.g. `coverage = 0.90` for a 90% interval, spanning [0.05, 0.95] quantiles).
    /// Uses each leaf's t-digest. Returns `(NaN, NaN)` if leaf digest was dropped.
    pub fn predict_interval(&self, x: &[Vec<Option<f64>>], coverage: f64) -> Result<Vec<(f64, f64)>, String> {
        if coverage <= 0.0 || coverage >= 1.0 || coverage.is_nan() {
            return Err("coverage must be in (0, 1)".into());
        }
        let alpha = (1.0 - coverage) / 2.0;
        let lo_tau = alpha;
        let hi_tau = 1.0 - alpha;
        Ok(x.iter()
            .map(|row| {
                let idx = self.leaf_index(row);
                let leaf = self.nodes[idx]
                    .leaf
                    .as_ref()
                    .expect("tree invariant: leaf holds a model");
                let lo = leaf.stats.quantile(lo_tau).unwrap_or(f64::NAN);
                let hi = leaf.stats.quantile(hi_tau).unwrap_or(f64::NAN);
                (lo, hi)
            })
            .collect())
    }

    /// Fitted conditional distribution P(Y <= value), not an empirical digest.
    /// Defined for binomial and Poisson leaves; Gaussian keeps empirical quantiles.
    pub fn cdf(&self, x: &[Vec<Option<f64>>], value: f64) -> Result<Vec<f64>, String> {
        if self.params.leaf_family == LeafFamily::Gaussian {
            return Err("cdf requires a binomial or poisson leaf family".into());
        }
        if value.is_nan() {
            return Err("cdf value must not be NaN".into());
        }
        if self.params.leaf_family != LeafFamily::NegativeBinomial {
            return Ok(self.predict(x).into_iter()
                .map(|mean| self.params.leaf_family.cdf(mean, value))
                .collect());
        }
        let entries = self.leaf_entries();
        self.predict(x)
            .into_iter()
            .zip(self.apply(x))
            .map(|(mean, leaf_id)| {
                let alpha = entries
                    .iter()
                    .find(|(_, _, id, _)| *id == leaf_id)
                    .and_then(|(leaf, ..)| leaf.linear.as_ref()?.dispersion_info.as_ref())
                    .map(|d| d.value)
                    .or(self.params.nb_alpha)
                    .ok_or_else(|| format!("leaf {leaf_id} has no dispersion estimate; fix nb_alpha to use cdf"))?;
                Ok(crate::family::nb2_cdf(mean, alpha, value))
            })
            .collect()
    }

    /// All splits in the tree (introspection / structure recovery).
    pub fn splits(&self) -> Vec<Split> {
        let seen = self.reachable();
        (0..self.nodes.len())
            .filter(|&i| seen[i])
            .filter_map(|i| self.nodes[i].split)
            .collect()
    }

    /// Evaluation paths represented by retained splits.
    ///
    /// This is intentionally narrower than a scan execution trace. A tree
    /// can evaluate candidates without retaining a split, so this diagnostic
    /// never claims that an unselected path ran.
    pub fn retained_split_paths(&self) -> Vec<String> {
        let mut paths = std::collections::BTreeSet::new();
        for split in self.splits() {
            let path = if split.oblique.is_some() {
                "oblique"
            } else if self.params.dtypes.get(split.col) == Some(&crate::split::ColType::Categorical) {
                "categorical_partition"
            } else if self.params.split_eval == SplitEval::Histogram
                && crate::split::uses_histogram_split(&self.params.gain)
            {
                "histogram"
            } else if self.params.split_eval == SplitEval::Exhaustive {
                "exhaustive"
            } else {
                "raw"
            };
            paths.insert(path.to_string());
        }
        paths.into_iter().collect()
    }

    /// Evaluation paths executed by candidate scans, including rejected scans.
    pub fn scan_paths(&self) -> Vec<String> {
        let mut paths = std::collections::BTreeSet::new();
        for profile in &self.profiles {
            paths.extend(profile.scan_paths.iter().cloned());
        }
        paths.into_iter().collect()
    }

    /// Maximum realized non-empty histogram-bin count observed per feature.
    /// The vector aligns with the fitted feature columns. Zero means that no
    /// histogram scan ran for that feature.
    pub fn realized_bin_counts(&self) -> Vec<usize> {
        let mut counts = vec![0usize; self.col_names.len()];
        for profile in &self.profiles {
            for &(col, bins) in &profile.realized_bins {
                if let Some(out) = counts.get_mut(col) {
                    *out = (*out).max(bins);
                }
            }
        }
        counts
    }

    /// Root node split (first decision boundary), if the tree split.
    pub fn root_split(&self) -> Option<Split> {
        self.nodes.get(self.root).and_then(|n| n.split)
    }

    /// Node training profiles (introspection / gates / timing diagnostics).
    pub fn profiles(&self) -> &[NodeProfile] {
        &self.profiles
    }

    /// SPORF oblique projections referenced by `Split::oblique`.
    pub fn oblique_parts(&self) -> &[crate::split::ObliqueProjection] {
        &self.oblique_parts
    }

    pub fn fast_interactions(&self) -> &[crate::fast_interaction::FastInteraction] {
        &self.fast_interactions
    }

    /// Feature importance — each column's share of the total split gain
    /// (rpart's "variable importance": summed goodness of split). Returns
    /// (column name, share) pairs sorted descending; shares sum to 1.
    pub fn feature_importances(&self) -> Vec<(String, f64)> {
        let mut totals = vec![0.0f64; self.col_names.len()];
        let mut sum = 0.0;
        let seen = self.reachable();
        for (i, nd) in self.nodes.iter().enumerate() {
            if !seen[i] {
                continue;
            }
            if let Some(sp) = nd.split {
                totals[sp.col] += sp.gain;
                sum += sp.gain;
            }
        }
        let mut out: Vec<(String, f64)> = self
            .col_names
            .iter()
            .enumerate()
            .map(|(j, name)| (name.clone(), if sum > 0.0 { totals[j] / sum } else { 0.0 }))
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    /// Break one prediction into path contributions (DALEX-style break-down
    /// for trees): `baseline` is the training mean; each split on the row's
    /// route contributes (child node mean − parent node mean) to its column,
    /// in path order; `residual` is the within-leaf model adjustment. They
    /// telescope: baseline + Σ steps + residual == prediction.
    pub fn break_down(&self, x: &[Option<f64>]) -> Result<BreakDown, String> {
        // Inner nodes keep no class shares; their mean is a mean class code.
        if self.params.leaf_family == LeafFamily::Softmax {
            return Err("break_down on a softmax tree is not currently implemented".into());
        }
        let mut node = &self.nodes[self.root];
        let baseline = node.stats.mean;
        let mut steps: Vec<(usize, f64)> = Vec::new();
        while let (Some(sp), Some(l), Some(r)) = (&node.split, node.left, node.right) {
            let go_left = if let Some(ob_idx) = sp.oblique {
                let proj = &self.oblique_parts[ob_idx];
                let mut sum = 0.0;
                let mut has_na = false;
                for (&c, &w) in proj.cols.iter().zip(proj.weights.iter()) {
                    match x.get(c).and_then(|v| *v) {
                        Some(v) => sum += w * v,
                        None => { has_na = true; break; }
                    }
                }
                if has_na {
                    self.surrogate_left(x, sp)
                } else {
                    sum <= sp.threshold
                }
            } else {
                match x.get(sp.col).and_then(|v| *v) {
                    Some(v) => self.goes_left(sp, v),
                    None => self.surrogate_left(x, sp),
                }
            };
            let child = &self.nodes[if go_left { l } else { r }];
            steps.push((sp.col, child.stats.mean - node.stats.mean));
            node = child;
        }
        let prediction = node
            .leaf
            .as_ref()
            .expect("tree invariant: leaf holds a model")
            .predict(x);
        Ok(BreakDown {
            baseline,
            steps,
            residual: prediction - node.stats.mean,
            prediction,
        })
    }

    /// Exact TreeSHAP feature attributions for a single row prediction.
    ///
    /// Computes exact Shapley values $\phi_j$ in $O(L \cdot D^2)$ time:
    /// efficiency invariant: `base_value + \sum \phi_j == prediction`.
    pub fn shapley(&self, x: &[Option<f64>]) -> Shapley {
        let seen = self.reachable();
        let mut ev = 0.0;
        let mut total_w = 0.0;
        for (i, nd) in self.nodes.iter().enumerate() {
            if seen[i] && nd.left.is_none() && nd.right.is_none() {
                if let Some(leaf) = &nd.leaf {
                    let n = nd.n as f64;
                    ev += n * leaf.predict(x);
                    total_w += n;
                }
            }
        }
        let base_value = if total_w > 0.0 { ev / total_w } else { self.nodes[self.root].stats.mean };

        let mut phi = vec![0.0f64; self.col_names.len()];
        let path = TreeShapPath::new();
        tree_shap_recurse(self, self.root, path, x, &mut phi);

        let prediction = self.predict(&[x.to_vec()])[0];
        let values: Vec<(usize, f64)> = (0..self.col_names.len())
            .map(|j| (j, phi[j]))
            .collect();

        Shapley {
            base_value,
            values,
            prediction,
        }
    }

    /// Mean absolute Shapley feature importance across a dataset:
    /// $\frac{1}{N} \sum_{i=1}^N |\phi_{i, j}|$, sorted descending by importance.
    pub fn shapley_importance(&self, x: &[Vec<Option<f64>>]) -> Vec<(String, f64)> {
        if x.is_empty() {
            return self.col_names.iter().map(|n| (n.clone(), 0.0)).collect();
        }
        let mut sum_abs = vec![0.0f64; self.col_names.len()];
        for row in x {
            let sh = self.shapley(row);
            for &(col, val) in &sh.values {
                sum_abs[col] += val.abs();
            }
        }
        let n = x.len() as f64;
        let mut out: Vec<(String, f64)> = self
            .col_names
            .iter()
            .enumerate()
            .map(|(j, name)| (name.clone(), sum_abs[j] / n))
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    /// Permutation feature importance: per-column validation loss degradation
    /// when the column is shuffled across rows. Returns `(column_name, degradation)`
    /// sorted descending.
    pub fn permutation_importance(
        &self,
        x: &[Vec<Option<f64>>],
        y: &[Option<f64>],
        metric: &str,
        n_repeats: usize,
        seed: u64,
    ) -> Result<Vec<(String, f64)>, String> {
        let n = x.len();
        if n == 0 || y.len() != n {
            return Err("x and y must have equal non-zero length".to_string());
        }
        let n_cols = self.col_names.len();
        let base_preds = self.predict(x);

        let loss_fn = |preds: &[f64]| -> Result<f64, String> {
            match metric {
                "rmse" => {
                    let mut sum_sq = 0.0;
                    let mut count = 0.0;
                    for (&t, &p) in y.iter().zip(preds.iter()) {
                        if let Some(act) = t {
                            sum_sq += (act - p).powi(2);
                            count += 1.0;
                        }
                    }
                    if count == 0.0 {
                        return Err("no valid targets".into());
                    }
                    Ok((sum_sq / count).sqrt())
                }
                "mae" => {
                    let mut sum_abs = 0.0;
                    let mut count = 0.0;
                    for (&t, &p) in y.iter().zip(preds.iter()) {
                        if let Some(act) = t {
                            sum_abs += (act - p).abs();
                            count += 1.0;
                        }
                    }
                    if count == 0.0 {
                        return Err("no valid targets".into());
                    }
                    Ok(sum_abs / count)
                }
                "r2" => {
                    let mut sum_y = 0.0;
                    let mut count = 0.0;
                    for &t in y {
                        if let Some(act) = t {
                            sum_y += act;
                            count += 1.0;
                        }
                    }
                    let mean_y = sum_y / count;
                    let mut ss_tot = 0.0;
                    let mut ss_res = 0.0;
                    for (&t, &p) in y.iter().zip(preds.iter()) {
                        if let Some(act) = t {
                            ss_tot += (act - mean_y).powi(2);
                            ss_res += (act - p).powi(2);
                        }
                    }
                    if ss_tot == 0.0 {
                        Ok(1.0)
                    } else {
                        Ok(1.0 - ss_res / ss_tot)
                    }
                }
                "logloss" => {
                    let mut loss = 0.0;
                    let mut count = 0.0;
                    for (&t, &p) in y.iter().zip(preds.iter()) {
                        if let Some(act) = t {
                            let p_clamped = p.clamp(1e-15, 1.0 - 1e-15);
                            loss += -act * p_clamped.ln() - (1.0 - act) * (1.0 - p_clamped).ln();
                            count += 1.0;
                        }
                    }
                    if count == 0.0 {
                        return Err("no valid targets".into());
                    }
                    Ok(loss / count)
                }
                other => Err(format!("unknown permutation metric: '{other}'")),
            }
        };

        let base_loss = loss_fn(&base_preds)?;
        let mut total_deg = vec![0.0f64; n_cols];
        let repeats = n_repeats.max(1);

        for j in 0..n_cols {
            for r in 0..repeats {
                // Deterministic Fisher-Yates shuffle of column j
                let mut perm_indices: Vec<usize> = (0..n).collect();
                let mut state = seed.wrapping_add((j as u64 + 1) * 31337).wrapping_add(r as u64 * 7919);
                for i in (1..n).rev() {
                    // xorshift64
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let pick = (state as usize) % (i + 1);
                    perm_indices.swap(i, pick);
                }

                // Construct permuted column inputs on-the-fly
                let mut perm_x = x.to_vec();
                for i in 0..n {
                    perm_x[i][j] = x[perm_indices[i]][j];
                }
                let perm_preds = self.predict(&perm_x);
                let perm_loss = loss_fn(&perm_preds)?;

                let deg = if metric == "r2" {
                    base_loss - perm_loss // For R2: degradation is drop in R2
                } else {
                    perm_loss - base_loss // For loss: degradation is increase in loss
                };
                total_deg[j] += deg;
            }
        }

        let mut out: Vec<(String, f64)> = self
            .col_names
            .iter()
            .enumerate()
            .map(|(j, name)| (name.clone(), total_deg[j] / repeats as f64))
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(out)
    }

    /// Unified feature importance accessor: `method` in `["gain", "shapley", "permutation"]`.
    pub fn feature_importance_by(
        &self,
        method: &str,
        x: Option<&[Vec<Option<f64>>]>,
        y: Option<&[Option<f64>]>,
    ) -> Result<Vec<(String, f64)>, String> {
        match method {
            "gain" => Ok(self.feature_importances()),
            "shapley" => {
                let x_data = x.ok_or_else(|| "feature_importance(method='shapley') requires X".to_string())?;
                Ok(self.shapley_importance(x_data))
            }
            "permutation" => {
                let x_data = x.ok_or_else(|| "feature_importance(method='permutation') requires X".to_string())?;
                let y_data = y.ok_or_else(|| "feature_importance(method='permutation') requires y".to_string())?;
                self.permutation_importance(x_data, y_data, "rmse", 5, 42)
            }
            other => Err(format!(
                "unknown importance method '{other}'; expected 'gain', 'shapley', or 'permutation'"
            )),
        }
    }

    /// Split columns along each root→leaf path — introspection for
    /// constraint checking (interaction groups: every path must stay within
    /// one group) and structure recovery.
    pub fn split_paths(&self) -> Vec<Vec<usize>> {
        fn walk(
            nodes: &[Node],
            i: usize,
            path: &mut Vec<usize>,
            out: &mut Vec<Vec<usize>>,
        ) {
            let n = &nodes[i];
            match (&n.split, n.left, n.right) {
                (Some(sp), Some(l), Some(r)) => {
                    path.push(sp.col);
                    walk(nodes, l, path, out);
                    walk(nodes, r, path, out);
                    path.pop();
                }
                _ => out.push(path.clone()),
            }
        }
        let mut out = Vec::new();
        walk(&self.nodes, self.root, &mut Vec::new(), &mut out);
        out
    }

    /// Leaf models with their row counts.
    pub fn leaves(&self) -> Vec<(&LeafModel, usize)> {
        let seen = self.reachable();
        (0..self.nodes.len())
            .filter(|&i| seen[i])
            .filter_map(|i| self.nodes[i].leaf.as_ref().map(|m| (m, self.nodes[i].n)))
            .collect()
    }

    /// Leaf models with their row counts, leaf IDs, and node indices:
    /// `(leaf_model, n_rows, leaf_id, node_idx)`.
    pub fn leaf_entries(&self) -> Vec<(&LeafModel, usize, usize, usize)> {
        let seen = self.reachable();
        let mut entries: Vec<_> = (0..self.nodes.len())
            .filter(|&i| seen[i] && self.nodes[i].leaf.is_some())
            .map(|i| {
                (
                    self.nodes[i].leaf.as_ref().unwrap(),
                    self.nodes[i].n,
                    self.nodes[i].leaf_id.unwrap_or(0),
                    i,
                )
            })
            .collect();
        entries.sort_by_key(|e| e.2);
        entries
    }

    /// Return the leaf_id (0..n_leaves-1) for each input row.
    pub fn apply(&self, x: &[Vec<Option<f64>>]) -> Vec<usize> {
        x.iter()
            .map(|row| {
                let node_idx = self.leaf_index(row);
                self.nodes[node_idx].leaf_id.unwrap_or(0)
            })
            .collect()
    }

    /// Return row indices grouped by leaf_id: leaf_id -> [row_indices].
    pub fn leaf_samples(&self, x: &[Vec<Option<f64>>]) -> std::collections::BTreeMap<usize, Vec<usize>> {
        let mut map = std::collections::BTreeMap::new();
        for (i, row) in x.iter().enumerate() {
            let node_idx = self.leaf_index(row);
            let leaf_id = self.nodes[node_idx].leaf_id.unwrap_or(0);
            map.entry(leaf_id).or_insert_with(Vec::new).push(i);
        }
        map
    }

    /// Leaf IDs of all active leaves in canonical order.
    pub fn leaf_ids(&self) -> Vec<usize> {
        let seen = self.reachable();
        (0..self.nodes.len())
            .filter(|&i| seen[i] && self.nodes[i].leaf.is_some())
            .map(|i| self.nodes[i].leaf_id.unwrap_or(0))
            .collect()
    }

    /// Assign canonical 0-indexed leaf IDs (0..n_leaves-1) in left-to-right DFS order.
    pub(crate) fn assign_leaf_ids(&mut self) {
        let mut leaf_counter = 0;
        let mut stack = vec![self.root];
        let mut dfs_leaves = Vec::new();
        while let Some(i) = stack.pop() {
            let nd = &self.nodes[i];
            match (nd.left, nd.right) {
                (Some(l), Some(r)) => {
                    stack.push(r);
                    stack.push(l);
                }
                _ => {
                    if nd.leaf.is_some() {
                        dfs_leaves.push(i);
                    }
                }
            }
        }
        for node_idx in dfs_leaves {
            self.nodes[node_idx].leaf_id = Some(leaf_counter);
            leaf_counter += 1;
        }
    }

    /// Number of leaves.
    pub fn n_leaves(&self) -> usize {
        self.leaves().len()
    }

    /// Per-node timings (every critical event, every level).
    pub fn profile_nodes(&self) -> &[NodeProfile] {
        &self.profiles
    }

    /// Timings aggregated per depth level.
    pub fn profile(&self) -> Vec<DepthProfile> {
        let mut levels: Vec<DepthProfile> = Vec::new();
        for p in &self.profiles {
            while levels.len() <= p.depth {
                levels.push(DepthProfile {
                    depth: levels.len(),
                    ..Default::default()
                });
            }
            let l = &mut levels[p.depth];
            l.nodes += 1;
            l.rows += p.rows;
            l.cols += p.cols;
            l.candidates += p.candidates;
            l.group_ns += p.group_ns;
            l.scan_ns += p.scan_ns;
            l.leaf_ns += p.leaf_ns;
        }
        levels
    }

    /// Extract a C5.0-style rule set from this fitted tree.
    ///
    /// Each root-to-leaf path becomes an IF-THEN rule that carries its leaf
    /// model, so a rule predicts exactly what `predict` does for a row routed
    /// to that leaf. With `prune = false` the rules are one per leaf and form a
    /// partition (for rows without missing split values). With data `x`, `y`,
    /// cover and errors come from the data (regression: MAE and RMSE) and
    /// `prune = true` greedily drops preconditions using Quinlan's pessimistic
    /// error bound (classification) or non-increasing RMSE (regression);
    /// rules left with identical conditions are merged. Without data, cover is
    /// the leaf size and error statistics are `None`.
    /// Survival rule text shows the stored Kaplan-Meier median, or states
    /// that it is not reached; numeric prediction behavior is unchanged.
    pub fn extract_rules(
        &self,
        x: Option<&[Vec<Option<f64>>]>,
        y: Option<&[f64]>,
        prune: bool,
        cf: f64,
    ) -> crate::rules::RuleSet {
        use crate::rules::{cf_to_z, pessimistic_error_bound, rule_stats, Rule, RuleCondition, RuleSet, RuleTarget};

        let mut raw_rules: Vec<Rule> = Vec::new();
        let mut path: Vec<RuleCondition> = Vec::new();
        self.traverse_for_rules(self.root, &mut path, &mut raw_rules);

        let family = self.params.leaf_family;
        let target = match family {
            LeafFamily::Binomial | LeafFamily::Probit => RuleTarget::Binary,
            LeafFamily::Softmax => RuleTarget::Class,
            _ => RuleTarget::Regression,
        };
        // Default rule = the root prediction: training mean / probability from
        // the root's stored stats; majority class (softmax) or cover-weighted
        // median time (survival), whose root mean is not a prediction.
        let default_prediction = match family {
            LeafFamily::Softmax => {
                let mut votes: Vec<(f64, usize)> = Vec::new();
                for r in &raw_rules {
                    match votes.iter_mut().find(|v| v.0 == r.prediction) {
                        Some(v) => v.1 += r.cover,
                        None => votes.push((r.prediction, r.cover)),
                    }
                }
                votes.iter().max_by_key(|v| v.1).map_or(0.0, |v| v.0)
            }
            LeafFamily::Survival => {
                let n: usize = raw_rules.iter().map(|r| r.cover).sum();
                raw_rules.iter().map(|r| r.prediction * r.cover as f64).sum::<f64>() / n.max(1) as f64
            }
            _ => self.nodes[self.root].stats.mean,
        };

        let z = cf_to_z(cf);
        let data = x.zip(y);
        let mut final_rules: Vec<Rule> = Vec::new();
        for mut rule in raw_rules {
            rule.simplify_conditions();
            if let (Some((x_data, y_data)), Some(leaf)) = (data, rule.leaf.clone()) {
                let apply = |rule: &mut Rule, st: crate::rules::RuleStats| {
                    rule.cover = st.cover;
                    rule.errors = st.errors;
                    rule.mae = st.mae;
                    rule.rmse = st.rmse;
                    rule.confidence = st
                        .errors
                        .map(|e| (1.0 - pessimistic_error_bound(e, st.cover, z)).max(0.01));
                };
                let mut st = rule_stats(&rule.conditions, &leaf, x_data, y_data, target);
                apply(&mut rule, st.clone());
                if prune {
                    let mut i = 0;
                    while rule.conditions.len() > 1 && i < rule.conditions.len() {
                        let mut trial = rule.conditions.clone();
                        trial.remove(i);
                        let t = rule_stats(&trial, &leaf, x_data, y_data, target);
                        let better = t.cover > 0
                            && match (t.errors, st.errors, t.rmse, st.rmse) {
                                (Some(te), Some(se), _, _) => {
                                    pessimistic_error_bound(te, t.cover, z)
                                        <= pessimistic_error_bound(se, st.cover, z)
                                }
                                (_, _, Some(tr), Some(sr)) => tr <= sr,
                                _ => false,
                            };
                        if better {
                            rule.conditions = trial;
                            st = t.clone();
                            apply(&mut rule, t);
                        } else {
                            i += 1;
                        }
                    }
                }
            }
            final_rules.push(rule);
        }

        final_rules.sort_by(|a, b| {
            b.rank()
                .partial_cmp(&a.rank())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.cover.cmp(&a.cover))
        });
        // Pruning can reduce two leaves to the same conditions; keep the best.
        let mut seen = std::collections::HashSet::new();
        final_rules.retain(|r| {
            let mut key: Vec<String> = r.conditions.iter().map(|c| format!("{c:?}")).collect();
            key.sort();
            seen.insert(key)
        });
        for (i, r) in final_rules.iter_mut().enumerate() {
            r.id = i + 1;
        }

        let default_confidence = match (target, y) {
            (RuleTarget::Regression, _) | (_, None) => None,
            (_, Some([])) => None,
            (RuleTarget::Binary, Some(yd)) => {
                let d = default_prediction >= 0.5;
                Some(yd.iter().filter(|&&v| (v >= 0.5) == d).count() as f64 / yd.len() as f64)
            }
            (RuleTarget::Class, Some(yd)) => Some(
                yd.iter().filter(|&&v| (v - default_prediction).abs() < 1e-9).count() as f64
                    / yd.len() as f64,
            ),
        };

        RuleSet {
            rules: final_rules,
            default_prediction,
            default_confidence,
            col_names: self.col_names.clone(),
        }
    }

    fn traverse_for_rules(
        &self,
        node_idx: usize,
        path: &mut Vec<crate::rules::RuleCondition>,
        rules: &mut Vec<crate::rules::Rule>,
    ) {
        use crate::rules::{ConditionOp, Rule, RuleCondition};

        let node = &self.nodes[node_idx];
        match (&node.split, node.left, node.right) {
            (Some(sp), Some(left_idx), Some(right_idx)) => {
                let col_name = self
                    .col_names
                    .get(sp.col)
                    .cloned()
                    .unwrap_or_else(|| format!("x{}", sp.col));

                let grid = crate::split::grid_of(&self.params.dtypes, self.params.split_precision, sp.col);
                let left_cond = if let Some(cat_idx) = sp.cat {
                    let set = self.cat_parts.get(cat_idx).cloned().unwrap_or_default();
                    RuleCondition {
                        col: sp.col,
                        col_name: col_name.clone(),
                        labels: Some(set.iter().map(|&v| self.level_label(sp.col, v)).collect()),
                        op: ConditionOp::InSet(set),
                        threshold: 0.0,
                        grid: None,
                    }
                } else {
                    RuleCondition {
                        col: sp.col,
                        col_name: col_name.clone(),
                        op: ConditionOp::LessOrEqual,
                        threshold: sp.threshold,
                        grid,
                        labels: None,
                    }
                };

                let right_cond = if let Some(cat_idx) = sp.cat {
                    let set = self.cat_parts.get(cat_idx).cloned().unwrap_or_default();
                    RuleCondition {
                        col: sp.col,
                        col_name,
                        labels: Some(set.iter().map(|&v| self.level_label(sp.col, v)).collect()),
                        op: ConditionOp::NotInSet(set),
                        threshold: 0.0,
                        grid: None,
                    }
                } else {
                    RuleCondition {
                        col: sp.col,
                        col_name,
                        op: ConditionOp::GreaterThan,
                        threshold: sp.threshold,
                        grid,
                        labels: None,
                    }
                };

                path.push(left_cond);
                self.traverse_for_rules(left_idx, path, rules);
                path.pop();

                path.push(right_cond);
                self.traverse_for_rules(right_idx, path, rules);
                path.pop();
            }
            _ => {
                // Row-dependent leaf models have no single value: show the leaf mean.
                let nominal = node.leaf.as_ref().map_or(node.stats.mean, |l| {
                    if l.linear.is_some() || l.mars.is_some() || l.knn.is_some() {
                        l.center.unwrap_or(l.stats.mean)
                    } else {
                        l.predict(&[])
                    }
                });
                rules.push(Rule {
                    id: rules.len() + 1,
                    conditions: path.clone(),
                    prediction: nominal,
                    cover: node.n,
                    errors: None,
                    confidence: None,
                    mae: None,
                    rmse: None,
                    leaf_id: node.leaf_id.unwrap_or(0),
                    leaf: node.leaf.clone(),
                });
            }
        }
    }

    /// Predict with Cubist-style k-NN sample neighbor adjustment.
    ///
    /// For each query row x_0:
    /// 1. Compute tree base prediction y_hat(x_0).
    /// 2. If neighbors > 0 and training memory is available, find the k nearest
    ///    training instances using normalized Manhattan distance.
    /// 3. Compute distance-weighted mean of training residuals:
    ///    w_i = 1 / (d(x_0, x_i) + 1e-5), delta = sum(w_i * (y_i - y_hat(x_i))) / sum(w_i).
    /// 4. Return y_hat(x_0) + delta.
    pub fn predict_adjusted(&self, x: &[Vec<Option<f64>>], neighbors: usize) -> Vec<f64> {
        let base_preds = self.predict(x);
        if neighbors == 0 {
            return base_preds;
        }
        let mem = match &self.training_memory {
            Some(m) if !m.x.is_empty() => m,
            _ => return base_preds,
        };

        let k = neighbors.min(mem.x.len());
        let d_cols = self.col_names.len();
        let mut adjusted = Vec::with_capacity(x.len());

        for (row_idx, row) in x.iter().enumerate() {
            let base_pred = base_preds[row_idx];
            if !base_pred.is_finite() {
                adjusted.push(base_pred);
                continue;
            }

            // Compute distance from `row` to each training sample in `mem`
            let mut dists: Vec<(f64, usize)> = mem
                .x
                .iter()
                .enumerate()
                .map(|(train_idx, train_row)| {
                    let mut dist_sum = 0.0;
                    let mut p_count = 0.0;
                    for j in 0..d_cols {
                        let scale = mem.col_stds.get(j).copied().unwrap_or(1.0);
                        match (row.get(j).and_then(|&v| v), train_row.get(j).and_then(|&v| v)) {
                            (Some(a), Some(b)) => {
                                dist_sum += (a - b).abs() / scale;
                                p_count += 1.0;
                            }
                            (None, None) => {}
                            _ => {
                                dist_sum += 1.0;
                                p_count += 1.0;
                            }
                        }
                    }
                    let avg_dist = if p_count > 0.0 { dist_sum / p_count } else { 1.0 };
                    (avg_dist, train_idx)
                })
                .collect();

            // Select top-k smallest distances
            dists.select_nth_unstable_by(k - 1, |a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut w_sum = 0.0;
            let mut weighted_res_sum = 0.0;
            for i in 0..k {
                let (dist, train_idx) = dists[i];
                let weight = 1.0 / (dist + 1e-5);
                let residual = mem.y[train_idx] - mem.base_preds[train_idx];
                weighted_res_sum += weight * residual;
                w_sum += weight;
            }

            let delta = if w_sum > 0.0 {
                weighted_res_sum / w_sum
            } else {
                0.0
            };

            adjusted.push(base_pred + delta);
        }

        adjusted
    }

    fn refresh_convergence_log(&mut self) {
        self.trace.retain(|s| !s.starts_with("[linear convergence]"));
        if self.params.leaf != LeafKind::Linear { return; }
        let lines: Vec<_> = self.leaf_entries().iter().map(|(leaf, _, id, _)|
            format!("[linear convergence] leaf={id} {}", leaf.convergence_text())
        ).collect();
        self.trace.extend(lines);
    }

    /// Format a leaf's model as an R `summary(lm)` / Python `statsmodels`-style table.
    /// Adds the secondary (missing-value) model and missing-value warnings when present.
    pub fn leaf_summary(&self, leaf_id: usize) -> Result<String, String> {
        let mut out = self.leaf_summary_core(leaf_id)?;
        let Some((leaf, _, _, _)) = self.leaf_entries().into_iter().find(|e| e.2 == leaf_id) else {
            return Ok(out);
        };
        if self.params.leaf == LeafKind::Linear {
            out.push_str(&format!("\nSolver: {}\n", leaf.convergence_text()));
        }
        let names = self.leaf_col_names(leaf);
        let name = |j: usize| names.get(j).cloned().unwrap_or_else(|| format!("x{j}"));
        if let Some(message) = self.ignored_categorical_warning().filter(|_| self.params.leaf == LeafKind::Mars) {
            out.push_str(&format!("\n{message}\n"));
        }
        if let Some(e) = leaf.encoding.as_ref().filter(|e| !e.terms.is_empty()) {
            let baselines = e.baselines(&self.col_names, &self.category_levels);
            out.push_str(&format!("\nCategorical encoding: {}", e.scheme.name()));
            if !baselines.is_empty() {
                out.push_str(&format!(" (baseline {})", baselines.join(", ")));
            }
            out.push('\n');
            if e.scheme.uses_target() {
                out.push_str("Columns marked '~' are built from the target: they have no valid standard error, t or p value.\n");
            }
        }
        if let Some(fb) = &leaf.na_fallback {
            let m = &fb.model;
            out.push_str(&format!(
                "\nSecondary model for rows with missing values (n={}, columns: {}):\n  {:<18} {:>12.4}\n",
                fb.n,
                m.cols.iter().map(|&j| name(j)).collect::<Vec<_>>().join(", "),
                "(Intercept)",
                m.intercept
            ));
            for (&j, &b) in m.cols.iter().zip(&m.coef) {
                out.push_str(&format!("  {:<18} {:>12.4}\n", name(j), b));
            }
            out.push_str("Rows missing any other leaf column get the leaf mean.\n");
        }
        for note in &leaf.na_notes {
            out.push_str(&format!("Warning: {}\n", note.text(&self.col_names)));
        }
        Ok(out)
    }

    /// The warning for categorical columns with more levels in a leaf than it
    /// gives terms to, or `None`.
    pub fn pooled_level_warning(&self) -> Option<String> {
        use crate::leaf_encoding::{TermLevel, MAX_LEAF_LEVELS};
        let mut columns: Vec<&str> = self
            .leaves()
            .iter()
            .filter_map(|(leaf, _)| leaf.encoding.as_ref())
            .flat_map(|e| e.terms.iter().filter(|t| t.level == TermLevel::Other))
            .map(|t| self.col_names[t.col].as_str())
            .collect();
        columns.sort_unstable();
        columns.dedup();
        (!columns.is_empty()).then(|| {
            format!(
                "categorical column(s) {} have more than {MAX_LEAF_LEVELS} levels in a leaf; the rarest share one '[other]' term",
                columns.join(", ")
            )
        })
    }

    /// The warning naming the categorical columns that MARS, ordinal and
    /// discriminant leaves do not use yet, or `None`.
    pub fn ignored_categorical_warning(&self) -> Option<String> {
        use crate::leaf_classical::ClassifierKind;
        let leaf = match self.params.leaf {
            LeafKind::Mars => "mars",
            LeafKind::Classifier(kind) if kind != ClassifierKind::NaiveBayes => kind.name(),
            _ => return None,
        };
        let columns: Vec<&str> = self
            .params
            .dtypes
            .iter()
            .zip(&self.col_names)
            .filter(|(&dtype, _)| dtype == ColType::Categorical)
            .map(|(_, name)| name.as_str())
            .collect();
        (!columns.is_empty()).then(|| {
            format!(
                "categorical column(s) {} are not currently implemented for {leaf} leaves and are not used inside them; the tree can still split on them",
                columns.join(", ")
            )
        })
    }

    /// Every warning about how leaf models treat categorical columns.
    pub fn categorical_leaf_warnings(&self) -> Vec<String> {
        self.pooled_level_warning().into_iter().chain(self.ignored_categorical_warning()).collect()
    }

    /// Names of the columns a leaf model reads: the data columns, then one per
    /// categorical term (`colour[blue]`).
    pub fn leaf_col_names(&self, leaf: &LeafModel) -> Vec<String> {
        match &leaf.encoding {
            Some(e) => e.names(&self.col_names, &self.category_levels),
            None => self.col_names.clone(),
        }
    }

    fn leaf_summary_core(&self, leaf_id: usize) -> Result<String, String> {
        let entries = self.leaf_entries();
        for (leaf_model, n_rows, id, node_idx) in entries {
            if id == leaf_id {
                let title = format!("Leaf Node {} (Leaf ID {}) [n={}]", node_idx, id, n_rows);
                let bar = "======================================================================";
                let sub = "----------------------------------------------------------------------";
                let names = self.leaf_col_names(leaf_model);
                let col_label = |idx: usize| -> String {
                    names
                        .get(idx)
                        .cloned()
                        .unwrap_or_else(|| format!("x{}", idx))
                };

                if let Some(model) = &leaf_model.classifier {
                    let class = |c: usize| {
                        self.class_labels
                            .as_ref()
                            .and_then(|l| l.get(c))
                            .cloned()
                            .unwrap_or_else(|| c.to_string())
                    };
                    return Ok(format!(
                        "{bar}\n{title}\n{sub}\n{} leaf model (n={}, classes={})\n\n{}{bar}",
                        model.kind.name(),
                        n_rows,
                        model.frequencies.len(),
                        model.render(&col_label, &class, &|col, code| {
                            self.category_levels
                                .get(col)
                                .and_then(Option::as_ref)
                                .and_then(|levels| levels.iter().find(|(_, &v)| v as usize == code))
                                .map_or_else(|| format!("level {code}"), |(name, _)| name.clone())
                        })
                    ));
                }

                if let Some(mars) = &leaf_model.mars {
                    let max_degree = mars.basis.iter().map(|b| b.factors.len()).max().unwrap_or(0);
                    let interaction_terms = mars.basis.iter().filter(|b| b.factors.len() > 1).count();
                    let additive_terms = mars.basis.iter().filter(|b| b.factors.len() == 1).count();
                    let mut out = format!(
                        "{bar}\n{title}\n{sub}\nMARS leaf model (n={}, rss={:.4}, gcv={:.4}, max_degree={}, additive_terms={}, interaction_terms={})\n\n",
                        mars.n_train, mars.rss, mars.gcv, max_degree, additive_terms, interaction_terms
                    );
                    out.push_str(&format!("{:<6} {:<6} {:<32} {:>12}\n", "Term", "Order", "Basis", "Coefficient"));
                    for (i, bf) in mars.basis.iter().enumerate() {
                        let coef = mars.coef.get(i).copied().unwrap_or(0.0);
                        let order = bf.factors.len();
                        let desc = if bf.factors.is_empty() {
                            "(Intercept)".to_string()
                        } else {
                            bf.factors
                                .iter()
                                .map(|f| {
                                    let orig_col = leaf_model
                                        .mars_cols
                                        .as_ref()
                                        .and_then(|cols| cols.get(f.feature).copied())
                                        .unwrap_or(f.feature);
                                    let fname = col_label(orig_col);
                                    if f.is_linear {
                                        fname
                                    } else if f.is_forward {
                                        format!("max(0, {} - {:.4})", fname, f.knot)
                                    } else {
                                        format!("max(0, {:.4} - {})", f.knot, fname)
                                    }
                                })
                                .collect::<Vec<_>>()
                                .join(" * ")
                        };
                        out.push_str(&format!("{:<6} {:<6} {:<32} {:>12.4}\n", i, order, desc, coef));
                    }
                    out.push_str("\nInference unavailable: knot locations and basis terms are selected from data; naive OLS standard errors/p-values are invalid without post-selection adjustment.\n");
                    out.push_str(bar);
                    return Ok(out);
                }

                if let Some(knn) = &leaf_model.knn {
                    let feats: Vec<String> = knn.chosen_cols.iter().map(|&c| col_label(c)).collect();
                    let gamma_str = match knn.gamma {
                        Some(g) => format!("{:.4}", g),
                        None => "auto (inverse median distance)".to_string(),
                    };
                    return Ok(format!(
                        "{bar}\n{title}\n{sub}\nk-NN leaf model (k={}, variant={}, metric={:?}, p={:.3}, gamma={}, k_validity={})\nRetained support: samples={}, features=[{}]\nTarget stats: mean={:.4}, std={:.4}, median={:.4}, range=[{:.4}, {:.4}]\nQuery explanation: call explain_knn(row) or leaf_summary(leaf_id, query=row) for neighbor IDs, distances, weights, and aggregation.\n{bar}",
                        knn.k,
                        knn.variant.as_str(),
                        knn.metric,
                        knn.p,
                        gamma_str,
                        knn.k_validity,
                        knn.samples.len(),
                        feats.join(", "),
                        leaf_model.stats.mean,
                        leaf_model.stats.std,
                        leaf_model.stats.median,
                        leaf_model.stats.min,
                        leaf_model.stats.max,
                    ));
                }

                if let Some(aft) = &leaf_model.aft {
                    let mut out = format!(
                        "{bar}\n{title}\n{sub}\nAFT Survival leaf model (dist={:?}, scale={:.4}, n={})\n\n{:<18} {:>12}\n{:<18} {:>12.4}\n",
                        aft.dist, aft.scale, n_rows, "", "Estimate", "(Intercept)", aft.intercept
                    );
                    for (&c_idx, &b) in aft.cols.iter().zip(&aft.coef) {
                        out.push_str(&format!("{:<18} {:>12.4}\n", col_label(c_idx), b));
                    }
                    out.push_str(bar);
                    return Ok(out);
                }

                if let Some(cure) = &leaf_model.cure {
                    let mut out = format!(
                        "{bar}\n{title}\n{sub}\nMixture Cure Survival leaf model (cure_rate={:.4}, n={})\n",
                        cure.cure_rate, n_rows
                    );
                    if let Some(aft) = &cure.aft {
                        out.push_str(&format!("Uncured AFT: dist={:?}, scale={:.4}, intercept={:.4}\n", aft.dist, aft.scale, aft.intercept));
                    } else if let Some(surv) = &cure.survival {
                        let med = if surv.median_reached || surv.survival.iter().any(|&s| s <= 0.5) {
                            format!("{:.4}", surv.median_time)
                        } else {
                            "not reached".to_string()
                        };
                        out.push_str(&format!("Uncured KM median_time={}, timepoints={}\n", med, surv.times.len()));
                    }
                    out.push_str(bar);
                    return Ok(out);
                }

                if let Some(sp) = &leaf_model.spline {
                    let mut out = format!(
                        "{bar}\n{title}\n{sub}\nSpline Survival leaf model (knots={}, n={})\n",
                        sp.knots.len(), n_rows
                    );
                    for (i, &g) in sp.gamma.iter().enumerate() {
                        out.push_str(&format!("  gamma_{}: {:.4}\n", i, g));
                    }
                    for (&c_idx, &b) in sp.cols.iter().zip(&sp.coef) {
                        out.push_str(&format!("  {:<16} {:>12.4}\n", col_label(c_idx), b));
                    }
                    out.push_str(bar);
                    return Ok(out);
                }

                if let Some(surv) = &leaf_model.survival {
                    let n_fit = if leaf_model.stats.n > 0 { leaf_model.stats.n } else { n_rows };
                    let total_events: usize = surv.event_counts.iter().sum();
                    let median_str = if surv.median_reached || surv.survival.iter().any(|&s| s <= 0.5) {
                        format!("{:.4}", surv.median_time)
                    } else {
                        let s_min = surv.survival.last().copied().unwrap_or(1.0);
                        format!("not reached (S_min={:.4} > 0.5)", s_min)
                    };
                    let mut out = format!(
                        "{bar}\n{title}\n{sub}\nSurvival leaf model (n={}, events={}, median_time={})\n\n",
                        n_fit, total_events, median_str
                    );
                    out.push_str(&format!(
                        "{:>10} {:>8} {:>8} {:>10} {:>19} {:>10}\n",
                        "Time", "AtRisk", "Events", "Survival", "95% CI (Greenwood)", "CumHazard"
                    ));
                    let m = surv.times.len();
                    let step = (m / 12).max(1);
                    let format_surv_row = |i: usize| -> String {
                        let ar_str = surv
                            .at_risk
                            .get(i)
                            .copied()
                            .filter(|v| v.is_finite())
                            .map_or_else(|| "N/A".to_string(), |v| format!("{v:.1}"));
                        let ev_str = surv
                            .events_at_time
                            .get(i)
                            .copied()
                            .filter(|v| v.is_finite())
                            .map_or_else(|| "N/A".to_string(), |v| format!("{v:.1}"));
                        let s = surv.survival[i];
                        let se = surv.survival_se.get(i).copied().unwrap_or(f64::NAN);
                        let ci_str = if se.is_finite() {
                            let lo = (s - 1.96 * se).clamp(0.0, 1.0);
                            let hi = (s + 1.96 * se).clamp(0.0, 1.0);
                            format!("[{:.4}, {:.4}]", lo, hi)
                        } else {
                            "unavailable".to_string()
                        };
                        format!(
                            "{:>10.4} {:>8} {:>8} {:>10.4} {:>19} {:>10.4}\n",
                            surv.times[i], ar_str, ev_str, s, ci_str, surv.cum_hazard[i]
                        )
                    };
                    for i in (0..m).step_by(step) {
                        out.push_str(&format_surv_row(i));
                    }
                    if m > 1 && (m - 1) % step != 0 {
                        out.push_str(&format_surv_row(m - 1));
                    }
                    out.push_str("\nAssumptions: non-informative censoring, independent observations, Greenwood asymptotic 95% CI.\n");
                    out.push_str(bar);
                    return Ok(out);
                }

                if let Some(sm) = &leaf_model.softmax {
                    let class_name = |c_idx: usize| -> String {
                        self.class_labels
                            .as_ref()
                            .and_then(|l| l.get(c_idx))
                            .cloned()
                            .unwrap_or_else(|| c_idx.to_string())
                    };
                    let parameterization = if sm.linear_models.is_some() {
                        format!("multinomial logit (class {} is the reference)", class_name(0))
                    } else {
                        "class frequencies".to_string()
                    };
                    let mut out = format!(
                        "{bar}\n{title}\n{sub}\nSoftmax leaf model (n={}, classes={})\nParameterization: {}\n\n{:<14} {:>12}\n",
                        n_rows, sm.n_classes, parameterization, "Class", "Prob"
                    );
                    let reported = leaf_model.class_frequencies().unwrap_or_default();
                    for (c_idx, &p) in reported.iter().enumerate() {
                        out.push_str(&format!("{:<14} {:>12.4}\n", class_name(c_idx), p));
                    }
                    if let Some(c) = &leaf_model.class_smooth {
                        out.push_str(&format!(
                            "\nProbabilities are smoothed: p = (n*p + m*share)/(n + m), n={}, m={}, shares={:?}\n",
                            c.n, c.m, c.shares
                        ));
                    }
                    if let Some(lms) = &sm.linear_models {
                        out.push_str(&format!(
                            "\nMultinomial log-odds relative to class {} (estimates only):\n",
                            class_name(0)
                        ));
                        for (c_idx, lm) in lms.iter().enumerate() {
                            if c_idx == 0 {
                                out.push_str(&format!(
                                    "Class {} (reference):\n  {:<18} {:>12.4}\n",
                                    class_name(c_idx),
                                    "(Intercept)",
                                    lm.intercept
                                ));
                                continue;
                            }
                            out.push_str(&format!(
                                "Class {}:\n  {:<18} {:>12.4}\n",
                                class_name(c_idx),
                                "(Intercept)",
                                lm.intercept
                            ));
                            for (&col_idx, &b) in lm.cols.iter().zip(&lm.coef) {
                                out.push_str(&format!("  {:<18} {:>12.4}\n", col_label(col_idx), b));
                            }
                        }
                    } else if let Some(reason) = &sm.fallback_reason {
                        out.push_str(&format!("\nFallback: class frequencies ({reason})\n"));
                    }
                    out.push_str(bar);
                    return Ok(out);
                }

                if let Some(het) = &leaf_model.heteroscedastic {
                    let mut out = format!(
                        "{bar}\n{title}\n{sub}\nHeteroscedastic location-scale leaf model (n={}, residual_scale={:.4})\n",
                        n_rows, het.scale
                    );
                    out.push_str("\nLocation function (link=identity, mu(x) = beta_0 + X * beta):\n");
                    if let Some(lm) = &leaf_model.linear {
                        out.push_str(&format!("  {:<18} {:>12.4}\n", "(Intercept)", lm.intercept));
                        for (&c_idx, &b) in lm.cols.iter().zip(&lm.coef) {
                            out.push_str(&format!("  {:<18} {:>12.4}\n", col_label(c_idx), b));
                        }
                    } else {
                        out.push_str(&format!(
                            "  {:<18} {:>12.4}\n",
                            "(Constant)",
                            leaf_model.center.unwrap_or(leaf_model.stats.mean)
                        ));
                    }
                    out.push_str("\nScale function (link=log-scale Harvey 1976, sigma(x) = exp(0.5 * (gamma_0 + X * gamma))):\n");
                    if let Some(slm) = &het.scale_linear {
                        out.push_str(&format!("  {:<18} {:>12.4}\n", "(Intercept)", slm.intercept));
                        for (&c_idx, &b) in slm.cols.iter().zip(&slm.coef) {
                            out.push_str(&format!("  {:<18} {:>12.4}\n", col_label(c_idx), b));
                        }
                    } else {
                        out.push_str(&format!("  {:<18} {:>12.4}\n", "(Constant scale)", het.scale));
                    }
                    out.push_str("\nNote: Interval coverage is not evaluated automatically; validate calibration on held-out data.\n");
                    out.push_str(bar);
                    return Ok(out);
                }

                if let Some(c) = &leaf_model.causal {
                    let se = c.tau_se.map_or_else(|| "unavailable".to_string(), |v| format!("{v:.4}"));
                    let interval = c
                        .interval()
                        .map_or_else(String::new, |(lo, hi)| format!(", 95% interval [{lo:.4}, {hi:.4}]"));
                    // An honest leaf's effect comes from rows other than the leaf's own.
                    let rows = if c.honest {
                        format!("estimation rows {}; {n_rows} other rows chose the splits", c.n_treated + c.n_control)
                    } else {
                        format!("leaf rows {n_rows}")
                    };
                    // With the correction the effect is not the difference of these means.
                    let observed = if self.uplift.as_ref().is_some_and(|u| u.dropped.is_some()) { "observed " } else { "" };
                    let mut out = format!(
                        "{bar}\n{title}\n{sub}\nCausal leaf model\n  treated rows {}, control rows {} ({rows})\n  {observed}mean_treated={:.4}, {observed}mean_control={:.4}\n  effect: tau={:.4}, standard error={se}{interval}\n  {}\n",
                        c.n_treated, c.n_control, c.mean_treated, c.mean_control, c.tau, self.effect_note(c)
                    );
                    if let Some(lm) = &c.tau_linear {
                        out.push_str(&format!("\nCATE linear model tau(x) = {:.4} + X * gamma (per-term SEs omitted for two-arm difference):\n", lm.intercept));
                        for (&c_idx, &b) in lm.cols.iter().zip(&lm.coef) {
                            out.push_str(&format!("  {:<18} {:>12.4}\n", col_label(c_idx), b));
                        }
                        for (&c_idx, &b) in lm.cols.iter().zip(&lm.na_coef) {
                            out.push_str(&format!("  {:<18} {:>12.4}\n", format!("is_na({})", col_label(c_idx)), b));
                        }
                    } else if let Some(lm) = &leaf_model.linear {
                        out.push_str(&format!("\nOutcome linear model (intercept={:.4}):\n", lm.intercept));
                        for (&c_idx, &b) in lm.cols.iter().zip(&lm.coef) {
                            out.push_str(&format!("  {:<18} {:>12.4}\n", col_label(c_idx), b));
                        }
                        for (&c_idx, &b) in lm.cols.iter().zip(&lm.na_coef) {
                            out.push_str(&format!("  {:<18} {:>12.4}\n", format!("is_na({})", col_label(c_idx)), b));
                        }
                    }
                    out.push_str(bar);
                    return Ok(out);
                }

                if let Some(lm) = &leaf_model.linear {
                    let n_fit = if leaf_model.stats.n > 0 { leaf_model.stats.n } else { n_rows };
                    let (link_name, resp_scale) = match leaf_model.family {
                        LeafFamily::Gaussian => ("identity", "mean response"),
                        LeafFamily::Binomial => ("logit", "probability P(Y=1|X)"),
                        LeafFamily::Probit => ("probit", "probability P(Y=1|X)"),
                        LeafFamily::Poisson | LeafFamily::NegativeBinomial => ("log", "expected count E[Y|X]"),
                        LeafFamily::Gamma | LeafFamily::Tweedie => ("log", "expected positive response E[Y|X]"),
                        LeafFamily::Tobit => ("identity (censored)", "latent / censored expectation"),
                        LeafFamily::Beta => ("logit", "bounded mean in (0, 1)"),
                        LeafFamily::Quantile => ("identity", "conditional quantile Q_tau(Y|X)"),
                        LeafFamily::Huber => ("identity", "robust location E_Huber[Y|X]"),
                        LeafFamily::Expectile => ("identity", "conditional expectile E_tau[Y|X]"),
                        _ => ("family-specific", "response scale"),
                    };
                    let is_penalized = self.params.l1 > 0.0
                        || self.params.l2 > 0.0
                        || self.params.group_l2 > 0.0
                        || self.params.shrinkage > 0.0;
                    let is_constrained = self
                        .params
                        .leaf_monotone
                        .iter()
                        .chain(&self.params.monotone)
                        .any(|&m| m != 0)
                        || self.params.non_negative
                        || self.params.non_negative_intercept;
                    let is_supported_solver = matches!(
                        self.params.leaf_solver,
                        crate::leaf::LeafSolver::Auto
                            | crate::leaf::LeafSolver::Irls
                            | crate::leaf::LeafSolver::Lbfgs
                    );

                    if let Some(qi) = &lm.quantile_info {
                        let has_valid_q_inf = !is_penalized && !is_constrained && is_supported_solver;
                        let mut out = format!(
                            "{bar}\n{title} [Quantile tau={:.3}]\n{sub}\nFamily: Quantile (link={link_name}, response_scale={resp_scale}, n={n_fit})\nPinball diagnostics: pinball_loss={:.4}, null_pinball_loss={:.4}, pseudo_R1={:.4}\n",
                            qi.tau, qi.pinball_loss, qi.null_pinball_loss, qi.pseudo_r1
                        );
                        if has_valid_q_inf {
                            if let Some(s) = &lm.summary {
                                if let Some(method) = &qi.uncertainty_method {
                                    out.push_str(&format!("Uncertainty method: {method}\n"));
                                }
                                out.push_str(&format!(
                                    "\nCoefficients:\n{:<18} {:>12} {:>12} {:>10} {:>12}\n",
                                    "", "Estimate", "Std. Error", "t value", "Pr(>|t|)"
                                ));
                                for c in &s.coefficients {
                                    let cname = match c.col_idx {
                                        None => "(Intercept)".to_string(),
                                        Some(idx) => col_label(idx),
                                    };
                                    let p_str = if c.p_value < 2e-16 {
                                        "< 2e-16".to_string()
                                    } else if c.p_value < 0.001 {
                                        format!("{:.3e}", c.p_value)
                                    } else {
                                        format!("{:.4}", c.p_value)
                                    };
                                    out.push_str(&format!(
                                        "{:<18} {:>12.4} {:>12.4} {:>10.3} {:>12}\n",
                                        cname, c.estimate, c.std_err, c.t_value, p_str
                                    ));
                                }
                                out.push_str(bar);
                                return Ok(out);
                            }
                        }
                        out.push_str(&format!("\n{:<18} {:>12}\n{:<18} {:>12.4}\n", "", "Estimate", "(Intercept)", lm.intercept));
                        for (&c_idx, &b) in lm.cols.iter().zip(&lm.coef) {
                            out.push_str(&format!("{:<18} {:>12.4}\n", col_label(c_idx), b));
                        }
                        for (&c_idx, &b) in lm.cols.iter().zip(&lm.na_coef) {
                            out.push_str(&format!("{:<18} {:>12.4}\n", format!("is_na({})", col_label(c_idx)), b));
                        }
                        let reason = if is_penalized {
                            "penalized or shrunk fit (l1/l2/shrinkage > 0)".to_string()
                        } else if is_constrained {
                            "constrained or bounded fit".to_string()
                        } else if !is_supported_solver {
                            "non-IRLS/non-LBFGS solver".to_string()
                        } else if let Some(m) = &qi.uncertainty_method {
                            m.clone()
                        } else {
                            "missing-value indicators or singular density matrix".to_string()
                        };
                        out.push_str(&format!("\nInference unavailable: {reason}; estimates only.\n"));
                        out.push_str(bar);
                        return Ok(out);
                    }

                    if let Some(hi) = &lm.huber_info {
                        let mut out = format!(
                            "{bar}\n{title}\n{sub}\nHuber robust linear leaf model (link={link_name}, response_scale={resp_scale}, n={n_fit})\nDiagnostics: delta={:.3}, robust_scale={:.4}, huber_loss={:.4}, converged={}, iter={}\n\n{:<18} {:>12}\n{:<18} {:>12.4}\n",
                            hi.delta, hi.scale, hi.huber_loss, hi.converged, hi.n_iter, "", "Estimate", "(Intercept)", lm.intercept
                        );
                        for (&c_idx, &b) in lm.cols.iter().zip(&lm.coef) {
                            out.push_str(&format!("{:<18} {:>12.4}\n", col_label(c_idx), b));
                        }
                        for (&c_idx, &b) in lm.cols.iter().zip(&lm.na_coef) {
                            out.push_str(&format!("{:<18} {:>12.4}\n", format!("is_na({})", col_label(c_idx)), b));
                        }
                        out.push_str("\nInference unavailable: Huber M-estimator asymptotic covariance is not emitted; estimates and robust scale/loss diagnostics only.\n");
                        out.push_str(bar);
                        return Ok(out);
                    }

                    let dispersion_line = lm.dispersion_info.as_ref().map(|d| {
                        let name = if leaf_model.family == LeafFamily::Beta { "precision phi" } else { "dispersion alpha" };
                        let how = if d.estimated { "estimated" } else { "fixed" };
                        let bound = if d.at_bound { ", at the limit of its range" } else { "" };
                        let test = d.poisson_p_value.map_or(String::new(), |p| format!("; Poisson vs NB p-value={p:.3e}"));
                        format!("{name}={:.4} ({how}{bound}){test}\n", d.value)
                    }).unwrap_or_default();

                    if is_penalized
                        && !is_constrained
                        && is_supported_solver
                        && self.params.group_l2 == 0.0
                        && self.params.shrinkage == 0.0
                    {
                        if let Some(txt) = lm.summary.as_ref().and_then(|s| {
                            s.to_penalized_format(
                                &format!("{title} [{:?}, link={link_name}, scale={resp_scale}]", leaf_model.family),
                                &names,
                            )
                        }) {
                            return Ok(txt + &dispersion_line);
                        }
                    }
                    let has_valid_inference = !is_penalized
                        && !is_constrained
                        && is_supported_solver
                        && !matches!(
                            leaf_model.family,
                            LeafFamily::Quantile | LeafFamily::Huber | LeafFamily::Expectile
                        );
                    if has_valid_inference {
                        if let Some(s) = &lm.summary {
                            return Ok(s.to_r_format(
                                &format!("{title} [{:?}, link={link_name}, scale={resp_scale}]", leaf_model.family),
                                &names,
                            ) + &dispersion_line);
                        }
                    }
                    let extra_note = match self.params.leaf {
                        LeafKind::Quantile(tau) => format!(", tau={:.3}", tau),
                        LeafKind::Expectile(tau) => format!(", tau={:.3}", tau),
                        _ => String::new(),
                    };
                    let mut out = format!(
                        "{bar}\n{title}\n{sub}\n{:?} {:?} leaf model (link={link_name}, response_scale={resp_scale}, n={n_fit}{})\n\n{:<18} {:>12}\n{:<18} {:>12.4}\n",
                        leaf_model.family, self.params.leaf, extra_note, "", "Estimate", "(Intercept)", lm.intercept
                    );
                    for (&c_idx, &b) in lm.cols.iter().zip(&lm.coef) {
                        out.push_str(&format!("{:<18} {:>12.4}\n", col_label(c_idx), b));
                    }
                    for (&c_idx, &b) in lm.cols.iter().zip(&lm.na_coef) {
                        out.push_str(&format!("{:<18} {:>12.4}\n", format!("is_na({})", col_label(c_idx)), b));
                    }
                    let reason = if is_penalized {
                        "penalized or shrunk fit (l1/l2/shrinkage > 0)"
                    } else if is_constrained {
                        "constrained or bounded fit"
                    } else if !is_supported_solver {
                        "iterative/non-IRLS solver without covariance"
                    } else if matches!(
                        leaf_model.family,
                        LeafFamily::Quantile | LeafFamily::Huber | LeafFamily::Expectile
                    ) {
                        "non-parametric/robust loss family"
                    } else if !lm.na_coef.is_empty() {
                        "missing-value indicator terms present"
                    } else if lm.summary.is_none() {
                        "singular design or insufficient degrees of freedom (n <= p)"
                    } else {
                        "inference unavailable"
                    };
                    out.push_str(&format!("\nInference unavailable: {reason}; estimates only.\n"));
                    out.push_str(&dispersion_line);
                    out.push_str(bar);
                    return Ok(out);
                }

                let val = leaf_model.center.unwrap_or(leaf_model.stats.mean);
                let n_fit = if leaf_model.stats.n > 0 { leaf_model.stats.n } else { n_rows };
                let range_str = format!(
                    "mad={:.4}, iqr={:.4}, range=[{:.4}, {:.4}]",
                    leaf_model.stats.mad,
                    leaf_model.stats.iqr,
                    leaf_model.stats.min,
                    leaf_model.stats.max
                );
                let (kind_label, extra_diag) = match self.params.leaf {
                    LeafKind::Mean => match leaf_model.family {
                        LeafFamily::Quantile => (
                            format!("Quantile constant leaf (tau={:.3})", self.params.tau),
                            range_str,
                        ),
                        LeafFamily::Huber => (
                            "Huber location constant leaf (1.345 * SD)".to_string(),
                            range_str,
                        ),
                        LeafFamily::Expectile => (
                            format!("Expectile constant leaf (tau={:.3})", self.params.expectile_tau),
                            range_str,
                        ),
                        _ => (
                            format!("{:?} constant leaf (mean estimator)", leaf_model.family),
                            range_str,
                        ),
                    },
                    LeafKind::Median => ("Median constant leaf".to_string(), range_str),
                    LeafKind::Quantile(tau) => (format!("Quantile constant leaf (tau={tau:.3})"), range_str),
                    LeafKind::Expectile(tau) => (format!("Expectile constant leaf (tau={tau:.3})"), range_str),
                    LeafKind::Huber => ("Huber location constant leaf (1.345 * SD)".to_string(), range_str),
                    LeafKind::Prob => ("Probability constant leaf".to_string(), range_str),
                    LeafKind::Odds => ("Odds constant leaf".to_string(), range_str),
                    LeafKind::LogOdds => ("Log-odds constant leaf".to_string(), range_str),
                    LeafKind::Linear => (
                        format!("Linear ({:?}) fallback to constant leaf", leaf_model.family),
                        range_str,
                    ),
                    other => (format!("{other:?} ({:?}) constant leaf", leaf_model.family), range_str),
                };
                // Say why a requested linear model is missing.
                let why = match &leaf_model.solver_used {
                    crate::leaf::LeafSolverDiagnostic::Failed { reason, .. }
                    | crate::leaf::LeafSolverDiagnostic::Rejected { reason, .. }
                        if self.params.leaf == LeafKind::Linear
                            && matches!(
                                leaf_model.family,
                                LeafFamily::Quantile | LeafFamily::Huber | LeafFamily::NegativeBinomial | LeafFamily::Beta
                            ) =>
                    {
                        format!("\nNo linear fit: {reason}")
                    }
                    _ => String::new(),
                };
                let why = match &leaf_model.constant_reason {
                    Some(reason) => {
                        let what = if val == leaf_model.stats.mean { "the mean " } else { "" };
                        format!("\nConstant leaf: predicts {what}{val:.4}. No linear model: {}.", reason.text())
                    }
                    None => why,
                };
                return Ok(format!(
                    "{bar}\n{title}\n{sub}\n{kind_label}: value={val:.4} (n={n_fit}, std={:.4}, median={:.4}, {extra_diag}){why}\n{bar}",
                    leaf_model.stats.std, leaf_model.stats.median
                ));
            }
        }
        Err(format!("Leaf ID {} not found", leaf_id))
    }

    /// Explains a k-NN prediction for a single query row: routes to the leaf,
    /// lists neighbor row IDs, distances, targets, weights, and exact aggregation.
    pub fn explain_knn_row(&self, row: &[Option<f64>]) -> Result<String, String> {
        let leaf_id = self
            .apply(&[row.to_vec()])
            .into_iter()
            .next()
            .ok_or_else(|| "Failed to route query row to a leaf".to_string())?;
        let (leaf_model, _, _, _) = self
            .leaf_entries()
            .into_iter()
            .find(|(_, _, id, _)| *id == leaf_id)
            .ok_or_else(|| format!("Leaf ID {} not found", leaf_id))?;
        let Some(knn) = &leaf_model.knn else {
            return Err(format!("Leaf {} is not a k-NN leaf", leaf_id));
        };
        let mut expl = knn.explain_query(row, leaf_model.family);
        if let (Some(c), Some(probs)) = (&leaf_model.class_smooth, expl.class_probs.as_mut()) {
            *probs = c.apply(probs);
            expl.prediction = crate::node_stats::most_probable(probs);
        }
        let bar = "======================================================================";
        let mut out = format!(
            "{bar}\nk-NN Query Explanation (leaf_id={}, k_requested={}, k_used={}, variant={}, metric={:?})\n",
            leaf_id, knn.k, expl.k_used, knn.variant.as_str(), knn.metric
        );
        out.push_str(&format!(
            "Prediction: {:.4} (fallback_used={}, sum_weights={:.6})\n\n",
            expl.prediction, expl.fallback_used, expl.sum_weights
        ));
        out.push_str(&format!(
            "{:>8} {:>10} {:>12} {:>12} {:>12} {:>12}\n",
            "Rank", "RowID", "Distance", "Target", "Weight", "NormWeight"
        ));
        for (rank, nb) in expl.neighbors.iter().enumerate() {
            let norm_w = if expl.sum_weights > 0.0 {
                nb.weight / expl.sum_weights
            } else {
                0.0
            };
            out.push_str(&format!(
                "{:>8} {:>10} {:>12.4} {:>12.4} {:>12.4} {:>12.4}\n",
                rank + 1,
                nb.row_id,
                nb.distance,
                nb.target,
                nb.weight,
                norm_w
            ));
        }
        if let Some(probs) = &expl.class_probs {
            out.push_str("\nClass probabilities: [");
            let parts: Vec<String> = probs.iter().map(|p| format!("{p:.4}")).collect();
            out.push_str(&parts.join(", "));
            out.push_str("]\n");
        }
        if let Some(c) = &leaf_model.class_smooth {
            out.push_str(&format!("Smoothed from the neighbour votes: p = (n*p + m*share)/(n + m), n={}, m={}\n", c.n, c.m));
        }
        let agg_line = if expl.fallback_used {
            format!("Aggregation: fallback used -> {:.4}", expl.prediction)
        } else if matches!(leaf_model.family, LeafFamily::Softmax) {
            format!("Aggregation: argmax(class_probs) -> class {:.0}", expl.prediction)
        } else if matches!(leaf_model.family, LeafFamily::Binomial | LeafFamily::Probit) {
            format!(
                "Aggregation: clamp(sum(NormWeight * Target), 1e-6, 1 - 1e-6) = {:.4}",
                expl.prediction
            )
        } else {
            format!("Aggregation: sum(NormWeight * Target) = {:.4}", expl.prediction)
        };
        out.push_str(&format!("{agg_line}\n{bar}"));
        Ok(out)
    }

    /// Compute actual fitted training loss over `training_memory` when defined and finite.
    fn fitted_training_loss(&self) -> Option<(f64, &'static str)> {
        if matches!(
            self.params.gain,
            GainFn::Causal
                | GainFn::Heteroscedastic
                | GainFn::LogRank
                | GainFn::LogRankWeighted { .. }
                | GainFn::GrayTest { .. }
                | GainFn::SurvivalBrier
                | GainFn::PseudoValue
                | GainFn::Rmst
                | GainFn::AftDeviance
        ) || matches!(
            self.params.leaf_family,
            LeafFamily::Survival
                | LeafFamily::Aft
                | LeafFamily::Cure
                | LeafFamily::Spline
                | LeafFamily::Softmax
                | LeafFamily::Heteroscedastic
                | LeafFamily::Huber
        ) || matches!(
            self.params.leaf,
            LeafKind::Huber | LeafKind::Odds | LeafKind::LogOdds
        ) {
            return None;
        }
        if self.params.leaf_family == LeafFamily::NegativeBinomial && self.params.nb_alpha.is_none() {
            return None;
        }
        if self
            .reachable()
            .into_iter()
            .enumerate()
            .filter(|&(_, ok)| ok)
            .any(|(idx, _)| {
                self.nodes[idx]
                    .leaf
                    .as_ref()
                    .is_some_and(|l| l.vector_mean.is_some())
            })
        {
            return None;
        }
        let mem = self.training_memory.as_ref()?;
        let preds = self.predict(&mem.x);
        let mut total = 0.0;
        let units = match (self.params.leaf, self.params.leaf_family) {
            (LeafKind::Median, _) => "L1 loss",
            (LeafKind::Quantile(_), _) | (_, LeafFamily::Quantile) => "pinball loss",
            (LeafKind::Expectile(_), _) | (_, LeafFamily::Expectile) => "expectile loss",
            (_, LeafFamily::Gaussian) => "SSE",
            _ => "deviance",
        };
        for (&y, &p) in mem.y.iter().zip(preds.iter()) {
            let loss = match (self.params.leaf, self.params.leaf_family) {
                (LeafKind::Median, _) => (y - p).abs(),
                (LeafKind::Quantile(tau), _) => {
                    let r = y - p;
                    if r >= 0.0 { tau * r } else { (tau - 1.0) * r }
                }
                (_, LeafFamily::Quantile) => {
                    let tau = self.params.tau;
                    let r = y - p;
                    if r >= 0.0 { tau * r } else { (tau - 1.0) * r }
                }
                (LeafKind::Expectile(tau), _) => {
                    2.0 * crate::solver::problems::expectile::expectile_loss(y - p, tau)
                }
                (_, LeafFamily::Expectile) => {
                    2.0 * crate::solver::problems::expectile::expectile_loss(
                        y - p,
                        self.params.expectile_tau,
                    )
                }
                (_, LeafFamily::NegativeBinomial) => {
                    let alpha = self.params.nb_alpha?;
                    crate::solver::problems::glm_extra::nb2_unit_deviance(y, p, alpha)
                }
                (_, LeafFamily::Binomial) => {
                    let p_clamped = p.clamp(1e-15, 1.0 - 1e-15);
                    self.params.leaf_family.deviance_with_params(
                        y,
                        p_clamped,
                        self.params.tweedie_p,
                        self.params.tobit_threshold,
                    )
                }
                _ => self.params.leaf_family.deviance_with_params(
                    y,
                    p,
                    self.params.tweedie_p,
                    self.params.tobit_threshold,
                ),
            };
            if !loss.is_finite() {
                return None;
            }
            total += loss;
        }
        Some((total, units))
    }

    /// Build a 4-section ModelReport for the fitted ModelTree.
    pub fn report(&self) -> crate::report::ModelReport {
        use std::collections::BTreeMap;
        let mut structure = BTreeMap::new();
        structure.insert("n_leaves".to_string(), self.n_leaves().to_string());
        structure.insert("n_nodes".to_string(), self.nodes.len().to_string());
        structure.insert("max_depth".to_string(), self.params.max_depth.map_or_else(|| "None".to_string(), |depth| depth.to_string()));
        structure.insert("active_features".to_string(), self.active_cols.len().to_string());

        let mut cfg = BTreeMap::new();
        let leaf_label = match self.params.leaf {
            LeafKind::Classifier(kind) => kind.name().to_string(),
            other => format!("{other:?}"),
        };
        cfg.insert("leaf".to_string(), leaf_label.clone());
        if let LeafKind::Classifier(kind) = self.params.leaf {
            use crate::leaf_classical::ClassifierKind;
            let c = &self.params.classifier;
            match kind {
                ClassifierKind::Lda => {
                    let value = c.lda_shrinkage.map_or_else(|| "ledoit_wolf".to_string(), |v| v.to_string());
                    cfg.insert("lda_shrinkage".to_string(), value);
                }
                ClassifierKind::Rda => {
                    cfg.insert("rda_lambda".to_string(), c.rda_lambda.to_string());
                    cfg.insert("rda_gamma".to_string(), c.rda_gamma.to_string());
                }
                ClassifierKind::NaiveBayes => {
                    cfg.insert("bayes_smoothing".to_string(), c.bayes_smoothing.to_string());
                    cfg.insert("bayes_var_smoothing".to_string(), c.bayes_var_smoothing.to_string());
                }
                ClassifierKind::OrdinalLogit | ClassifierKind::OrdinalProbit => {}
            }
        }
        cfg.insert("family".to_string(), format!("{:?}", self.params.leaf_family));
        cfg.insert("gain".to_string(), format!("{:?}", self.params.gain));
        cfg.insert("max_depth".to_string(), self.params.max_depth.map_or_else(|| "None".to_string(), |depth| depth.to_string()));
        cfg.insert("min_rows".to_string(), self.params.min_rows.to_string());
        cfg.insert("min_gain".to_string(), format!("{}", self.params.min_gain));
        cfg.insert("minprob".to_string(), format!("{}", self.params.minprob));
        if let Some(ms) = self.params.minsplit {
            cfg.insert("minsplit".to_string(), ms.to_string());
        }
        if let Some(mb) = self.params.minbucket {
            cfg.insert("minbucket".to_string(), mb.to_string());
        }
        cfg.insert("leaf_cols".to_string(), format!("{:?}", self.params.leaf_cols));
        cfg.insert("leaf_na_policy".to_string(), format!("{:?}", self.params.leaf_na_policy));
        cfg.insert("leaf_encoding".to_string(), self.params.leaf_encoding.name().to_string());
        cfg.insert("leaf_solver".to_string(), format!("{:?}", self.params.leaf_solver));
        cfg.insert("l1".to_string(), format!("{}", self.params.l1));
        cfg.insert("l2".to_string(), format!("{}", self.params.l2));
        cfg.insert("shrinkage".to_string(), format!("{}", self.params.shrinkage));
        if let Some(m) = self.params.class_smooth {
            cfg.insert("class_smooth".to_string(), format!("{m}"));
        }
        cfg.insert("non_negative".to_string(), format!("{}", self.params.non_negative));
        cfg.insert("non_negative_intercept".to_string(), format!("{}", self.params.non_negative_intercept));
        cfg.insert("prune".to_string(), format!("{:?}", self.params.prune));
        cfg.insert("cp_alpha".to_string(), format!("{}", self.params.cp_alpha));
        if let Some(cp) = self.params.cp {
            cfg.insert("cp".to_string(), format!("{}", cp));
        }
        if let Some(max_leaves) = self.params.max_leaf_nodes {
            cfg.insert("max_leaf_nodes".to_string(), max_leaves.to_string());
        }
        cfg.insert("honesty".to_string(), format!("{}", self.params.honesty));
        if self.params.honesty {
            cfg.insert("honesty_fraction".to_string(), format!("{}", self.params.honesty_fraction));
        }
        cfg.insert("split_eval".to_string(), format!("{:?}", self.params.split_eval));
        let split_eval_eligible = match self.params.split_eval {
            SplitEval::Histogram if crate::split::uses_histogram_split(&self.params.gain) => "histogram",
            SplitEval::Histogram => "raw",
            SplitEval::Fast => "raw",
            SplitEval::Exhaustive => "exhaustive",
        };
        cfg.insert("split_eval_eligible".to_string(), split_eval_eligible.to_string());
        cfg.insert(
            "retained_split_paths".to_string(),
            self.retained_split_paths().join(","),
        );
        cfg.insert("max_bins".to_string(), self.params.max_bins.to_string());
        cfg.insert("min_bin_rows".to_string(), self.params.min_bin_rows.to_string());
        cfg.insert("split_test".to_string(), format!("{:?}", self.params.split_test));
        cfg.insert("split_alpha".to_string(), format!("{}", self.params.split_alpha));
        cfg.insert("bonferroni".to_string(), format!("{}", self.params.bonferroni));
        if matches!(self.params.gain, GainFn::Causal) {
            cfg.insert("min_arm_rows".to_string(), self.params.min_arm_rows.to_string());
            cfg.insert("min_arm_events".to_string(), self.params.min_arm_events.to_string());
        }
        cfg.insert("alpha".to_string(), format!("{}", self.params.alpha));
        cfg.insert("imbalance_penalty".to_string(), format!("{}", self.params.imbalance_penalty));
        cfg.insert("maxsurrogate".to_string(), self.params.maxsurrogate.to_string());
        cfg.insert("cat_order".to_string(), format!("{:?}", self.params.cat_order));
        cfg.insert("cat_search".to_string(), format!("{:?}", self.params.cat_search));
        if let Some(floor) = self.params.min_level_rows {
            cfg.insert("min_level_rows".to_string(), floor.to_string());
        }
        if self.params.cat_order == CatOrder::TargetMean {
            cfg.insert("cat_smooth".to_string(), self.params.cat_smooth.to_string());
        }
        cfg.insert("extratrees".to_string(), format!("{}", self.params.extratrees));
        cfg.insert("ebm_fast".to_string(), format!("{}", self.params.ebm_fast));
        if let Some(cs) = self.params.col_sample {
            cfg.insert("col_sample".to_string(), format!("{}", cs));
        }
        if let Some(mr) = self.params.min_relevance {
            cfg.insert("min_relevance".to_string(), format!("{}", mr));
        }
        if let Some(sp) = self.params.split_precision {
            cfg.insert("split_precision".to_string(), format!("{}", sp));
        }
        if self.params.leaf_family == LeafFamily::Quantile {
            cfg.insert("tau".to_string(), format!("{}", self.params.tau));
        }
        if self.params.leaf == LeafKind::Huber || self.params.leaf_family == LeafFamily::Huber {
            cfg.insert("huber_delta".to_string(), format!("{}", self.params.huber_delta));
        }
        if matches!(self.params.leaf, LeafKind::Expectile(_)) || self.params.leaf_family == LeafFamily::Expectile {
            cfg.insert("expectile_tau".to_string(), format!("{}", self.params.expectile_tau));
        }
        if self.params.leaf_family == LeafFamily::Tweedie || matches!(self.params.gain, GainFn::Tweedie { .. }) {
            cfg.insert("tweedie_p".to_string(), format!("{}", self.params.tweedie_p));
        }
        if self.params.leaf_family == LeafFamily::Tobit || matches!(self.params.gain, GainFn::Tobit { .. }) {
            cfg.insert("tobit_threshold".to_string(), format!("{}", self.params.tobit_threshold));
        }
        if let Some(alpha) = self.params.nb_alpha {
            cfg.insert("nb_alpha".to_string(), format!("{}", alpha));
        }
        if let Some(phi) = self.params.beta_phi {
            cfg.insert("beta_phi".to_string(), format!("{}", phi));
        }

        let n_train_rows = self
            .training_memory
            .as_ref()
            .map(|m| m.y.len())
            .unwrap_or(self.nodes[self.root].stats.n);
        let mut metrics = BTreeMap::new();
        metrics.insert("n_leaves".to_string(), self.n_leaves() as f64);
        metrics.insert("n_nodes".to_string(), self.nodes.len() as f64);
        metrics.insert("n_train_rows".to_string(), n_train_rows as f64);

        let (final_value, units) = match self.fitted_training_loss() {
            Some((v, u)) => (Some(v), Some(u.to_string())),
            None => (None, None),
        };
        let direction = if final_value.is_none()
            && matches!(
                self.params.gain,
                GainFn::Causal
                    | GainFn::LogRank
                    | GainFn::LogRankWeighted { .. }
                    | GainFn::GrayTest { .. }
                    | GainFn::Rmst
            ) {
            crate::report::OptimizationDirection::Maximize
        } else {
            crate::report::OptimizationDirection::Minimize
        };

        let linear_leaves: std::collections::BTreeMap<_, _> = if self.params.leaf == LeafKind::Linear {
            self.leaf_entries().iter().map(|(leaf, _, id, _)| (*id, leaf.linear_convergence())).collect()
        } else { Default::default() };
        let mut converged = if linear_leaves.is_empty() || linear_leaves.values().any(Option::is_none) {
            None
        } else { Some(linear_leaves.values().all(|s| s.as_ref().unwrap().converged)) };
        let mut warnings = self.categorical_leaf_warnings();
        warnings.extend(crate::uplift::uplift_warnings(self));
        for (idx, ok) in self.reachable().into_iter().enumerate() {
            if !ok {
                continue;
            }
            let node = &self.nodes[idx];
            if let (Some(leaf_id), Some(leaf)) = (node.leaf_id, &node.leaf) {
                match &leaf.solver_used {
                    crate::leaf::LeafSolverDiagnostic::Failed { reason, .. } => {
                        converged = Some(false);
                        warnings.push(format!("Leaf {} solver failed: {}", leaf_id, reason));
                    }
                    crate::leaf::LeafSolverDiagnostic::Rejected { reason, .. } => {
                        warnings.push(format!("Leaf {} solver rejected: {}", leaf_id, reason));
                    }
                    _ => {}
                }
                if let Some(reason) = &leaf.constant_reason {
                    warnings.push(format!("Leaf {leaf_id} constant: {}", reason.text()));
                }
                if let Some(model) = &leaf.classifier {
                    if let Some(reason) = &model.fallback_reason {
                        warnings.push(format!("Leaf {leaf_id} fallback: {reason}"));
                    }
                    if let crate::leaf_classical::ClassifierFit::Ordinal { converged: false, .. } = model.fit {
                        converged = Some(false);
                        warnings.push(format!("Leaf {leaf_id}: ordinal fit did not converge"));
                    }
                    for note in &leaf.na_notes {
                        warnings.push(format!("Leaf {leaf_id}: {}", note.text(&self.col_names)));
                    }
                }
            }
        }
        let stop_reason = if converged == Some(false) {
            Some("One or more linear leaf fits did not converge".to_string())
        } else {
            Some("Tree growth and leaf fitting completed".to_string())
        };

        crate::report::ModelReport::new(
            "ModelTree Report",
            crate::report::ObjectiveSection {
                name: format!("{:?} split + {leaf_label} {:?} leaf", self.params.gain, self.params.leaf_family),
                math_form: None,
                direction,
                final_value,
                components: Vec::new(),
                units,
            },
            crate::report::LearnerSection {
                family: "ModelTree".to_string(),
                kind: format!("ModelTree(leaf={leaf_label}, family={:?})", self.params.leaf_family),
                representation: "Decision tree with parametric or nonparametric leaves".to_string(),
                structure,
                nominal_complexity: self.n_leaves(),
                effective_complexity: None,
                capabilities: vec![
                    "predict".to_string(),
                    "summary".to_string(),
                    "leaf_summary".to_string(),
                    "extract_rules".to_string(),
                    "to_json".to_string(),
                ],
            },
            crate::report::ControllerSection {
                kind: format!("{:?}", self.params.leaf_solver),
                config: cfg,
                seed: Some(self.params.seed),
                iteration_budget: None,
                evaluation_budget: None,
                missing_policy: "native_routing".to_string(),
                fallback_reason: constant_leaf_warning(&[self]),
            },
            crate::report::DiagnosticsSection {
                linear_leaves,
                converged,
                stop_reason,
                fit_time_sec: None,
                eval_count: None,
                metrics,
                warnings,
            },
            None,
        )
    }

    /// How a leaf's effect and standard error were computed, and why it has no interval.
    fn effect_note(&self, c: &crate::node_stats::CausalStats) -> String {
        let weighted = self.uplift.as_ref().is_some_and(|u| u.weighted);
        let corrected = self.uplift.as_ref().is_some_and(|u| u.dropped.is_some());
        let error = match (corrected, weighted) {
            (true, _) => "standard error of the mean doubly robust score (weighted sandwich)",
            (false, true) => "standard error: weighted sandwich, unequal variances",
            (false, false) => "standard error: unequal variances (Welch)",
        };
        let linear = if c.tau_linear.is_some() {
            "; it belongs to the leaf's average effect, not to a row's prediction"
        } else {
            ""
        };
        let interval = if c.honest {
            "interval: Welch t, from rows that did not choose the splits"
        } else if self.params.honesty {
            "no interval: this leaf had too few estimation rows, so the rows that chose the split estimate it"
        } else if self.n_leaves() == 1 {
            "no interval: given only with honesty=True"
        } else {
            "no interval: the same rows chose the split and estimate it; honesty=True gives one"
        };
        format!("{error}{linear}\n  {interval}")
    }

    /// Leaf effects of a causal tree, printed under the tree.
    pub(crate) fn effect_table(&self) -> String {
        let mut out = String::new();
        let mut note = None;
        for (leaf, _, id, _) in self.leaf_entries() {
            let Some(c) = &leaf.causal else { continue };
            let se = c.tau_se.map_or_else(|| "n/a".to_string(), |v| format!("{v:.4}"));
            let interval = c.interval().map_or_else(String::new, |(lo, hi)| format!("  [{lo:.4}, {hi:.4}]"));
            out.push_str(&format!(
                "  leaf {id}: treated {}, control {}, effect {:.4}, se {se}{interval}\n",
                c.n_treated, c.n_control, c.tau
            ));
            if note.is_none() || !c.honest {
                note = Some(self.effect_note(c));
            }
        }
        match note {
            Some(note) => format!("\nLeaf effects:\n{out}  {note}\n"),
            None => out,
        }
    }

    /// Print comprehensive summary of the tree structure and all leaf models.
    pub fn summary(&self) -> String {
        self.summary_with_options(false)
    }

    /// Print summary of the tree structure and leaf models, optionally including full report.
    pub fn summary_with_options(&self, full: bool) -> String {
        let mut out = String::new();
        out.push_str("======================================================================\n");
        out.push_str("                        mltreelib ModelTree Summary                   \n");
        out.push_str(&format!(
            "Depth: {}, Total Nodes: {}, Active Features: {}\n",
            self.params.max_depth.map_or_else(|| "None".to_string(), |depth| depth.to_string()),
            self.nodes.len(),
            self.active_cols.len()
        ));
        out.push_str("======================================================================\n\n");
        if full {
            out.push_str(&self.report().to_text());
            out.push('\n');
        }
        out.push_str("Tree Structure:\n");
        out.push_str(&format!("{}\n\n", self));
        let entries = self.leaf_entries();
        for (_, _, leaf_id, _) in entries {
            if let Ok(leaf_str) = self.leaf_summary(leaf_id) {
                out.push_str(&leaf_str);
                out.push_str("\n\n");
            }
        }
        out
    }
}

pub(crate) struct Grower<'a> {
    /// Strength and class shares for smoothing the final leaves.
    pub(crate) smoother: Option<(f64, Vec<f64>)>,
    pub(crate) cols: &'a [Vec<Option<f64>>],
    pub(crate) col_names: &'a [String],
    pub(crate) y: &'a [f64],
    pub(crate) w: &'a [f64],
    pub(crate) histogram_cuts: Option<Vec<Vec<f64>>>,
    pub(crate) histogram_codes: Option<Vec<crate::split::BinCodes>>,
    pub(crate) treatments: Option<&'a [f64]>,
    pub(crate) target_vectors: Option<&'a [Vec<f64>]>,
    pub(crate) events: Option<&'a [f64]>,
    pub(crate) params: &'a ModelTreeParams,
    pub(crate) active: &'a [usize],
    pub(crate) nodes: Vec<Node>,
    pub(crate) profiles: Vec<NodeProfile>,
    /// Categorical partitions referenced by `Split::cat` (moved into the
    /// fitted tree).
    pub(crate) cat_parts: Vec<Vec<f64>>,
    /// Surrogate splits referenced by `Split::sur` (moved into the tree).
    pub(crate) sur_parts: Vec<Vec<crate::surrogate::Surrogate>>,
    /// SPORF oblique projections referenced by `Split::oblique`.
    pub(crate) oblique_parts: Vec<crate::split::ObliqueProjection>,
    /// EBM FAST screened bivariate interactions.
    pub(crate) fast_interactions: Vec<crate::fast_interaction::FastInteraction>,
    /// Training log lines (`params.verbose`).
    pub(crate) trace: Vec<String>,
    /// Prune-cost bookkeeping aligned with node indices (`prune != None`).
    pub(crate) costs: Vec<f64>,
    /// Resolved per-leaf cost-complexity penalty (`cp_alpha`, or `cp` times the root cost).
    pub(crate) cp_penalty: f64,
    /// Per-node counter for the random column subset (seeded, deterministic).
    pub(crate) rng_counter: u64,
    /// Tail bounds (lower, upper) for extrema protection.
    pub(crate) tail_bounds: Option<(f64, f64)>,
    pub(crate) max_depth_seen: usize,
    /// Set when the exhaustive linear scan meets categorical leaf columns.
    pub(crate) scan_design: Option<crate::leaf_encoding::ScanDesign>,
}

enum GrowOp {
    Grow {
        depth: usize,
        rows: Vec<usize>,
        est: Vec<usize>,
        budget: usize,
        res_idx: usize,
        parent_mean: Option<f64>,
        parent_probs: Option<Vec<f64>>,
    },
    AfterLeft {
        depth: usize,
        rows: Vec<usize>,
        est: Vec<usize>,
        rrows: Vec<usize>,
        est_r: Vec<usize>,
        sp: Split,
        budget: usize,
        prof: NodeProfile,
        left_res_idx: usize,
        right_res_idx: usize,
        res_idx: usize,
        node_mean: Option<f64>,
        node_probs: Option<Vec<f64>>,
    },
    FinishSplit {
        rows: Vec<usize>,
        est: Vec<usize>,
        sp: Split,
        prof: NodeProfile,
        left_res_idx: usize,
        right_res_idx: usize,
        res_idx: usize,
    },
}

impl<'a> Grower<'a> {
    /// Grid-aware left test (see `ModelTree::goes_left`).
    pub(crate) fn goes_left(&self, sp: &Split, v: f64) -> bool {
        if let Some(i) = sp.cat {
            return self.cat_parts[i].contains(&v);
        }
        match crate::split::grid_of(&self.params.dtypes, self.params.split_precision, sp.col) {
            Some(p) if p > 0.0 => {
                let q = 1.0 / p;
                (v * q).round() / q <= sp.threshold
            }
            _ => v <= sp.threshold,
        }
    }

    fn add(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// Record a leaf's missing-value warnings. Warnings are kept in the
    /// training log at every verbosity level (printed only when `verbose > 0`).
    fn log_leaf_notes(&mut self, leaf: &LeafModel, n_rows: usize) {
        for note in &leaf.na_notes {
            let msg = format!(
                "[warning] leaf (n={}): {}",
                n_rows,
                note.text(self.col_names)
            );
            if self.params.verbose > 0 {
                println!("{}", msg);
            }
            self.trace.push(msg);
        }
    }

    pub(crate) fn log(&mut self, level: u8, msg: &str) {
        if self.params.verbose >= level {
            println!("{}", msg);
            self.trace.push(msg.to_string());
        }
    }

    /// The leaf of a node: fitted on the estimation rows where they can support it.
    fn grow_leaf(&self, rows: &[usize], est: &[usize], path: &[usize]) -> LeafModel {
        let used = self.leaf_rows(rows, est);
        let honest = self.params.honesty && std::ptr::eq(used, est);
        let mut leaf = self.make_leaf(used, path);
        smooth_leaf(&mut leaf, &self.smoother, self.w, used);
        if let Some(c) = &mut leaf.causal {
            c.honest = honest;
        }
        leaf
    }

    /// Iterative tree growth via an explicit work stack and bottom-up post-order pruning.
    fn grow_iterative(
        &mut self,
        root_rows: &[usize],
        root_est: &[usize],
        budget: usize,
    ) -> (usize, usize) {
        let mut path: Vec<usize> = Vec::new();
        let mut results: Vec<(usize, usize)> = vec![(0, 0)];
        let mut stack: Vec<GrowOp> = vec![GrowOp::Grow {
            depth: 0,
            rows: root_rows.to_vec(),
            est: root_est.to_vec(),
            budget,
            res_idx: 0,
            parent_mean: None,
            parent_probs: None,
        }];

        while let Some(op) = stack.pop() {
            match op {
                GrowOp::Grow {
                    depth,
                    rows,
                    est,
                    budget,
                    res_idx,
                    parent_mean,
                    parent_probs,
                } => {
                    if depth > self.max_depth_seen {
                        self.max_depth_seen = depth;
                        let depth_msg = format!("[ModelTree] reached depth {}", depth);
                        self.log(1, &depth_msg);
                    }
                    let mut prof = NodeProfile {
                        depth,
                        rows: rows.len(),
                        ..Default::default()
                    };
                    let mut best = if self.params.max_depth.is_none_or(|max_depth| depth < max_depth) {
                        if self.params.split_test == SplitTest::Mob || matches!(self.params.gain, GainFn::Mob) {
                            self.mob_split(&rows, &path, &mut prof)
                        } else if self.params.split_test == SplitTest::Ctree || matches!(self.params.gain, GainFn::Ctree) {
                            self.ctree_split(&rows, &path, &mut prof)
                        } else if self.target_vectors.is_some() && matches!(self.params.gain, GainFn::Wasserstein2) {
                            self.wasserstein_split(&rows, &path, &mut prof)
                        } else if self.target_vectors.is_some() && matches!(self.params.gain, GainFn::EnergyDistance | GainFn::Mmd { .. }) {
                            self.metric_split(&rows, &path, &mut prof)
                        } else {
                            let axis_best = self.best_split(&rows, &path, &mut prof);
                            if self.params.sporf_d >= 2 {
                                let sporf_cand = self.sporf_split(&rows, &path, &mut prof);
                                match (axis_best, sporf_cand) {
                                    (Some((ab, al, ar)), Some((sb, sl, sr))) => {
                                        if sb.gain > ab.gain {
                                            Some((sb, sl, sr))
                                        } else {
                                            Some((ab, al, ar))
                                        }
                                    }
                                    (None, Some(s)) => Some(s),
                                    (Some(a), None) => Some(a),
                                    (None, None) => None,
                                }
                            } else {
                                axis_best
                            }
                        }
                    } else {
                        None
                    };
                    // Statistical stopping gate (default off): the scan's chosen split
                    // must significantly beat the pooled node model — else the node
                    // stays a leaf. Bonferroni divides alpha by the number of
                    // candidate splits evaluated here (best-of-many multiplicity).
                    if self.params.split_test == SplitTest::Chow {
                        let gate = best
                            .as_ref()
                            .and_then(|(sp, lrows, rrows)| {
                                self.chow_test(&rows, lrows, rrows, &path, sp.col)
                            });
                        if let Some((f, p)) = gate {
                            let alpha = if self.params.bonferroni {
                                self.params.split_alpha / prof.candidates.max(1) as f64
                            } else {
                                self.params.split_alpha
                            };
                            let passed = p < alpha;
                            prof.gate = Some(GateNote {
                                f,
                                p,
                                alpha,
                                passed,
                                test_name: "chow",
                                var_p_values: Vec::new(),
                            });
                            if !passed {
                                best = None;
                            }
                        }
                    }
                    if self.params.split_test == SplitTest::Effect {
                        if let Some((_, lrows, rrows)) = &best {
                            let gate = self.effect_gate(&rows, lrows, rrows, &prof);
                            let passed = gate.passed;
                            prof.gate = Some(gate);
                            if !passed {
                                best = None;
                            }
                        }
                    }
                    // Purity gate (default off): a node whose target variation is at
                    // most `purity_gate` has no signal left — it stays a leaf.
                    if let Some(t) = self.params.purity_gate {
                        let mut is_extrema = false;
                        if let Some((y_low, y_high)) = self.tail_bounds {
                            for &r in &rows {
                                if self.y[r] <= y_low || self.y[r] >= y_high {
                                    is_extrema = true;
                                    break;
                                }
                            }
                        }
                        if !is_extrema {
                            let yws: Vec<(f64, f64)> =
                                rows.iter().map(|&r| (self.y[r], self.w[r])).collect();
                            let sd = crate::stats::w_sd(&yws);
                            let score = match self.params.purity_gate_metric {
                                PurityMetric::Sd => sd,
                                PurityMetric::Cv => {
                                    let mean = crate::stats::w_mean(&yws);
                                    if mean.abs() < 1e-12 {
                                        if sd < 1e-12 { 0.0 } else { f64::INFINITY }
                                    } else {
                                        sd / mean.abs()
                                    }
                                }
                            };
                            if score <= t {
                                best = None;
                            }
                        }
                    }
                    // Leaf-cap budget (default off, budget = usize::MAX): a split
                    // needs room for at least two leaves; the left subtree reports its
                    // spend and the right gets the remainder -- exact bound.
                    if best.is_some() && budget < 2 {
                        best = None;
                    }
                    if self.params.verbose >= 2 {
                        let mut line = format!(
                            "[node depth={}] rows={} cols={} candidates={} scan_ms={} leaf_ms={}",
                            prof.depth,
                            prof.rows,
                            prof.cols,
                            prof.candidates,
                            prof.scan_ns / 1_000_000,
                            prof.leaf_ns / 1_000_000
                        );
                        if let Some(g) = &prof.gate {
                            line.push_str(&format!(
                                " {0}_stat={1:.4} {0}_p={2:.4} {0}_alpha={3:.4} {0}={4}",
                                g.test_name,
                                g.f,
                                g.p,
                                g.alpha,
                                if g.passed { "pass" } else { "stop" }
                            ));
                        }
                        self.log(2, &line);
                    }

                    match best {
                        None => {
                            let t = Instant::now();
                            let mut leaf = self.grow_leaf(&rows, &est, &path);
                            self.log_leaf_notes(&leaf, rows.len());
                            if self.params.shrinkage > 0.0 {
                                if let Some(p_mean) = parent_mean {
                                    let n_samples = rows.len() as f64;
                                    let gamma = n_samples / (n_samples + self.params.shrinkage);
                                    if let Some(lm) = &mut leaf.linear {
                                        lm.intercept = p_mean + gamma * (lm.intercept - p_mean);
                                        for c in &mut lm.coef {
                                            *c *= gamma;
                                        }
                                        for c in &mut lm.na_coef {
                                            *c *= gamma;
                                        }
                                    }
                                    if let Some(fb) = &mut leaf.na_fallback {
                                        fb.model.intercept = p_mean + gamma * (fb.model.intercept - p_mean);
                                        for c in &mut fb.model.coef {
                                            *c *= gamma;
                                        }
                                    }
                                    let cur_center = leaf.center.unwrap_or(leaf.stats.mean);
                                    leaf.center = Some(p_mean + gamma * (cur_center - p_mean));
                                    if let (Some(sm), Some(p_probs)) = (&mut leaf.softmax, parent_probs) {
                                        let n_c = sm.probs.len().min(p_probs.len());
                                        let mut sum_p = 0.0;
                                        for c in 0..n_c {
                                            sm.probs[c] = p_probs[c] + gamma * (sm.probs[c] - p_probs[c]);
                                            sum_p += sm.probs[c];
                                        }
                                        if sum_p > 0.0 {
                                            for c in 0..n_c { sm.probs[c] /= sum_p; }
                                        }
                                    }
                                    if leaf.class_smooth.is_some() {
                                        leaf.center = leaf.class_frequencies().map(|p| crate::node_stats::most_probable(&p));
                                    }
                                }
                            }
                            prof.leaf_ns += t.elapsed().as_nanos() as u64;
                            let stats = FrameStats::from_ty(self.y, self.w, &rows);
                            let cost = if self.params.prune == PruneCost::None {
                                0.0
                            } else {
                                self.leaf_cost(&rows, &path, stats.sse)
                            };
                            let reason = if self.params.max_depth.is_some_and(|max_depth| depth >= max_depth) {
                                "max_depth"
                            } else if rows.len() < self.params.minsplit.unwrap_or(2 * self.params.min_rows) {
                                "min_rows"
                            } else if let Some(g) = prof.gate.as_ref().filter(|g| !g.passed) {
                                if g.test_name == "effect" { "effect_gate" } else { "chow_gate" }
                            } else {
                                "purity_or_no_gain"
                            };
                            if self.params.verbose >= 2 {
                                let leaf_msg = format!(
                                    "  [leaf] depth={} rows={} cost={:.4} reason={}",
                                    depth,
                                    rows.len(),
                                    cost,
                                    reason
                                );
                                self.log(2, &leaf_msg);
                            }
                            self.profiles.push(prof);
                            let node_idx = self.add(Node {
                                split: None,
                                left: None,
                                right: None,
                                leaf_id: None,
                                leaf: Some(leaf),
                                n: rows.len(),
                                stats,
                            });
                            self.costs.push(cost);
                            results[res_idx] = (node_idx, 1);
                        }
                        Some((mut sp, lrows, rrows)) => {
                            if self.params.verbose >= 2 {
                                let col_name = self.col_names.get(sp.col).map(|s| s.as_str()).unwrap_or("?");
                                let op_str = if sp.cat.is_some() { "in" } else { "<=" };
                                let split_msg = format!(
                                    "  [split] col='{}' (idx={}) {} threshold={:.4} gain={:.6} left={} right={}",
                                    col_name,
                                    sp.col,
                                    op_str,
                                    sp.threshold,
                                    sp.gain,
                                    lrows.len(),
                                    rrows.len()
                                );
                                self.log(2, &split_msg);
                            }
                            // NA surrogate splits (Phase 3D: only search when the primary split
                            // column has missing values in this node; off unless maxsurrogate > 0).
                            if self.params.maxsurrogate > 0 && rows.iter().any(|&r| self.cols[sp.col][r].is_none()) {
                                let found = self.find_surrogates(&rows, &sp, &lrows);
                                if !found.is_empty() {
                                    sp.sur = Some(self.sur_parts.len());
                                    self.sur_parts.push(found);
                                }
                            }
                            let (est_l, est_r) = self.partition_rows(&est, &sp);
                            let left_res_idx = results.len();
                            results.push((0, 0));
                            let right_res_idx = results.len();
                            results.push((0, 0));

                            let node_mean = if self.params.shrinkage > 0.0 {
                                let (mut swy, mut sw) = (0.0, 0.0);
                                for &r in &rows {
                                    swy += self.w[r] * self.y[r];
                                    sw += self.w[r];
                                }
                                if sw > 0.0 { Some(swy / sw) } else { None }
                            } else {
                                None
                            };
                            let node_probs = if self.params.shrinkage > 0.0 && self.params.leaf_family == LeafFamily::Softmax {
                                let n_c = self.params.n_classes.unwrap_or(2);
                                let mut counts = vec![0.0; n_c];
                                let mut sw = 0.0;
                                for &r in &rows {
                                    let c = self.y[r] as usize;
                                    if c < n_c {
                                        counts[c] += self.w[r];
                                        sw += self.w[r];
                                    }
                                }
                                if sw > 0.0 { for c in 0..n_c { counts[c] /= sw; } }
                                Some(counts)
                            } else {
                                None
                            };

                            stack.push(GrowOp::AfterLeft {
                                depth,
                                rows,
                                est,
                                rrows,
                                est_r,
                                sp,
                                budget,
                                prof,
                                left_res_idx,
                                right_res_idx,
                                res_idx,
                                node_mean,
                                node_probs: node_probs.clone(),
                            });
                            path.push(sp.col);
                            stack.push(GrowOp::Grow {
                                depth: depth + 1,
                                rows: lrows,
                                est: est_l,
                                budget: budget.saturating_sub(1),
                                res_idx: left_res_idx,
                                parent_mean: node_mean,
                                parent_probs: node_probs,
                            });
                        }
                    }
                }
                GrowOp::AfterLeft {
                    depth,
                    rows,
                    est,
                    rrows,
                    est_r,
                    sp,
                    budget,
                    prof,
                    left_res_idx,
                    right_res_idx,
                    res_idx,
                    node_mean,
                    node_probs,
                } => {
                    let (_l, lu) = results[left_res_idx];
                    stack.push(GrowOp::FinishSplit {
                        rows,
                        est,
                        sp,
                        prof,
                        left_res_idx,
                        right_res_idx,
                        res_idx,
                    });
                    stack.push(GrowOp::Grow {
                        depth: depth + 1,
                        rows: rrows,
                        est: est_r,
                        budget: budget.saturating_sub(lu),
                        res_idx: right_res_idx,
                        parent_mean: node_mean,
                        parent_probs: node_probs,
                    });
                }
                GrowOp::FinishSplit {
                    rows,
                    est,
                    sp,
                    mut prof,
                    left_res_idx,
                    right_res_idx,
                    res_idx,
                } => {
                    path.pop();
                    let (l, lu) = results[left_res_idx];
                    let (r, ru) = results[right_res_idx];
                    let used = lu + ru;
                    if self.params.prune != PruneCost::None && self.target_vectors.is_none() {
                        // Bottom-up cost pruning: keep the subtree only when it
                        // codes cheaper than this node as one leaf.
                        let stats = FrameStats::from_ty(self.y, self.w, &rows);
                        let leaf_c = self.leaf_cost(&rows, &path, stats.sse);
                        let split_bit = self.params.prune.split_bit(rows.len() as f64);
                        let sub_c = self.costs[l] + self.costs[r] + split_bit;
                        if leaf_c <= sub_c {
                            let t = Instant::now();
                            let leaf = self.grow_leaf(&rows, &est, &path);
                            self.log_leaf_notes(&leaf, rows.len());
                            prof.leaf_ns += t.elapsed().as_nanos() as u64;
                            self.profiles.push(prof);
                            let node_idx = self.add(Node {
                                split: None,
                                left: None,
                                right: None,
                                leaf_id: None,
                                leaf: Some(leaf),
                                n: rows.len(),
                                stats,
                            });
                            self.costs.push(leaf_c);
                            results[res_idx] = (node_idx, 1);
                            continue;
                        }
                        self.profiles.push(prof);
                        let node_idx = self.add(Node {
                            split: Some(sp),
                            left: Some(l),
                            right: Some(r),
                            leaf_id: None,
                            leaf: None,
                            n: rows.len(),
                            stats,
                        });
                        self.costs.push(sub_c);
                        results[res_idx] = (node_idx, used);
                        continue;
                    }
                    self.profiles.push(prof);
                    let node_idx = self.add(Node {
                        split: Some(sp),
                        left: Some(l),
                        right: Some(r),
                        leaf_id: None,
                        leaf: None,
                        n: rows.len(),
                        stats: FrameStats::from_ty(self.y, self.w, &rows),
                    });
                    self.costs.push(0.0);
                    results[res_idx] = (node_idx, used);
                }
            }
        }

        results[0]
    }
}

// ---------------------------------------------------------------- TreeSHAP helpers

#[derive(Clone, Debug)]
struct TreeShapPath {
    features: Vec<usize>,
    zero_fractions: Vec<f64>,
    one_fractions: Vec<f64>,
    weights: Vec<f64>,
}

impl TreeShapPath {
    fn new() -> Self {
        Self {
            features: Vec::new(),
            zero_fractions: Vec::new(),
            one_fractions: Vec::new(),
            weights: vec![1.0],
        }
    }

    fn extend(&mut self, feature: usize, zero_frac: f64, one_frac: f64) {
        let l = self.features.len();
        self.features.push(feature);
        self.zero_fractions.push(zero_frac);
        self.one_fractions.push(one_frac);

        let mut next_w = vec![0.0; l + 2];
        for i in 0..=l {
            let wi = self.weights[i];
            let p_o_step = (i + 1) as f64 / (l + 1) as f64;
            let p_z_step = (l + 1 - i) as f64 / (l + 1) as f64;
            next_w[i + 1] += one_frac * wi * p_o_step;
            next_w[i] += zero_frac * wi * p_z_step;
        }
        self.weights = next_w;
    }

    fn unwind_feature(&self, idx: usize) -> (Vec<f64>, f64, f64) {
        let n = self.features.len();
        let p_z = self.zero_fractions[idx];
        let p_o = self.one_fractions[idx];
        let mut unwound = vec![0.0; n];

        if p_o != 0.0 {
            unwound[n - 1] = self.weights[n] / p_o;
            for j in (0..n - 1).rev() {
                let t = self.weights[j + 1] - unwound[j + 1] * p_z * ((n - 1 - j) as f64 / n as f64);
                unwound[j] = t * (n as f64) / ((j + 1) as f64 * p_o);
            }
        } else if p_z != 0.0 {
            unwound[0] = self.weights[0] / p_z;
            for j in 1..n {
                let t = self.weights[j] - unwound[j - 1] * p_o * (j as f64 / n as f64);
                unwound[j] = t * (n as f64) / ((n - j) as f64 * p_z);
            }
        }
        (unwound, p_z, p_o)
    }
}

fn tree_shap_recurse(
    tree: &ModelTree,
    node_idx: usize,
    path: TreeShapPath,
    x: &[Option<f64>],
    phi: &mut [f64],
) {
    let node = &tree.nodes[node_idx];
    if let (Some(sp), Some(l), Some(r)) = (&node.split, node.left, node.right) {
        let left_child = &tree.nodes[l];
        let right_child = &tree.nodes[r];
        let n_parent = node.n as f64;
        let p_z_left = if n_parent > 0.0 { left_child.n as f64 / n_parent } else { 0.5 };
        let p_z_right = if n_parent > 0.0 { right_child.n as f64 / n_parent } else { 0.5 };

        let goes_left = match x.get(sp.col).and_then(|v| *v) {
            Some(v) => tree.goes_left(sp, v),
            None => tree.surrogate_left(x, sp),
        };
        let p_o_left = if goes_left { 1.0 } else { 0.0 };
        let p_o_right = if goes_left { 0.0 } else { 1.0 };

        if let Some(existing_idx) = path.features.iter().position(|&f| f == sp.col) {
            let (unwound_w, old_pz, old_po) = path.unwind_feature(existing_idx);
            let mut base_path = path.clone();
            base_path.features.remove(existing_idx);
            base_path.zero_fractions.remove(existing_idx);
            base_path.one_fractions.remove(existing_idx);
            base_path.weights = unwound_w;

            let new_po_left = old_po * p_o_left;
            let new_po_right = old_po * p_o_right;

            if p_z_left > 0.0 || new_po_left > 0.0 {
                let mut left_path = base_path.clone();
                left_path.extend(sp.col, old_pz * p_z_left, new_po_left);
                tree_shap_recurse(tree, l, left_path, x, phi);
            }
            if p_z_right > 0.0 || new_po_right > 0.0 {
                let mut right_path = base_path;
                right_path.extend(sp.col, old_pz * p_z_right, new_po_right);
                tree_shap_recurse(tree, r, right_path, x, phi);
            }
        } else {
            if p_z_left > 0.0 || p_o_left > 0.0 {
                let mut left_path = path.clone();
                left_path.extend(sp.col, p_z_left, p_o_left);
                tree_shap_recurse(tree, l, left_path, x, phi);
            }
            if p_z_right > 0.0 || p_o_right > 0.0 {
                let mut right_path = path;
                right_path.extend(sp.col, p_z_right, p_o_right);
                tree_shap_recurse(tree, r, right_path, x, phi);
            }
        }
    } else {
        let val = node.leaf.as_ref().map(|m| m.predict(x)).unwrap_or(node.stats.mean);
        let m = path.features.len() as f64;
        if m > 0.0 {
            for k in 0..path.features.len() {
                let feat = path.features[k];
                let (unwound_w, p_z, p_o) = path.unwind_feature(k);
                let sum_w: f64 = unwound_w.iter().sum();
                phi[feat] += (sum_w / m) * (p_o - p_z) * val;
            }
        }
    }
}


