//! `ModelForest`: bagging and random forest over `ModelTree` members.

use std::{fs, path::Path, time::Instant};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{aggregation, derive_seed, oob, sampler};
use crate::family::LeafFamily;
use crate::model_tree::{ModelTree, ModelTreeParams};
use crate::solver::groups::GroupKind;
use crate::persistence::{decode_snapshot, encode_snapshot, write_snapshot, PersistenceError};

const FORMAT: &str = "mltreelib.model_forest";
const SAMPLE_STREAM: u64 = 1;
const TREE_STREAM: u64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ForestKind {
    /// Breiman bagging: every split may use every column.
    Bagging,
    /// Breiman random forest: bagging plus a fresh column draw at every split.
    Rf,
}

impl ForestKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bagging => "bagging",
            Self::Rf => "rf",
        }
    }
}

/// Columns drawn at each split of a random forest.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MaxFeatures {
    All,
    Sqrt,
    Log2,
    Count(usize),
    Fraction(f64),
}

impl MaxFeatures {
    /// Number of columns drawn out of `d` (at least 1, at most `d`).
    pub fn count(self, d: usize) -> Result<usize, String> {
        let k = match self {
            Self::All => d,
            Self::Sqrt => (d as f64).sqrt() as usize,
            Self::Log2 => (d as f64).log2() as usize,
            Self::Count(k) if k >= 1 && k <= d => k,
            Self::Count(k) => return Err(format!("max_features must be 1 to {d}, got {k}")),
            Self::Fraction(f) if f > 0.0 && f <= 1.0 => (f * d as f64) as usize,
            Self::Fraction(f) => {
                return Err(format!("a max_features fraction must be in (0, 1], got {f}"))
            }
        };
        Ok(k.clamp(1, d.max(1)))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForestParams {
    pub kind: ForestKind,
    pub n_estimators: usize,
    /// `None` takes the kind's default: all columns for bagging, sqrt for rf.
    pub max_features: Option<MaxFeatures>,
    /// Draw rows with replacement; `false` draws distinct rows.
    pub bootstrap: bool,
    /// Rows per member as a fraction of the training rows; `None` = all.
    pub max_samples: Option<f64>,
    pub random_state: u64,
    /// Threads for fitting and prediction; `None` = the global rayon pool.
    #[serde(skip)]
    pub n_jobs: Option<usize>,
}

impl Default for ForestParams {
    fn default() -> Self {
        Self {
            kind: ForestKind::Bagging,
            n_estimators: 200,
            max_features: None,
            bootstrap: true,
            max_samples: None,
            random_state: 0,
            n_jobs: None,
        }
    }
}

/// A fitted forest. Its members are complete `ModelTree`s, except that they
/// keep no copy of their training rows.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelForest {
    pub params: ForestParams,
    /// Member options as requested, before the per-member seed and column
    /// share. A binding may replace them with its own unresolved form; a saved
    /// forest is refitted from these.
    pub options: ModelTreeParams,
    pub members: Vec<ModelTree>,
    /// Row indices of each member, with repeats, in the order it was fitted on.
    pub samples: Vec<Vec<usize>>,
    pub n_train: usize,
    /// Columns drawn at each split.
    pub features_per_split: usize,
    pub(crate) oob_predictions: Vec<Option<Vec<f64>>>,
    pub(crate) oob_score: Option<oob::OobScore>,
    #[serde(skip)]
    pub(crate) fit_time_sec: Option<f64>,
}

/// Run `f` inside a pool of `n_jobs` threads, so nested column scans obey it too.
fn in_pool<T: Send>(n_jobs: Option<usize>, f: impl FnOnce() -> T + Send) -> Result<T, String> {
    match n_jobs {
        None => Ok(f()),
        Some(n) => Ok(rayon::ThreadPoolBuilder::new()
            .num_threads(n.max(1))
            .build()
            .map_err(|e| e.to_string())?
            .install(f)),
    }
}

fn is_classification(params: &ModelTreeParams) -> bool {
    matches!(
        params.leaf_family,
        LeafFamily::Binomial | LeafFamily::Probit | LeafFamily::Softmax
    )
}

/// One member's output per row: the response, or the class distribution.
fn outputs(member: &ModelTree, x: &[Vec<Option<f64>>]) -> Result<Vec<Vec<f64>>, String> {
    if is_classification(&member.params) {
        member.predict_proba_matrix(x)
    } else {
        Ok(member.predict(x).into_iter().map(|v| vec![v]).collect())
    }
}

impl ModelForest {
    /// Fit on row-major data (`None` = missing). `tree` configures every member;
    /// its `seed` is replaced by a per-member seed.
    pub fn fit(
        col_names: Vec<String>,
        x: &[Vec<Option<f64>>],
        y: &[Option<f64>],
        w: &[f64],
        mut tree: ModelTreeParams,
        params: ForestParams,
    ) -> Result<Self, String> {
        let start = Instant::now();
        let options = tree.clone();
        let n = y.len();
        if n == 0 || x.len() != n || w.len() != n {
            return Err("x, y and w must have the same, non-zero number of rows".into());
        }
        if params.n_estimators == 0 {
            return Err("n_estimators must be at least 1".into());
        }
        if tree.events.is_some()
            || tree.treatments.is_some()
            || tree.target_vectors.is_some()
            || matches!(
                tree.leaf_family,
                LeafFamily::Survival | LeafFamily::Aft | LeafFamily::Cure | LeafFamily::Spline
            )
        {
            return Err(
                "ModelForest supports regression and classification; survival, causal and \
                 vector targets are not supported yet"
                    .into(),
            );
        }
        // Panel and hierarchical groups list row indices, which resampling would break.
        if tree
            .groups
            .iter()
            .flatten()
            .any(|g| g.kind != GroupKind::CoefficientGroup)
        {
            return Err("ModelForest supports coefficient groups only".into());
        }
        if tree.honesty && params.bootstrap {
            // A repeated row could land in both halves, so the leaves would not be honest.
            return Err("honesty needs bootstrap=False".into());
        }
        let m = match params.max_samples {
            None => n,
            Some(f) if f > 0.0 && f <= 1.0 => ((f * n as f64).round() as usize).max(1),
            Some(f) => return Err(format!("max_samples must be in (0, 1], got {f}")),
        };

        let d = tree.split_cols.as_ref().map_or(col_names.len(), Vec::len);
        let features_per_split = match params.kind {
            ForestKind::Bagging => {
                if params.max_features.is_some_and(|f| f != MaxFeatures::All) {
                    return Err("max_features applies to kind='rf'; bagging uses all".into());
                }
                d
            }
            ForestKind::Rf => {
                if tree.col_sample.is_some() {
                    return Err("use max_features instead of col_sample with kind='rf'".into());
                }
                let k = params.max_features.unwrap_or(MaxFeatures::Sqrt).count(d)?;
                if k < d {
                    if tree.sporf_d >= 2 {
                        return Err("sporf_d does not draw columns per split".into());
                    }
                    tree.col_sample = Some(k as f64 / d as f64);
                }
                k
            }
        };
        let samples: Vec<Vec<usize>> = (0..params.n_estimators)
            .map(|b| {
                let seed = derive_seed(params.random_state, b, SAMPLE_STREAM);
                if params.bootstrap {
                    sampler::bootstrap(n, m, seed)
                } else {
                    sampler::subsample(n, m, seed)
                }
            })
            .collect();

        let fit_member = |b: usize| -> Result<(ModelTree, Vec<usize>, Vec<Vec<f64>>), String> {
            let rows = &samples[b];
            let mut member_params = tree.clone();
            member_params.seed = Self::seed_of(params.random_state, b);
            let mut member = ModelTree::fit_weighted_named(
                col_names.clone(),
                &rows.iter().map(|&r| x[r].clone()).collect::<Vec<_>>(),
                &rows.iter().map(|&r| y[r]).collect::<Vec<_>>(),
                &rows.iter().map(|&r| w[r]).collect::<Vec<_>>(),
                member_params,
            )?;
            member.training_memory = None;
            let left_out: Vec<usize> = sampler::counts(rows, n)
                .iter()
                .enumerate()
                .filter(|(_, &c)| c == 0)
                .map(|(r, _)| r)
                .collect();
            let oob_x: Vec<_> = left_out.iter().map(|&r| x[r].clone()).collect();
            let oob_out = outputs(&member, &oob_x)?;
            Ok((member, left_out, oob_out))
        };
        let fitted = in_pool(params.n_jobs, || {
            (0..params.n_estimators)
                .into_par_iter()
                .map(fit_member)
                .collect::<Result<Vec<_>, _>>()
        })??;

        let classification = is_classification(&fitted[0].0.params);
        let width = match fitted[0].0.params.leaf_family {
            LeafFamily::Softmax => fitted[0].0.params.n_classes.unwrap_or(1),
            LeafFamily::Binomial | LeafFamily::Probit => 2,
            _ => 1,
        };
        let mut totals = oob::OobTotals::new(n, width);
        let members = fitted
            .into_iter()
            .map(|(member, rows, out)| {
                totals.add(&rows, &out);
                member
            })
            .collect();
        let oob_predictions = totals.finish();
        let oob_score = oob::score(&oob_predictions, y, w, classification);
        Ok(Self {
            params,
            options,
            members,
            samples,
            n_train: n,
            features_per_split,
            oob_predictions,
            oob_score,
            fit_time_sec: Some(start.elapsed().as_secs_f64()),
        })
    }

    /// The tree seed of member `b`.
    pub fn seed_of(random_state: u64, b: usize) -> u64 {
        derive_seed(random_state, b, TREE_STREAM)
    }

    pub fn member_seeds(&self) -> Vec<u64> {
        self.members.iter().map(|m| m.params.seed).collect()
    }

    pub fn is_classification(&self) -> bool {
        is_classification(&self.members[0].params)
    }

    /// Attach the metadata the language bindings keep on a tree to every member.
    pub fn set_metadata(
        &mut self,
        category_levels: &[Option<std::collections::BTreeMap<String, f64>>],
        class_labels: Option<&[String]>,
        class_values: Option<&[crate::model_tree::ClassValue]>,
    ) {
        for member in &mut self.members {
            member.category_levels = category_levels.to_vec();
            member.class_labels = class_labels.map(<[_]>::to_vec);
            member.class_values = class_values.map(<[_]>::to_vec);
        }
    }

    fn each_member<T: Send>(&self, f: impl Fn(&ModelTree) -> T + Sync + Send) -> Vec<T> {
        let run = || self.members.par_iter().map(&f).collect();
        match in_pool(self.params.n_jobs, run) {
            Ok(out) => out,
            // Only a failed thread-pool build lands here.
            Err(_) => self.members.iter().map(f).collect(),
        }
    }

    /// Uniform mean of the member predictions (the response scale).
    pub fn predict(&self, x: &[Vec<Option<f64>>]) -> Vec<f64> {
        aggregation::mean(&self.each_member(|m| m.predict(x)))
    }

    /// `predict` plus at most one extrapolation warning for the whole forest.
    pub fn predict_checked(&self, x: &[Vec<Option<f64>>]) -> (Vec<f64>, Option<String>) {
        let per_member = self.each_member(|m| {
            let (preds, nodes): (Vec<f64>, Vec<usize>) = m.predict_routed(x).unzip();
            let flagged = m.flagged_rows(x, &preds, |i| nodes[i]);
            (preds, flagged)
        });
        let (preds, flags): (Vec<_>, Vec<_>) = per_member.into_iter().unzip();
        let mut rows = std::collections::BTreeSet::new();
        let mut worst: Option<(f64, usize, usize, usize)> = None;
        for (b, member_flags) in flags.iter().enumerate() {
            rows.extend(member_flags.iter().map(|f| f.1));
            if let Some(&(distance, i, node)) = member_flags.first() {
                if worst.is_none_or(|w| distance > w.0) {
                    worst = Some((distance, b, i, node));
                }
            }
        }
        let warning = worst.map(|(_, b, i, node)| {
            format!(
                "{} of {} rows have a member prediction far from its leaf's training targets \
                 ({} of {} members). Farthest, member {b}:\n  {}\nPredictions are unchanged; \
                 check these rows.",
                rows.len(),
                x.len(),
                flags.iter().filter(|f| !f.is_empty()).count(),
                self.members.len(),
                self.members[b].flag_text(&x[i], preds[b][i], i, node),
            )
        });
        (aggregation::mean(&preds), warning)
    }

    fn member_proba(&self, x: &[Vec<Option<f64>>]) -> Result<Vec<Vec<Vec<f64>>>, String> {
        self.each_member(|m| m.predict_proba_matrix(x))
            .into_iter()
            .collect()
    }

    /// Mean class distribution per row.
    pub fn predict_proba(&self, x: &[Vec<Option<f64>>]) -> Result<Vec<Vec<f64>>, String> {
        Ok(aggregation::mean_proba(&self.member_proba(x)?))
    }

    /// Plurality vote of the members' most probable classes.
    pub fn predict_vote(&self, x: &[Vec<Option<f64>>]) -> Result<Vec<usize>, String> {
        Ok(aggregation::plurality(&self.member_proba(x)?))
    }

    /// Leaf id of each row in each member: `[row][member]`.
    pub fn apply(&self, x: &[Vec<Option<f64>>]) -> Vec<Vec<usize>> {
        let by_member = self.each_member(|m| m.apply(x));
        (0..x.len())
            .map(|row| by_member.iter().map(|m| m[row]).collect())
            .collect()
    }

    /// Mean output per training row from the members that did not draw it;
    /// `None` when every member drew the row.
    pub fn oob_predictions(&self) -> &[Option<Vec<f64>>] {
        &self.oob_predictions
    }

    pub fn oob_score(&self) -> Option<&oob::OobScore> {
        self.oob_score.as_ref()
    }

    /// Mean over members of each tree's impurity importances, largest first.
    pub fn feature_importances(&self) -> Vec<(String, f64)> {
        let mut total: std::collections::HashMap<String, f64> = Default::default();
        for member in &self.members {
            for (name, value) in member.feature_importances() {
                *total.entry(name).or_default() += value;
            }
        }
        // A member that never split adds nothing, so shares are of the whole.
        let sum: f64 = self.members[0].col_names.iter().filter_map(|n| total.get(n)).sum();
        if sum > 0.0 {
            total.values_mut().for_each(|value| *value /= sum);
        }
        let mut out: Vec<(String, f64)> = self.members[0]
            .col_names
            .iter()
            .map(|n| (n.clone(), total.get(n).copied().unwrap_or(0.0)))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    pub fn to_json(&self) -> Result<String, PersistenceError> {
        for member in &self.members {
            member.check_saveable()?;
        }
        encode_snapshot(FORMAT, self)
    }

    pub fn from_json(data: &str) -> Result<Self, PersistenceError> {
        let forest: Self = decode_snapshot(FORMAT, data)?;
        for member in &forest.members {
            member.check_snapshot()?;
        }
        if forest.members.is_empty()
            || forest.samples.len() != forest.members.len()
            || forest.samples.iter().flatten().any(|&r| r >= forest.n_train)
            || forest.oob_predictions.len() != forest.n_train
        {
            return Err(PersistenceError::Invalid("invalid model forest"));
        }
        Ok(forest)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), PersistenceError> {
        write_snapshot(path.as_ref(), self.to_json()?.as_bytes()).map_err(PersistenceError::Io)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, PersistenceError> {
        let data = fs::read(path).map_err(PersistenceError::Io)?;
        Self::from_json(std::str::from_utf8(&data).map_err(PersistenceError::Utf8)?)
    }
}
