//! Post-growth pruning (the `prune` knob): encoding cost (MDL/BIC) of a
//! subtree versus its parent kept as one leaf.

use crate::model_tree::Grower;
/// Optional post-growth pruning cost (bottom-up: a subtree is replaced by
/// its parent leaf when the leaf's cost is lower).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PruneCost {
    /// No cost pruning (min_gain only).
    None,
    /// Bayesian information criterion: `n·ln(SSE/n) + ln(n)` per leaf for
    /// Gaussian, `family deviance + k·ln(n)` (k = fitted parameter count)
    /// for distributional families.
    Bic,
    /// Mehta/Rissanen/Agrawal MDL node cost over class labels.
    /// Regression targets are unsupported and return a fit error.
    Mdl,
    /// Cost-complexity (rpart `cp` / sklearn `ccp_alpha` semantics):
    /// node deviance + `cp_alpha` per leaf, greedy bottom-up (the
    /// whole-tree weakest-link path arrives with `cp_xval`).
    Cp,
}

impl PruneCost {
    /// Cost of keeping one split in the subtree's total (`ln(n)` for the
    /// encoding criteria; free for cost-complexity, whose per-leaf penalty
    /// is already in the leaf costs).
    pub(crate) fn split_bit(self, n: f64) -> f64 {
        match self {
            PruneCost::Bic | PruneCost::Mdl => n.ln().max(0.0),
            _ => 0.0,
        }
    }
}
impl<'a> Grower<'a> {
    /// Leaf deviance used for pruning. Survival-family leaves (KM, AFT, Cure,
    /// Spline) use the exponential deviance `-2(D ln(D/T) - D)` (D = weighted
    /// events, T = weighted time at risk) instead of squared error on raw
    /// durations: rescaling time by `c` shifts it by `2 D ln c`, which cancels
    /// between a parent and its children.
    fn prune_deviance(&self, rows: &[usize], leaf: &crate::node_stats::LeafModel) -> f64 {
        if !matches!(
            self.params.leaf_family,
            crate::family::LeafFamily::Survival
                | crate::family::LeafFamily::Aft
                | crate::family::LeafFamily::Cure
                | crate::family::LeafFamily::Spline
        ) {
            return self.leaf_deviance(rows, leaf);
        }
        let (mut d, mut t) = (0.0, 0.0);
        for &r in rows {
            let ev = self.events.and_then(|e| e.get(r)).copied().unwrap_or(1.0);
            d += self.w[r] * f64::from(ev >= 1.0);
            t += self.w[r] * self.y[r];
        }
        if d > 0.0 && t > 0.0 { -2.0 * (d * (d / t).ln() - d) } else { 0.0 }
    }

    /// `-2 sum_k n_k ln(n_k / n)` over the weighted class counts of a softmax
    /// node, and the number of classes present. Targets are class codes, so
    /// nothing may be computed from their values.
    fn class_deviance(&self, rows: &[usize]) -> (f64, usize) {
        let mut counts: std::collections::BTreeMap<u64, f64> = std::collections::BTreeMap::new();
        for &r in rows {
            if self.w[r] > 0.0 {
                *counts.entry(self.y[r].to_bits()).or_insert(0.0) += self.w[r];
            }
        }
        let total: f64 = counts.values().sum();
        let deviance = -2.0 * counts.values().map(|&c| c * (c / total).ln()).sum::<f64>();
        (deviance, counts.len())
    }

    /// Softmax trees are scored from class counts. Naive Bayes leaves keep the
    /// score of their own probabilities: with counts their trees did clearly
    /// worse held out.
    fn scores_classes(&self) -> bool {
        self.params.leaf_family == crate::family::LeafFamily::Softmax
            && self.params.leaf
                != crate::leaf::LeafKind::Classifier(crate::leaf_classical::ClassifierKind::NaiveBayes)
    }

    /// Cost of the whole training set as one leaf, before any penalty: the
    /// reference that the scale-free `cp` is a fraction of (as in rpart).
    pub(crate) fn root_prune_cost(&self, rows: &[usize]) -> f64 {
        if self.scores_classes() {
            return self.class_deviance(rows).0;
        }
        if self.params.leaf_family != crate::family::LeafFamily::Gaussian {
            let leaf = self.make_leaf_for_scan(rows, &[]);
            let deviance = self.prune_deviance(rows, &leaf);
            return if deviance.is_finite() { deviance } else { 0.0 };
        }
        crate::node_stats::FrameStats::from_ty(self.y, self.w, rows).sse
    }

    /// Encoding cost of treating `rows` as one leaf (prune criterion).
    pub(crate) fn leaf_cost(&self, rows: &[usize], path: &[usize], sse: f64) -> f64 {
        let n = rows.len() as f64;
        if n <= 1.0 {
            return 0.0;
        }
        if self.scores_classes() {
            let (deviance, classes) = self.class_deviance(rows);
            match self.params.prune {
                PruneCost::Cp => return deviance + self.cp_penalty,
                PruneCost::Bic => return deviance + classes.saturating_sub(1) as f64 * n.ln(),
                _ => {}
            }
        }
        if self.params.leaf_family != crate::family::LeafFamily::Gaussian
            && matches!(self.params.prune, PruneCost::Cp | PruneCost::Bic)
        {
            let leaf = self.make_leaf_for_scan(rows, path);
            let deviance = self.prune_deviance(rows, &leaf);
            if deviance.is_nan() {
                return f64::NAN;
            }
            return match self.params.prune {
                PruneCost::Cp => deviance + self.cp_penalty,
                PruneCost::Bic => {
                    let k = leaf.classifier.as_ref().map(|m| m.n_params()).unwrap_or_else(|| {
                        leaf.linear.as_ref().map(|m| 1 + m.coef.len() + m.na_coef.len()).unwrap_or(1)
                    });
                    deviance + k as f64 * n.ln()
                }
                _ => unreachable!(),
            };
        }
        match self.params.prune {
            PruneCost::None => 0.0,
            PruneCost::Cp => sse + self.cp_penalty,
            PruneCost::Bic => {
                n * (sse / n).max(1e-300).ln() + n.ln()
            }
            PruneCost::Mdl => {
                // Mehta/Rissanen/Agrawal node cost over y-as-class-labels
                // (weighted class masses).
                let mut counts: std::collections::HashMap<u64, f64> =
                    std::collections::HashMap::new();
                for &r in rows {
                    *counts.entry(self.y[r].to_bits()).or_insert(0.0) += self.w[r];
                }
                let k = counts.len() as f64;
                let total: f64 = counts.values().sum();
                let data: f64 = counts
                    .values()
                    .map(|&c| if c > 0.0 { c * (total / c).ln() } else { 0.0 })
                    .sum();
                data + (k - 1.0) / 2.0 * (total / 2.0).ln() + k / 2.0 * (k / 2.0).ln().max(0.0)
            }
        }
    }
}
