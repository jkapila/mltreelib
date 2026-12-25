//! Node/leaf statistics and models — standalone functions and value types.
//! `model_tree.rs` routes rows and scans split candidates; everything about
//! what a node *stores* (moments, t-digest, linear model) and the small
//! numerics of split scoring live here, one concern per function.
//!
//! Everything is **row-weighted**: sample weights flow through the Gram
//! statistics, the leaf moments, and the gains, so boosting/forest
//! reweighting and case weights work without touching the tree.

use crate::family::{std_norm_cdf, std_norm_inv_cdf, std_norm_pdf, LeafFamily};
use tdigest::TDigest;

/// Target summary stored at every leaf — mean nodes and model nodes alike.
/// Weighted by sample weights (`w`); `std` is the weighted sample standard
/// deviation. The t-digest (Cam Davidson-Pilon semantics via the `tdigest`
/// crate) keeps quantiles queryable without storing every target.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LeafStats {
    pub n: usize,
    /// Sum of the sample weights.
    #[serde(with = "crate::persistence::float")]
    pub wsum: f64,
    #[serde(with = "crate::persistence::float")]
    pub mean: f64,
    #[serde(with = "crate::persistence::float")]
    pub std: f64,
    #[serde(with = "crate::persistence::float")]
    pub var: f64,
    #[serde(with = "crate::persistence::float")]
    pub skew: f64,
    #[serde(with = "crate::persistence::float")]
    pub kurtosis: f64,
    #[serde(with = "crate::persistence::float")]
    pub median: f64,
    #[serde(with = "crate::persistence::float")]
    pub mad: f64,
    #[serde(with = "crate::persistence::float")]
    pub iqr: f64,
    #[serde(with = "crate::persistence::float")]
    pub min: f64,
    #[serde(with = "crate::persistence::float")]
    pub max: f64,
    #[serde(with = "crate::persistence::float")]
    pub prob: f64,
    #[serde(with = "crate::persistence::float")]
    pub odds: f64,
    #[serde(with = "crate::persistence::float")]
    pub log_odds: f64,
    pub majority_class: usize,
    #[serde(with = "crate::persistence::float")]
    pub entropy: f64,
    #[serde(with = "crate::persistence::float")]
    pub gini: f64,
    #[serde(with = "crate::persistence::float")]
    pub zero_fraction: f64,
    #[serde(with = "crate::persistence::float")]
    pub dispersion: f64,
    #[serde(with = "crate::persistence::digest")]
    pub digest: TDigest,
}

impl LeafStats {
    /// Class targets are codes, so these come from the weighted class shares.
    /// Entropy uses the natural logarithm, as for yes/no targets.
    pub(crate) fn set_class_shares(&mut self, y: &[f64], w: &[f64], rows: &[usize]) {
        let mut weight = std::collections::BTreeMap::new();
        for &r in rows.iter().filter(|&&r| w[r] > 0.0) {
            *weight.entry(y[r] as usize).or_insert(0.0) += w[r];
        }
        let total: f64 = weight.values().sum();
        let Some((&class, _)) = weight.iter().max_by(|a, b| a.1.total_cmp(b.1)) else {
            return;
        };
        self.majority_class = class;
        self.entropy = weight.values().fold(0.0, |sum, n| sum - n / total * (n / total).ln());
        self.gini = 1.0 - weight.values().map(|n| (n / total).powi(2)).sum::<f64>();
    }

    /// Weighted moments + t-digest of one leaf's targets. Rows with weight 0
    /// are ignored entirely (a zero-weight row is an absent row).
    pub fn from_targets(y: &[f64], w: &[f64]) -> Self {
        let mut idx: Vec<usize> = (0..y.len()).filter(|&i| w[i] > 0.0).collect();
        assert!(!idx.is_empty(), "leaf must have positive-weight rows");
        let wsum: f64 = idx.iter().map(|&i| w[i]).sum();
        let mean = idx.iter().map(|&i| w[i] * y[i]).sum::<f64>() / wsum;
        let mut m2 = 0.0;
        let mut m3 = 0.0;
        let mut m4 = 0.0;
        let mut w_zero = 0.0;
        for &i in &idx {
            let diff = y[i] - mean;
            let diff2 = diff * diff;
            m2 += w[i] * diff2;
            m3 += w[i] * diff2 * diff;
            m4 += w[i] * diff2 * diff2;
            if y[i].abs() < 1e-9 {
                w_zero += w[i];
            }
        }
        let var = m2 / wsum;
        let std = var.sqrt();
        let skew = if std > 1e-9 {
            (m3 / wsum) / (var * std)
        } else {
            0.0
        };
        let kurtosis = if std > 1e-9 {
            (m4 / wsum) / (var * var) - 3.0
        } else {
            0.0
        };
        let zero_fraction = w_zero / wsum;
        let dispersion = if mean.abs() > 1e-9 {
            var / mean.abs()
        } else {
            0.0
        };

        idx.sort_by(|&a, &b| y[a].partial_cmp(&y[b]).expect("NaN in target"));
        let mut digest = TDigest::new_with_size(100);
        digest.extend_values(idx.iter().map(|&i| y[i]));
        digest.flush();

        let q25 = digest.estimate_quantile(0.25).unwrap_or(mean);
        let q50 = digest.estimate_quantile(0.5).unwrap_or(mean);
        let q75 = digest.estimate_quantile(0.75).unwrap_or(mean);
        let median = q50;
        let iqr = q75 - q25;

        let mut abs_devs: Vec<(f64, f64)> =
            idx.iter().map(|&i| ((y[i] - median).abs(), w[i])).collect();
        abs_devs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum_w = 0.0;
        let half_w = wsum * 0.5;
        let mut mad = 0.0;
        for &(dev, wi) in &abs_devs {
            cum_w += wi;
            if cum_w >= half_w {
                mad = dev;
                break;
            }
        }

        let p_clamped = mean.clamp(0.0, 1.0);
        let p_smooth = mean.clamp(1e-6, 1.0 - 1e-6);
        let odds = p_smooth / (1.0 - p_smooth);
        let log_odds = odds.ln();
        let majority_class = if p_clamped >= 0.5 { 1 } else { 0 };
        let entropy = if p_clamped > 0.0 && p_clamped < 1.0 {
            -p_clamped * p_clamped.ln() - (1.0 - p_clamped) * (1.0 - p_clamped).ln()
        } else {
            0.0
        };
        let gini = 2.0 * p_clamped * (1.0 - p_clamped);

        Self {
            n: idx.len(),
            wsum,
            mean,
            std,
            var,
            skew,
            kurtosis,
            median,
            mad,
            iqr,
            min: y[idx[0]],
            max: y[*idx.last().unwrap()],
            prob: p_clamped,
            odds,
            log_odds,
            majority_class,
            entropy,
            gini,
            zero_fraction,
            dispersion,
            digest,
        }
    }

    /// Quantile estimate from the leaf's t-digest (q in 0..=1).
    pub fn quantile(&self, q: f64) -> Option<f64> {
        self.digest.estimate_quantile(q)
    }

    /// Class probability P(Y=1) for binary targets (clamped to [0, 1]).
    pub fn prob(&self) -> f64 {
        self.prob
    }

    /// Odds ratio p / (1 - p), with epsilon smoothing to prevent division by zero.
    pub fn odds(&self) -> f64 {
        self.odds
    }

    /// Log-odds (logit) ln(p / (1 - p)).
    pub fn log_odds(&self) -> f64 {
        self.log_odds
    }

    /// Majority class label (1 if prob >= 0.5, else 0).
    pub fn majority_class(&self) -> usize {
        self.majority_class
    }

    /// Moments for split-candidate fits, without sorting targets or building
    /// a digest. The stored empty digest is never exposed as a final leaf.
    pub(crate) fn from_rows(y: &[f64], w: &[f64], rows: &[usize]) -> Self {
        let frame = FrameStats::from_ty(y, w, rows);
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &r in rows {
            if w[r] > 0.0 {
                min = min.min(y[r]);
                max = max.max(y[r]);
            }
        }
        let var = if frame.wsum > 0.0 {
            frame.sse / frame.wsum
        } else {
            0.0
        };
        let p_clamped = frame.mean.clamp(0.0, 1.0);
        let p_smooth = frame.mean.clamp(1e-6, 1.0 - 1e-6);
        let odds = p_smooth / (1.0 - p_smooth);
        Self {
            n: frame.n,
            wsum: frame.wsum,
            mean: frame.mean,
            std: var.sqrt(),
            var,
            skew: 0.0,
            kurtosis: 0.0,
            median: frame.mean,
            mad: 0.0,
            iqr: 0.0,
            min,
            max,
            prob: p_clamped,
            odds,
            log_odds: odds.ln(),
            majority_class: if frame.mean >= 0.5 { 1 } else { 0 },
            entropy: 0.0,
            gini: 2.0 * p_clamped * (1.0 - p_clamped),
            zero_fraction: 0.0,
            dispersion: if frame.mean.abs() > 1e-9 {
                var / frame.mean.abs()
            } else {
                0.0
            },
            digest: TDigest::new_with_size(1),
        }
    }
}

/// Single coefficient statistics matching R summary(lm) and statsmodels.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CoeffStats {
    pub col_idx: Option<usize>,
    #[serde(with = "crate::persistence::float")]
    pub estimate: f64,
    #[serde(with = "crate::persistence::float")]
    pub std_err: f64,
    #[serde(with = "crate::persistence::float")]
    pub t_value: f64,
    #[serde(with = "crate::persistence::float")]
    pub p_value: f64,
}

/// Strip trailing whitespace from every line (keeps the final newline).
fn trim_line_ends(text: &str) -> String {
    text.lines().map(|l| format!("{}\n", l.trim_end())).collect()
}

fn default_true() -> bool {
    true
}

/// Goodness-of-fit and hypothesis testing summary for a leaf regression model.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RegressionSummary {
    pub n: usize,
    pub df_residuals: usize,
    #[serde(with = "crate::persistence::float")]
    pub r_squared: f64,
    #[serde(with = "crate::persistence::float")]
    pub adj_r_squared: f64,
    #[serde(with = "crate::persistence::float")]
    pub sigma: f64,
    #[serde(with = "crate::persistence::float")]
    pub f_statistic: f64,
    #[serde(with = "crate::persistence::float")]
    pub f_p_value: f64,
    pub coefficients: Vec<CoeffStats>,
    #[serde(default = "default_true")]
    pub is_gaussian: bool,
    #[serde(default, with = "crate::persistence::float")]
    pub null_deviance: f64,
    #[serde(default, with = "crate::persistence::float")]
    pub residual_deviance: f64,
    #[serde(default, with = "crate::persistence::float")]
    pub dispersion: f64,
    #[serde(default = "default_true")]
    pub use_t: bool,
    /// `tr(H)` of a ridge fit, or nonzero slopes + 1 of an l1 fit; `None` when unpenalized.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "crate::persistence::float")]
    pub effective_df: Option<f64>,
    /// "ridge", "lasso" or "elastic_net" for penalized Gaussian leaves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub penalty: Option<String>,
    /// Nonzero slope count (l1 penalties only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_nonzero: Option<usize>,
}

impl RegressionSummary {
    /// Format as standard R summary(lm) / summary(glm) / Python statsmodels table.
    pub fn to_r_format(&self, title: &str, col_names: &[String]) -> String {
        let mut out = String::new();
        out.push_str("======================================================================\n");
        out.push_str(&format!("{}\n", title));
        out.push_str("----------------------------------------------------------------------\n");
        if self.is_gaussian {
            out.push_str(&format!(
                "Residual standard error: {:.4} on {} degrees of freedom\n",
                self.sigma, self.df_residuals
            ));
            out.push_str(&format!(
                "Multiple R-squared:  {:.4},  Adjusted R-squared:  {:.4}\n",
                self.r_squared, self.adj_r_squared
            ));
            let f_p_str = if self.f_p_value < 2.2e-16 {
                "< 2.2e-16".to_string()
            } else {
                format!("{:.4e}", self.f_p_value)
            };
            let p_df = self.coefficients.len().saturating_sub(1).max(1);
            out.push_str(&format!(
                "F-statistic: {:.2} on {} and {} DF,  p-value: {}\n\n",
                self.f_statistic, p_df, self.df_residuals, f_p_str
            ));
        } else {
            out.push_str(&format!(
                "Dispersion parameter: {:.4}\n",
                self.dispersion
            ));
            out.push_str(&format!(
                "Null deviance:     {:.4}  on {}  degrees of freedom\n",
                self.null_deviance,
                self.n.saturating_sub(1)
            ));
            out.push_str(&format!(
                "Residual deviance: {:.4}  on {}  degrees of freedom\n\n",
                self.residual_deviance, self.df_residuals
            ));
        }
        out.push_str("Coefficients:\n");
        let (stat_col, p_col) = if self.use_t {
            ("t value", "Pr(>|t|)")
        } else {
            ("z value", "Pr(>|z|)")
        };
        out.push_str(&format!(
            "{:<18} {:>12} {:>12} {:>10} {:>12} \n",
            "", "Estimate", "Std. Error", stat_col, p_col
        ));

        for c in &self.coefficients {
            let name = match c.col_idx {
                None => "(Intercept)".to_string(),
                Some(idx) => col_names
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| format!("x{}", idx)),
            };
            let p_str = if c.p_value < 2e-16 {
                "< 2e-16".to_string()
            } else if c.p_value < 0.001 {
                format!("{:.3e}", c.p_value)
            } else {
                format!("{:.4}", c.p_value)
            };
            let stars = if c.p_value < 0.001 {
                "***"
            } else if c.p_value < 0.01 {
                "**"
            } else if c.p_value < 0.05 {
                "*"
            } else if c.p_value < 0.10 {
                "."
            } else {
                " "
            };
            out.push_str(&format!(
                "{:<18} {:>12.4} {:>12.4} {:>10.2} {:>12} {:<3}\n",
                name, c.estimate, c.std_err, c.t_value, p_str, stars
            ));
        }
        out.push_str("---\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1\n");
        out.push_str("======================================================================\n");
        trim_line_ends(&out)
    }

    /// Format a penalized Gaussian leaf: ridge gets t/p from the ridge covariance,
    /// l1 penalties print estimates and the active set only. `None` when unpenalized.
    pub fn to_penalized_format(&self, title: &str, col_names: &[String]) -> Option<String> {
        let (penalty, df_eff) = (self.penalty.as_deref()?, self.effective_df?);
        let bar = "======================================================================\n";
        let mut out = format!("{bar}{title}\n----------------------------------------------------------------------\n");
        let ridge = penalty == "ridge";
        out.push_str(&format!(
            "Residual standard error: {:.4} on {:.2} effective degrees of freedom\n",
            self.sigma,
            self.n as f64 - df_eff
        ));
        out.push_str(&format!(
            "Multiple R-squared:  {:.4},  Adjusted R-squared:  {:.4}\n",
            self.r_squared, self.adj_r_squared
        ));
        if ridge {
            out.push_str(&format!("Effective df: {df_eff:.4}\n\n"));
        } else {
            let k = self.n_nonzero.unwrap_or(0);
            out.push_str(&format!(
                "Nonzero coefficients: {k} of {} (adjusted R-squared uses df = {k} + intercept)\n\n",
                self.coefficients.len().saturating_sub(1)
            ));
        }
        out.push_str("Coefficients:\n");
        if ridge {
            out.push_str(&format!("{:<18} {:>12} {:>12} {:>10} {:>12} \n", "", "Estimate", "Std. Error", "t value", "Pr(>|t|)"));
        } else {
            out.push_str(&format!("{:<18} {:>12}\n", "", "Estimate"));
        }
        for c in &self.coefficients {
            let name = match c.col_idx {
                None => "(Intercept)".to_string(),
                Some(idx) => col_names.get(idx).cloned().unwrap_or_else(|| format!("x{}", idx)),
            };
            if !ridge {
                out.push_str(&format!("{:<18} {:>12.4}\n", name, c.estimate));
                continue;
            }
            let p_str = if c.p_value < 2e-16 {
                "< 2e-16".to_string()
            } else if c.p_value < 0.001 {
                format!("{:.3e}", c.p_value)
            } else {
                format!("{:.4}", c.p_value)
            };
            let stars = match c.p_value {
                p if p < 0.001 => "***",
                p if p < 0.01 => "**",
                p if p < 0.05 => "*",
                p if p < 0.10 => ".",
                _ => " ",
            };
            out.push_str(&format!(
                "{:<18} {:>12.4} {:>12.4} {:>10.2} {:>12} {:<3}\n",
                name, c.estimate, c.std_err, c.t_value, p_str, stars
            ));
        }
        if ridge {
            out.push_str("---\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1\n");
            out.push_str("Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).\n");
        } else {
            out.push_str("\np-values not reported: naive inference is invalid after l1 selection.\n");
        }
        out.push_str(bar);
        Some(trim_line_ends(&out))
    }
}

/// Fit diagnostics and uncertainty method metadata for quantile regression leaves.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct QuantileFitSummary {
    #[serde(with = "crate::persistence::float")]
    pub tau: f64,
    #[serde(with = "crate::persistence::float")]
    pub pinball_loss: f64,
    #[serde(with = "crate::persistence::float")]
    pub null_pinball_loss: f64,
    #[serde(with = "crate::persistence::float")]
    pub pseudo_r1: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_method: Option<String>,
}

/// Fit diagnostics and robust scale metadata for Huber regression leaves.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HuberFitSummary {
    #[serde(with = "crate::persistence::float")]
    pub delta: f64,
    #[serde(with = "crate::persistence::float")]
    pub scale: f64,
    #[serde(with = "crate::persistence::float")]
    pub huber_loss: f64,
    pub n_iter: usize,
    pub converged: bool,
}

/// Extra shape parameter of a count or bounded-response leaf: negative
/// binomial `alpha` (`V = mu + alpha mu^2`) or beta `phi` (`V = mu (1 - mu) / (1 + phi)`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DispersionFitSummary {
    #[serde(with = "crate::persistence::float")]
    pub value: f64,
    /// False when the caller fixed it with `nb_alpha` or `beta_phi`.
    pub estimated: bool,
    /// The estimate stopped at a limit of its search range.
    pub at_bound: bool,
    /// Negative binomial only: one-sided p-value of Poisson against overdispersion.
    #[serde(default, with = "crate::persistence::float")]
    pub poisson_p_value: Option<f64>,
}

/// Fitted link-scale linear predictor:
/// `intercept + Σ coef·x + Σ na_coef·1{missing}`. Gaussian uses the identity
/// link. Missing predictors contribute nothing to value terms and have their
/// own indicator term — missingness is an effect, never a lost row.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LinearModel {
    pub cols: Vec<usize>,
    #[serde(with = "crate::persistence::float")]
    pub coef: Vec<f64>,
    #[serde(with = "crate::persistence::float")]
    pub na_coef: Vec<f64>,
    #[serde(with = "crate::persistence::float")]
    pub feature_means: Vec<Option<f64>>,
    #[serde(with = "crate::persistence::float")]
    pub intercept: f64,
    pub summary: Option<RegressionSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantile_info: Option<QuantileFitSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<crate::node_stats::LinearFitDiagnostics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub huber_info: Option<HuberFitSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispersion_info: Option<DispersionFitSummary>,
}

/// Solver termination data. The gap is the final absolute objective change, not an optimality bound.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LinearFitDiagnostics {
    pub converged: bool,
    pub iterations: usize,
    pub final_objective_gap: Option<f64>,
    pub stop_reason: String,
}

impl From<crate::solver::Convergence> for LinearFitDiagnostics {
    fn from(status: crate::solver::Convergence) -> Self {
        Self {
            converged: status.converged(),
            iterations: status.iterations,
            final_objective_gap: status.final_objective_gap,
            stop_reason: status.reason.as_str().into(),
        }
    }
}

/// Secondary linear model fitted on the rows dropped from the primary fit,
/// using only columns observed in all of them.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NaFallback {
    pub model: LinearModel,
    pub n: usize,
}

impl LinearModel {
    pub fn new(cols: Vec<usize>, coef: Vec<f64>, na_coef: Vec<f64>, intercept: f64) -> Self {
        Self {
            cols,
            coef,
            na_coef,
            feature_means: Vec::new(),
            intercept,
            summary: None,
            quantile_info: None,
            convergence: None,
            huber_info: None,
            dispersion_info: None,
        }
    }

    pub fn new_with_means(
        cols: Vec<usize>,
        coef: Vec<f64>,
        na_coef: Vec<f64>,
        feature_means: Vec<Option<f64>>,
        intercept: f64,
    ) -> Self {
        Self {
            cols,
            coef,
            na_coef,
            feature_means,
            intercept,
            summary: None,
            quantile_info: None,
            convergence: None,
            huber_info: None,
            dispersion_info: None,
        }
    }

    /// Predict for one row (`None` = missing). Always returns a value; a row
    /// shorter than the fit-time width treats absent cells as missing (an NA
    /// never blocks a prediction, and never panics).
    pub fn predict(&self, x: &[Option<f64>]) -> f64 {
        let mut y = self.intercept;
        for (k, &j) in self.cols.iter().enumerate() {
            match x.get(j).copied().flatten() {
                Some(v) => y += self.coef[k] * v,
                None => {
                    if let Some(Some(mean_val)) = self.feature_means.get(k) {
                        y += self.coef[k] * mean_val;
                    } else {
                        y += self.na_coef.get(k).copied().unwrap_or(0.0);
                    }
                }
            }
        }
        y
    }
}

/// Summary statistics for non-parametric survival curves (Nelson-Aalen / Kaplan-Meier)
/// and competing risks Cumulative Incidence Functions (Aalen-Johansen CIF).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SurvivalStats {
    #[serde(with = "crate::persistence::float")]
    pub times: Vec<f64>,
    #[serde(with = "crate::persistence::float")]
    pub cum_hazard: Vec<f64>,
    #[serde(with = "crate::persistence::float")]
    pub survival: Vec<f64>,
    #[serde(with = "crate::persistence::float")]
    pub median_time: f64,
    pub causes: Vec<usize>,
    #[serde(with = "crate::persistence::float")]
    pub cif: Vec<Vec<f64>>,
    pub event_counts: Vec<usize>,
    #[serde(default, with = "crate::persistence::float")]
    pub at_risk: Vec<f64>,
    #[serde(default, with = "crate::persistence::float")]
    pub events_at_time: Vec<f64>,
    #[serde(default, with = "crate::persistence::float")]
    pub survival_se: Vec<f64>,
    #[serde(default)]
    pub median_reached: bool,
}

/// `p = (n * p + m * share) / (n + m)` on a leaf's class probabilities.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClassSmooth {
    /// Training weight in the leaf.
    #[serde(with = "crate::persistence::float")]
    pub n: f64,
    #[serde(with = "crate::persistence::float")]
    pub m: f64,
    /// Class shares of all training rows of the tree.
    #[serde(with = "crate::persistence::float")]
    pub shares: Vec<f64>,
}

impl ClassSmooth {
    pub(crate) fn apply(&self, probs: &[f64]) -> Vec<f64> {
        if probs.len() != self.shares.len() {
            return probs.to_vec();
        }
        probs
            .iter()
            .zip(&self.shares)
            .map(|(p, share)| (self.n * p + self.m * share) / (self.n + self.m))
            .collect()
    }
}

/// Fitted class frequencies and optional multinomial logit models (class 0 reference) for a softmax leaf.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SoftmaxModel {
    pub n_classes: usize,
    #[serde(with = "crate::persistence::float")]
    pub probs: Vec<f64>,
    pub linear_models: Option<Vec<LinearModel>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<LinearFitDiagnostics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
}

/// Fitted heteroscedastic location-scale parameters for a leaf.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HeteroscedasticModel {
    #[serde(with = "crate::persistence::float")]
    pub scale: f64,
    pub scale_linear: Option<LinearModel>,
}

/// Fitted causal / treatment effect parameters for a leaf.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CausalStats {
    /// Estimated Conditional Average Treatment Effect (CATE): `mean_treated - mean_control`.
    #[serde(with = "crate::persistence::float")]
    pub tau: f64,
    #[serde(with = "crate::persistence::float")]
    pub mean_treated: f64,
    #[serde(with = "crate::persistence::float")]
    pub mean_control: f64,
    pub n_treated: usize,
    pub n_control: usize,
    #[serde(with = "crate::persistence::float")]
    pub w_treated: f64,
    #[serde(with = "crate::persistence::float")]
    pub w_control: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau_linear: Option<LinearModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau_se: Option<f64>,
    /// Welch degrees of freedom of `tau_se`.
    #[serde(default, with = "crate::persistence::float", skip_serializing_if = "Option::is_none")]
    pub tau_df: Option<f64>,
    /// Estimated on rows that did not choose the splits: an interval is valid.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub honest: bool,
    /// An arm has fewer than the default events or non-events (0/1 outcome).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub few_events: bool,
}

impl CausalStats {
    /// 95% interval of the leaf's average effect; only for honest leaves.
    pub fn interval(&self) -> Option<(f64, f64)> {
        let half = self.tau_se? * crate::uplift::t95(self.tau_df?);
        self.honest.then_some((self.tau - half, self.tau + half))
    }
}

/// Parametric distribution for Accelerated Failure Time (AFT) models.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum AftDist {
    #[default]
    Weibull,
    LogNormal,
    LogLogistic,
}

/// Fitted parametric Accelerated Failure Time (AFT) model for a leaf.
/// Models ln(T) = intercept + sum(coef_j * x_j) + scale * epsilon.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AftModel {
    pub dist: AftDist,
    #[serde(with = "crate::persistence::float")]
    pub intercept: f64,
    #[serde(with = "crate::persistence::float")]
    pub coef: Vec<f64>,
    pub cols: Vec<usize>,
    #[serde(with = "crate::persistence::float")]
    pub scale: f64,
    /// Fitted by censored maximum likelihood. False for models saved before
    /// v0.4.23, which keep their old predictions.
    #[serde(default)]
    pub censored_fit: bool,
}

impl AftModel {
    /// Whether `x` holds a value for every column of the model. A row that does
    /// not gets the leaf's own survival curve: nothing is filled in.
    pub fn observes(&self, x: &[f64]) -> bool {
        !self.censored_fit || self.cols.iter().all(|&c| x.get(c).is_some_and(|v| !v.is_nan()))
    }

    pub fn linear_predictor(&self, x: &[f64]) -> f64 {
        let mut eta = self.intercept;
        for (k, &col) in self.cols.iter().enumerate() {
            if col < x.len() && !x[col].is_nan() {
                eta += self.coef[k] * x[col];
            }
        }
        eta
    }

    pub fn predict_survival(&self, x: &[f64], t: f64) -> f64 {
        if t <= 0.0 {
            return 1.0;
        }
        let eta = self.linear_predictor(x);
        let sigma = self.scale.max(1e-4);
        let z = (t.ln() - eta) / sigma;
        match self.dist {
            AftDist::Weibull => (-z.exp()).exp().clamp(0.0, 1.0),
            AftDist::LogNormal => (1.0 - std_norm_cdf(z)).clamp(0.0, 1.0),
            AftDist::LogLogistic => (1.0 / (1.0 + z.exp())).clamp(0.0, 1.0),
        }
    }

    pub fn predict_cumulative_hazard(&self, x: &[f64], t: f64) -> f64 {
        if self.censored_fit {
            if t <= 0.0 {
                return 0.0;
            }
            let z = (t.ln() - self.linear_predictor(x)) / self.scale;
            return match self.dist {
                AftDist::Weibull => z.exp(),
                AftDist::LogNormal => -crate::aft::normal_log_survival(z),
                AftDist::LogLogistic => crate::aft::softplus(z),
            };
        }
        let s = self.predict_survival(x, t).max(1e-15);
        -s.ln()
    }

    pub fn predict_median(&self, x: &[f64]) -> f64 {
        let eta = self.linear_predictor(x);
        let sigma = self.scale.max(1e-4);
        match self.dist {
            AftDist::Weibull => {
                let z = (2.0f64.ln()).ln();
                (eta + sigma * z).exp()
            }
            AftDist::LogNormal => eta.exp(),
            AftDist::LogLogistic => eta.exp(),
        }
    }
}

/// Fitted mixture cure rate model for a leaf.
/// Models S(t | x) = cure_rate + (1 - cure_rate) * S_uncured(t | x).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CureModel {
    #[serde(with = "crate::persistence::float")]
    pub cure_rate: f64,
    pub aft: Option<AftModel>,
    pub survival: Option<SurvivalStats>,
}

impl CureModel {
    pub fn predict_survival(&self, x: &[f64], t: f64) -> f64 {
        let pi = self.cure_rate.clamp(0.0, 1.0);
        let s_u = if let Some(aft) = &self.aft {
            aft.predict_survival(x, t)
        } else if let Some(surv) = &self.survival {
            if surv.times.is_empty() {
                1.0
            } else {
                match surv.times.binary_search_by(|v| v.partial_cmp(&t).unwrap()) {
                    Ok(idx) => surv.survival[idx],
                    Err(0) => 1.0,
                    Err(idx) => surv.survival[idx - 1],
                }
            }
        } else {
            1.0
        };
        (pi + (1.0 - pi) * s_u).clamp(0.0, 1.0)
    }

    pub fn predict_cumulative_hazard(&self, x: &[f64], t: f64) -> f64 {
        let s = self.predict_survival(x, t).max(1e-15);
        -s.ln()
    }
}

/// Fitted Royston-Parmar restricted cubic spline model for a leaf.
/// Models ln(Lambda(t | x)) = s(ln t; gamma) + beta^T x.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SplineSurvivalModel {
    #[serde(with = "crate::persistence::float")]
    pub knots: Vec<f64>,
    #[serde(with = "crate::persistence::float")]
    pub gamma: Vec<f64>,
    #[serde(with = "crate::persistence::float")]
    pub coef: Vec<f64>,
    pub cols: Vec<usize>,
}

impl SplineSurvivalModel {
    pub fn predict_survival(&self, x: &[f64], t: f64) -> f64 {
        if t <= 0.0 {
            return 1.0;
        }
        let ln_t = t.ln();
        let mut s_val = self.gamma.first().copied().unwrap_or(0.0);
        if self.gamma.len() > 1 {
            s_val += self.gamma[1] * ln_t;
        }
        if self.knots.len() >= 3 && self.gamma.len() >= 3 {
            let k_min = self.knots[0];
            let k_max = *self.knots.last().unwrap();
            for j in 1..(self.knots.len() - 1) {
                if j + 1 < self.gamma.len() {
                    let kj = self.knots[j];
                    let lam = (k_max - kj) / (k_max - k_min);
                    let term1 = (ln_t - kj).max(0.0).powi(3);
                    let term2 = lam * (ln_t - k_min).max(0.0).powi(3);
                    let term3 = (1.0 - lam) * (ln_t - k_max).max(0.0).powi(3);
                    let basis = term1 - term2 - term3;
                    s_val += self.gamma[j + 1] * basis;
                }
            }
        }
        let mut cov_val = 0.0;
        for (k, &col) in self.cols.iter().enumerate() {
            if col < x.len() && !x[col].is_nan() && k < self.coef.len() {
                cov_val += self.coef[k] * x[col];
            }
        }
        let ln_cum_hazard = (s_val + cov_val).clamp(-30.0, 30.0);
        let cum_hazard = ln_cum_hazard.exp();
        (-cum_hazard).exp().clamp(0.0, 1.0)
    }

    pub fn predict_cumulative_hazard(&self, x: &[f64], t: f64) -> f64 {
        let s = self.predict_survival(x, t).max(1e-15);
        -s.ln()
    }
}

pub(crate) fn most_probable(probs: &[f64]) -> f64 {
    probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0.0, |(c, _)| c as f64)
}

/// Leaf payload: distribution stats always; a linear model for model-tree
/// leaves (`None` for mean/CART leaves).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LeafModel {
    pub family: LeafFamily,
    pub stats: LeafStats,
    pub linear: Option<LinearModel>,
    /// Fitted response-scale constant (robust Gaussian locations or exact
    /// boundary family means). `None` = the weighted response mean.
    #[serde(with = "crate::persistence::float")]
    pub center: Option<f64>,
    pub softmax: Option<SoftmaxModel>,
    pub survival: Option<SurvivalStats>,
    pub heteroscedastic: Option<HeteroscedasticModel>,
    pub causal: Option<CausalStats>,
    pub aft: Option<AftModel>,
    pub cure: Option<CureModel>,
    pub spline: Option<SplineSurvivalModel>,
    pub mars: Option<crate::mars::MarsModel>,
    pub mars_cols: Option<Vec<usize>>,
    pub knn: Option<crate::knn::LeafKnnModel>,
    pub knn_cols: Option<Vec<usize>>,
    #[serde(with = "crate::persistence::float")]
    pub vector_mean: Option<Vec<f64>>,
    /// Solver actually used, or why requested solver did not apply.
    #[serde(default)]
    pub solver_used: crate::leaf::LeafSolverDiagnostic,
    /// Optimization problem declared by this leaf.
    #[serde(default)]
    pub leaf_problem_type: crate::leaf::LeafProblemType,
    /// DropFallback secondary model for rows the primary model cannot score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub na_fallback: Option<NaFallback>,
    /// Missing-value warnings raised while fitting this leaf.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub na_notes: Vec<crate::leaf::LeafNaNote>,
    /// Training range of each column the leaf model reads (empty in older snapshots).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub col_ranges: Vec<crate::extrapolation::ColRange>,
    /// Classical classifier payload; `stats` and `softmax` keep the class frequencies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classifier: Option<Box<crate::leaf_classical::ClassifierModel>>,
    /// Categorical term tables of this leaf; absent for numeric leaves and in
    /// older snapshots, which keep reading level codes as numbers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<Box<crate::leaf_encoding::LeafCatEncoding>>,
    /// Why a leaf that asked for a model predicts a constant instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constant_reason: Option<ConstantReason>,
    /// Smoothing of the reported class probabilities; absent when it is off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_smooth: Option<ClassSmooth>,
}

/// Why a model leaf could not be trained.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ConstantReason {
    OneValue,
    TooFewRows { rows: usize, terms: usize },
    NoColumn,
    SolverFailed(String),
    /// A classifier leaf's own words.
    Other(String),
}

impl ConstantReason {
    /// For one leaf: "28 rows for 51 terms".
    pub fn text(&self) -> String {
        match self {
            Self::OneValue => "every training row has the same target value".into(),
            Self::TooFewRows { rows, terms } => format!("{rows} rows for {terms} terms"),
            Self::NoColumn => "no usable column".into(),
            Self::SolverFailed(why) => format!("the solver failed: {why}"),
            Self::Other(why) => why.clone(),
        }
    }

    /// For a count of leaves: "4 have one target value".
    pub(crate) fn group(&self) -> String {
        match self {
            Self::OneValue => "have one target value".into(),
            Self::TooFewRows { .. } => "have too few rows".into(),
            Self::NoColumn => "have no usable column".into(),
            Self::SolverFailed(_) => "had a solver failure".into(),
            Self::Other(why) => format!("report \"{why}\""),
        }
    }
}

impl LeafModel {
    /// The leaf's own record, or a classifier or softmax leaf's fallback.
    pub fn constant_reason(&self) -> Option<ConstantReason> {
        self.constant_reason.clone().or_else(|| {
            self.classifier
                .as_ref()
                .filter(|c| matches!(c.fit, crate::leaf_classical::ClassifierFit::Frequencies))
                .and_then(|c| c.fallback_reason.clone())
                .or_else(|| {
                    self.softmax.as_ref().filter(|s| s.linear_models.is_none()).and_then(|s| s.fallback_reason.clone())
                })
                .map(ConstantReason::Other)
        })
    }

    pub fn linear_convergence(&self) -> Option<LinearFitDiagnostics> {
        if let crate::leaf::LeafSolverDiagnostic::Failed { reason, .. } = &self.solver_used {
            return Some(LinearFitDiagnostics {
                converged: false,
                iterations: 0,
                final_objective_gap: None,
                stop_reason: reason.clone(),
            });
        }
        if let Some(model) = &self.linear {
            return model.convergence.clone();
        }
        let sm = self.softmax.as_ref()?;
        if let Some(status) = &sm.convergence {
            return Some(status.clone());
        }
        let models = sm.linear_models.as_ref()?;
        let fits: Option<Vec<_>> = models.iter().map(|m| m.convergence.as_ref()).collect();
        let fits = fits?;
        if fits.is_empty() { return None; }
        let converged = fits.iter().all(|s| s.converged);
        let gaps: Option<Vec<_>> = fits.iter().map(|s| s.final_objective_gap).collect();
        Some(LinearFitDiagnostics {
            converged,
            iterations: fits.iter().map(|s| s.iterations).sum(),
            final_objective_gap: gaps.map(|g| g.iter().sum()),
            stop_reason: if converged { "tolerance" } else { "class_fit_incomplete" }.into(),
        })
    }

    pub fn convergence_text(&self) -> String {
        match self.linear_convergence() {
            Some(s) => format!("converged={} iterations={} final_objective_gap={} stop_reason={}",
                s.converged, s.iterations,
                s.final_objective_gap.map(|v| format!("{v:.12e}")).unwrap_or_else(|| "unavailable".into()),
                s.stop_reason),
            None => format!("converged=unavailable iterations=unavailable final_objective_gap=unavailable stop_reason={:?}", self.solver_used),
        }
    }

    /// Linear model that scores a row: the primary model when it handles the
    /// row's missing pattern (complete row, or indicator/impute terms), else
    /// the secondary model when every column it uses is observed, else `None`
    /// (the caller falls back to the leaf mean).
    /// `get` reads the row of [`LeafModel::design_row`].
    pub fn route_linear(&self, get: impl Fn(usize) -> Option<f64>) -> Option<&LinearModel> {
        let m = self.linear.as_ref()?;
        if self.scorable(m, &get) && (m.cols.iter().all(|&j| get(j).is_some()) || !m.na_coef.is_empty() || !m.feature_means.is_empty()) {
            return Some(m);
        }
        self.na_fallback
            .as_ref()
            .filter(|f| f.model.cols.iter().all(|&j| get(j).is_some()))
            .map(|f| &f.model)
    }

    /// A level without term values (unseen or absent in this leaf) has no
    /// indicator to fill in: only imputation, when opted into, can score it.
    fn scorable(&self, model: &LinearModel, get: &impl Fn(usize) -> Option<f64>) -> bool {
        self.encoding.as_ref().is_none_or(|e| {
            !model.feature_means.is_empty() || model.cols.iter().all(|&j| j < e.width || get(j).is_some())
        })
    }

    /// The row the leaf model reads: the data row, plus the term columns of an
    /// encoded leaf.
    pub fn design_row<'a>(&self, x: &'a [Option<f64>]) -> std::borrow::Cow<'a, [Option<f64>]> {
        match &self.encoding {
            Some(e) => e.expand(|c| x.get(c).copied().flatten()).into(),
            None => x.into(),
        }
    }

    /// Hierarchical shrinkage of leaf coefficients toward an ancestor/parent leaf model:
    /// beta_shrunk = beta_parent + (N_t / (N_t + lambda)) * (beta_leaf - beta_parent)
    pub fn shrink_toward(&mut self, parent: &LeafModel, lambda: f64, n_samples: f64) {
        if lambda <= 0.0 || n_samples <= 0.0 {
            return;
        }
        let gamma = n_samples / (n_samples + lambda);

        // 1. Shrink LinearModel if present
        let encoding = self.encoding.clone();
        let theirs = parent.encoding.as_deref();
        if let Some(lm) = &mut self.linear {
            if let Some(plm) = &parent.linear {
                let plm = match &encoding {
                    Some(e) => e.translate(plm, lm, theirs),
                    None => plm.clone(),
                };
                lm.intercept = plm.intercept + gamma * (lm.intercept - plm.intercept);
                for (k, &col) in lm.cols.iter().enumerate() {
                    let p_coef = plm
                        .cols
                        .iter()
                        .position(|&pc| pc == col)
                        .map(|idx| plm.coef[idx])
                        .unwrap_or(0.0);
                    lm.coef[k] = p_coef + gamma * (lm.coef[k] - p_coef);
                    if k < lm.na_coef.len() {
                        let p_na = plm
                            .cols
                            .iter()
                            .position(|&pc| pc == col)
                            .and_then(|idx| plm.na_coef.get(idx))
                            .copied()
                            .unwrap_or(0.0);
                        lm.na_coef[k] = p_na + gamma * (lm.na_coef[k] - p_na);
                    }
                }
            } else {
                let p_mean = parent.center.unwrap_or(parent.stats.mean);
                lm.intercept = p_mean + gamma * (lm.intercept - p_mean);
                for c in &mut lm.coef {
                    *c *= gamma;
                }
                for c in &mut lm.na_coef {
                    *c *= gamma;
                }
            }
        }

        // 2. Shrink response-scale center / mean
        let p_center = parent.center.unwrap_or(parent.stats.mean);
        let cur_center = self.center.unwrap_or(self.stats.mean);
        let shrunk_center = p_center + gamma * (cur_center - p_center);
        self.center = Some(shrunk_center);

        // 3. Shrink SoftmaxModel if present
        if let (Some(sm), Some(psm)) = (&mut self.softmax, &parent.softmax) {
            let n_c = sm.probs.len().min(psm.probs.len());
            let mut sum_p = 0.0;
            for c in 0..n_c {
                sm.probs[c] = psm.probs[c] + gamma * (sm.probs[c] - psm.probs[c]);
                sum_p += sm.probs[c];
            }
            if sum_p > 0.0 {
                for c in 0..n_c {
                    sm.probs[c] /= sum_p;
                }
            }
            if let (Some(lms), Some(plms)) = (&mut sm.linear_models, &psm.linear_models) {
                let m_len = lms.len().min(plms.len());
                for c in 0..m_len {
                    let lm = &mut lms[c];
                    let plm = match &encoding {
                        Some(e) => e.translate(&plms[c], lm, theirs),
                        None => plms[c].clone(),
                    };
                    lm.intercept = plm.intercept + gamma * (lm.intercept - plm.intercept);
                    for (k, &col) in lm.cols.iter().enumerate() {
                        let p_coef = plm
                            .cols
                            .iter()
                            .position(|&pc| pc == col)
                            .map(|idx| plm.coef[idx])
                            .unwrap_or(0.0);
                        lm.coef[k] = p_coef + gamma * (lm.coef[k] - p_coef);
                    }
                }
            }
        }
    }

    /// Linear model when present, the fitted constant otherwise (weighted
    /// mean for `LeafKind::Mean`).
    /// Response of a classifier leaf: P(class 1) for two-class (binomial)
    /// trees, the most probable class index otherwise.
    fn classify(&self, value: impl Fn(usize) -> Option<f64>) -> Option<f64> {
        let probs = self.classifier.as_ref()?.proba(value);
        Some(match self.family {
            LeafFamily::Softmax => (1..probs.len()).fold(0, |best, c| if probs[c] > probs[best] { c } else { best }) as f64,
            _ => probs[1],
        })
    }

    pub fn predict(&self, x: &[Option<f64>]) -> f64 {
        if let Some(median) = self.aft_median(x) {
            return median;
        }
        self.predict_design(&self.design_row(x))
    }

    /// The AFT model's median for a row it can score.
    fn aft_median(&self, x: &[Option<f64>]) -> Option<f64> {
        let aft = self.aft.as_ref().filter(|a| a.censored_fit)?;
        let x = self.survival_x(x).filter(|x| aft.observes(x))?;
        Some(aft.predict_median(&x))
    }

    fn predict_design(&self, x: &[Option<f64>]) -> f64 {
        // The predicted class is the most probable one as reported.
        if self.class_smooth.is_some() {
            return most_probable(&self.proba_design(x));
        }
        if let Some(response) = self.classify(|c| x.get(c).copied().flatten()) {
            return response;
        }
        if let (Some(knn), Some(_chosen)) = (&self.knn, &self.knn_cols) {
            return knn.predict(x, self.family);
        }
        if let (Some(mars), Some(chosen)) = (&self.mars, &self.mars_cols) {
            // A missing basis column is never filled in: the leaf mean scores the row.
            let Some(row_f64) = chosen
                .iter()
                .map(|&c| x.get(c).and_then(|&v| v))
                .collect::<Option<Vec<f64>>>()
            else {
                return self.center.unwrap_or(self.stats.mean);
            };
            return mars.predict_row(&row_f64);
        }
        match self.family {
            LeafFamily::Softmax => {
                if self.softmax.is_some() {
                    let probs = self.proba_design(x);
                    probs
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(c, _)| c as f64)
                        .unwrap_or(0.0)
                } else {
                    self.center.unwrap_or(self.stats.mean)
                }
            }
            LeafFamily::Survival => {
                if let Some(surv) = &self.survival {
                    surv.median_time
                } else {
                    self.center.unwrap_or(self.stats.mean)
                }
            }
            _ => match &self.linear {
                Some(_) => match self.route_linear(|j| x.get(j).copied().flatten()) {
                    Some(m) => self.family.inverse_link(m.predict(x)),
                    None => self.center.unwrap_or(self.stats.mean),
                },
                None => self.center.unwrap_or(self.stats.mean),
            },
        }
    }

    /// Conditional Average Treatment Effect (CATE) / uplift prediction at this leaf.
    pub fn predict_uplift(&self) -> f64 {
        self.causal.as_ref().map(|c| c.tau).unwrap_or(0.0)
    }

    pub fn predict_uplift_row(&self, row: &[Option<f64>]) -> f64 {
        if let Some(c) = &self.causal {
            let one_arm = self.encoding.as_ref().is_some_and(|e| e.one_arm(row));
            let row = self.design_row(row);
            if let Some(lm) = c.tau_linear.as_ref().filter(|m| !one_arm && self.scorable(m, &|j| row.get(j).copied().flatten())) {
                let has_na = lm
                    .cols
                    .iter()
                    .any(|&col| row.get(col).copied().flatten().is_none());
                if has_na && lm.na_coef.is_empty() && lm.feature_means.is_empty() {
                    return c.tau;
                }
                let mut val = lm.intercept;
                for (k, &col) in lm.cols.iter().enumerate() {
                    if let Some(v) = row.get(col).and_then(|x| *x) {
                        val += lm.coef[k] * v;
                    } else if let Some(Some(m)) = lm.feature_means.get(k) {
                        val += lm.coef[k] * m;
                    }
                    if k < lm.na_coef.len() && row.get(col).and_then(|x| *x).is_none() {
                        val += lm.na_coef[k];
                    }
                }
                if val.is_finite() {
                    return val;
                }
            }
            return c.tau;
        }
        0.0
    }

    /// Column-major prediction for training-row scoring, without allocating
    /// or copying a row for every candidate leaf.
    pub(crate) fn predict_columns(&self, cols: &[Vec<Option<f64>>], r: usize) -> f64 {
        if self.encoding.is_some() || self.aft.is_some() {
            let row: Vec<Option<f64>> = cols.iter().map(|c| c.get(r).copied().flatten()).collect();
            return self.predict(&row);
        }
        if let Some(response) = self.classify(|c| cols[c][r]) {
            return response;
        }
        if let (Some(mars), Some(chosen)) = (&self.mars, &self.mars_cols) {
            let Some(row_f64) = chosen.iter().map(|&c| cols[c][r]).collect::<Option<Vec<f64>>>() else {
                return self.center.unwrap_or(self.stats.mean);
            };
            return mars.predict_row(&row_f64);
        }
        let Some(model) = self.route_linear(|c| cols[c][r]) else {
            return self.center.unwrap_or(self.stats.mean);
        };
        let mut eta = model.intercept;
        for (k, &c) in model.cols.iter().enumerate() {
            match cols[c][r] {
                Some(value) => eta += model.coef[k] * value,
                None => {
                    if let Some(Some(mean_val)) = model.feature_means.get(k) {
                        eta += model.coef[k] * mean_val;
                    } else {
                        eta += model.na_coef.get(k).copied().unwrap_or(0.0);
                    }
                }
            }
        }
        self.family.inverse_link(eta)
    }

    /// Predict class probabilities for classification leaves (Softmax, Binomial, Probit, Knn).
    pub fn predict_proba_row(&self, x: &[Option<f64>]) -> Vec<f64> {
        self.proba_design(&self.design_row(x))
    }

    /// The class frequencies as reported, smoothed when the leaf is.
    pub fn class_frequencies(&self) -> Option<Vec<f64>> {
        let probs = &self.softmax.as_ref()?.probs;
        Some(match &self.class_smooth {
            Some(s) => s.apply(probs),
            None => probs.clone(),
        })
    }

    /// The class a softmax leaf names: its most frequent one, as reported.
    pub(crate) fn named_class(&self) -> Option<usize> {
        let knn = || self.knn.as_ref().map(|k| k.fallback_probs.clone());
        self.class_frequencies().or_else(knn).map(|p| most_probable(&p) as usize)
    }

    pub(crate) fn smooth_classes(&mut self, n: f64, m: f64, shares: &[f64]) {
        self.class_smooth = Some(ClassSmooth { n, m, shares: shares.to_vec() });
        // Rules read the named class from `center`.
        if let Some(probs) = self.class_frequencies() {
            self.center = Some(most_probable(&probs));
        }
    }

    fn proba_design(&self, x: &[Option<f64>]) -> Vec<f64> {
        let probs = self.unsmoothed_proba(x);
        match &self.class_smooth {
            Some(s) => s.apply(&probs),
            None => probs,
        }
    }

    fn unsmoothed_proba(&self, x: &[Option<f64>]) -> Vec<f64> {
        if let Some(model) = &self.classifier {
            return model.proba(|c| x.get(c).copied().flatten());
        }
        if let Some(knn) = &self.knn {
            return knn.predict_proba(x);
        }
        match self.family {
            LeafFamily::Softmax => {
                if let Some(sm) = &self.softmax {
                    if let Some(models) = &sm.linear_models {
                        let has_na = models
                            .first()
                            .map(|m| {
                                m.cols
                                    .iter()
                                    .any(|&j| x.get(j).copied().flatten().is_none())
                            })
                            .unwrap_or(false);
                        if (has_na
                            && models
                                .first()
                                .map(|m| m.na_coef.is_empty() && m.feature_means.is_empty())
                                .unwrap_or(false))
                            || models.first().is_some_and(|m| !self.scorable(m, &|j| x.get(j).copied().flatten()))
                        {
                            sm.probs.clone()
                        } else {
                            let etas: Vec<f64> = models.iter().map(|m| m.predict(x)).collect();
                            let max_eta = etas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let exps: Vec<f64> =
                                etas.iter().map(|&eta| (eta - max_eta).exp()).collect();
                            let sum_exp: f64 = exps.iter().sum();
                            if sum_exp > 0.0 {
                                exps.iter().map(|&e| e / sum_exp).collect()
                            } else {
                                vec![1.0 / sm.n_classes as f64; sm.n_classes]
                            }
                        }
                    } else {
                        sm.probs.clone()
                    }
                } else {
                    vec![1.0]
                }
            }
            LeafFamily::Binomial | LeafFamily::Probit => {
                let p = self.predict_design(x);
                vec![1.0 - p, p]
            }
            _ => {
                let p = self.predict_design(x);
                vec![p]
            }
        }
    }

    /// Predict survival step probabilities S(t) across a given time grid.
    pub fn predict_survival_row(&self, times: &[f64]) -> Vec<f64> {
        self.predict_survival_row_with_x(times, None)
    }

    /// Covariates of a parametric survival leaf, missing as NaN; `None` when a
    /// level has no term values, so the leaf's own curve answers.
    pub(crate) fn survival_x(&self, x: &[Option<f64>]) -> Option<Vec<f64>> {
        let row = self.design_row(x);
        match &self.encoding {
            Some(e) if row[e.width..].iter().any(Option::is_none) => None,
            _ => Some(row.iter().map(|v| v.unwrap_or(f64::NAN)).collect()),
        }
    }

    pub fn predict_survival_row_with_x(&self, times: &[f64], x: Option<&[f64]>) -> Vec<f64> {
        if let Some((aft, x_row)) = self.aft.as_ref().zip(x).filter(|(a, x)| a.observes(x)) {
            return times
                .iter()
                .map(|&t| aft.predict_survival(x_row, t))
                .collect();
        }
        if let (Some(cure), Some(x_row)) = (&self.cure, x) {
            return times
                .iter()
                .map(|&t| cure.predict_survival(x_row, t))
                .collect();
        }
        if let (Some(spline), Some(x_row)) = (&self.spline, x) {
            return times
                .iter()
                .map(|&t| spline.predict_survival(x_row, t))
                .collect();
        }
        let Some(surv) = &self.survival else {
            return vec![1.0; times.len()];
        };
        times
            .iter()
            .map(|&t| {
                if surv.times.is_empty() || t < surv.times[0] {
                    1.0
                } else {
                    let idx = match surv.times.binary_search_by(|st| {
                        st.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal)
                    }) {
                        Ok(exact) => exact,
                        Err(ins) => ins.saturating_sub(1),
                    };
                    surv.survival[idx]
                }
            })
            .collect()
    }

    /// Predict cumulative hazard Lambda(t) across a given time grid.
    pub fn predict_hazard_row(&self, times: &[f64]) -> Vec<f64> {
        self.predict_hazard_row_with_x(times, None)
    }

    pub fn predict_hazard_row_with_x(&self, times: &[f64], x: Option<&[f64]>) -> Vec<f64> {
        if let Some((aft, x_row)) = self.aft.as_ref().zip(x).filter(|(a, x)| a.observes(x)) {
            return times
                .iter()
                .map(|&t| aft.predict_cumulative_hazard(x_row, t))
                .collect();
        }
        if let (Some(cure), Some(x_row)) = (&self.cure, x) {
            return times
                .iter()
                .map(|&t| cure.predict_cumulative_hazard(x_row, t))
                .collect();
        }
        if let (Some(spline), Some(x_row)) = (&self.spline, x) {
            return times
                .iter()
                .map(|&t| spline.predict_cumulative_hazard(x_row, t))
                .collect();
        }
        let Some(surv) = &self.survival else {
            return vec![0.0; times.len()];
        };
        times
            .iter()
            .map(|&t| {
                if surv.times.is_empty() || t < surv.times[0] {
                    0.0
                } else {
                    let idx = match surv.times.binary_search_by(|st| {
                        st.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal)
                    }) {
                        Ok(exact) => exact,
                        Err(ins) => ins.saturating_sub(1),
                    };
                    surv.cum_hazard[idx]
                }
            })
            .collect()
    }

    /// Predict cause-specific Cumulative Incidence Functions F_j(t) for competing risks.
    pub fn predict_cif_row(&self, times: &[f64], cause: usize) -> Vec<f64> {
        let Some(surv) = &self.survival else {
            return vec![0.0; times.len()];
        };
        let cause_idx = surv.causes.iter().position(|&c| c == cause);
        let cif_curve = cause_idx.and_then(|idx| surv.cif.get(idx));
        times
            .iter()
            .map(|&t| {
                if surv.times.is_empty() || t < surv.times[0] {
                    0.0
                } else if let Some(curve) = cif_curve {
                    let idx = match surv.times.binary_search_by(|st| {
                        st.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal)
                    }) {
                        Ok(exact) => exact,
                        Err(ins) => ins.saturating_sub(1),
                    };
                    curve.get(idx).copied().unwrap_or(0.0)
                } else {
                    // Fallback to 1 - S(t) if single-event
                    let idx = match surv.times.binary_search_by(|st| {
                        st.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal)
                    }) {
                        Ok(exact) => exact,
                        Err(ins) => ins.saturating_sub(1),
                    };
                    (1.0 - surv.survival[idx]).max(0.0)
                }
            })
            .collect()
    }

    /// Predict location mu and dispersion sigma for heteroscedastic leaves.
    pub fn predict_dist_row(&self, x: &[Option<f64>]) -> (f64, f64) {
        let row = self.design_row(x);
        let mu = self.predict_design(&row);
        let sigma = match &self.heteroscedastic {
            Some(het) => match &het.scale_linear {
                Some(sm) => (0.5 * sm.predict(&row)).exp().clamp(1e-6, 1e8),
                None => het.scale.max(1e-6),
            },
            None => self.stats.std.max(1e-6),
        };
        (mu, sigma)
    }
}

/// Weighted sufficient statistics of a least-squares design: `xtx`
/// (dim×dim row major), `xty`, `yty`, `n` (rows), `ws` (weight sum).
/// Additive per row or per value group — the split scan keeps running
/// left/right aggregates and scores candidates without refitting.
#[derive(Clone, Debug)]
pub struct Gram {
    pub xtx: Vec<f64>,
    pub xty: Vec<f64>,
    pub yty: f64,
    pub n: usize,
    pub ws: f64,
    /// Σ w·y (available as xty[0] too; kept for cheap leaf means).
    pub wy: f64,
    dim: usize,
}

impl Gram {
    pub fn new(dim: usize) -> Self {
        Self {
            xtx: vec![0.0; dim * dim],
            xty: vec![0.0; dim],
            yty: 0.0,
            n: 0,
            ws: 0.0,
            wy: 0.0,
            dim,
        }
    }

    /// Rank-1 update: add one design row with target `y` and weight `w`.
    /// Allocation-free.
    pub fn add_row(&mut self, x: &[f64], y: f64, w: f64) {
        let d = self.dim;
        for i in 0..d {
            let xi = x[i];
            if xi != 0.0 {
                self.xty[i] += w * xi * y;
                let row = i * d;
                for j in 0..d {
                    self.xtx[row + j] += w * xi * x[j];
                }
            }
        }
        self.yty += w * y * y;
        self.wy += w * y;
        self.ws += w;
        self.n += 1;
    }

    /// Add a whole aggregate (one value group).
    pub fn add(&mut self, other: &Gram) {
        for (a, b) in self.xtx.iter_mut().zip(&other.xtx) {
            *a += b;
        }
        for (a, b) in self.xty.iter_mut().zip(&other.xty) {
            *a += b;
        }
        self.yty += other.yty;
        self.wy += other.wy;
        self.ws += other.ws;
        self.n += other.n;
    }

    /// Subtract a whole aggregate (scan step the other way).
    pub fn sub(&mut self, other: &Gram) {
        for (a, b) in self.xtx.iter_mut().zip(&other.xtx) {
            *a -= b;
        }
        for (a, b) in self.xty.iter_mut().zip(&other.xty) {
            *a -= b;
        }
        self.yty -= other.yty;
        self.wy -= other.wy;
        self.ws -= other.ws;
        self.n -= other.n;
    }

    /// Design dimension of this aggregate (intercept included).
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Weighted mean of the target over this aggregate.
    pub fn mean(&self) -> f64 {
        if self.ws > 0.0 {
            self.wy / self.ws
        } else {
            0.0
        }
    }
}

/// Working memory for solving the normal equations — allocated once per
/// node, reused for every candidate (the "preallocate the matrix" lesson
/// from LightGBM's `linear_tree_learner.cpp`).
pub struct SolveScratch {
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

impl SolveScratch {
    pub(crate) fn coefficients(&self) -> &[f64] {
        &self.b
    }

    pub fn new(dim: usize) -> Self {
        Self {
            a: vec![0.0; dim * dim],
            b: vec![0.0; dim],
            c: vec![0.0; dim],
        }
    }
}

/// Residual SSE of `xtx·b = xty` (least squares over the design), solved by
/// Gaussian elimination with partial pivoting into `scratch`. `l1`/`l2` are
/// the elastic-net penalties (ridge = l2 only, lasso = l1 only, OLS = both
/// 0); the intercept is unpenalized. At convergence the penalized objective
/// still equals `yty - b·xty`, so the SSE stays exact. Rank-deficient
/// directions are dropped (coefficient 0). Solution lands in `scratch.b`.
pub fn solve_normal(
    xtx: &[f64],
    xty: &[f64],
    yty: f64,
    dim: usize,
    l1: f64,
    l2: f64,
    scratch: &mut SolveScratch,
) -> f64 {
    scratch.a[..dim * dim].copy_from_slice(&xtx[..dim * dim]);
    scratch.b[..dim].copy_from_slice(&xty[..dim]);
    solve_prepared(scratch, yty, dim, l1, l2, None)
}

/// Dense SPD solve via faer's blocked Cholesky — the split scan's hot
/// path (thousands of small/medium Gram solves per fit). Returns `None`
/// for rank-deficient Grams so the caller falls back to the rank-revealing
/// elimination (singular directions keep coefficient 0).
fn faer_cholesky_solve(a: &[f64], b: &[f64], dim: usize) -> Option<Vec<f64>> {
    use faer::prelude::*;
    let mut m = faer::Mat::<f64>::zeros(dim, dim);
    for i in 0..dim {
        for j in 0..dim {
            m[(i, j)] = a[i * dim + j];
        }
    }
    let llt = m.as_ref().llt(faer::Side::Lower).ok()?;
    let mut rhs = faer::Mat::<f64>::zeros(dim, 1);
    for i in 0..dim {
        rhs[(i, 0)] = b[i];
    }
    let x = llt.solve(rhs.as_ref());
    Some((0..dim).map(|i| x[(i, 0)]).collect())
}

/// Solve the normal equations already copied into `scratch.a`/`scratch.b`.
pub fn solve_prepared(
    scratch: &mut SolveScratch,
    yty: f64,
    dim: usize,
    l1: f64,
    l2: f64,
    warm: Option<&mut [f64]>,
) -> f64 {
    scratch.c[..dim].copy_from_slice(&scratch.b[..dim]); // keep xty
    if l1 > 0.0 {
        return solve_elastic(scratch, yty, dim, l1, l2, warm);
    }
    if l2 > 0.0 {
        for i in 1..dim {
            scratch.a[i * dim + i] += l2; // ridge, intercept unpenalized
        }
    }
    // Fast path: faer Cholesky on the SPD Gram (the common case —
    // thousands of solves per split scan). Falls through to the
    // rank-revealing elimination below when the Gram is singular.
    if let Some(x) = faer_cholesky_solve(&scratch.a[..dim * dim], &scratch.b[..dim], dim) {
        scratch.b[..dim].copy_from_slice(&x);
        let explained: f64 = scratch.c[..dim]
            .iter()
            .zip(&scratch.b[..dim])
            .map(|(t, s)| t * s)
            .sum();
        return (yty - explained).max(0.0);
    }
    let scale = (0..dim)
        .map(|i| scratch.a[i * dim + i].abs())
        .fold(0.0, f64::max)
        .max(1.0);
    let eps = 1e-10 * scale;

    for col in 0..dim {
        // partial pivot
        let mut piv_row = col;
        let mut piv_val = scratch.a[col * dim + col].abs();
        for r in col + 1..dim {
            let v = scratch.a[r * dim + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_val <= eps {
            // rank-deficient direction: free variable, coefficient 0
            scratch.b[col] = 0.0;
            for r in 0..dim {
                scratch.a[r * dim + col] = 0.0;
            }
            continue;
        }
        if piv_row != col {
            for c in 0..dim {
                scratch.a.swap(col * dim + c, piv_row * dim + c);
            }
            scratch.b.swap(col, piv_row);
        }
        let diag = scratch.a[col * dim + col];
        for r in col + 1..dim {
            let f = scratch.a[r * dim + col] / diag;
            if f != 0.0 {
                for c in col..dim {
                    scratch.a[r * dim + c] -= f * scratch.a[col * dim + c];
                }
                scratch.b[r] -= f * scratch.b[col];
            }
        }
    }

    // back substitution (dropped columns keep coefficient 0)
    for col in (0..dim).rev() {
        let mut s = scratch.b[col];
        for c in col + 1..dim {
            s -= scratch.a[col * dim + c] * scratch.b[c];
        }
        let d = scratch.a[col * dim + col];
        scratch.b[col] = if d.abs() <= eps { 0.0 } else { s / d };
    }

    let explained: f64 = scratch.c[..dim]
        .iter()
        .zip(&scratch.b[..dim])
        .map(|(t, s)| t * s)
        .sum();
    (yty - explained).max(0.0)
}

/// Residual SSE of `(a + b)`'s normal equations without materializing the
/// sum: fills the shared scratch from `a` (+ `b`), then solves in place.
pub fn solve_normal_sum(
    a: &Gram,
    b: Option<&Gram>,
    dim: usize,
    l1: f64,
    l2: f64,
    scratch: &mut SolveScratch,
    warm: Option<&mut [f64]>,
) -> f64 {
    scratch.a[..dim * dim].copy_from_slice(&a.xtx[..dim * dim]);
    scratch.b[..dim].copy_from_slice(&a.xty[..dim]);
    let mut yty = a.yty;
    if let Some(e) = b {
        for (dst, src) in scratch.a[..dim * dim].iter_mut().zip(&e.xtx[..dim * dim]) {
            *dst += *src;
        }
        for (dst, src) in scratch.b[..dim].iter_mut().zip(&e.xty[..dim]) {
            *dst += *src;
        }
        yty += e.yty;
    }
    solve_prepared(scratch, yty, dim, l1, l2, warm)
}

/// Lower-triangular Cholesky factor of a moving design's normal matrix
/// (`xtx` + the `l2` ridge, intercept unpenalized), maintained across the
/// split sweep: rows entering a side apply a rank-1 update, rows leaving a
/// guarded rank-1 downdate. The Gram aggregate stays the source of truth —
/// the factor is a disposable cache around it, rebuilt on demand, so
/// correctness never depends on the incremental path. Storage is the
/// lower triangle, column-major (`L[i][j]` at `l[j*dim + i]`) so the
/// recurrence works contiguous slices; the recurrences are the classic
/// LINPACK `dchud`/`dchdd` shapes.
pub struct Chol {
    l: Vec<f64>,
    v: Vec<f64>, // rank-1 work buffer (allocation-free updates)
    dim: usize,
}

impl Chol {
    /// Factor `(a + b).xtx + l2·I*` (intercept unpenalized) — `None` when
    /// the matrix is not positive definite, in which case the caller keeps
    /// solving the exact historical way.
    pub fn factor_grams(a: &Gram, b: Option<&Gram>, l2: f64) -> Option<Chol> {
        let dim = a.dim();
        let mut xtx = a.xtx[..dim * dim].to_vec();
        if let Some(e) = b {
            for (dst, src) in xtx.iter_mut().zip(&e.xtx[..dim * dim]) {
                *dst += *src;
            }
        }
        let mut l = vec![0.0; dim * dim];
        for j in 0..dim {
            for i in j..dim {
                let mut s = xtx[i * dim + j] + if i == j && j > 0 { l2 } else { 0.0 };
                for k in 0..j {
                    s -= l[k * dim + i] * l[k * dim + j];
                }
                if i == j {
                    if !(s.is_finite() && s > 0.0) {
                        return None;
                    }
                    l[j * dim + j] = s.sqrt();
                } else {
                    l[j * dim + i] = s / l[j * dim + j];
                }
            }
        }
        Some(Chol {
            l,
            v: vec![0.0; dim],
            dim,
        })
    }

    /// `A + w·φφᵀ` — never fails: a positive-semidefinite addition keeps
    /// the factor valid.
    pub fn rank1_add(&mut self, phi: &[f64], w: f64) {
        self.rank1(phi, w, true);
    }

    /// `A − w·φφᵀ` — `false` when the downdate would leave the matrix
    /// non-positive-definite; the factor is then unusable and the caller
    /// drops it. (A refused downdate may leave `l` half-updated — dropping
    /// is the contract.)
    pub fn rank1_sub(&mut self, phi: &[f64], w: f64) -> bool {
        self.rank1(phi, w, false)
    }

    /// Shared recurrence for both directions: the L column update differs
    /// only in sign, and the work vector's update collapses to
    /// `(v − s·l_old)/c` in both (the rotation identities make the two
    /// textbook formulas coincide).
    fn rank1(&mut self, phi: &[f64], w: f64, add: bool) -> bool {
        if w <= 0.0 {
            return true;
        }
        let d = self.dim;
        let sw = w.sqrt();
        for (t, &s) in self.v[..d].iter_mut().zip(&phi[..d]) {
            *t = s * sw;
        }
        for j in 0..d {
            let x = self.l[j * d + j];
            let y = self.v[j];
            let r2 = if add { x * x + y * y } else { x * x - y * y };
            if !(add || r2.is_finite() && r2 > 1e-12 * x * x) {
                return false;
            }
            let r = r2.sqrt();
            let c = r / x;
            let s = y / x;
            let inv_c = 1.0 / c;
            self.l[j * d + j] = r;
            for (lp, vp) in self.l[j * d + j + 1..j * d + d]
                .iter_mut()
                .zip(&mut self.v[j + 1..d])
            {
                let lold = *lp;
                let sv = s * *vp;
                *lp = (lold + if add { sv } else { -sv }) * inv_c;
                *vp = (*vp - s * lold) * inv_c;
            }
        }
        true
    }

    /// Solve `(xtx + ridge)·b = xty` through the factor — O(dim²).
    pub fn solve_into(&self, xty: &[f64], out: &mut [f64]) {
        let d = self.dim;
        for i in 0..d {
            let mut s = xty[i];
            for k in 0..i {
                s -= self.l[k * d + i] * out[k];
            }
            out[i] = s / self.l[i * d + i];
        }
        for i in (0..d).rev() {
            let mut s = out[i];
            for k in i + 1..d {
                s -= self.l[i * d + k] * out[k];
            }
            out[i] = s / self.l[i * d + i];
        }
    }
}

/// One side of the linear scan's sweep. The moving Gram aggregate crosses
/// the cut in whole value groups (exact historical arithmetic); on top of
/// it, Cholesky factors of the two solve systems the side takes part in —
/// `gram` and `gram + extra` (`extra` = the column's fixed missing
/// aggregate) — follow the same rows one rank-1 step at a time and let
/// candidates be scored in O(dim²) instead of a fresh O(dim³) fit. The
/// folding is economic, not unconditional: a group wider than ~dim/3 rows
/// costs more to fold than to re-factor, so the sweep drops the factors
/// there and the solves take the exact historical path until a finer
/// group's [`SideTrack::ensure`] re-materializes them. Factors are
/// disposable (failed downdate, periodic refresh); correctness never
/// depends on the incremental path.
pub struct SideTrack {
    pub gram: Gram,
    pub extra: Option<Gram>,
    dim: usize,
    l2: f64,
    chols: [Option<Chol>; 2], // [plain, +extra]
    ops: u32,
    warm: [Vec<f64>; 2], // elastic-net warm starts (raw coefficients)
    xty: Vec<f64>,
    coef: Vec<f64>,
}

impl SideTrack {
    pub fn new(gram: Gram, extra: Option<Gram>, l2: f64) -> Self {
        let dim = gram.dim();
        Self {
            gram,
            extra,
            dim,
            l2,
            chols: [None, None],
            ops: 0,
            warm: [vec![0.0; dim], vec![0.0; dim]],
            xty: vec![0.0; dim],
            coef: vec![0.0; dim],
        }
    }

    /// Materialize the maintained factors from the current aggregate —
    /// called at groups small enough for the row-by-row folding to pay.
    /// Must run before the next group is folded into the Gram so the
    /// factor and the rank-1 steps stay consistent.
    pub fn ensure(&mut self) {
        if self.chols[0].is_none() {
            self.chols[0] = Chol::factor_grams(&self.gram, None, self.l2);
        }
        if self.chols[1].is_none() && self.extra.is_some() {
            self.chols[1] = Chol::factor_grams(&self.gram, self.extra.as_ref(), self.l2);
        }
    }

    /// Drop the maintained factors — the caller is folding a group too
    /// large for row-by-row updates.
    pub fn drop_factors(&mut self) {
        self.chols[0] = None;
        self.chols[1] = None;
    }

    /// One row crossing the cut: `dir > 0` entering this side (rank-1
    /// update), `dir < 0` leaving (guarded rank-1 downdate). The Gram
    /// aggregate is moved by the caller in whole groups; the factors track
    /// the same contributions row by row.
    pub fn move_row(&mut self, phi: &[f64], w: f64, dir: i32) {
        self.ops += 1;
        if self.ops.is_multiple_of(2048) {
            self.chols[0] = None;
            self.chols[1] = None; // periodic refresh bounds drift
        }
        for i in 0..2 {
            if let Some(c) = self.chols[i].as_mut() {
                let ok = if dir > 0 {
                    c.rank1_add(phi, w);
                    true
                } else {
                    c.rank1_sub(phi, w)
                };
                if !ok {
                    self.chols[i] = None;
                }
            }
        }
    }

    /// Residual score of this side's system in the shared `yty − xty·b`
    /// convention (`plus` selects the `gram + extra` system).
    pub fn sse(&mut self, plus: bool, l1: f64, scratch: &mut SolveScratch) -> f64 {
        let idx = if plus && self.extra.is_some() { 1 } else { 0 };
        let extra = if plus { self.extra.as_ref() } else { None };
        if l1 > 0.0 {
            // Elastic net: no maintained factor — the historical descent,
            // warm-started from the previous candidate's coefficients.
            return solve_normal_sum(
                &self.gram,
                extra,
                self.dim,
                l1,
                self.l2,
                scratch,
                Some(&mut self.warm[idx][..]),
            );
        }
        let d = self.dim;
        self.xty[..d].copy_from_slice(&self.gram.xty[..d]);
        let mut yty = self.gram.yty;
        if let Some(e) = extra {
            for (t, s) in self.xty[..d].iter_mut().zip(&e.xty[..d]) {
                *t += *s;
            }
            yty += e.yty;
        }
        if let Some(c) = self.chols[idx].as_ref() {
            c.solve_into(&self.xty[..d], &mut self.coef[..d]);
            let explained: f64 = self.xty[..d]
                .iter()
                .zip(&self.coef[..d])
                .map(|(t, s)| t * s)
                .sum();
            (yty - explained).max(0.0)
        } else {
            solve_normal_sum(&self.gram, extra, d, l1, self.l2, scratch, None)
        }
    }
}

/// Elastic net by coordinate descent on the standardised Gram (glmnet's
/// approach): features standardised to unit scale so the penalty is fair
/// across columns, soft-thresholding for L1, coefficients unscaled on the
/// way out. The intercept is never penalized.
fn solve_elastic(
    scratch: &mut SolveScratch,
    yty: f64,
    dim: usize,
    l1: f64,
    l2: f64,
    warm: Option<&mut [f64]>,
) -> f64 {
    let n = scratch.a[0].max(1.0);
    let sum_y = scratch.c[0];
    let mut mean = vec![0.0; dim];
    let mut scale = vec![1.0; dim];
    for j in 1..dim {
        mean[j] = scratch.a[j] / n; // xtx[0][j] = sum of column j
    }
    for j in 1..dim {
        let var = scratch.a[j * dim + j] - n * mean[j] * mean[j];
        scale[j] = if var > 1e-12 { var.sqrt() } else { 1.0 };
    }
    let mut g = vec![0.0; (dim - 1) * (dim - 1)];
    let mut r = vec![0.0; dim - 1];
    for j in 1..dim {
        r[j - 1] = (scratch.c[j] - mean[j] * sum_y) / scale[j];
        for k in 1..dim {
            let gc = scratch.a[j * dim + k] - n * mean[j] * mean[k];
            g[(j - 1) * (dim - 1) + (k - 1)] = gc / (scale[j] * scale[k]);
        }
    }
    let mut b = vec![0.0; dim - 1];
    // Warm start from the previous candidate's coefficients (scaled into
    // this candidate's standardization): adjacent candidates differ by one
    // value group, so the descent usually converges in a few sweeps.
    if let Some(w) = warm.as_deref() {
        for j in 1..dim {
            b[j - 1] = w[j] * scale[j];
        }
    }
    for _ in 0..200 {
        let mut delta = 0.0f64;
        for j in 0..dim - 1 {
            let gjj = g[j * (dim - 1) + j];
            if gjj <= 0.0 {
                continue;
            }
            let mut partial = r[j];
            for k in 0..dim - 1 {
                if k != j {
                    partial -= g[j * (dim - 1) + k] * b[k];
                }
            }
            let raw = partial / (gjj + l2);
            let shrunk = raw.signum() * (raw.abs() - l1 / (gjj + l2)).max(0.0);
            delta = delta.max((shrunk - b[j]).abs());
            b[j] = shrunk;
        }
        if delta < 1e-10 {
            break;
        }
    }
    scratch.b[0] = sum_y / n;
    for j in 1..dim {
        let bj = b[j - 1] / scale[j];
        scratch.b[j] = bj;
        scratch.b[0] -= mean[j] * bj;
    }
    if let Some(w) = warm {
        w[..dim].copy_from_slice(&scratch.b[..dim]);
    }
    let explained: f64 = scratch.c[..dim]
        .iter()
        .zip(&scratch.b[..dim])
        .map(|(t, s)| t * s)
        .sum();
    (yty - explained).max(0.0)
}

/// Extract the fitted `LinearModel` from a design Gram. Layout: `[1, values
/// (0 where missing), NA indicators (only when `with_indicators`)]`. `l1`/`l2`
/// are the elastic-net penalties (intercept unpenalized). `mono` is indexed by
/// ORIGINAL column: a nonzero entry constrains the feature's direction, and
/// linear leaves carry feature effects in their coefficients - so the
/// coefficient is projected onto the allowed halfline (`+1` ⇒ coef ≥ 0,
/// `-1` ⇒ coef ≤ 0) to keep predictions monotone. Indicators and the
/// intercept are never constrained.
pub fn fit_linear(
    g: &Gram,
    chosen: &[usize],
    with_indicators: bool,
    mono: &[i8],
    l1: f64,
    l2: f64,
) -> LinearModel {
    let nc = chosen.len();
    let dim = 1 + nc + if with_indicators { nc } else { 0 };
    let mut scratch = SolveScratch::new(dim);
    solve_normal(&g.xtx, &g.xty, g.yty, dim, l1, l2, &mut scratch);
    let mut sol = scratch.b.clone();
    for (k, &c) in chosen.iter().enumerate() {
        match mono.get(c).copied().unwrap_or(0) {
            1 => sol[k + 1] = sol[k + 1].max(0.0),
            -1 => sol[k + 1] = sol[k + 1].min(0.0),
            _ => {}
        }
    }
    let is_constrained = chosen
        .iter()
        .any(|&c| mono.get(c).copied().unwrap_or(0) != 0);
    let summary = if l1 == 0.0 && l2 == 0.0 && !is_constrained && !with_indicators {
        compute_regression_summary(&g.xtx, &g.xty, g.yty, g.n, &sol[..1 + nc], chosen, None)
    } else {
        None
    };
    LinearModel {
        cols: chosen.to_vec(),
        coef: sol[1..1 + nc].to_vec(),
        na_coef: if with_indicators {
            sol[1 + nc..1 + 2 * nc].to_vec()
        } else {
            Vec::new()
        },
        feature_means: Vec::new(),
        intercept: sol[0],
        summary,
        quantile_info: None,
        convergence: None,
        huber_info: None,
        dispersion_info: None,
    }
}

/// Maps standardized-scale estimates and their covariance to original units with `t`
/// (`original = t * standardized`); returns `(estimates, variances)`.
fn map_params(
    t: Option<&[f64]>,
    p: usize,
    sol: &[f64],
    cov: impl Fn(usize, usize) -> f64,
) -> (Vec<f64>, Vec<f64>) {
    match t {
        None => (sol.to_vec(), (0..p).map(|i| cov(i, i)).collect()),
        Some(t) => {
            let est = (0..p)
                .map(|i| (0..p).map(|j| t[i * p + j] * sol[j]).sum())
                .collect();
            let var = (0..p)
                .map(|i| {
                    let mut v = 0.0;
                    for j in 0..p {
                        for k in 0..p {
                            v += t[i * p + j] * t[i * p + k] * cov(j, k);
                        }
                    }
                    v
                })
                .collect();
            (est, var)
        }
    }
}

/// `back` is the standardization back-transform from [`Standardization::back_matrix`]:
/// when set, `xtx`, `xty` and `sol` are on the standardized scale and the table is
/// reported in original units.
pub fn compute_regression_summary(
    xtx: &[f64],
    xty: &[f64],
    yty: f64,
    n: usize,
    sol: &[f64],
    chosen: &[usize],
    back: Option<&[f64]>,
) -> Option<RegressionSummary> {
    let p = sol.len();
    if n <= p {
        return None;
    }
    let df_residuals = n - p;

    let mut beta_xtx_beta = 0.0;
    for i in 0..p {
        let mut row_sum = 0.0;
        for j in 0..p {
            row_sum += xtx[i * p + j] * sol[j];
        }
        beta_xtx_beta += sol[i] * row_sum;
    }
    let mut beta_xty = 0.0;
    for i in 0..p {
        beta_xty += sol[i] * xty[i];
    }
    let rss = (yty - 2.0 * beta_xty + beta_xtx_beta).max(0.0);
    let sigma2 = rss / (df_residuals as f64);
    let sigma = sigma2.sqrt();

    let y_mean = xty[0] / (n as f64);
    let tss = (yty - (n as f64) * y_mean * y_mean).max(1e-12);
    let r_squared = (1.0 - rss / tss).clamp(0.0, 1.0);
    let adj_r_squared =
        (1.0 - (1.0 - r_squared) * ((n - 1) as f64) / (df_residuals as f64)).max(0.0);

    let p_pred = p.saturating_sub(1);
    let f_statistic = if p_pred > 0 && rss > 1e-12 {
        ((tss - rss) / (p_pred as f64)) / (rss / (df_residuals as f64))
    } else {
        0.0
    };
    let f_p_value = crate::stats::f_sf(f_statistic, p_pred as u32, df_residuals as u32);

    let mut m = faer::Mat::<f64>::zeros(p, p);
    for i in 0..p {
        for j in 0..p {
            m[(i, j)] = xtx[i * p + j];
        }
    }
    let llt = m.as_ref().llt(faer::Side::Lower).ok()?;
    let mut identity = faer::Mat::<f64>::zeros(p, p);
    for i in 0..p {
        identity[(i, i)] = 1.0;
    }
    use faer::prelude::Solve;
    let inv = llt.solve(identity.as_ref());
    // Near-singular designs (collinear columns) must not report inference.
    if (0..p).any(|i| {
        !inv[(i, i)].is_finite() || inv[(i, i)] <= 0.0 || inv[(i, i)] * xtx[i * p + i] > 1e12
    }) {
        return None;
    }

    let (est_v, var_v) = map_params(back, p, sol, |j, k| inv[(j, k)] * sigma2);
    let mut coefficients = Vec::new();
    for i in 0..p {
        let col_idx = if i == 0 {
            None
        } else {
            chosen.get(i - 1).copied()
        };
        let var_beta = var_v[i].max(1e-12);
        let std_err = var_beta.sqrt();
        let est = est_v[i];
        let t_val = est / std_err;
        let p_val = crate::solver::summary::GlmSummary::p_value_t(t_val, df_residuals);

        coefficients.push(CoeffStats {
            col_idx,
            estimate: est,
            std_err,
            t_value: t_val,
            p_value: p_val,
        });
    }

    Some(RegressionSummary {
        n,
        df_residuals,
        r_squared,
        adj_r_squared,
        sigma,
        f_statistic,
        f_p_value,
        coefficients,
        is_gaussian: true,
        null_deviance: tss,
        residual_deviance: rss,
        dispersion: sigma2,
        use_t: true,
        effective_df: None,
        penalty: None,
        n_nonzero: None,
    })
}

/// Summary of a penalized Gaussian linear leaf on the scale the coefficients
/// are reported on (raw design, intercept unpenalized, same Gram the solver used).
///
/// Ridge (`l1 == 0`): with `A = X'WX` and `M = A + l2*D` (`D = diag(0,1,..,1)`),
/// `Var(b) = s2 * M^-1 A M^-1`, `df_eff = tr(M^-1 A)`, `s2 = RSS / (n - df_eff)`
/// (Cule, Vineis & De Iorio 2011); t statistics use `n - df_eff` degrees of freedom.
/// l1 > 0: estimates only, `df_eff` = nonzero slopes + intercept, no p-values.
pub fn compute_penalized_summary(
    xtx: &[f64],
    xty: &[f64],
    yty: f64,
    n: usize,
    sol: &[f64],
    chosen: &[usize],
    l1: f64,
    l2: f64,
    back: Option<&[f64]>,
) -> Option<RegressionSummary> {
    let p = sol.len();
    let mut rss = yty;
    for i in 0..p {
        let mut row = 0.0;
        for j in 0..p {
            row += xtx[i * p + j] * sol[j];
        }
        rss += sol[i] * (row - 2.0 * xty[i]);
    }
    let rss = rss.max(0.0);
    let y_mean = xty[0] / (n as f64);
    let tss = (yty - (n as f64) * y_mean * y_mean).max(1e-12);
    let r_squared = (1.0 - rss / tss).clamp(0.0, 1.0);
    let col = |i: usize| if i == 0 { None } else { chosen.get(i - 1).copied() };
    let (df_eff, sigma2, se, penalty, n_nonzero) = if l1 > 0.0 {
        let k = sol[1..].iter().filter(|b| **b != 0.0).count();
        let df_eff = (k + 1) as f64;
        if (n as f64) <= df_eff {
            return None;
        }
        let pen = if l2 > 0.0 { "elastic_net" } else { "lasso" };
        (df_eff, rss / (n as f64 - df_eff), vec![f64::NAN; p], pen, Some(k))
    } else {
        use faer::prelude::Solve;
        let mut m = faer::Mat::<f64>::zeros(p, p);
        for i in 0..p {
            for j in 0..p {
                m[(i, j)] = xtx[i * p + j] + if i == j && i > 0 { l2 } else { 0.0 };
            }
        }
        let llt = m.as_ref().llt(faer::Side::Lower).ok()?;
        let mut id = faer::Mat::<f64>::zeros(p, p);
        for i in 0..p {
            id[(i, i)] = 1.0;
        }
        let minv = llt.solve(id.as_ref());
        // B = M^-1 A; df_eff = tr(B); Var = s2 * B M^-1.
        let mut b = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..p {
                b[i * p + j] = (0..p).map(|k| minv[(i, k)] * xtx[k * p + j]).sum();
            }
        }
        let df_eff: f64 = (0..p).map(|i| b[i * p + i]).sum();
        if !df_eff.is_finite() || (n as f64) <= df_eff {
            return None;
        }
        let sigma2 = rss / (n as f64 - df_eff);
        let mut cov = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..p {
                cov[i * p + j] = sigma2 * (0..p).map(|k| b[i * p + k] * minv[(k, j)]).sum::<f64>();
            }
        }
        let (_, var) = map_params(back, p, sol, |j, k| cov[j * p + k]);
        let se = var.into_iter().map(|v| v.max(0.0).sqrt()).collect();
        (df_eff, sigma2, se, "ridge", None)
    };
    let df_res = n as f64 - df_eff;
    let adj_r_squared = (1.0 - (1.0 - r_squared) * ((n - 1) as f64) / df_res).max(0.0);
    let (sol_out, _) = map_params(back, p, sol, |_, _| 0.0);
    let sol = &sol_out[..];
    let coefficients = (0..p)
        .map(|i| {
            let t = if l1 > 0.0 { f64::NAN } else { sol[i] / se[i] };
            let p_value = if l1 > 0.0 {
                f64::NAN
            } else {
                crate::solver::summary::GlmSummary::p_value_t_f(t, df_res)
            };
            CoeffStats { col_idx: col(i), estimate: sol[i], std_err: se[i], t_value: t, p_value }
        })
        .collect();
    Some(RegressionSummary {
        n,
        df_residuals: df_res.round() as usize,
        r_squared,
        adj_r_squared,
        sigma: sigma2.sqrt(),
        f_statistic: f64::NAN,
        f_p_value: f64::NAN,
        coefficients,
        is_gaussian: true,
        null_deviance: tss,
        residual_deviance: rss,
        dispersion: sigma2,
        use_t: true,
        effective_df: Some(df_eff),
        penalty: Some(penalty.to_string()),
        n_nonzero,
    })
}

/// Compute Fisher-information covariance and R `summary(glm)`-style table for
/// unpenalized, unconstrained parametric GLM leaf models.
pub(crate) fn compute_glm_summary<D: crate::solver::DesignMatrix>(
    design: &D,
    chosen: &[usize],
    model: &LinearModel,
    family: LeafFamily,
    tweedie_p: f64,
    tobit_threshold: f64,
    scale_param: Option<f64>,
    back: Option<&[f64]>,
) -> Option<RegressionSummary> {
    let p = 1 + chosen.len();
    if design.n_features() != p {
        return None;
    }
    let mut n = 0usize;
    let mut w_sum = 0.0;
    let mut wy_sum = 0.0;
    for r in 0..design.n_rows() {
        let w = design.get_weight(r);
        if w > 0.0 {
            n += 1;
            w_sum += w;
            wy_sum += w * design.get_y(r);
        }
    }
    if n <= p || w_sum <= 0.0 {
        return None;
    }
    let df_residuals = n - p;
    let y_mean = wy_sum / w_sum;

    let mut info = faer::Mat::<f64>::zeros(p, p);
    let mut row = vec![0.0; p];
    let mut null_deviance = 0.0;
    let mut residual_deviance = 0.0;
    let mut pearson_chi2 = 0.0;

    let nb_alpha = scale_param.unwrap_or(0.1);
    let beta_phi = scale_param.unwrap_or(1.0);

    for r in 0..design.n_rows() {
        let w = design.get_weight(r);
        if w <= 0.0 {
            continue;
        }
        let y = design.get_y(r);
        design.copy_design_row(r, &mut row);
        let eta = model.eval_design(&row);
        let mean = family.inverse_link(eta);

        let (d_null, d_res) = if family == LeafFamily::NegativeBinomial {
            (
                crate::solver::problems::glm_extra::nb2_unit_deviance(y, y_mean, nb_alpha),
                crate::solver::problems::glm_extra::nb2_unit_deviance(y, mean, nb_alpha),
            )
        } else {
            (
                family.deviance_with_params(y, y_mean, tweedie_p, tobit_threshold),
                family.deviance_with_params(y, mean, tweedie_p, tobit_threshold),
            )
        };
        if d_null.is_finite() {
            null_deviance += w * d_null;
        }
        if d_res.is_finite() {
            residual_deviance += w * d_res;
        }

        let fisher_w = match family {
            LeafFamily::Binomial => w * (mean * (1.0 - mean)).max(1e-12),
            LeafFamily::Probit => {
                let phi = std_norm_pdf(eta).max(1e-12);
                let var = (mean * (1.0 - mean)).max(1e-12);
                w * (phi * phi) / var
            }
            LeafFamily::Poisson => w * mean.max(1e-12),
            LeafFamily::Gamma => {
                let m = mean.max(1e-12);
                pearson_chi2 += w * ((y - m) / m).powi(2);
                w
            }
            LeafFamily::Tweedie => {
                let m = mean.max(1e-12);
                pearson_chi2 += w * (y - m).powi(2) / m.powf(tweedie_p);
                w * m.powf(2.0 - tweedie_p)
            }
            LeafFamily::NegativeBinomial => {
                let m = mean.max(1e-12);
                w * m / (1.0 + nb_alpha * m)
            }
            LeafFamily::Beta => {
                let var = (mean * (1.0 - mean)).max(1e-12);
                w * var
            }
            LeafFamily::Tobit => {
                if y <= tobit_threshold {
                    let delta = tobit_threshold - eta;
                    let cdf = std_norm_cdf(delta).max(1e-12);
                    let pdf = std_norm_pdf(delta);
                    let lam = pdf / cdf;
                    w * (lam * (lam + delta)).max(1e-12)
                } else {
                    w
                }
            }
            _ => return None,
        };

        for i in 0..p {
            let wi = fisher_w * row[i];
            for j in 0..=i {
                let val = wi * row[j];
                info[(i, j)] += val;
                if i != j {
                    info[(j, i)] += val;
                }
            }
        }
    }

    let (dispersion, use_t) = match family {
        LeafFamily::Gamma | LeafFamily::Tweedie => {
            ((pearson_chi2 / (df_residuals as f64)).max(1e-12), true)
        }
        LeafFamily::Beta => (1.0 / (1.0 + beta_phi.max(0.0)), false),
        _ => (1.0, false),
    };

    let llt = info.as_ref().llt(faer::Side::Lower).ok()?;
    let mut identity = faer::Mat::<f64>::zeros(p, p);
    for i in 0..p {
        identity[(i, i)] = 1.0;
    }
    use faer::prelude::Solve;
    let inv = llt.solve(identity.as_ref());
    if (0..p).any(|i| !inv[(i, i)].is_finite() || inv[(i, i)] <= 0.0) {
        return None;
    }

    let mut sol = vec![model.intercept];
    sol.extend_from_slice(&model.coef);
    let (est_v, var_v) = map_params(back, p, &sol, |j, k| inv[(j, k)] * dispersion);
    let mut coefficients = Vec::with_capacity(p);
    for i in 0..p {
        let col_idx = if i == 0 {
            None
        } else {
            chosen.get(i - 1).copied()
        };
        let estimate = est_v[i];
        let std_err = var_v[i].sqrt();
        let stat_value = if std_err > 1e-12 {
            estimate / std_err
        } else {
            0.0
        };
        let p_value = if use_t {
            crate::solver::summary::GlmSummary::p_value_t(stat_value, df_residuals)
        } else {
            crate::solver::summary::GlmSummary::p_value_z(stat_value)
        };
        coefficients.push(CoeffStats {
            col_idx,
            estimate,
            std_err,
            t_value: stat_value,
            p_value,
        });
    }

    Some(RegressionSummary {
        n,
        df_residuals,
        r_squared: 0.0,
        adj_r_squared: 0.0,
        sigma: dispersion.sqrt(),
        f_statistic: 0.0,
        f_p_value: 1.0,
        coefficients,
        is_gaussian: false,
        null_deviance,
        residual_deviance,
        dispersion,
        use_t,
        effective_df: None,
        penalty: None,
        n_nonzero: None,
    })
}

/// Computes pinball-loss diagnostics and optional Powell kernel sandwich covariance
/// for linear quantile regression leaves.
pub(crate) fn compute_quantile_summary<D: crate::solver::DesignMatrix>(
    design: &D,
    chosen: &[usize],
    model: &LinearModel,
    tau: f64,
    compute_inference: bool,
) -> (Option<RegressionSummary>, QuantileFitSummary) {
    let p = 1 + chosen.len();
    let mut n = 0usize;
    let mut w_sum = 0.0;
    let mut yw = Vec::new();
    let mut res_w = Vec::new();
    let mut row = vec![0.0; p];
    let mut pinball_sum = 0.0;

    for r in 0..design.n_rows() {
        let w = design.get_weight(r);
        if w <= 0.0 {
            continue;
        }
        n += 1;
        w_sum += w;
        let y = design.get_y(r);
        yw.push((y, w));
        design.copy_design_row(r, &mut row);
        let pred = model.eval_design(&row);
        let resid = y - pred;
        let loss = if resid >= 0.0 { tau * resid } else { (tau - 1.0) * resid };
        pinball_sum += w * loss;
        res_w.push((resid, w));
    }

    let pinball_loss = if w_sum > 0.0 { pinball_sum / w_sum } else { 0.0 };
    let null_q = if yw.is_empty() {
        0.0
    } else {
        crate::stats::w_quantile(&yw, tau)
    };
    let null_pinball_sum: f64 = yw
        .iter()
        .map(|&(y, w)| {
            let resid = y - null_q;
            let loss = if resid >= 0.0 { tau * resid } else { (tau - 1.0) * resid };
            w * loss
        })
        .sum();
    let null_pinball_loss = if w_sum > 0.0 { null_pinball_sum / w_sum } else { 0.0 };
    let pseudo_r1 = if null_pinball_loss > 1e-12 {
        1.0 - (pinball_loss / null_pinball_loss)
    } else {
        0.0
    };

    if !compute_inference || design.n_features() != p || n <= p || w_sum <= 0.0 {
        let reason = if !compute_inference {
            None
        } else {
            Some("insufficient degrees of freedom (n <= p) or missing-value indicators".to_string())
        };
        return (
            None,
            QuantileFitSummary {
                tau,
                pinball_loss,
                null_pinball_loss,
                pseudo_r1,
                uncertainty_method: reason,
            },
        );
    }

    let mad_scale = crate::solver::problems::huber::weighted_mad_scale(&res_w);
    let bandwidth = 1.06 * mad_scale * (n as f64).powf(-0.2);
    let df_residuals = n - p;

    let mut d0 = faer::Mat::<f64>::zeros(p, p);
    let mut d1 = faer::Mat::<f64>::zeros(p, p);
    let mut in_band = 0usize;

    let mut idx = 0usize;
    for r in 0..design.n_rows() {
        let w = design.get_weight(r);
        if w <= 0.0 {
            continue;
        }
        let resid = res_w[idx].0;
        idx += 1;
        design.copy_design_row(r, &mut row);
        let kernel_w = if resid.abs() <= bandwidth {
            in_band += 1;
            w / (2.0 * bandwidth)
        } else {
            0.0
        };
        for i in 0..p {
            let w0 = w * row[i];
            let w1 = kernel_w * row[i];
            for j in 0..=i {
                let v0 = w0 * row[j];
                d0[(i, j)] += v0;
                if i != j {
                    d0[(j, i)] += v0;
                }
                if kernel_w > 0.0 {
                    let v1 = w1 * row[j];
                    d1[(i, j)] += v1;
                    if i != j {
                        d1[(j, i)] += v1;
                    }
                }
            }
        }
    }

    if in_band < p {
        return (
            None,
            QuantileFitSummary {
                tau,
                pinball_loss,
                null_pinball_loss,
                pseudo_r1,
                uncertainty_method: Some(format!(
                    "Powell kernel sandwich unavailable: only {in_band} observations within bandwidth h={bandwidth:.4}"
                )),
            },
        );
    }

    let Some(llt) = d1.as_ref().llt(faer::Side::Lower).ok() else {
        return (
            None,
            QuantileFitSummary {
                tau,
                pinball_loss,
                null_pinball_loss,
                pseudo_r1,
                uncertainty_method: Some(
                    "Powell kernel sandwich unavailable: singular density Jacobian matrix".to_string(),
                ),
            },
        );
    };

    use faer::prelude::Solve;
    let mut identity = faer::Mat::<f64>::zeros(p, p);
    for i in 0..p {
        identity[(i, i)] = 1.0;
    }
    let d1_inv = llt.solve(identity.as_ref());
    let cov = &d1_inv * &d0 * &d1_inv * (tau * (1.0 - tau));
    if (0..p).any(|i| !cov[(i, i)].is_finite() || cov[(i, i)] <= 0.0) {
        return (
            None,
            QuantileFitSummary {
                tau,
                pinball_loss,
                null_pinball_loss,
                pseudo_r1,
                uncertainty_method: Some(
                    "Powell kernel sandwich unavailable: non-positive variance estimate".to_string(),
                ),
            },
        );
    }

    let mut coefficients = Vec::with_capacity(p);
    for i in 0..p {
        let col_idx = if i == 0 {
            None
        } else {
            chosen.get(i - 1).copied()
        };
        let estimate = if i == 0 {
            model.intercept
        } else {
            model.coef[i - 1]
        };
        let std_err = cov[(i, i)].sqrt();
        let t_val = if std_err > 0.0 {
            estimate / std_err
        } else {
            0.0
        };
        let p_value = crate::solver::summary::GlmSummary::p_value_t(t_val, df_residuals);
        coefficients.push(CoeffStats {
            col_idx,
            estimate,
            std_err,
            t_value: t_val,
            p_value,
        });
    }

    let summary = RegressionSummary {
        n,
        df_residuals,
        r_squared: pseudo_r1,
        adj_r_squared: pseudo_r1,
        sigma: mad_scale,
        f_statistic: 0.0,
        f_p_value: 1.0,
        coefficients,
        is_gaussian: false,
        null_deviance: null_pinball_loss,
        residual_deviance: pinball_loss,
        dispersion: tau * (1.0 - tau),
        use_t: true,
        effective_df: None,
        penalty: None,
        n_nonzero: None,
    };
    (
        Some(summary),
        QuantileFitSummary {
            tau,
            pinball_loss,
            null_pinball_loss,
            pseudo_r1,
            uncertainty_method: Some(format!(
                "Powell kernel sandwich (bandwidth h={bandwidth:.4}, df={df_residuals})"
            )),
        },
    )
}

impl LinearModel {
    /// Evaluate on a design row `[1, values (0 where missing), NA
    /// indicators]` — the raw model output, used for monotone boundary
    /// ordering (comparing children's fitted outputs AT the split threshold).
    pub fn eval_design(&self, row: &[f64]) -> f64 {
        let nc = self.coef.len();
        let mut y = self.intercept;
        for k in 0..nc {
            y += self.coef[k] * row[1 + k];
        }
        for k in 0..self.na_coef.len() {
            y += self.na_coef[k] * row[1 + nc + k];
        }
        y
    }
}

/// Penalized canonical-link GLM by damped IRLS. The weighted least-squares
/// step reuses the Gaussian Gram/faer solver; constrained/lasso steps use
/// coordinate descent on the same Gram. L1 standardization is fixed from
/// the original case-weighted design, not changed by IRLS working weights.
///
/// Fisher variances are floored at 1e-12, steps are backtracked against
/// penalized deviance, and convergence requires relative objective change
/// below 1e-11. Separation therefore approaches a finite numerical boundary;
/// exact pure/zero leaves are handled by the caller. A failed or exhausted
/// fit returns None, never a successful-looking constant fallback.
#[allow(unused)]
pub(crate) fn fit_glm(
    cols: &[Vec<Option<f64>>],
    y: &[f64],
    w: &[f64],
    rows: &[usize],
    chosen: &[usize],
    with_indicators: bool,
    mono: &[i8],
    l1: f64,
    l2: f64,
    family: LeafFamily,
    mean: f64,
    extra: Option<&std::collections::HashMap<String, f64>>,
    verbose: u8,
) -> Option<LinearModel> {
    fit_glm_imputed(
        cols,
        y,
        w,
        rows,
        chosen,
        with_indicators,
        None,
        mono,
        l1,
        l2,
        family,
        mean,
        extra,
        verbose,
    )
}

pub(crate) fn fit_glm_imputed(
    cols: &[Vec<Option<f64>>],
    y: &[f64],
    w: &[f64],
    rows: &[usize],
    chosen: &[usize],
    with_indicators: bool,
    impute_means: Option<&[f64]>,
    mono: &[i8],
    l1: f64,
    l2: f64,
    family: LeafFamily,
    mean: f64,
    extra: Option<&std::collections::HashMap<String, f64>>,
    verbose: u8,
) -> Option<LinearModel> {
    let design = crate::solver::ColumnSliceView::new_with_imputation(
        cols,
        y,
        w,
        rows,
        chosen,
        with_indicators,
        impute_means,
    );
    let options = crate::solver::SolverOptions {
        l1,
        l2,
        max_iter: 100,
        tol: 1e-11,
        verbose,
        ..Default::default()
    };
    let (mut model, convergence) =
        fit_glm_design(&design, chosen, mono, family, mean, extra, &options).ok()?;
    if convergence.reason != crate::solver::StopReason::Tolerance {
        return None;
    }
    model.feature_means = impute_means
        .map(|means| means.iter().copied().map(Some).collect())
        .unwrap_or_default();
    Some(model)
}

pub(crate) fn fit_glm_design<D: crate::solver::DesignMatrix>(
    design: &D,
    chosen: &[usize],
    mono: &[i8],
    family: LeafFamily,
    mean: f64,
    extra: Option<&std::collections::HashMap<String, f64>>,
    options: &crate::solver::SolverOptions,
) -> Result<(LinearModel, crate::solver::Convergence), String> {
    let result = fit_glm_design_attempt(design, chosen, mono, family, mean, extra, options, false)?;
    if family == LeafFamily::Tobit && result.1.reason == crate::solver::StopReason::IterationLimit {
        return fit_glm_design_attempt(design, chosen, mono, family, mean, extra, options, true);
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn fit_glm_design_attempt<D: crate::solver::DesignMatrix>(
    design: &D,
    chosen: &[usize],
    mono: &[i8],
    family: LeafFamily,
    mean: f64,
    extra: Option<&std::collections::HashMap<String, f64>>,
    options: &crate::solver::SolverOptions,
    newton: bool,
) -> Result<(LinearModel, crate::solver::Convergence), String> {
    crate::solver::check_group_solver(
        crate::leaf::LeafSolver::Irls,
        options.groups.as_deref(),
        options.group_l2,
    )?;
    let nc = chosen.len();
    let dim = design.n_features();
    let with_indicators = dim > nc + 1;
    let crate::solver::SolverOptions {
        l1,
        l2,
        max_iter,
        tol,
        verbose,
        ..
    } = *options;
    let mut current = LinearModel {
        cols: chosen.to_vec(),
        coef: vec![0.0; nc],
        na_coef: if with_indicators {
            vec![0.0; nc]
        } else {
            Vec::new()
        },
        feature_means: Vec::new(),
        intercept: match family {
            LeafFamily::Binomial | LeafFamily::Beta => {
                let m = mean.clamp(1e-4, 1.0 - 1e-4);
                m.ln() - (-m).ln_1p()
            }
            LeafFamily::Probit => std_norm_inv_cdf(mean),
            LeafFamily::Poisson | LeafFamily::Gamma | LeafFamily::Tweedie | LeafFamily::NegativeBinomial => mean.max(1e-12).ln(),
            LeafFamily::Gaussian
            | LeafFamily::Tobit
            | LeafFamily::Softmax
            | LeafFamily::Survival
            | LeafFamily::Heteroscedastic
            | LeafFamily::Aft
            | LeafFamily::Cure
            | LeafFamily::Spline
            | LeafFamily::Quantile
            | LeafFamily::Huber
            | LeafFamily::Expectile => mean,
        },
        summary: None,
        quantile_info: None,
        convergence: None,
        huber_info: None,
        dispersion_info: None,
    };
    let mut gram = Gram::new(dim);
    let mut row = vec![0.0; dim];
    let scales = vec![1.0; dim];
    let penalty = |model: &LinearModel| -> f64 {
        model
            .coef
            .iter()
            .chain(&model.na_coef)
            .enumerate()
            .map(|(j, &b)| {
                let standardized = b * scales[j + 1];
                l1 * standardized.abs() + 0.5 * l2 * standardized * standardized
            })
            .sum()
    };
    let tweedie_p = extra
        .and_then(|m| m.get("tweedie_p"))
        .copied()
        .unwrap_or(1.5);
    let tobit_threshold = extra
        .and_then(|m| m.get("tobit_threshold"))
        .copied()
        .unwrap_or(0.0);
    let objective = |model: &LinearModel, row: &mut [f64]| -> f64 {
        let mut loss = 0.0;
        for r in 0..design.n_rows() {
            let w = design.get_weight(r);
            let y = design.get_y(r);
            if w <= 0.0 {
                continue;
            }
            design.copy_design_row(r, row);
            let mean = family.inverse_link(model.eval_design(row));
            let deviance = if family == LeafFamily::NegativeBinomial {
                crate::solver::problems::nb2_unit_deviance(
                    y, mean, extra.and_then(|e| e.get("nb_alpha")).copied().unwrap_or(0.1),
                )
            } else {
                family.deviance_with_params(y, mean, tweedie_p, tobit_threshold)
            };
            loss += 0.5 * w * deviance;
        }
        loss + penalty(model)
    };
    let constrained = chosen
        .iter()
        .any(|&c| mono.get(c).copied().unwrap_or(0) != 0);
    let mut old_objective = objective(&current, &mut row);
    if !old_objective.is_finite() {
        return Err("IRLS produced a non-finite objective or weighted design".into());
    }
    if verbose >= 3 {
        println!(
            "      [glm start] family={:?} rows={} dim={} initial_obj={:.6}",
            family,
            design.n_rows(),
            dim,
            old_objective
        );
    }
    let mut beta = vec![0.0; dim];
    let mut final_gap = None;
    for iter in 0..max_iter {
        gram.xtx.fill(0.0);
        gram.xty.fill(0.0);
        gram.yty = 0.0;
        gram.wy = 0.0;
        gram.ws = 0.0;
        gram.n = 0;
        for r in 0..design.n_rows() {
            let w = design.get_weight(r);
            let y = design.get_y(r);
            if w <= 0.0 {
                continue;
            }
            design.copy_design_row(r, &mut row);
            let eta = current.eval_design(&row);
            let mean = family.inverse_link(eta);
            match family {
                LeafFamily::Binomial => {
                    let variance = (mean * (1.0 - mean)).max(1e-12);
                    let working = eta + (y - mean) / variance;
                    gram.add_row(&row, working, w * variance);
                }
                LeafFamily::Probit => {
                    let phi = std_norm_pdf(eta).max(1e-12);
                    let variance = (mean * (1.0 - mean)).max(1e-12);
                    let weight = w * (phi * phi) / variance;
                    let working = eta + (y - mean) / phi;
                    gram.add_row(&row, working, weight.max(1e-12));
                }
                LeafFamily::Poisson => {
                    let variance = mean.max(1e-12);
                    let working = eta + (y - mean) / variance;
                    gram.add_row(&row, working, w * variance);
                }
                LeafFamily::Gamma => {
                    let working = eta + (y - mean) / mean.max(1e-12);
                    gram.add_row(&row, working, w);
                }
                LeafFamily::Tweedie => {
                    let weight = w * mean.max(1e-12).powf(2.0 - tweedie_p);
                    let working = eta + (y - mean) / mean.max(1e-12);
                    gram.add_row(&row, working, weight.max(1e-12));
                }
                LeafFamily::Tobit => {
                    if newton && y <= tobit_threshold {
                        let delta = tobit_threshold - eta;
                        let lambda = std_norm_pdf(delta) / std_norm_cdf(delta).max(1e-12);
                        let curvature = (lambda * (lambda + delta)).max(1e-12);
                        gram.add_row(&row, eta - lambda / curvature, w * curvature);
                        continue;
                    }
                    let y_latent = if y <= tobit_threshold {
                        let delta = tobit_threshold - eta;
                        let cdf = std_norm_cdf(delta).max(1e-12);
                        let pdf = std_norm_pdf(delta);
                        eta - pdf / cdf
                    } else {
                        y
                    };
                    gram.add_row(&row, y_latent, w);
                }
                LeafFamily::NegativeBinomial => {
                    let alpha = extra.and_then(|e| e.get("nb_alpha")).copied().unwrap_or(0.1);
                    let working = eta + (y - mean) / mean.max(1e-12);
                    let weight = w * mean.max(1e-12) / (1.0 + alpha * mean);
                    gram.add_row(&row, working, weight.max(1e-12));
                }
                LeafFamily::Beta => {
                    let variance = (mean * (1.0 - mean)).max(1e-12);
                    let working = eta + (y - mean) / variance;
                    gram.add_row(&row, working, w * variance);
                }
                LeafFamily::Gaussian
                | LeafFamily::Softmax
                | LeafFamily::Survival
                | LeafFamily::Heteroscedastic
                | LeafFamily::Aft
                | LeafFamily::Cure
                | LeafFamily::Spline
                | LeafFamily::Quantile
                | LeafFamily::Huber
                | LeafFamily::Expectile => {
                    gram.add_row(&row, y, w);
                }
            }
        }
        if gram
            .xtx
            .iter()
            .chain(&gram.xty)
            .any(|value| !value.is_finite())
        {
            return Err("IRLS produced a non-finite objective or weighted design".into());
        }
        let mut candidate = if l1 == 0.0 && !constrained {
            // Normalize working mass so the shared solver's rank threshold
            // stays relative even when separation makes Fisher weights tiny.
            let mass = gram.ws;
            if !(mass > 0.0 && mass.is_finite()) {
                return Err("IRLS produced a non-finite objective or weighted design".into());
            }
            for value in gram.xtx.iter_mut().chain(&mut gram.xty) {
                *value /= mass;
            }
            gram.yty /= mass;
            fit_linear(&gram, chosen, with_indicators, mono, 0.0, l2 / mass)
        } else {
            beta[0] = current.intercept;
            beta[1..1 + nc].copy_from_slice(&current.coef);
            if with_indicators {
                beta[1 + nc..].copy_from_slice(&current.na_coef);
            }
            let mut converged = false;
            for _ in 0..2000 {
                let mut delta = 0.0_f64;
                let mut magnitude = 1.0_f64;
                for j in 0..dim {
                    let ridge = if j == 0 {
                        0.0
                    } else {
                        l2 * scales[j] * scales[j]
                    };
                    let diagonal = gram.xtx[j * dim + j] + ridge;
                    if diagonal <= 0.0 {
                        beta[j] = 0.0;
                        continue;
                    }
                    let mut partial = gram.xty[j];
                    for k in 0..dim {
                        if j != k {
                            partial -= gram.xtx[j * dim + k] * beta[k];
                        }
                    }
                    let threshold = if j == 0 { 0.0 } else { l1 * scales[j] };
                    let mut next =
                        partial.signum() * (partial.abs() - threshold).max(0.0) / diagonal;
                    if j > 0 && j <= nc {
                        match mono.get(chosen[j - 1]).copied().unwrap_or(0) {
                            1 => next = next.max(0.0),
                            -1 => next = next.min(0.0),
                            _ => {}
                        }
                    }
                    delta = delta.max((next - beta[j]).abs() * scales[j]);
                    magnitude = magnitude.max(next.abs() * scales[j]);
                    beta[j] = next;
                }
                if delta <= 1e-10 * magnitude {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err("IRLS penalized least-squares step did not converge".into());
            }
            LinearModel {
                cols: chosen.to_vec(),
                coef: beta[1..1 + nc].to_vec(),
                na_coef: if with_indicators {
                    beta[1 + nc..].to_vec()
                } else {
                    Vec::new()
                },
                feature_means: Vec::new(),
                intercept: beta[0],
                summary: None,
                quantile_info: None,
                convergence: None,
                huber_info: None,
                dispersion_info: None,
            }
        };
        if !candidate.intercept.is_finite()
            || candidate
                .coef
                .iter()
                .chain(&candidate.na_coef)
                .any(|b| !b.is_finite())
        {
            return Err("IRLS produced non-finite coefficients".into());
        }
        let mut next_objective = objective(&candidate, &mut row);
        for _ in 0..20 {
            if next_objective.is_finite() && next_objective <= old_objective {
                break;
            }
            candidate.intercept = 0.5 * (candidate.intercept + current.intercept);
            for (new, old) in candidate.coef.iter_mut().zip(&current.coef) {
                *new = 0.5 * (*new + old);
            }
            for (new, old) in candidate.na_coef.iter_mut().zip(&current.na_coef) {
                *new = 0.5 * (*new + old);
            }
            next_objective = objective(&candidate, &mut row);
        }
        // A candidate that is worse only by rounding noise means the optimum was reached.
        if next_objective.is_finite() && next_objective > old_objective
            && next_objective - old_objective <= tol * (1.0 + old_objective.abs())
        {
            if l1 == 0.0 && l2 == 0.0 && !constrained && !with_indicators {
                current.summary = compute_glm_summary(
                    design, chosen, &current, family, tweedie_p, tobit_threshold, None, None,
                );
            }
            let status = crate::solver::Convergence::tolerance(iter + 1)
                .with_gap((old_objective - next_objective).abs());
            current.convergence = Some(status.into());
            return Ok((current, status));
        }
        if !next_objective.is_finite() || next_objective > old_objective {
            return Ok((
                current,
                crate::solver::Convergence {
                    iterations: iter,
                    reason: crate::solver::StopReason::LineSearchFailed,
                    final_objective_gap: final_gap,
                },
            ));
        }
        let improvement = old_objective - next_objective;
        final_gap = Some(improvement.abs());
        current = candidate;
        if verbose >= 3 {
            println!(
                "      [glm iter {}] obj={:.6} imp={:.6e}",
                iter, next_objective, improvement
            );
        }
        if improvement <= tol * (1.0 + old_objective) {
            if verbose >= 3 {
                println!(
                    "      [glm converged] iters={} final_obj={:.6}",
                    iter + 1,
                    next_objective
                );
            }
            if l1 == 0.0 && l2 == 0.0 && !constrained && !with_indicators {
                current.summary = compute_glm_summary(
                    design,
                    chosen,
                    &current,
                    family,
                    tweedie_p,
                    tobit_threshold,
                    None,
                    None,
                );
            }
            let status = crate::solver::Convergence::tolerance(iter + 1)
                .with_gap((old_objective - next_objective).abs());
            current.convergence = Some(status.into());
            return Ok((current, status));
        }
        old_objective = next_objective;
    }
    if verbose >= 3 {
        println!("      [glm did not converge after {max_iter} iters]");
    }
    let mut status = crate::solver::Convergence::limit(max_iter);
    status.final_objective_gap = final_gap;
    current.convergence = Some(status.into());
    Ok((current, status))
}

/// Per-node frame statistics for printing (rpart's `frame`): count, weighted
/// mean and residual SSE. O(rows) to accumulate - no digest.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct FrameStats {
    pub n: usize,
    #[serde(with = "crate::persistence::float")]
    pub wsum: f64,
    #[serde(with = "crate::persistence::float")]
    pub mean: f64,
    #[serde(with = "crate::persistence::float")]
    pub sse: f64,
}

impl FrameStats {
    pub fn from_ty(y: &[f64], w: &[f64], rows: &[usize]) -> Self {
        let mut wsum = 0.0;
        let mut wy = 0.0;
        for &r in rows {
            if w[r] > 0.0 {
                wsum += w[r];
                wy += w[r] * y[r];
            }
        }
        let mean = wy / wsum.max(1e-300);
        let sse: f64 = rows
            .iter()
            .filter(|&&r| w[r] > 0.0)
            .map(|&r| w[r] * (y[r] - mean) * (y[r] - mean))
            .sum();
        Self {
            n: rows.iter().filter(|&&r| w[r] > 0.0).count(),
            wsum,
            mean,
            sse,
        }
    }
}

/// One design row from column-major storage: `[1, values (0 where missing),
/// NA indicators]`. Allocation-free; the indicator block is included only
/// when `with_indicators`.
pub fn design_row(
    out: &mut [f64],
    cols: &[Vec<Option<f64>>],
    r: usize,
    chosen: &[usize],
    with_indicators: bool,
) {
    design_row_imputed(out, cols, r, chosen, with_indicators, None)
}

/// One design row with optional feature mean imputation for missing values.
pub fn design_row_imputed(
    out: &mut [f64],
    cols: &[Vec<Option<f64>>],
    r: usize,
    chosen: &[usize],
    with_indicators: bool,
    impute_means: Option<&[f64]>,
) {
    let nc = chosen.len();
    for slot in out.iter_mut() {
        *slot = 0.0;
    }
    out[0] = 1.0;
    for (k, &c) in chosen.iter().enumerate() {
        match cols[c][r] {
            Some(v) => out[1 + k] = v,
            None => {
                if let Some(means) = impute_means {
                    out[1 + k] = means.get(k).copied().unwrap_or(0.0);
                }
                if with_indicators {
                    out[1 + nc + k] = 1.0;
                }
            }
        }
    }
}
