//! Classical classifier leaves (Spec 23, wave 1): cumulative ordinal,
//! linear/regularized discriminant analysis and naive Bayes.
//!
//! A fit never fails: when the requested model cannot be estimated the model
//! holds [`ClassifierFit::Frequencies`] and says why in `fallback_reason`.
//! Callers that must fail instead (the whole training set) check for that.

use crate::leaf::LeafNaPolicy;
use serde::{Deserialize, Serialize};

/// Which classical classifier a leaf fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassifierKind {
    OrdinalLogit,
    OrdinalProbit,
    Lda,
    Rda,
    NaiveBayes,
}

impl ClassifierKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::OrdinalLogit => "ordinal_logit",
            Self::OrdinalProbit => "ordinal_probit",
            Self::Lda => "lda",
            Self::Rda => "rda",
            Self::NaiveBayes => "naive_bayes",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        [Self::OrdinalLogit, Self::OrdinalProbit, Self::Lda, Self::Rda, Self::NaiveBayes]
            .into_iter()
            .find(|k| k.name() == name)
    }

    pub fn is_ordinal(self) -> bool {
        matches!(self, Self::OrdinalLogit | Self::OrdinalProbit)
    }
}

/// Settings of the classifier leaves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClassifierParams {
    /// LDA covariance shrinkage toward the scaled identity; `None` = Ledoit-Wolf.
    pub lda_shrinkage: Option<f64>,
    /// RDA: 0 = class covariances (QDA), 1 = pooled covariance (LDA).
    pub rda_lambda: f64,
    /// RDA: shrinkage of each covariance toward the scaled identity.
    pub rda_gamma: f64,
    /// Naive Bayes additive (Laplace) smoothing of priors and category counts.
    pub bayes_smoothing: f64,
    /// Naive Bayes variance floor, as a share of the largest leaf variance.
    pub bayes_var_smoothing: f64,
    /// `(column, number of levels)` of the categorical predictors.
    pub categorical: Vec<(usize, usize)>,
}

impl Default for ClassifierParams {
    fn default() -> Self {
        Self {
            lda_shrinkage: None,
            rda_lambda: 0.5,
            rda_gamma: 0.1,
            bayes_smoothing: 1.0,
            bayes_var_smoothing: 1e-9,
            categorical: Vec::new(),
        }
    }
}

impl ClassifierParams {
    pub fn validate(&self) -> Result<(), String> {
        let unit = |name: &str, v: f64| {
            if (0.0..=1.0).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} must be in [0, 1], got {v}"))
            }
        };
        if let Some(s) = self.lda_shrinkage {
            unit("lda_shrinkage", s)?;
        }
        unit("rda_lambda", self.rda_lambda)?;
        unit("rda_gamma", self.rda_gamma)?;
        for (name, v) in [
            ("bayes_smoothing", self.bayes_smoothing),
            ("bayes_var_smoothing", self.bayes_var_smoothing),
        ] {
            if !(v >= 0.0 && v.is_finite()) {
                return Err(format!("{name} must be finite and >= 0, got {v}"));
            }
        }
        Ok(())
    }

    /// Record which columns are categorical and how many levels each has.
    pub fn set_categories(&mut self, cols: &[Vec<Option<f64>>], is_categorical: impl Fn(usize) -> bool) {
        self.categorical = (0..cols.len())
            .filter(|&c| is_categorical(c))
            .map(|c| {
                let levels = cols[c].iter().flatten().fold(0usize, |m, &v| m.max(v as usize + 1));
                (c, levels)
            })
            .collect();
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaussianTerm {
    pub col: usize,
    pub mean: Vec<f64>,
    pub var: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CategoricalTerm {
    pub col: usize,
    /// `prob[class][level]`; empty for absent classes.
    pub prob: Vec<Vec<f64>>,
    /// Levels observed in this leaf; other levels add no evidence.
    pub seen: Vec<bool>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassifierFit {
    /// The leaf predicts its class frequencies.
    Frequencies,
    Ordinal {
        /// K - 1 increasing cut points of the latent score `x'coef`.
        thresholds: Vec<f64>,
        coef: Vec<f64>,
        converged: bool,
        iterations: usize,
        nll: f64,
    },
    /// Gaussian classes in the space `(x - center) / scale`.
    Discriminant {
        priors: Vec<f64>,
        center: Vec<f64>,
        scale: Vec<f64>,
        means: Vec<Vec<f64>>,
        /// Row-major lower Cholesky factor per class (empty if absent).
        chol: Vec<Vec<f64>>,
        /// LDA shrinkage actually applied; `None` for RDA and the diagonal fallback.
        shrinkage: Option<f64>,
        /// RDA `(lambda, gamma)`; `None` for LDA.
        rda: Option<(f64, f64)>,
    },
    NaiveBayes {
        priors: Vec<f64>,
        gaussian: Vec<GaussianTerm>,
        categorical: Vec<CategoricalTerm>,
        smoothing: f64,
        var_smoothing: f64,
    },
}

/// A fitted classifier leaf.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassifierModel {
    pub kind: ClassifierKind,
    /// Weighted class frequencies of the leaf's rows.
    pub frequencies: Vec<f64>,
    /// Columns the model reads.
    pub cols: Vec<usize>,
    /// Categorical columns this kind cannot use (ordinal, LDA, RDA).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_categorical: Vec<usize>,
    /// Fit-time means used to fill missing values (`impute_local` only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub impute: Vec<f64>,
    pub fit: ClassifierFit,
    /// Why a simpler model than the requested one was used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
}

impl ClassifierModel {
    /// Class probabilities for one row, `value(col)` giving its predictors.
    pub fn proba(&self, value: impl Fn(usize) -> Option<f64>) -> Vec<f64> {
        let k = self.frequencies.len();
        let fallback = || self.frequencies.clone();
        // Ordinal and discriminant models need every column.
        let dense = || -> Option<Vec<f64>> {
            self.cols
                .iter()
                .enumerate()
                .map(|(i, &c)| value(c).or_else(|| self.impute.get(i).copied()))
                .collect()
        };
        match &self.fit {
            ClassifierFit::Frequencies => fallback(),
            ClassifierFit::Ordinal { thresholds, coef, .. } => {
                let Some(x) = dense() else { return fallback() };
                let eta: f64 = x.iter().zip(coef).map(|(a, b)| a * b).sum();
                let probit = self.kind == ClassifierKind::OrdinalProbit;
                (0..k)
                    .map(|c| {
                        let lo = if c == 0 { f64::NEG_INFINITY } else { thresholds[c - 1] - eta };
                        let hi = if c == k - 1 { f64::INFINITY } else { thresholds[c] - eta };
                        interval(lo, hi, probit)
                    })
                    .collect()
            }
            ClassifierFit::Discriminant { priors, center, scale, means, chol, .. } => {
                let Some(x) = dense() else { return fallback() };
                let z: Vec<f64> = x.iter().zip(center).zip(scale).map(|((v, m), s)| (v - m) / s).collect();
                let p = z.len();
                let log: Vec<f64> = (0..k)
                    .map(|c| {
                        if priors[c] <= 0.0 {
                            return f64::NEG_INFINITY;
                        }
                        let l = &chol[c];
                        let mut u = vec![0.0; p];
                        let mut score = priors[c].ln();
                        for i in 0..p {
                            let s: f64 = (0..i).map(|j| l[i * p + j] * u[j]).sum();
                            u[i] = (z[i] - means[c][i] - s) / l[i * p + i];
                            score -= l[i * p + i].ln() + 0.5 * u[i] * u[i];
                        }
                        score
                    })
                    .collect();
                softmax(&log).unwrap_or_else(fallback)
            }
            ClassifierFit::NaiveBayes { priors, gaussian, categorical, .. } => {
                let mut log: Vec<f64> = priors.iter().map(|p| p.ln()).collect();
                for term in gaussian {
                    let Some(v) = value(term.col) else { continue };
                    for c in (0..k).filter(|&c| priors[c] > 0.0) {
                        let d = v - term.mean[c];
                        log[c] -= 0.5 * ((2.0 * std::f64::consts::PI * term.var[c]).ln() + d * d / term.var[c]);
                    }
                }
                for term in categorical {
                    let Some(v) = value(term.col) else { continue };
                    let level = v as usize;
                    if !term.seen.get(level).copied().unwrap_or(false) {
                        continue;
                    }
                    for c in (0..k).filter(|&c| priors[c] > 0.0) {
                        log[c] += term.prob[c][level].ln();
                    }
                }
                softmax(&log).unwrap_or_else(fallback)
            }
        }
    }

    /// Whether array lengths agree, so that a loaded snapshot cannot index out of bounds.
    pub fn shape_is_valid(&self) -> bool {
        let (k, p) = (self.frequencies.len(), self.cols.len());
        k >= 2
            && (self.impute.is_empty() || self.impute.len() == p)
            && match &self.fit {
                ClassifierFit::Frequencies => true,
                ClassifierFit::Ordinal { thresholds, coef, .. } => thresholds.len() == k - 1 && coef.len() == p,
                ClassifierFit::Discriminant { priors, center, scale, means, chol, .. } => {
                    priors.len() == k
                        && center.len() == p
                        && scale.len() == p
                        && means.len() == k
                        && means.iter().all(|m| m.len() == p)
                        && chol.len() == k
                        && chol.iter().zip(priors).all(|(l, &prior)| prior <= 0.0 || l.len() == p * p)
                }
                ClassifierFit::NaiveBayes { priors, gaussian, categorical, .. } => {
                    priors.len() == k
                        && gaussian.iter().all(|t| t.mean.len() == k && t.var.len() == k)
                        && categorical.iter().all(|t| {
                            t.prob.len() == k
                                && t.prob
                                    .iter()
                                    .zip(priors)
                                    .all(|(row, &prior)| prior <= 0.0 || row.len() == t.seen.len())
                        })
                }
            }
    }

    /// Free parameters, for cost-complexity pruning.
    pub fn n_params(&self) -> usize {
        let k = self.frequencies.iter().filter(|&&f| f > 0.0).count().max(1);
        let p = self.cols.len();
        match &self.fit {
            ClassifierFit::Frequencies => k - 1,
            ClassifierFit::Ordinal { thresholds, coef, .. } => thresholds.len() + coef.len(),
            ClassifierFit::Discriminant { rda, .. } => {
                let covariances = if rda.is_some() { k } else { 1 };
                k - 1 + k * p + covariances * p * (p + 1) / 2
            }
            ClassifierFit::NaiveBayes { gaussian, categorical, .. } => {
                k - 1
                    + 2 * k * gaussian.len()
                    + categorical
                        .iter()
                        .map(|t| k * t.seen.iter().filter(|&&s| s).count().saturating_sub(1))
                        .sum::<usize>()
            }
        }
    }

    /// The fitted parameters as JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("classifier models hold only finite numbers")
    }

    /// Text block for `summary()`.
    pub fn render(
        &self,
        col: &dyn Fn(usize) -> String,
        class: &dyn Fn(usize) -> String,
        level: &dyn Fn(usize, usize) -> String,
    ) -> String {
        let k = self.frequencies.len();
        let mut out = String::new();
        let mut line = |s: String| {
            out.push_str(&s);
            out.push('\n');
        };
        let priors = match &self.fit {
            ClassifierFit::Discriminant { priors, .. } | ClassifierFit::NaiveBayes { priors, .. } => Some(priors),
            _ => None,
        };
        line(match priors {
            Some(_) => format!("{:<18} {:>12} {:>12}", "Class", "Frequency", "Prior"),
            None => format!("{:<18} {:>12}", "Class", "Frequency"),
        });
        for c in 0..k {
            let mut row = format!("{:<18} {:>12.4}", class(c), self.frequencies[c]);
            if let Some(p) = priors {
                row.push_str(&format!(" {:>12.4}", p[c]));
            }
            line(row);
        }
        let by_class = |name: &str, values: &[f64]| {
            let mut row = format!("{name:<24}");
            for v in values {
                row.push_str(&format!(" {v:>12.4}"));
            }
            row
        };
        let header = || {
            let mut row = format!("{:<24}", "column");
            for c in 0..k {
                row.push_str(&format!(" {:>12}", class(c)));
            }
            row
        };
        match &self.fit {
            ClassifierFit::Frequencies => {}
            ClassifierFit::Ordinal { thresholds, coef, converged, iterations, nll } => {
                line("\nLatent score coefficients (proportional odds: one slope for every cut):".into());
                for (&c, b) in self.cols.iter().zip(coef) {
                    line(format!("  {:<22} {b:>12.4}", col(c)));
                }
                line("Thresholds:".into());
                for (j, t) in thresholds.iter().enumerate() {
                    line(format!("  {:<22} {t:>12.4}", format!("{} | {}", class(j), class(j + 1))));
                }
                line(format!("converged={converged} iterations={iterations} negative_log_likelihood={nll:.6}"));
            }
            ClassifierFit::Discriminant { center, scale, means, shrinkage, rda, .. } => {
                if let Some(s) = shrinkage {
                    line(format!("\nCovariance shrinkage: {s:.6}"));
                }
                if let Some((lambda, gamma)) = rda {
                    line(format!("\nrda_lambda={lambda} rda_gamma={gamma}"));
                }
                line("\nClass means:".into());
                line(header());
                for (i, &c) in self.cols.iter().enumerate() {
                    let raw: Vec<f64> = (0..k)
                        .map(|cls| if self.frequencies[cls] > 0.0 { center[i] + scale[i] * means[cls][i] } else { f64::NAN })
                        .collect();
                    line(by_class(&col(c), &raw));
                }
            }
            ClassifierFit::NaiveBayes { gaussian, categorical, smoothing, var_smoothing, .. } => {
                let variant = match (gaussian.is_empty(), categorical.is_empty()) {
                    (false, true) => "Gaussian",
                    (true, false) => "categorical",
                    _ => "mixed",
                };
                line(format!("\nVariant: {variant} naive Bayes"));
                line(format!("bayes_smoothing={smoothing} bayes_var_smoothing={var_smoothing:e}"));
                if !gaussian.is_empty() {
                    line("\nGaussian means and variances:".into());
                    line(header());
                    for t in gaussian {
                        line(by_class(&format!("{} mean", col(t.col)), &t.mean));
                        line(by_class(&format!("{} var", col(t.col)), &t.var));
                    }
                }
                if !categorical.is_empty() {
                    line("\nSmoothed category probabilities:".into());
                    line(header());
                    for t in categorical {
                        for (code, _) in t.seen.iter().enumerate().filter(|(_, &s)| s) {
                            let values: Vec<f64> =
                                (0..k).map(|c| t.prob[c].get(code).copied().unwrap_or(f64::NAN)).collect();
                            line(by_class(&format!("{} = {}", col(t.col), level(t.col, code)), &values));
                        }
                    }
                }
            }
        }
        if !self.skipped_categorical.is_empty() {
            let names: Vec<String> = self.skipped_categorical.iter().map(|&c| col(c)).collect();
            line(format!("\nCategorical columns not used by this leaf: {}", names.join(", ")));
        }
        if let Some(reason) = &self.fallback_reason {
            line(format!("\nFallback: {reason}"));
        }
        out
    }
}

/// Inputs shared by every classifier fit.
pub struct ClassifierData<'a> {
    pub cols: &'a [Vec<Option<f64>>],
    /// Class index per row.
    pub y: &'a [f64],
    pub w: &'a [f64],
    pub rows: &'a [usize],
    pub chosen: &'a [usize],
    pub n_classes: usize,
}

pub fn fit(
    kind: ClassifierKind,
    data: &ClassifierData,
    params: &ClassifierParams,
    na_policy: LeafNaPolicy,
    l2: f64,
    standardize: bool,
) -> ClassifierModel {
    let k = data.n_classes;
    let rows: Vec<usize> = data.rows.iter().copied().filter(|&r| data.w[r] > 0.0).collect();
    let mut frequencies = vec![0.0; k];
    for &r in &rows {
        frequencies[data.y[r] as usize] += data.w[r];
    }
    let total: f64 = frequencies.iter().sum();
    for f in &mut frequencies {
        *f = if total > 0.0 { *f / total } else { 1.0 / k as f64 };
    }
    let mut model = ClassifierModel {
        kind,
        frequencies,
        cols: Vec::new(),
        skipped_categorical: Vec::new(),
        impute: Vec::new(),
        fit: ClassifierFit::Frequencies,
        fallback_reason: None,
    };
    if model.frequencies.iter().filter(|&&f| f > 0.0).count() < 2 {
        model.fallback_reason = Some("only one class in the leaf".into());
        return model;
    }
    let result = if kind == ClassifierKind::NaiveBayes {
        fit_naive_bayes(&mut model, data, &rows, params)
    } else {
        fit_dense(&mut model, data, &rows, params, na_policy, l2, standardize)
    };
    match result {
        Ok(fit) => model.fit = fit,
        Err(reason) => {
            model.cols.clear();
            model.impute.clear();
            model.fallback_reason = Some(reason);
        }
    }
    model
}

/// Ordinal and discriminant leaves: numeric columns, complete (or imputed) rows.
fn fit_dense(
    model: &mut ClassifierModel,
    data: &ClassifierData,
    rows: &[usize],
    params: &ClassifierParams,
    na_policy: LeafNaPolicy,
    l2: f64,
    standardize: bool,
) -> Result<ClassifierFit, String> {
    let impute = na_policy == LeafNaPolicy::ImputeLocal;
    let mut used = Vec::new();
    for &c in data.chosen {
        if params.categorical.iter().any(|&(j, _)| j == c) {
            model.skipped_categorical.push(c);
            continue;
        }
        let (mut sum, mut weight, mut lo, mut hi) = (0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY);
        for &r in rows {
            if let Some(v) = data.cols[c][r] {
                sum += data.w[r] * v;
                weight += data.w[r];
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        // A constant or unobserved column carries no evidence.
        if lo < hi {
            used.push(c);
            if impute {
                model.impute.push(sum / weight);
            }
        }
    }
    if used.is_empty() {
        return Err("no varying numeric leaf column".into());
    }
    let mut x = Vec::with_capacity(rows.len() * used.len());
    let (mut y, mut w) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
    'rows: for &r in rows {
        let start = x.len();
        for (i, &c) in used.iter().enumerate() {
            match data.cols[c][r].or_else(|| model.impute.get(i).copied()) {
                Some(v) => x.push(v),
                None => {
                    x.truncate(start);
                    continue 'rows;
                }
            }
        }
        y.push(data.y[r] as usize);
        w.push(data.w[r]);
    }
    let k = data.n_classes;
    let p = used.len();
    model.cols = used;
    let mut count = vec![0usize; k];
    for &c in &y {
        count[c] += 1;
    }
    if model.kind.is_ordinal() {
        if let Some(c) = count.iter().position(|&n| n < 2) {
            return Err(format!(
                "ordinal thresholds need at least 2 complete rows of every class; class index {c} has {}",
                count[c]
            ));
        }
        fit_ordinal(&x, &y, &w, p, k, model.kind == ClassifierKind::OrdinalProbit, l2, standardize)
    } else {
        if count.iter().filter(|&&n| n > 0).count() < 2 {
            return Err("fewer than 2 classes among complete rows".into());
        }
        let (fit, reason) = fit_discriminant(model.kind, &x, &y, &w, p, k, params, standardize)?;
        model.fallback_reason = reason;
        Ok(fit)
    }
}

/// Weighted total mean and variance of column `j` of a row-major matrix.
fn moments(x: &[f64], w: &[f64], p: usize, j: usize) -> (f64, f64) {
    let total: f64 = w.iter().sum();
    let mean = w.iter().enumerate().map(|(i, wi)| wi * x[i * p + j]).sum::<f64>() / total;
    let var = w.iter().enumerate().map(|(i, wi)| wi * (x[i * p + j] - mean).powi(2)).sum::<f64>() / total;
    (mean, var)
}

fn cholesky(a: &[f64], reference: &[f64]) -> Option<Vec<f64>> {
    let p = reference.len();
    let mut l = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..=i {
            let s: f64 = (0..j).map(|t| l[i * p + t] * l[j * p + t]).sum();
            if i == j {
                let d = a[i * p + i] - s;
                // A pivot this far below its diagonal is rank deficiency.
                if d.is_nan() || d <= 1e-10 * a[i * p + i].max(reference[i]) {
                    return None;
                }
                l[i * p + i] = d.sqrt();
            } else {
                l[i * p + j] = (a[i * p + j] - s) / l[j * p + j];
            }
        }
    }
    Some(l)
}

/// `(1 - g) a + g (trace(a) / p) I`.
fn shrink(a: &[f64], p: usize, g: f64) -> Vec<f64> {
    let mu = (0..p).map(|i| a[i * p + i]).sum::<f64>() / p as f64;
    let mut out: Vec<f64> = a.iter().map(|v| (1.0 - g) * v).collect();
    for i in 0..p {
        out[i * p + i] += g * mu;
    }
    out
}

fn fit_discriminant(
    kind: ClassifierKind,
    x: &[f64],
    y: &[usize],
    w: &[f64],
    p: usize,
    k: usize,
    params: &ClassifierParams,
    standardize: bool,
) -> Result<(ClassifierFit, Option<String>), String> {
    let n = y.len();
    let mut class_w = vec![0.0; k];
    let mut means = vec![vec![0.0; p]; k];
    for i in 0..n {
        class_w[y[i]] += w[i];
        for j in 0..p {
            means[y[i]][j] += w[i] * x[i * p + j];
        }
    }
    for c in 0..k {
        if class_w[c] > 0.0 {
            means[c].iter_mut().for_each(|m| *m /= class_w[c]);
        }
    }
    let total: f64 = class_w.iter().sum();
    let mut center = vec![0.0; p];
    let mut scale = vec![1.0; p];
    let mut floor = vec![0.0; p];
    let mut floored = false;
    for j in 0..p {
        let (mean, var) = moments(x, w, p, j);
        let within = (0..n).map(|i| w[i] * (x[i * p + j] - means[y[i]][j]).powi(2)).sum::<f64>() / total;
        center[j] = mean;
        // A column constant inside every class separates them exactly.
        floor[j] = 1e-9 * var;
        floored |= within <= floor[j];
        if standardize {
            scale[j] = within.max(floor[j]).sqrt();
            floor[j] /= scale[j] * scale[j];
        }
    }
    for c in 0..k {
        for j in 0..p {
            means[c][j] = if class_w[c] > 0.0 { (means[c][j] - center[j]) / scale[j] } else { 0.0 };
        }
    }
    let residual = |i: usize| -> Vec<f64> {
        (0..p).map(|j| (x[i * p + j] - center[j]) / scale[j] - means[y[i]][j]).collect()
    };
    let mut scatter = vec![vec![0.0; p * p]; k];
    for i in 0..n {
        let r = residual(i);
        for a in 0..p {
            for b in 0..p {
                scatter[y[i]][a * p + b] += w[i] * r[a] * r[b];
            }
        }
    }
    let mut pooled = vec![0.0; p * p];
    for s in &scatter {
        pooled.iter_mut().zip(s).for_each(|(a, b)| *a += b / total);
    }
    let floor_diag = |a: &mut Vec<f64>| {
        for j in 0..p {
            a[j * p + j] = a[j * p + j].max(floor[j]);
        }
    };

    let mut shrinkage = None;
    let covariances: Vec<Option<Vec<f64>>> = if kind == ClassifierKind::Lda {
        let s = params.lda_shrinkage.unwrap_or_else(|| {
            // Ledoit-Wolf (2004), target mu * I, with weights as row counts.
            let target = shrink(&pooled, p, 1.0);
            let d2: f64 = pooled.iter().zip(&target).map(|(a, b)| (a - b) * (a - b)).sum();
            let mut b2 = 0.0;
            for i in 0..n {
                let r = residual(i);
                let mut dist = 0.0;
                for a in 0..p {
                    for b in 0..p {
                        dist += (r[a] * r[b] - pooled[a * p + b]).powi(2);
                    }
                }
                b2 += w[i] * dist;
            }
            b2 /= total * total;
            if d2 > 0.0 {
                (b2 / d2).min(1.0)
            } else {
                0.0
            }
        });
        shrinkage = Some(s);
        let mut cov = shrink(&pooled, p, s);
        floor_diag(&mut cov);
        class_w.iter().map(|&cw| (cw > 0.0).then(|| cov.clone())).collect()
    } else {
        let lambda = params.rda_lambda;
        (0..k)
            .map(|c| {
                (class_w[c] > 0.0).then(|| {
                    let denom = (1.0 - lambda) * class_w[c] + lambda * total;
                    let mixed: Vec<f64> = scatter[c]
                        .iter()
                        .zip(&pooled)
                        .map(|(s, s_pooled)| ((1.0 - lambda) * s + lambda * s_pooled * total) / denom)
                        .collect();
                    shrink(&mixed, p, params.rda_gamma)
                })
            })
            .collect()
    };

    let mut reason = (floored && kind == ClassifierKind::Lda)
        .then(|| "a column has no within-class variance; its variance was floored".to_string());
    // Pivots are judged against the pooled variance too, so that rounding noise
    // in a column constant within one class does not count as variance.
    let reference: Vec<f64> = (0..p).map(|j| pooled[j * p + j].max(floor[j])).collect();
    let mut chol: Option<Vec<Vec<f64>>> = covariances
        .iter()
        .map(|cov| cov.as_ref().map_or(Some(Vec::new()), |c| cholesky(c, &reference)))
        .collect();
    if chol.is_none() && kind == ClassifierKind::Rda {
        let bad = covariances
            .iter()
            .position(|cov| cov.as_ref().is_some_and(|c| cholesky(c, &reference).is_none()))
            .unwrap_or(0);
        return Err(format!(
            "singular covariance for class index {bad}; raise rda_gamma or rda_lambda"
        ));
    }
    if chol.is_none() {
        let mut diag = shrink(&pooled, p, 0.0);
        for a in 0..p {
            for b in 0..p {
                if a != b {
                    diag[a * p + b] = 0.0;
                }
            }
        }
        floor_diag(&mut diag);
        let l = cholesky(&diag, &reference).ok_or("singular covariance, also on its diagonal")?;
        chol = Some(class_w.iter().map(|&cw| if cw > 0.0 { l.clone() } else { Vec::new() }).collect());
        reason = Some("singular covariance; used diagonal LDA".into());
        shrinkage = None;
    }
    let priors = class_w.iter().map(|cw| cw / total).collect();
    Ok((
        ClassifierFit::Discriminant {
            priors,
            center,
            scale,
            means,
            chol: chol.unwrap_or_default(),
            shrinkage,
            rda: (kind == ClassifierKind::Rda).then_some((params.rda_lambda, params.rda_gamma)),
        },
        reason,
    ))
}

fn cdf(t: f64, probit: bool) -> f64 {
    if probit {
        0.5 * statrs::function::erf::erfc(-t / std::f64::consts::SQRT_2)
    } else {
        1.0 / (1.0 + (-t).exp())
    }
}

/// Latent density and its derivative (both zero at infinity).
fn density(t: f64, probit: bool) -> (f64, f64) {
    if !t.is_finite() {
        return (0.0, 0.0);
    }
    if probit {
        let f = (-0.5 * t * t).exp() / (2.0 * std::f64::consts::PI).sqrt();
        (f, -t * f)
    } else {
        let f = cdf(t, false) * cdf(-t, false);
        (f, f * (cdf(-t, false) - cdf(t, false)))
    }
}

/// `F(hi) - F(lo)`, taken from the tail with the smaller values.
fn interval(lo: f64, hi: f64, probit: bool) -> f64 {
    if lo > 0.0 {
        cdf(-lo, probit) - cdf(-hi, probit)
    } else {
        cdf(hi, probit) - cdf(lo, probit)
    }
}

/// Penalized maximum likelihood by Newton's method with step halving. The
/// negative log likelihood is convex in (thresholds, coefficients) for both links.
fn fit_ordinal(
    x: &[f64],
    y: &[usize],
    w: &[f64],
    p: usize,
    k: usize,
    probit: bool,
    l2: f64,
    standardize: bool,
) -> Result<ClassifierFit, String> {
    let n = y.len();
    let cuts = k - 1;
    let (mut mean, mut sd) = (vec![0.0; p], vec![1.0; p]);
    for j in 0..p {
        let (m, v) = moments(x, w, p, j);
        mean[j] = m;
        if standardize {
            sd[j] = v.sqrt();
        }
    }
    // Centering only moves the thresholds; it keeps the Hessian well conditioned.
    let z: Vec<f64> = (0..n * p).map(|i| (x[i] - mean[i % p]) / sd[i % p]).collect();
    let dim = cuts + p;
    let total: f64 = w.iter().sum();
    let mut theta = vec![0.0; dim];
    let mut cumulative = 0.0;
    for j in 0..cuts {
        cumulative += (0..n).filter(|&i| y[i] == j).map(|i| w[i]).sum::<f64>() / total;
        theta[j] = (cumulative / (1.0 - cumulative)).ln() / if probit { 1.6 } else { 1.0 };
    }
    let bounds = |t: &[f64], i: usize| {
        let eta: f64 = (0..p).map(|j| z[i * p + j] * t[cuts + j]).sum();
        let c = y[i];
        (
            if c == 0 { f64::NEG_INFINITY } else { t[c - 1] - eta },
            if c == cuts { f64::INFINITY } else { t[c] - eta },
        )
    };
    let objective = |t: &[f64]| -> f64 {
        if t[..cuts].windows(2).any(|pair| pair[0] >= pair[1]) {
            return f64::INFINITY;
        }
        let mut value = 0.5 * l2 * t[cuts..].iter().map(|b| b * b).sum::<f64>();
        for i in 0..n {
            let (lo, hi) = bounds(t, i);
            value -= w[i] * interval(lo, hi, probit).max(1e-300).ln();
        }
        value
    };
    let mut value = objective(&theta);
    let (mut iterations, mut converged) = (0, false);
    let mut stalled = false;
    while iterations < 100 && !converged && !stalled {
        iterations += 1;
        let mut grad = vec![0.0; dim];
        let mut hess = nalgebra::DMatrix::<f64>::zeros(dim, dim);
        for j in 0..p {
            grad[cuts + j] = l2 * theta[cuts + j];
            hess[(cuts + j, cuts + j)] = l2;
        }
        for i in 0..n {
            let (lo, hi) = bounds(&theta, i);
            let prob = interval(lo, hi, probit).max(1e-300);
            let ((f_lo, d_lo), (f_hi, d_hi)) = (density(lo, probit), density(hi, probit));
            // Derivatives of P with respect to its two bounds, as sparse vectors.
            let mut up = vec![0.0; dim];
            let mut low = vec![0.0; dim];
            let c = y[i];
            if c < cuts {
                up[c] = 1.0;
                (0..p).for_each(|j| up[cuts + j] = -z[i * p + j]);
            }
            if c > 0 {
                low[c - 1] = 1.0;
                (0..p).for_each(|j| low[cuts + j] = -z[i * p + j]);
            }
            let dp: Vec<f64> = (0..dim).map(|a| f_hi * up[a] - f_lo * low[a]).collect();
            for a in 0..dim {
                grad[a] -= w[i] * dp[a] / prob;
                for b in 0..dim {
                    hess[(a, b)] += w[i]
                        * (dp[a] * dp[b] / (prob * prob) - (d_hi * up[a] * up[b] - d_lo * low[a] * low[b]) / prob);
                }
            }
        }
        let g = nalgebra::DVector::from_column_slice(&grad);
        let step = hess
            .clone()
            .cholesky()
            .or_else(|| (hess + nalgebra::DMatrix::identity(dim, dim) * 1e-8).cholesky())
            .ok_or("ordinal Hessian is singular (try l2 > 0)")?
            .solve(&g);
        converged = step.amax() < 1e-10;
        let mut length = 1.0;
        loop {
            let next: Vec<f64> = (0..dim).map(|a| theta[a] - length * step[a]).collect();
            let next_value = objective(&next);
            // Rounding can raise a converged objective in the last digits.
            if next_value <= value + 1e-12 * value.abs() {
                theta = next;
                value = next_value;
                break;
            }
            length *= 0.5;
            if length < 1e-8 {
                converged = step.amax() < 1e-6;
                stalled = true;
                break;
            }
        }
    }
    let coef: Vec<f64> = (0..p).map(|j| theta[cuts + j] / sd[j]).collect();
    let shift: f64 = coef.iter().zip(&mean).map(|(b, m)| b * m).sum();
    let thresholds = theta[..cuts].iter().map(|t| t + shift).collect();
    let nll = value - 0.5 * l2 * theta[cuts..].iter().map(|b| b * b).sum::<f64>();
    Ok(ClassifierFit::Ordinal { thresholds, coef, converged, iterations, nll })
}

/// Missing values add no term, at fit and at predict time.
fn fit_naive_bayes(
    model: &mut ClassifierModel,
    data: &ClassifierData,
    rows: &[usize],
    params: &ClassifierParams,
) -> Result<ClassifierFit, String> {
    let k = data.n_classes;
    let alpha = params.bayes_smoothing;
    let mut class_w = vec![0.0; k];
    for &r in rows {
        class_w[data.y[r] as usize] += data.w[r];
    }
    let present = class_w.iter().filter(|&&v| v > 0.0).count() as f64;
    let total: f64 = class_w.iter().sum();
    let priors = class_w
        .iter()
        .map(|&cw| if cw > 0.0 { (cw + alpha) / (total + alpha * present) } else { 0.0 })
        .collect();

    let (mut gaussian, mut categorical) = (Vec::new(), Vec::new());
    let mut max_var: f64 = 0.0;
    for &c in data.chosen {
        let column = &data.cols[c];
        if let Some(&(_, levels)) = params.categorical.iter().find(|&&(j, _)| j == c) {
            let mut counts = vec![vec![0.0; levels]; k];
            for &r in rows {
                if let Some(v) = column[r] {
                    counts[data.y[r] as usize][v as usize] += data.w[r];
                }
            }
            let seen: Vec<bool> = (0..levels).map(|l| counts.iter().any(|row| row[l] > 0.0)).collect();
            if seen.iter().filter(|&&s| s).count() < 2 {
                continue;
            }
            let prob = counts
                .iter()
                .enumerate()
                .map(|(cls, row)| {
                    if class_w[cls] <= 0.0 {
                        return Vec::new();
                    }
                    let n: f64 = row.iter().sum();
                    let denom = n + alpha * levels as f64;
                    row.iter().map(|v| if denom > 0.0 { (v + alpha) / denom } else { 1.0 }).collect()
                })
                .collect();
            categorical.push(CategoricalTerm { col: c, prob, seen });
        } else {
            let (mut sum, mut weight) = (vec![0.0; k], vec![0.0; k]);
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &r in rows {
                if let Some(v) = column[r] {
                    let cls = data.y[r] as usize;
                    sum[cls] += data.w[r] * v;
                    weight[cls] += data.w[r];
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            // Constant, or unobserved for a present class: no comparable evidence.
            if lo >= hi || (0..k).any(|cls| class_w[cls] > 0.0 && weight[cls] <= 0.0) {
                continue;
            }
            let mean: Vec<f64> = (0..k).map(|cls| if weight[cls] > 0.0 { sum[cls] / weight[cls] } else { 0.0 }).collect();
            let mut var = vec![0.0; k];
            let all: f64 = weight.iter().sum();
            let grand = sum.iter().sum::<f64>() / all;
            let mut spread = 0.0;
            for &r in rows {
                if let Some(v) = column[r] {
                    let cls = data.y[r] as usize;
                    var[cls] += data.w[r] * (v - mean[cls]).powi(2) / weight[cls];
                    spread += data.w[r] * (v - grand).powi(2) / all;
                }
            }
            max_var = max_var.max(spread);
            gaussian.push(GaussianTerm { col: c, mean, var });
        }
    }
    let floor = params.bayes_var_smoothing * max_var;
    for term in &mut gaussian {
        term.var.iter_mut().for_each(|v| *v += floor);
    }
    let n_gaussian = gaussian.len();
    gaussian.retain(|t| (0..k).all(|cls| class_w[cls] <= 0.0 || t.var[cls] > 0.0));
    if gaussian.len() < n_gaussian {
        model.fallback_reason =
            Some("columns with zero class variance were left out (set bayes_var_smoothing > 0)".into());
    }
    model.cols = gaussian.iter().map(|t| t.col).chain(categorical.iter().map(|t| t.col)).collect();
    model.cols.sort_unstable();
    if model.cols.is_empty() {
        return Err("no varying leaf column".into());
    }
    Ok(ClassifierFit::NaiveBayes {
        priors,
        gaussian,
        categorical,
        smoothing: alpha,
        var_smoothing: params.bayes_var_smoothing,
    })
}

/// `None` when every class has zero likelihood.
fn softmax(log: &[f64]) -> Option<Vec<f64>> {
    let max = log.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return None;
    }
    let exp: Vec<f64> = log.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    Some(exp.into_iter().map(|v| v / sum).collect())
}
