//! Accelerated failure time: censored maximum likelihood for
//! `ln T = intercept + x'coef + scale * error`, as R's `survreg`.
//!
//! An event adds the log density, a censored row the log survival, each times
//! its weight. Newton's method on (intercept, coef, ln scale), with damping
//! where the likelihood is not concave. The reported `ln t` Jacobian is left
//! out: it does not depend on the parameters.

use crate::node_stats::AftDist;

/// One row: time, event (0 censored), weight and its predictors.
pub(crate) struct AftRow<'a> {
    pub time: f64,
    pub event: bool,
    pub weight: f64,
    pub x: &'a [f64],
}

pub(crate) struct AftFit {
    pub intercept: f64,
    pub coef: Vec<f64>,
    pub scale: f64,
}

/// `ln(1 + e^z)`.
pub(crate) fn softplus(z: f64) -> f64 {
    if z > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    }
}

/// `ln(1 - Phi(z))` of the standard normal, also far in the tail.
pub(crate) fn normal_log_survival(z: f64) -> f64 {
    if z < 30.0 {
        (0.5 * statrs::function::erf::erfc(z / std::f64::consts::SQRT_2)).ln()
    } else {
        -0.5 * z * z - (z * (2.0 * std::f64::consts::PI).sqrt()).ln() + (-1.0 / (z * z)).ln_1p()
    }
}

/// Log contribution of the standardised residual `z` (density for an event,
/// survival otherwise) with its first two derivatives.
fn term(dist: AftDist, z: f64, event: bool) -> (f64, f64, f64) {
    match dist {
        AftDist::Weibull => {
            let e = z.exp();
            if event {
                (z - e, 1.0 - e, -e)
            } else {
                (-e, -e, -e)
            }
        }
        AftDist::LogNormal => {
            let log_density = -0.5 * z * z - 0.5 * (2.0 * std::f64::consts::PI).ln();
            if event {
                (log_density, -z, -1.0)
            } else {
                let s = normal_log_survival(z);
                let h = (log_density - s).exp();
                (s, -h, -h * (h - z))
            }
        }
        AftDist::LogLogistic => {
            let f = 1.0 / (1.0 + (-z).exp());
            if event {
                (z - 2.0 * softplus(z), 1.0 - 2.0 * f, -2.0 * f * (1.0 - f))
            } else {
                (-softplus(z), -f, -f * (1.0 - f))
            }
        }
    }
}

/// Fit one leaf. `l2` penalises the coefficients (not the intercept or the
/// scale) as `0.5 * l2 * b^2`, on standardised columns when `standardize`.
pub(crate) fn fit_aft(rows: &[AftRow], p: usize, dist: AftDist, l2: f64, standardize: bool) -> Result<AftFit, String> {
    // A censored row at time 0 says nothing; an event there has no log time.
    let rows: Vec<&AftRow> = rows.iter().filter(|r| r.weight > 0.0 && (r.event || r.time > 0.0)).collect();
    if rows.iter().any(|r| r.event && r.time <= 0.0) {
        return Err("an event at time 0 has no log time".into());
    }
    if !rows.iter().any(|r| r.event) {
        return Err("no events".into());
    }
    let total: f64 = rows.iter().map(|r| r.weight).sum();
    let mean_of = |f: &dyn Fn(&AftRow) -> f64| rows.iter().map(|r| r.weight * f(r)).sum::<f64>() / total;
    let y_mean = mean_of(&|r| r.time.ln());
    let y_sd = mean_of(&|r| (r.time.ln() - y_mean).powi(2)).sqrt();
    // Columns are centred and scaled for conditioning; constant ones keep a 0.
    let (mut used, mut mean, mut sd) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..p {
        if rows.iter().all(|r| r.x[j] == rows[0].x[j]) {
            continue;
        }
        let m = mean_of(&|r| r.x[j]);
        let s = mean_of(&|r| (r.x[j] - m).powi(2)).sqrt();
        if s > 0.0 {
            used.push(j);
            mean.push(m);
            sd.push(s);
        }
    }
    let q = used.len();
    let dim = q + 2;
    let design: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| {
            std::iter::once(1.0)
                .chain((0..q).map(|k| (r.x[used[k]] - mean[k]) / sd[k]))
                .collect()
        })
        .collect();
    let y: Vec<f64> = rows.iter().map(|r| r.time.ln() - y_mean).collect();
    let penalty: Vec<f64> = sd.iter().map(|s| if standardize { l2 } else { l2 / (s * s) }).collect();

    let objective = |t: &[f64]| -> f64 {
        let scale = t[q + 1].exp();
        let mut value: f64 = (0..q).map(|k| 0.5 * penalty[k] * t[k + 1] * t[k + 1]).sum();
        for ((x, &y), r) in design.iter().zip(&y).zip(&rows) {
            let eta: f64 = x.iter().zip(t).map(|(a, b)| a * b).sum();
            let (g, ..) = term(dist, (y - eta) / scale, r.event);
            value -= r.weight * (g - if r.event { t[q + 1] } else { 0.0 });
        }
        value
    };

    let mut theta = vec![0.0; dim];
    theta[q + 1] = y_sd.max(1e-3).ln();
    // The extreme value error is centred below 0; start where it fits.
    if dist == AftDist::Weibull {
        theta[0] = 0.5772 * theta[q + 1].exp();
    }
    let mut value = objective(&theta);
    let mut damping = 0.0;
    for _ in 0..200 {
        let scale = theta[q + 1].exp();
        let mut grad = nalgebra::DVector::<f64>::zeros(dim);
        let mut hess = nalgebra::DMatrix::<f64>::zeros(dim, dim);
        for k in 0..q {
            grad[k + 1] = penalty[k] * theta[k + 1];
            hess[(k + 1, k + 1)] = penalty[k];
        }
        for ((x, &y), r) in design.iter().zip(&y).zip(&rows) {
            let eta: f64 = x.iter().zip(&theta).map(|(a, b)| a * b).sum();
            let z = (y - eta) / scale;
            let (_, d1, d2) = term(dist, z, r.event);
            let w = r.weight;
            let s = q + 1;
            for (a, &xa) in x.iter().enumerate() {
                grad[a] += w * d1 * xa / scale;
                for (b, &xb) in x.iter().enumerate() {
                    hess[(a, b)] -= w * d2 * xa * xb / (scale * scale);
                }
                let cross = w * (d2 * z + d1) * xa / scale;
                hess[(a, s)] -= cross;
                hess[(s, a)] -= cross;
            }
            grad[s] += w * (d1 * z + if r.event { 1.0 } else { 0.0 });
            hess[(s, s)] -= w * (d2 * z * z + d1 * z);
        }
        let flat = grad.amax() <= 1e-9 * total;
        let identity = nalgebra::DMatrix::<f64>::identity(dim, dim);
        let Some(chol) = (&hess + &identity * damping).cholesky() else {
            damping = (damping * 10.0).max(1e-8 * total);
            continue;
        };
        let mut step = chol.solve(&grad);
        let largest = step.amax();
        if flat && largest < 1e-7 {
            let coef = {
                let mut coef = vec![0.0; p];
                for k in 0..q {
                    coef[used[k]] = theta[k + 1] / sd[k];
                }
                coef
            };
            let shift: f64 = (0..q).map(|k| coef[used[k]] * mean[k]).sum();
            return Ok(AftFit { intercept: theta[0] + y_mean - shift, coef, scale });
        }
        if largest > 2.0 {
            step *= 2.0 / largest;
        }
        let mut length = 1.0;
        loop {
            let next: Vec<f64> = (0..dim).map(|a| theta[a] - length * step[a]).collect();
            let next_value = objective(&next);
            // Rounding can raise a converged objective in the last digits.
            if next_value <= value + 1e-12 * value.abs() {
                theta = next;
                value = next_value;
                damping *= 0.1;
                break;
            }
            length *= 0.5;
            if length < 1e-10 {
                damping = (damping * 10.0).max(1e-8 * total);
                break;
            }
        }
        // Times fitted exactly: the likelihood has no maximum.
        if theta[q + 1] < (1e-6_f64).ln() {
            return Err("the scale went to zero: the event times are fitted exactly".into());
        }
    }
    Err("the likelihood did not reach a maximum (a coefficient may be growing without bound)".into())
}
