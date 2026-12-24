//! Quantile regression problem formulations, smoothed pinball surrogate,
//! L-BFGS solver, and quantile crossing diagnostics (Spec 27 Phase 2).

use crate::solver::design::DesignMatrix;
use crate::solver::generic::{require_dimension, require_finite, Bounds, Objective, ObjectiveError, SmoothObjective};

/// Computes the asymmetric quantile weight for a given residual:
///
/// $$w_\tau(r) = \begin{cases} \tau & \text{if } r \ge 0 \\ 1 - \tau & \text{if } r < 0 \end{cases}$$
#[inline]
pub fn asymmetric_weight(r: f64, tau: f64) -> f64 {
    if r >= 0.0 {
        tau
    } else {
        1.0 - tau
    }
}

/// Evaluates exact check (pinball) loss:
///
/// $$\rho_\tau(r) = r \cdot (\tau - \mathbb{1}(r < 0)) = \begin{cases} \tau r & \text{if } r \ge 0 \\ (1 - \tau)(-r) & \text{if } r < 0 \end{cases}$$
#[inline]
pub fn pinball_loss(r: f64, tau: f64) -> f64 {
    r * (tau - if r < 0.0 { 1.0 } else { 0.0 })
}

/// Evaluates smoothed surrogate pinball loss and its first derivative with respect to residual $r$
/// using a quadratic splice within $[-\epsilon, \epsilon]$:
///
/// - For $r > \epsilon$: $q_\tau(r) = \tau r, \quad q'_\tau(r) = \tau$
/// - For $r < -\epsilon$: $q_\tau(r) = (1 - \tau)(-r), \quad q'_\tau(r) = \tau - 1$
/// - For $|r| \le \epsilon$: $q_\tau(r) = \frac{r^2}{4\epsilon} + (\tau - 0.5)r + \frac{\epsilon}{4}, \quad q'_\tau(r) = \frac{r}{2\epsilon} + (\tau - 0.5)$
///
/// This surrogate is $C^1$ smooth everywhere, continuous in value and gradient across boundaries $\pm \epsilon$.
#[inline]
pub fn smoothed_pinball_loss(r: f64, tau: f64, eps: f64) -> (f64, f64) {
    let eps = if eps > 0.0 { eps } else { 1e-4 };
    if r > eps {
        (tau * r, tau)
    } else if r < -eps {
        ((1.0 - tau) * (-r), tau - 1.0)
    } else {
        let q = (r * r) / (4.0 * eps) + (tau - 0.5) * r + 0.25 * eps;
        let dq = r / (2.0 * eps) + (tau - 0.5);
        (q, dq)
    }
}

/// Evaluates total smoothed quantile loss and gradient vector over a `DesignMatrix`.
pub fn eval_quantile_loss_and_grad<D: DesignMatrix>(
    design: &D,
    tau: f64,
    eps: f64,
    beta: &[f64],
    l2: f64,
    grad: &mut [f64],
    row_buf: &mut [f64],
) -> f64 {
    let n = design.n_rows();
    let p = design.n_features();
    grad.fill(0.0);
    let mut total_loss = 0.0;

    for i in 0..n {
        let wi = design.get_weight(i);
        if wi <= 0.0 {
            continue;
        }
        let yi = design.get_y(i);
        let eta = design.eval_row(i, beta);
        let residual = yi - eta;
        let (q_loss, dq_dr) = smoothed_pinball_loss(residual, tau, eps);
        total_loss += wi * q_loss;

        // Gradient w.r.t beta: d(loss)/d(beta_j) = wi * dq/dr * (-x_ij) = -wi * dq/dr * x_ij
        let factor = -wi * dq_dr;
        design.copy_design_row(i, row_buf);
        for j in 0..p {
            grad[j] += factor * row_buf[j];
        }
    }

    // L2 Ridge penalty on non-intercept coefficients
    if l2 > 0.0 {
        for j in 1..p {
            total_loss += 0.5 * l2 * beta[j] * beta[j];
            grad[j] += l2 * beta[j];
        }
    }

    total_loss
}

/// Evaluates total smoothed quantile loss only (used in backtracking line search).
pub fn eval_quantile_loss<D: DesignMatrix>(
    design: &D,
    tau: f64,
    eps: f64,
    beta: &[f64],
    l2: f64,
) -> f64 {
    let n = design.n_rows();
    let p = design.n_features();
    let mut total_loss = 0.0;

    for i in 0..n {
        let wi = design.get_weight(i);
        if wi <= 0.0 {
            continue;
        }
        let yi = design.get_y(i);
        let eta = design.eval_row(i, beta);
        let residual = yi - eta;
        let (q_loss, _) = smoothed_pinball_loss(residual, tau, eps);
        total_loss += wi * q_loss;
    }

    if l2 > 0.0 {
        for j in 1..p {
            total_loss += 0.5 * l2 * beta[j] * beta[j];
        }
    }

    total_loss
}

/// Smoothed quantile regression objective implementing the generic optimization traits
/// [`Objective`] and [`SmoothObjective`].
pub struct SmoothedQuantileObjective<'a, D: DesignMatrix> {
    pub design: &'a D,
    pub tau: f64,
    pub eps: f64,
    pub l2: f64,
    bounds: Bounds,
}

impl<'a, D: DesignMatrix> SmoothedQuantileObjective<'a, D> {
    /// Creates a new smoothed quantile regression objective.
    pub fn new(design: &'a D, tau: f64, eps: f64, l2: f64) -> Self {
        let p = design.n_features();
        Self {
            design,
            tau,
            eps: if eps > 0.0 { eps } else { 1e-4 },
            l2: l2.max(0.0),
            bounds: Bounds::unbounded(p),
        }
    }
}

impl<D: DesignMatrix> Objective for SmoothedQuantileObjective<'_, D> {
    fn dim(&self) -> usize {
        self.design.n_features()
    }

    fn bounds(&self) -> &Bounds {
        &self.bounds
    }

    fn value(&self, x: &[f64]) -> Result<f64, ObjectiveError> {
        require_dimension(self.dim(), x)?;
        let loss = eval_quantile_loss(self.design, self.tau, self.eps, x, self.l2);
        require_finite(loss)
    }
}

impl<D: DesignMatrix> SmoothObjective for SmoothedQuantileObjective<'_, D> {
    fn gradient(&self, x: &[f64]) -> Result<Vec<f64>, ObjectiveError> {
        require_dimension(self.dim(), x)?;
        let p = self.dim();
        let mut grad = vec![0.0; p];
        let mut row_buf = vec![0.0; p];
        let loss = eval_quantile_loss_and_grad(
            self.design,
            self.tau,
            self.eps,
            x,
            self.l2,
            &mut grad,
            &mut row_buf,
        );
        require_finite(loss)?;
        for &g in &grad {
            require_finite(g)?;
        }
        Ok(grad)
    }
}

/// Design with columns and response brought to unit scale, so that tolerances
/// and smoothing constants mean the same thing in any unit.
pub(crate) struct UnitScale {
    /// Standardized rows `[1, x...]` for positive-weight observations.
    pub rows: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    pub w: Vec<f64>,
    center: Vec<f64>,
    pub x_scale: Vec<f64>,
    y_center: f64,
    pub y_scale: f64,
}

impl UnitScale {
    pub fn new<D: DesignMatrix>(design: &D) -> Result<Self, String> {
        let p = design.n_features();
        let (mut rows, mut y, mut w) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..design.n_rows() {
            let wi = design.get_weight(i);
            if wi > 0.0 {
                let mut row = vec![0.0; p];
                design.copy_design_row(i, &mut row);
                rows.push(row);
                y.push(design.get_y(i));
                w.push(wi);
            }
        }
        if rows.is_empty() || p == 0 {
            return Err("empty design matrix".into());
        }
        let total: f64 = w.iter().sum();
        let mean = |v: &dyn Fn(usize) -> f64| (0..w.len()).map(|i| w[i] * v(i)).sum::<f64>() / total;
        let mut center = vec![0.0; p];
        let mut x_scale = vec![1.0; p];
        for j in 1..p {
            let m = mean(&|i| rows[i][j]);
            let sd = mean(&|i| (rows[i][j] - m).powi(2)).sqrt();
            if sd > 1e-12 * m.abs() {
                center[j] = m;
                x_scale[j] = sd;
            }
        }
        let pairs: Vec<(f64, f64)> = y.iter().copied().zip(w.iter().copied()).collect();
        let y_center = crate::stats::w_median(&pairs);
        let spread = mean(&|i| (y[i] - y_center).abs());
        let y_scale = if spread > 0.0 { spread } else { 1.0 };
        for row in &mut rows {
            for j in 1..p {
                row[j] = (row[j] - center[j]) / x_scale[j];
            }
        }
        for v in &mut y {
            *v = (*v - y_center) / y_scale;
        }
        if !y_scale.is_finite() || !y.iter().chain(rows.iter().flatten()).all(|v| v.is_finite()) {
            return Err("design values are too large to standardize".into());
        }
        Ok(Self { rows, y, w, center, x_scale, y_center, y_scale })
    }

    pub fn residual(&self, i: usize, beta: &[f64]) -> f64 {
        self.y[i] - self.rows[i].iter().zip(beta).map(|(x, b)| x * b).sum::<f64>()
    }

    /// Coefficients on the original scale.
    pub fn unscale(&self, beta: &[f64]) -> Vec<f64> {
        let mut out: Vec<f64> = beta.iter().zip(&self.x_scale).map(|(b, s)| b * self.y_scale / s).collect();
        out[0] = beta[0] * self.y_scale + self.y_center
            - (1..beta.len()).map(|j| out[j] * self.center[j]).sum::<f64>();
        out
    }
}

/// Solves the weighted ridge normal equations `(X'VX + diag(penalty)) b = X'Vy + offset`.
pub(crate) fn weighted_step(data: &UnitScale, v: &[f64], offset: &[f64], penalty: &[f64]) -> Option<Vec<f64>> {
    let p = penalty.len();
    let mut g = vec![vec![0.0; p]; p];
    let mut c = offset.to_vec();
    for (i, row) in data.rows.iter().enumerate() {
        for j in 0..p {
            c[j] += v[i] * row[j] * data.y[i];
            for k in 0..p {
                g[j][k] += v[i] * row[j] * row[k];
            }
        }
    }
    for j in 0..p {
        // A tiny relative jitter keeps constant or duplicated columns solvable.
        g[j][j] += penalty[j] + 1e-12 * g[j][j].max(1.0);
    }
    crate::solver::problems::nnls::solve_cholesky(&g, &c)
}

/// Quantile regression by the Hunter-Lange majorize-minimize iteration with a
/// shrinking smoothing constant. `l2` is the ridge penalty on the original scale.
pub fn solve_quantile_mm<D: DesignMatrix>(
    design: &D,
    tau: f64,
    l2: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, String> {
    solve_quantile_mm_report(design, tau, l2, max_iter, tol).map(|(beta, _)| beta)
}

pub(crate) fn solve_quantile_mm_report<D: DesignMatrix>(
    design: &D,
    tau: f64,
    l2: f64,
    max_iter: usize,
    tol: f64,
) -> Result<(Vec<f64>, crate::solver::Convergence), String> {
    if !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
        return Err(format!("quantile tau must be in [0, 1], got {tau}"));
    }
    let data = UnitScale::new(design)?;
    let p = design.n_features();
    let penalty: Vec<f64> = (0..p)
        .map(|j| if j == 0 { 0.0 } else { l2.max(0.0) * data.y_scale / data.x_scale[j].powi(2) })
        .collect();
    let mut offset = vec![0.0; p];
    for (i, row) in data.rows.iter().enumerate() {
        for j in 0..p {
            offset[j] += data.w[i] * (tau - 0.5) * row[j];
        }
    }
    let objective = |beta: &[f64]| -> f64 {
        let loss: f64 = (0..data.y.len()).map(|i| data.w[i] * pinball_loss(data.residual(i, beta), tau)).sum();
        loss + 0.5 * beta.iter().zip(&penalty).map(|(b, l)| l * b * b).sum::<f64>()
    };
    let mut beta = vec![0.0; p];
    let mut loss = objective(&beta);
    let mut eps = 1.0;
    let mut gap = 0.0;
    for iter in 1..=max_iter {
        let v: Vec<f64> = (0..data.y.len())
            .map(|i| data.w[i] / (2.0 * (eps + data.residual(i, &beta).abs())))
            .collect();
        let next = weighted_step(&data, &v, &offset, &penalty)
            .ok_or_else(|| "quantile normal equations are singular".to_string())?;
        let next_loss = objective(&next);
        gap = (loss - next_loss).abs();
        beta = next;
        loss = next_loss;
        if eps <= 1e-9 && gap <= tol * (1.0 + loss.abs()) {
            return Ok((data.unscale(&beta), crate::solver::Convergence::tolerance(iter).with_gap(gap * data.y_scale)));
        }
        eps = (eps * 0.7).max(1e-9);
    }
    Ok((data.unscale(&beta), crate::solver::Convergence::limit(max_iter).with_gap(gap * data.y_scale)))
}

/// Orders predictions across quantile levels row by row (monotone
/// rearrangement). `preds[t][i]` is the prediction of level `taus[t]` for row
/// `i`; the values of each row are reassigned so a larger tau never predicts lower.
pub fn enforce_quantile_order(preds: &[Vec<f64>], taus: &[f64]) -> Result<Vec<Vec<f64>>, String> {
    if preds.len() != taus.len() || taus.is_empty() {
        return Err("one prediction column is required per tau".into());
    }
    let n = preds[0].len();
    if preds.iter().any(|c| c.len() != n) {
        return Err("prediction columns must have equal length".into());
    }
    let mut order: Vec<usize> = (0..taus.len()).collect();
    order.sort_by(|&a, &b| taus[a].total_cmp(&taus[b]));
    let mut out = preds.to_vec();
    for i in 0..n {
        let mut values: Vec<f64> = preds.iter().map(|c| c[i]).collect();
        values.sort_by(f64::total_cmp);
        for (&t, v) in order.iter().zip(values) {
            out[t][i] = v;
        }
    }
    Ok(out)
}

/// Summary report of row-level quantile crossings across multiple evaluated quantiles.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct QuantileCrossingReport {
    /// Total number of inverted pairs detected: $\hat{Q}_{\tau_1} > \hat{Q}_{\tau_2}$ for $\tau_1 < \tau_2$.
    pub n_crossings: usize,
    /// Number of rows exhibiting at least one crossing.
    pub n_violating_rows: usize,
    /// Rate of violating pairs over all evaluated pairs across all rows: $\frac{\text{crossings}}{N \cdot \binom{T}{2}}$.
    pub crossing_rate: f64,
    /// Maximum crossing violation magnitude: $\max(\hat{Q}_{\tau_1} - \hat{Q}_{\tau_2})_+$.
    pub max_violation: f64,
    /// Detailed record of violations: `(row_idx, tau_lo_idx, tau_hi_idx)`.
    pub crossings: Vec<(usize, usize, usize)>,
}

/// Detects row-level quantile crossing violations ($\hat{Q}_{\tau_1} > \hat{Q}_{\tau_2}$ when $\tau_1 < \tau_2$)
/// across predictions for multiple quantiles.
///
/// Accepts `preds_matrix` formatted either as row-major ($N \times T$) or column-major ($T \times N$).
pub fn detect_quantile_crossings(
    preds_matrix: &[Vec<f64>],
    taus: &[f64],
) -> QuantileCrossingReport {
    let t = taus.len();
    if t < 2 || preds_matrix.is_empty() {
        return QuantileCrossingReport {
            n_crossings: 0,
            n_violating_rows: 0,
            crossing_rate: 0.0,
            max_violation: 0.0,
            crossings: Vec::new(),
        };
    }

    // Determine orientation: column-major if outer length matches taus and inner != taus
    let col_major = preds_matrix.len() == t && preds_matrix[0].len() != t;
    let n_rows = if col_major {
        preds_matrix[0].len()
    } else {
        preds_matrix.len()
    };

    // Sort taus to establish canonical ordering
    let mut tau_order: Vec<usize> = (0..t).collect();
    tau_order.sort_by(|&a, &b| taus[a].partial_cmp(&taus[b]).unwrap());

    let mut crossings = Vec::new();
    let mut violating_rows = 0;
    let mut max_violation = 0.0f64;

    for i in 0..n_rows {
        let mut row_has_violation = false;
        for a_idx in 0..t {
            for b_idx in (a_idx + 1)..t {
                let j = tau_order[a_idx];
                let k = tau_order[b_idx];
                if (taus[k] - taus[j]).abs() < 1e-12 {
                    continue;
                }
                let y_j = if col_major {
                    preds_matrix[j][i]
                } else {
                    preds_matrix[i][j]
                };
                let y_k = if col_major {
                    preds_matrix[k][i]
                } else {
                    preds_matrix[i][k]
                };

                if y_j > y_k + 1e-9 {
                    let diff = y_j - y_k;
                    if diff > max_violation {
                        max_violation = diff;
                    }
                    crossings.push((i, j, k));
                    row_has_violation = true;
                }
            }
        }
        if row_has_violation {
            violating_rows += 1;
        }
    }

    let num_pairs = t * (t - 1) / 2;
    let total_evaluations = (n_rows * num_pairs).max(1);
    let crossing_rate = crossings.len() as f64 / total_evaluations as f64;

    QuantileCrossingReport {
        n_crossings: crossings.len(),
        n_violating_rows: violating_rows,
        crossing_rate,
        max_violation,
        crossings,
    }
}
