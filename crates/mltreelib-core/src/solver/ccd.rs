//! Cyclic Coordinate Descent (CCD) Solver for Elastic Net, Lasso, Group Lasso, and Sparse-Group Lasso.
//!
//! Features:
//! - Exact $L_1$ soft-thresholding and $L_2$ Ridge shrinkage.
//! - Group soft-thresholding for Group Lasso and Sparse-Group Lasso (Simon et al. 2013).
//! - Deterministic canonical group ordering and group validation.
//! - Grouped monotone constraints shared across group members.
//! - Internal feature standardization ensuring equitable penalization.
//! - Active-set cycling strategy (glmnet style) for sparse high-dimensional problems.
//! - Monotone constraints (direction -1, 0, +1).
//! - Warm start support from parent nodes or path regularization.

use crate::solver::design::DesignMatrix;
use crate::solver::groups::{canonicalize_groups, validate_groups, GroupKind, GroupSpec};

/// Options controlling Coordinate Descent optimization.
#[derive(Clone, Debug)]
pub struct CcdOptions {
    pub l1: f64,
    pub l2: f64,
    pub max_iter: usize,
    pub tol: f64,
    pub monotone: Vec<i8>,
    pub groups: Option<Vec<GroupSpec>>,
    pub group_l2: f64,
}

impl Default for CcdOptions {
    fn default() -> Self {
        Self {
            l1: 0.0,
            l2: 0.0,
            max_iter: 1000,
            tol: 1e-7,
            monotone: Vec::new(),
            groups: None,
            group_l2: 0.0,
        }
    }
}

/// Fits an ElasticNet model ($L_1 / L_2$) or Group / Sparse-Group Lasso using Cyclic Coordinate Descent with active set.
pub fn solve_ccd<D: DesignMatrix>(
    design: &D,
    options: &CcdOptions,
    warm_start: Option<&[f64]>,
) -> Result<Vec<f64>, String> {
    solve_ccd_report(design, options, warm_start, true).map(|(beta, _)| beta)
}

pub(super) fn solve_ccd_report<D: DesignMatrix>(
    design: &D,
    options: &CcdOptions,
    warm_start: Option<&[f64]>,
    standardize: bool,
) -> Result<(Vec<f64>, super::Convergence), String> {
    let n = design.n_rows();
    let p = design.n_features();
    if n == 0 || p == 0 {
        return Err("Empty design matrix".to_string());
    }

    super::check_group_solver(crate::leaf::LeafSolver::Ccd, options.groups.as_deref(), options.group_l2)?;

    // Check if group structure is specified
    let has_groups = options
        .groups
        .as_ref()
        .is_some_and(|g| !g.is_empty())
        || options.group_l2 > 0.0;

    if has_groups {
        return solve_ccd_grouped_report(design, options, warm_start, standardize);
    }

    // Scalar Coordinate Descent Path
    // 1. Compute column standardizations (intercept at index 0 unpenalized)
    let mut col_scales = vec![1.0; p];
    let mut col_norms = vec![0.0; p];
    for j in 0..p {
        let norm_sq = design.col_norm_sq(j, None);
        col_norms[j] = norm_sq;
        if standardize && j > 0 && options.l1 > 0.0 {
            let scale = (norm_sq / (n as f64).max(1.0)).sqrt();
            if scale > 1e-12 {
                col_scales[j] = scale;
            }
        }
    }

    // 2. Initialize coefficients & residuals
    let mut beta = vec![0.0; p];
    if let Some(warm) = warm_start {
        let copy_len = p.min(warm.len());
        beta[..copy_len].copy_from_slice(&warm[..copy_len]);
    } else {
        // Start intercept at weighted mean
        let mut sum_y = 0.0;
        let mut sum_w = 0.0;
        for i in 0..n {
            let w = design.get_weight(i);
            sum_y += w * design.get_y(i);
            sum_w += w;
        }
        if sum_w > 0.0 {
            beta[0] = sum_y / sum_w;
        }
    }

    let mut residuals = vec![0.0; n];
    for i in 0..n {
        let y_hat = design.eval_row(i, &beta);
        residuals[i] = design.get_y(i) - y_hat;
    }

    // 3. Active set tracking & reusable buffer
    let mut active: Vec<usize> = (0..p).filter(|&j| beta[j] != 0.0 || j == 0).collect();
    let mut row_buf = vec![0.0; p];

    // 4. Main Active-Set Coordinate Descent Loop
    let objective = |beta: &[f64]| {
        let mut value = 0.0;
        for i in 0..n {
            let weight = design.get_weight(i);
            if weight > 0.0 {
                let residual = design.get_y(i) - design.eval_row(i, beta);
                value += 0.5 * weight * residual * residual;
            }
        }
        for j in 1..beta.len() {
            let b = beta[j] * col_scales[j];
            value += options.l1 * b.abs() + 0.5 * options.l2 * b*b;
        }
        value
    };
    let mut previous_objective = objective(&beta);
    if !previous_objective.is_finite() || beta.iter().any(|b| !b.is_finite()) {
        return Err("Fit produced a non-finite objective or coefficient".to_string());
    }
    let mut final_gap = 0.0;
    for iter in 0..options.max_iter {
        let mut max_active_delta = 0.0f64;

        // Inner loop: cycle over currently active set until convergence
        for _inner in 0..100 {
            let mut inner_delta = 0.0f64;
            for &j in &active {
                let diag = col_norms[j];
                if diag <= 0.0 {
                    continue;
                }
                let old_b = beta[j];
                let dot_res = design.col_dot_residuals(j, &residuals, None);
                let rho = dot_res + diag * old_b;

                let next_b = if j == 0 {
                    // Intercept is unpenalized
                    rho / diag
                } else {
                    let scale = col_scales[j];
                    let l1_pen = options.l1 * scale;
                    let l2_pen = options.l2 * scale * scale;
                    let denom = diag + l2_pen;
                    let raw = rho.signum() * (rho.abs() - l1_pen).max(0.0) / denom;

                    // Monotone constraint
                    let mono = options
                        .monotone
                        .get(j.saturating_sub(1))
                        .copied()
                        .unwrap_or(0);
                    match mono {
                        1 => raw.max(0.0),
                        -1 => raw.min(0.0),
                        _ => raw,
                    }
                };

                let delta = next_b - old_b;
                if delta.abs() > 1e-15 {
                    beta[j] = next_b;
                    // Update residuals in-place using preallocated row_buf
                    for i in 0..n {
                        design.copy_design_row(i, &mut row_buf);
                        residuals[i] -= delta * row_buf[j];
                    }
                    inner_delta = inner_delta.max(delta.abs());
                }
            }
            max_active_delta = max_active_delta.max(inner_delta);
            if inner_delta < options.tol {
                break;
            }
        }

        // Outer sweep: check all features to see if new features enter the active set
        let mut new_active_added = false;
        for j in 0..p {
            if active.contains(&j) {
                continue;
            }
            let diag = col_norms[j];
            if diag <= 0.0 {
                continue;
            }
            let rho = design.col_dot_residuals(j, &residuals, None);
            let scale = col_scales[j];
            let l1_pen = options.l1 * scale;
            if rho.abs() > l1_pen {
                let l2_pen = options.l2 * scale * scale;
                let denom = diag + l2_pen;
                let raw = rho.signum() * (rho.abs() - l1_pen) / denom;
                let mono = options
                    .monotone
                    .get(j.saturating_sub(1))
                    .copied()
                    .unwrap_or(0);
                let next_b = match mono {
                    1 => raw.max(0.0),
                    -1 => raw.min(0.0),
                    _ => raw,
                };

                if next_b != 0.0 {
                    beta[j] = next_b;
                    for i in 0..n {
                        design.copy_design_row(i, &mut row_buf);
                        residuals[i] -= next_b * row_buf[j];
                    }
                    active.push(j);
                    new_active_added = true;
                }
            }
        }

        let next_objective = objective(&beta);
        if !next_objective.is_finite() || beta.iter().any(|b| !b.is_finite()) {
            return Err("Fit produced a non-finite objective or coefficient".to_string());
        }
        final_gap = (previous_objective - next_objective).abs();
        previous_objective = next_objective;
        if !new_active_added && max_active_delta < options.tol {
            return Ok((beta, super::Convergence::tolerance(iter + 1).with_gap(final_gap)));
        }
    }

    Ok((beta, super::Convergence::limit(options.max_iter).with_gap(final_gap)))
}

/// Group Lasso and Sparse-Group Lasso solver using active-set coordinate descent.
fn solve_ccd_grouped_report<D: DesignMatrix>(
    design: &D,
    options: &CcdOptions,
    warm_start: Option<&[f64]>,
    standardize: bool,
) -> Result<(Vec<f64>, super::Convergence), String> {
    let n = design.n_rows();
    let p = design.n_features();

    let mut groups: Vec<GroupSpec> = options
        .groups
        .as_ref()
        .map(|g| {
            g.iter()
                .filter(|item| item.kind == GroupKind::CoefficientGroup)
                .cloned()
                .collect()
        })
        .unwrap_or_default();

    validate_groups(&groups, p, true, Some(n)).map_err(|e| e.to_string())?;
    canonicalize_groups(&mut groups);

    // Compute column standardizations (intercept at index 0 unpenalized)
    let mut col_scales = vec![1.0; p];
    let mut col_norms = vec![0.0; p];
    for j in 0..p {
        let norm_sq = design.col_norm_sq(j, None);
        col_norms[j] = norm_sq;
        if standardize && j > 0 && (options.l1 > 0.0 || options.group_l2 > 0.0) {
            let scale = (norm_sq / (n as f64).max(1.0)).sqrt();
            if scale > 1e-12 {
                col_scales[j] = scale;
            }
        }
    }

    // Map column indices to group indices
    let mut col_to_group: Vec<Option<usize>> = vec![None; p];
    for (g_idx, g) in groups.iter().enumerate() {
        for &m in &g.members {
            col_to_group[m] = Some(g_idx);
        }
    }
    let ungrouped_cols: Vec<usize> = (1..p).filter(|&j| col_to_group[j].is_none()).collect();

    // Grouped monotone constraints: if any member has a constraint, the whole group shares it
    let mut effective_monotone = vec![0i8; p];
    for j in 1..p {
        if let Some(&m) = options.monotone.get(j.saturating_sub(1)) {
            effective_monotone[j] = m;
        }
    }
    for g in &groups {
        let mut grp_mono = 0i8;
        for &m in &g.members {
            if effective_monotone[m] != 0 {
                grp_mono = effective_monotone[m];
                break;
            }
        }
        if grp_mono != 0 {
            for &m in &g.members {
                effective_monotone[m] = grp_mono;
            }
        }
    }

    // Precompute group thresholds and Lipschitz constants for proximal block updates
    let mut row_buf = vec![0.0; p];
    let mut group_thresholds = Vec::with_capacity(groups.len());
    let mut group_lipschitz = Vec::with_capacity(groups.len());

    for g in &groups {
        let p_g = g.members.len();
        let w_g = g.effective_weight();
        let avg_scale = g.members.iter().map(|&j| col_scales[j]).sum::<f64>()
            / (p_g as f64).max(1.0);
        group_thresholds.push(options.group_l2 * w_g * avg_scale);

        let ridge = options.l2 * g.members.iter().map(|&j| col_scales[j] * col_scales[j]).fold(0.0, f64::max);
        if p_g == 1 {
            let j = g.members[0];
            group_lipschitz.push(col_norms[j] + ridge);
        } else {
            let mut gram = vec![vec![0.0; p_g]; p_g];
            for i in 0..n {
                design.copy_design_row(i, &mut row_buf);
                let weight = design.get_weight(i);
                for (a, &j) in g.members.iter().enumerate() {
                    for (b, &k) in g.members.iter().enumerate() {
                        gram[a][b] += weight * row_buf[j] * row_buf[k];
                    }
                }
            }
            let trace: f64 = (0..p_g).map(|j| gram[j][j]).sum();
            let max_row = gram.iter().map(|row| row.iter().map(|v| v.abs()).sum::<f64>()).fold(0.0, f64::max);
            group_lipschitz.push(trace.min(max_row).max(1e-10) + ridge);
        }
    }

    // Initialize coefficients & residuals
    let mut beta = vec![0.0; p];
    if let Some(warm) = warm_start {
        let copy_len = p.min(warm.len());
        beta[..copy_len].copy_from_slice(&warm[..copy_len]);
    } else {
        let mut sum_y = 0.0;
        let mut sum_w = 0.0;
        for i in 0..n {
            let w = design.get_weight(i);
            sum_y += w * design.get_y(i);
            sum_w += w;
        }
        if sum_w > 0.0 {
            beta[0] = sum_y / sum_w;
        }
    }

    let mut residuals = vec![0.0; n];
    for i in 0..n {
        let y_hat = design.eval_row(i, &beta);
        residuals[i] = design.get_y(i) - y_hat;
    }

    // Active sets: active groups and active ungrouped features
    let mut active_groups: Vec<usize> = (0..groups.len())
        .filter(|&g| groups[g].members.iter().any(|&m| beta[m] != 0.0))
        .collect();
    let mut active_ungrouped: Vec<usize> = ungrouped_cols
        .iter()
        .copied()
        .filter(|&j| beta[j] != 0.0)
        .collect();

    let mut row_buf = vec![0.0; p];

    // Main Coordinate Descent Loop
    let objective = |beta: &[f64]| {
        let mut value = 0.0;
        for i in 0..n {
            let weight = design.get_weight(i);
            if weight > 0.0 {
                let residual = design.get_y(i) - design.eval_row(i, beta);
                value += 0.5 * weight * residual * residual;
            }
        }
        for j in 1..beta.len() {
            let b = beta[j] * col_scales[j];
            value += options.l1 * b.abs() + 0.5 * options.l2 * b*b;
        }
        for (group, threshold) in groups.iter().zip(&group_thresholds) {
            let norm = group.members.iter().map(|&j| beta[j] * beta[j]).sum::<f64>().sqrt();
            value += threshold * norm;
        }
        value
    };
    let mut previous_objective = objective(&beta);
    if !previous_objective.is_finite() || beta.iter().any(|b| !b.is_finite()) {
        return Err("Fit produced a non-finite objective or coefficient".to_string());
    }
    let mut final_gap = 0.0;
    for iter in 0..options.max_iter {
        let mut max_active_delta = 0.0f64;

        // Inner loop: cycle over active set
        for _inner in 0..100 {
            let mut inner_delta = 0.0f64;

            // 1. Intercept update (unpenalized)
            let diag0 = col_norms[0];
            if diag0 > 0.0 {
                let old_b0 = beta[0];
                let dot_res0 = design.col_dot_residuals(0, &residuals, None);
                let rho0 = dot_res0 + diag0 * old_b0;
                let next_b0 = rho0 / diag0;
                let delta0 = next_b0 - old_b0;
                if delta0.abs() > 1e-15 {
                    beta[0] = next_b0;
                    for i in 0..n {
                        residuals[i] -= delta0;
                    }
                    inner_delta = inner_delta.max(delta0.abs());
                }
            }

            // 2. Active groups update (Proximal block step with Sparse-Group Lasso thresholding)
            for &g_idx in &active_groups {
                let members = &groups[g_idx].members;
                let l_g = group_lipschitz[g_idx];
                let tau_step = group_thresholds[g_idx] / l_g;

                let mut u_vec = Vec::with_capacity(members.len());
                for &j in members {
                    let dot_res = design.col_dot_residuals(j, &residuals, None);
                    let scale = col_scales[j];
                    let ridge = options.l2 * scale * scale;
                    let u_j = beta[j] + (dot_res - ridge * beta[j]) / l_g;
                    let l1_step = (options.l1 * scale) / l_g;
                    let raw_v = u_j.signum() * (u_j.abs() - l1_step).max(0.0);
                    let mono = effective_monotone[j];
                    let v_j = match mono {
                        1 => raw_v.max(0.0),
                        -1 => raw_v.min(0.0),
                        _ => raw_v,
                    };
                    u_vec.push(v_j);
                }

                let v_norm = u_vec.iter().map(|&x| x * x).sum::<f64>().sqrt();
                let mut next_b = vec![0.0; members.len()];
                if v_norm > tau_step && v_norm > 1e-15 {
                    let factor = if tau_step > 0.0 {
                        1.0 - tau_step / v_norm
                    } else {
                        1.0
                    };
                    for (idx, &v) in u_vec.iter().enumerate() {
                        next_b[idx] = factor * v;
                    }
                }

                for (idx, &j) in members.iter().enumerate() {
                    let new_val = next_b[idx];
                    let old_val = beta[j];
                    let delta = new_val - old_val;
                    if delta.abs() > 1e-15 {
                        beta[j] = new_val;
                        for i in 0..n {
                            design.copy_design_row(i, &mut row_buf);
                            residuals[i] -= delta * row_buf[j];
                        }
                        inner_delta = inner_delta.max(delta.abs());
                    }
                }
            }

            // 3. Active ungrouped features update
            for &j in &active_ungrouped {
                let diag = col_norms[j];
                if diag <= 0.0 {
                    continue;
                }
                let old_b = beta[j];
                let dot_res = design.col_dot_residuals(j, &residuals, None);
                let rho = dot_res + diag * old_b;
                let scale = col_scales[j];
                let l1_pen = options.l1 * scale;
                let l2_pen = options.l2 * scale * scale;
                let denom = diag + l2_pen;
                let raw = rho.signum() * (rho.abs() - l1_pen).max(0.0) / denom;
                let mono = effective_monotone[j];
                let next_b = match mono {
                    1 => raw.max(0.0),
                    -1 => raw.min(0.0),
                    _ => raw,
                };
                let delta = next_b - old_b;
                if delta.abs() > 1e-15 {
                    beta[j] = next_b;
                    for i in 0..n {
                        design.copy_design_row(i, &mut row_buf);
                        residuals[i] -= delta * row_buf[j];
                    }
                    inner_delta = inner_delta.max(delta.abs());
                }
            }

            // Prune inactive members from active sets
            active_groups.retain(|&g| groups[g].members.iter().any(|&m| beta[m] != 0.0));
            active_ungrouped.retain(|&j| beta[j] != 0.0);

            max_active_delta = max_active_delta.max(inner_delta);
            if inner_delta < options.tol {
                break;
            }
        }

        // Outer sweep: check all inactive groups and features
        let mut new_active_added = false;

        // Inactive groups check
        for g_idx in 0..groups.len() {
            if active_groups.contains(&g_idx) {
                continue;
            }
            let members = &groups[g_idx].members;
            let l_g = group_lipschitz[g_idx];
            let tau_step = group_thresholds[g_idx] / l_g;

            let mut u_vec = Vec::with_capacity(members.len());
            for &j in members {
                let dot_res = design.col_dot_residuals(j, &residuals, None);
                let scale = col_scales[j];
                let u_j = dot_res / l_g;
                let l1_step = (options.l1 * scale) / l_g;
                let raw_v = u_j.signum() * (u_j.abs() - l1_step).max(0.0);
                let mono = effective_monotone[j];
                let v_j = match mono {
                    1 => raw_v.max(0.0),
                    -1 => raw_v.min(0.0),
                    _ => raw_v,
                };
                u_vec.push(v_j);
            }

            let v_norm = u_vec.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if v_norm > tau_step && v_norm > 1e-15 {
                let factor = if tau_step > 0.0 {
                    1.0 - tau_step / v_norm
                } else {
                    1.0
                };
                for (idx, &j) in members.iter().enumerate() {
                    let val = factor * u_vec[idx];
                    beta[j] = val;
                    if val != 0.0 {
                        for i in 0..n {
                            design.copy_design_row(i, &mut row_buf);
                            residuals[i] -= val * row_buf[j];
                        }
                    }
                }
                active_groups.push(g_idx);
                new_active_added = true;
            }
        }

        // Inactive ungrouped features check
        for &j in &ungrouped_cols {
            if active_ungrouped.contains(&j) {
                continue;
            }
            let diag = col_norms[j];
            if diag <= 0.0 {
                continue;
            }
            let rho = design.col_dot_residuals(j, &residuals, None);
            let scale = col_scales[j];
            let l1_pen = options.l1 * scale;
            if rho.abs() > l1_pen {
                let l2_pen = options.l2 * scale * scale;
                let denom = diag + l2_pen;
                let raw = rho.signum() * (rho.abs() - l1_pen) / denom;
                let mono = effective_monotone[j];
                let next_b = match mono {
                    1 => raw.max(0.0),
                    -1 => raw.min(0.0),
                    _ => raw,
                };
                if next_b != 0.0 {
                    beta[j] = next_b;
                    for i in 0..n {
                        design.copy_design_row(i, &mut row_buf);
                        residuals[i] -= next_b * row_buf[j];
                    }
                    active_ungrouped.push(j);
                    new_active_added = true;
                }
            }
        }

        let next_objective = objective(&beta);
        if !next_objective.is_finite() || beta.iter().any(|b| !b.is_finite()) {
            return Err("Fit produced a non-finite objective or coefficient".to_string());
        }
        final_gap = (previous_objective - next_objective).abs();
        previous_objective = next_objective;
        if !new_active_added && max_active_delta < options.tol {
            return Ok((beta, super::Convergence::tolerance(iter + 1).with_gap(final_gap)));
        }
    }

    Ok((beta, super::Convergence::limit(options.max_iter).with_gap(final_gap)))
}

#[cfg(test)]
mod regression_tests {
    use super::*;
    use crate::solver::design::DenseView;

    fn fixture(rho: f64) -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut seed = 42_u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64 / ((1_u64 << 53) as f64)) - 0.5
        };
        let mut a: Vec<_> = (0..30).map(|_| random()).collect();
        let mut b: Vec<_> = (0..30).map(|_| random()).collect();
        for v in [&mut a, &mut b] {
            let mean = v.iter().sum::<f64>() / 30.0;
            for item in v { *item -= mean; }
        }
        let dot: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let norm: f64 = a.iter().map(|x| x * x).sum();
        for i in 0..30 { b[i] -= dot / norm * a[i]; }
        for v in [&mut a, &mut b] {
            let norm = (v.iter().map(|x| x * x).sum::<f64>() / 30.0).sqrt();
            for item in v { *item /= norm; }
        }
        let x: Vec<_> = (0..30).map(|i| vec![a[i], rho * a[i] + (1.0 - rho * rho).sqrt() * b[i]]).collect();
        let y = x.iter().map(|r| 0.7 + 1.3 * r[0] - 0.9 * r[1]).collect();
        (x, y)
    }

    fn options(group_l2: f64) -> CcdOptions {
        CcdOptions {
            groups: Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "g", vec![1, 2])]),
            group_l2, l2: 0.5, tol: 1e-11, max_iter: 1000,
            ..Default::default()
        }
    }

    fn ridge(x: &[Vec<f64>], y: &[f64], weights: &[f64]) -> [f64; 3] {
        let mut a = [[0.0; 4]; 3];
        for i in 0..x.len() {
            let row = [1.0, x[i][0], x[i][1]];
            for j in 0..3 {
                for k in 0..3 { a[j][k] += weights[i] * row[j] * row[k]; }
                a[j][3] += weights[i] * row[j] * y[i];
            }
        }
        a[1][1] += 0.5;
        a[2][2] += 0.5;
        for j in 0..3 {
            let pivot = a[j][j];
            for k in j..4 { a[j][k] /= pivot; }
            for i in 0..3 {
                if i != j {
                    let factor = a[i][j];
                    for k in j..4 { a[i][k] -= factor * a[j][k]; }
                }
            }
        }
        [a[0][3], a[1][3], a[2][3]]
    }

    #[test]
    fn negatively_correlated_group_matches_weighted_ridge() {
        for rho in [-0.6, -0.93] {
            let (x, y) = fixture(rho);
            for weighted in [false, true] {
                let weights: Vec<_> = (0..30).map(|i| if weighted { 0.5 + (i % 7) as f64 / 7.0 } else { 1.0 }).collect();
                let view = DenseView::new(&x, &y, Some(&weights), true);
                let (actual, status) = solve_ccd_report(&view, &options(0.0), None, false).unwrap();
                let expected = ridge(&x, &y, &weights);
                let error = (0..3).map(|j| (actual[j] - expected[j]).abs()).fold(0.0, f64::max);
                println!("ridge rho={rho} weighted={weighted} max_error={error:.3e}");
                assert!(status.converged(), "rho={rho}, status={status:?}");
                for j in 0..3 { assert!((actual[j] - expected[j]).abs() < 1e-8, "rho={rho}, weighted={weighted}, actual={actual:?}, expected={expected:?}"); }
            }
        }
    }

    #[test]
    fn non_finite_objective_is_never_success() {
        let (x, _) = fixture(-0.6);
        let y: Vec<_> = (0..30).map(|i| if i % 2 == 0 { 1e200 } else { -1e200 }).collect();
        let view = DenseView::new(&x, &y, None, true);
        for opts in [options(0.05), CcdOptions::default()] {
            let result = solve_ccd_report(&view, &opts, None, false);
            assert!(result.is_err(), "non-finite objective returned {result:?}");
        }
    }
    #[test]
    fn group_penalty_matches_independent_fista() {
        for rho in [-0.6, -0.93] {
            let (x, y) = fixture(rho);
            let view = DenseView::new(&x, &y, None, true);
            let (actual, status) = solve_ccd_report(&view, &options(0.05), None, false).unwrap();
            let mut beta = [0.0; 3];
            let mut momentum = beta;
            let mut t = 1.0_f64;
            let step = 1.0 / (90.0 + 0.5);
            for _ in 0..5000 {
                let mut gradient = [0.0; 3];
                for (row, target) in x.iter().zip(&y) {
                    let residual = momentum[0] + momentum[1] * row[0] + momentum[2] * row[1] - target;
                    for (j, value) in [1.0, row[0], row[1]].iter().enumerate() { gradient[j] += residual * value; }
                }
                gradient[1] += 0.5 * momentum[1];
                gradient[2] += 0.5 * momentum[2];
                let mut next = [0.0; 3];
                for j in 0..3 { next[j] = momentum[j] - step * gradient[j]; }
                let norm = next[1].hypot(next[2]);
                let shrink = (1.0 - step * 0.05 * 2.0_f64.sqrt() / norm).max(0.0);
                next[1] *= shrink;
                next[2] *= shrink;
                let next_t = (1.0 + (1.0 + 4.0 * t * t).sqrt()) / 2.0;
                for j in 0..3 { momentum[j] = next[j] + (t - 1.0) / next_t * (next[j] - beta[j]); }
                beta = next;
                t = next_t;
            }
            assert!(status.converged());
            let error = (0..3).map(|j| (actual[j] - beta[j]).abs()).fold(0.0, f64::max);
            println!("fista rho={rho} max_error={error:.3e}");
            for j in 0..3 { assert!((actual[j] - beta[j]).abs() < 1e-6, "rho={rho}, actual={actual:?}, reference={beta:?}"); }
        }
    }

    #[test]
    fn group_iteration_limit_is_not_convergence() {
        let (x, y) = fixture(-0.6);
        let view = DenseView::new(&x, &y, None, true);
        let mut opts = options(0.05);
        opts.max_iter = 1;
        let (_, status) = solve_ccd_report(&view, &opts, None, false).unwrap();
        assert!(!status.converged());
        assert_eq!(status.reason, super::super::StopReason::IterationLimit);
    }

    #[test]
    fn mixed_correlation_group_of_three_matches_ridge() {
        let (mut x, _) = fixture(-0.6);
        for (i, row) in x.iter_mut().enumerate() {
            row.push(0.35 * row[0] + ((i * 11 % 17) as f64 - 8.0) / 5.0);
        }
        let y: Vec<_> = x.iter().map(|r| 0.4 + 0.8*r[0] - 1.2*r[1] + 0.3*r[2]).collect();
        let view = DenseView::new(&x, &y, None, true);
        let mut opts = options(0.0);
        opts.groups = Some(vec![GroupSpec::new(GroupKind::CoefficientGroup, "g", vec![1, 2, 3])]);
        let (actual, status) = solve_ccd_report(&view, &opts, None, false).unwrap();
        let (expected, _) = crate::solver::solve_normal(&view, 0.5, None).unwrap();
        assert!(status.converged());
        for j in 0..4 { assert!((actual[j] - expected[j]).abs() < 1e-8, "actual={actual:?}, expected={expected:?}"); }
    }

}
