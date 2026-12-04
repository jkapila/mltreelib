//! Multinomial logistic regression (softmax with class 0 as reference).

use crate::leaf::LeafSolver;
use crate::node_stats::LinearFitDiagnostics;
use crate::solver::design::DesignMatrix;
use crate::solver::problems::nnls::solve_cholesky;

/// Result of fitting a multinomial logit model (`n_classes - 1` non-reference class vectors).
#[derive(Clone, Debug, PartialEq)]
pub struct MultinomialFitResult {
    /// Coefficient vectors for each class `0..n_classes`, each of length `design.n_features()`.
    /// Class 0 is the reference class (all zeros).
    pub class_betas: Vec<Vec<f64>>,
    pub convergence: LinearFitDiagnostics,
}

fn eval_multinomial_objective_and_grad<D: DesignMatrix>(
    design: &D,
    n_classes: usize,
    theta: &[f64],
    l2: f64,
    grad: &mut [f64],
    row_buf: &mut [f64],
    etas: &mut [f64],
) -> Result<f64, String> {
    let n = design.n_rows();
    let d = design.n_features();
    let m = n_classes - 1;
    grad.fill(0.0);

    let mut total_loss = 0.0;
    for i in 0..n {
        let wi = design.get_weight(i);
        if wi <= 0.0 {
            continue;
        }
        let yi = design.get_y(i);
        if !yi.is_finite() || yi < 0.0 || yi.fract() != 0.0 {
            return Err("softmax targets must be non-negative integers (0, 1, 2, ...)".into());
        }
        let y_class = yi as usize;
        if y_class >= n_classes {
            return Err(format!(
                "softmax target class {y_class} exceeds n_classes={n_classes}"
            ));
        }

        let mut max_eta = 0.0_f64;
        for c in 0..m {
            let eta = design.eval_row(i, &theta[c * d..(c + 1) * d]);
            etas[c] = eta;
            if eta > max_eta {
                max_eta = eta;
            }
        }
        let mut sum_exp = (-max_eta).exp();
        for c in 0..m {
            sum_exp += (etas[c] - max_eta).exp();
        }
        let lse = max_eta + sum_exp.ln();
        let target_eta = if y_class == 0 { 0.0 } else { etas[y_class - 1] };
        total_loss += wi * (lse - target_eta);

        design.copy_design_row(i, row_buf);
        for c in 0..m {
            let p_c = (etas[c] - lse).exp();
            let indicator = if y_class == c + 1 { 1.0 } else { 0.0 };
            let diff = wi * (p_c - indicator);
            let g_slice = &mut grad[c * d..(c + 1) * d];
            for j in 0..d {
                g_slice[j] += diff * row_buf[j];
            }
        }
    }

    if l2 > 0.0 {
        for c in 0..m {
            let offset = c * d;
            for j in 1..d {
                let b = theta[offset + j];
                total_loss += 0.5 * l2 * b * b;
                grad[offset + j] += l2 * b;
            }
        }
    }

    Ok(total_loss)
}

fn eval_multinomial_objective<D: DesignMatrix>(
    design: &D,
    n_classes: usize,
    theta: &[f64],
    l2: f64,
    etas: &mut [f64],
) -> f64 {
    let n = design.n_rows();
    let d = design.n_features();
    let m = n_classes - 1;

    let mut total_loss = 0.0;
    for i in 0..n {
        let wi = design.get_weight(i);
        if wi <= 0.0 {
            continue;
        }
        let y_class = design.get_y(i) as usize;
        let mut max_eta = 0.0_f64;
        for c in 0..m {
            let eta = design.eval_row(i, &theta[c * d..(c + 1) * d]);
            etas[c] = eta;
            if eta > max_eta {
                max_eta = eta;
            }
        }
        let mut sum_exp = (-max_eta).exp();
        for c in 0..m {
            sum_exp += (etas[c] - max_eta).exp();
        }
        let lse = max_eta + sum_exp.ln();
        let target_eta = if y_class == 0 { 0.0 } else { etas[y_class - 1] };
        total_loss += wi * (lse - target_eta);
    }

    if l2 > 0.0 {
        for c in 0..m {
            let offset = c * d;
            for j in 1..d {
                let b = theta[offset + j];
                total_loss += 0.5 * l2 * b * b;
            }
        }
    }

    total_loss
}

fn initial_theta<D: DesignMatrix>(
    design: &D,
    n_classes: usize,
) -> Result<Vec<f64>, String> {
    let n = design.n_rows();
    let d = design.n_features();
    if n == 0 || d == 0 || n_classes < 2 {
        return Err("empty design matrix or insufficient classes for multinomial logit".into());
    }

    let mut class_weights = vec![0.0; n_classes];
    let mut total_w = 0.0;
    for i in 0..n {
        let wi = design.get_weight(i);
        if wi <= 0.0 {
            continue;
        }
        let yi = design.get_y(i);
        if !yi.is_finite() || yi < 0.0 || yi.fract() != 0.0 {
            return Err("softmax targets must be non-negative integers (0, 1, 2, ...)".into());
        }
        let c = yi as usize;
        if c >= n_classes {
            return Err(format!(
                "softmax target class {c} exceeds n_classes={n_classes}"
            ));
        }
        class_weights[c] += wi;
        total_w += wi;
    }

    if total_w <= 0.0 {
        return Err("zero total weight in softmax leaf".into());
    }
    if class_weights.iter().any(|&cw| cw <= 0.0) {
        return Err("absent class in leaf training rows".into());
    }

    let m = n_classes - 1;
    let mut theta = vec![0.0; m * d];
    for c in 0..m {
        theta[c * d] = (class_weights[c + 1] / class_weights[0]).ln();
    }
    Ok(theta)
}

fn unpack_class_betas(theta: &[f64], n_classes: usize, d: usize) -> Vec<Vec<f64>> {
    let mut class_betas = Vec::with_capacity(n_classes);
    class_betas.push(vec![0.0; d]);
    for c in 0..(n_classes - 1) {
        class_betas.push(theta[c * d..(c + 1) * d].to_vec());
    }
    class_betas
}

fn solve_multinomial_newton<D: DesignMatrix>(
    design: &D,
    n_classes: usize,
    mut theta: Vec<f64>,
    l2: f64,
    max_iter: usize,
    tol: f64,
) -> Result<MultinomialFitResult, String> {
    let n = design.n_rows();
    let d = design.n_features();
    let m = n_classes - 1;
    let k_dim = m * d;

    let mut grad = vec![0.0; k_dim];
    let mut row_buf = vec![0.0; d];
    let mut etas = vec![0.0; m];
    let mut probs = vec![0.0; m];
    let mut current_loss = eval_multinomial_objective_and_grad(
        design,
        n_classes,
        &theta,
        l2,
        &mut grad,
        &mut row_buf,
        &mut etas,
    )?;
    if !current_loss.is_finite() {
        return Err("initial multinomial objective is not finite".into());
    }

    let mut hess = vec![vec![0.0; k_dim]; k_dim];
    let mut neg_grad = vec![0.0; k_dim];
    let mut trial_theta = vec![0.0; k_dim];
    let mut final_gap = None;

    for iter in 0..max_iter {
        let max_grad = grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
        if max_grad < tol {
            return Ok(MultinomialFitResult {
                class_betas: unpack_class_betas(&theta, n_classes, d),
                convergence: LinearFitDiagnostics {
                    converged: true,
                    iterations: iter,
                    final_objective_gap: Some(final_gap.unwrap_or(0.0)),
                    stop_reason: "tolerance".into(),
                },
            });
        }

        for row in &mut hess {
            row.fill(0.0);
        }
        for i in 0..n {
            let wi = design.get_weight(i);
            if wi <= 0.0 {
                continue;
            }
            let mut max_eta = 0.0_f64;
            for c in 0..m {
                let eta = design.eval_row(i, &theta[c * d..(c + 1) * d]);
                etas[c] = eta;
                if eta > max_eta {
                    max_eta = eta;
                }
            }
            let mut sum_exp = (-max_eta).exp();
            for c in 0..m {
                sum_exp += (etas[c] - max_eta).exp();
            }
            let lse = max_eta + sum_exp.ln();
            for c in 0..m {
                probs[c] = (etas[c] - lse).exp();
            }
            design.copy_design_row(i, &mut row_buf);

            for c1 in 0..m {
                let p1 = probs[c1];
                let r_off = c1 * d;
                // Diagonal block (upper triangle)
                let w_diag = wi * p1 * (1.0 - p1);
                if w_diag > 0.0 {
                    for a in 0..d {
                        let xa = w_diag * row_buf[a];
                        for b in a..d {
                            hess[r_off + a][r_off + b] += xa * row_buf[b];
                        }
                    }
                }
                // Off-diagonal blocks (c2 > c1)
                for c2 in (c1 + 1)..m {
                    let w_off = -wi * p1 * probs[c2];
                    if w_off != 0.0 {
                        let c_off = c2 * d;
                        for a in 0..d {
                            let xa = w_off * row_buf[a];
                            for b in 0..d {
                                hess[r_off + a][c_off + b] += xa * row_buf[b];
                            }
                        }
                    }
                }
            }
        }
        for r in 0..k_dim {
            for c in 0..r {
                hess[r][c] = hess[c][r];
            }
        }
        if l2 > 0.0 {
            for c in 0..m {
                let off = c * d;
                for j in 1..d {
                    hess[off + j][off + j] += l2;
                }
            }
        }

        for j in 0..k_dim {
            neg_grad[j] = -grad[j];
        }

        let mut step = solve_cholesky(&hess, &neg_grad).filter(|s| {
            s.iter().all(|v| v.is_finite())
                && grad.iter().zip(s).map(|(g, d)| g * d).sum::<f64>() < 0.0
        });
        if step.is_none() {
            let avg_diag = (0..k_dim).map(|i| hess[i][i].abs()).sum::<f64>() / k_dim as f64;
            let jitter = (avg_diag * 1e-6).max(1e-8);
            for i in 0..k_dim {
                hess[i][i] += jitter;
            }
            step = solve_cholesky(&hess, &neg_grad).filter(|s| {
                s.iter().all(|v| v.is_finite())
                    && grad.iter().zip(s).map(|(g, d)| g * d).sum::<f64>() < 0.0
            });
        }
        let step = step.unwrap_or_else(|| neg_grad.clone());

        let dir_deriv: f64 = grad.iter().zip(&step).map(|(g, s)| g * s).sum();
        let c1 = 1e-4;
        let mut alpha = 1.0;
        let mut accepted = false;
        let mut trial_loss = current_loss;
        for _ in 0..30 {
            for j in 0..k_dim {
                trial_theta[j] = theta[j] + alpha * step[j];
            }
            trial_loss = eval_multinomial_objective(design, n_classes, &trial_theta, l2, &mut etas);
            if trial_loss.is_finite() && trial_loss <= current_loss + c1 * alpha * dir_deriv {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }

        if !accepted {
            if max_grad < 1e-6 {
                return Ok(MultinomialFitResult {
                    class_betas: unpack_class_betas(&theta, n_classes, d),
                    convergence: LinearFitDiagnostics {
                        converged: true,
                        iterations: iter,
                        final_objective_gap: final_gap,
                        stop_reason: "tolerance".into(),
                    },
                });
            }
            return Ok(MultinomialFitResult {
                class_betas: unpack_class_betas(&theta, n_classes, d),
                convergence: LinearFitDiagnostics {
                    converged: false,
                    iterations: iter,
                    final_objective_gap: final_gap,
                    stop_reason: "line_search_failed".into(),
                },
            });
        }

        let loss_diff = (current_loss - trial_loss).abs();
        final_gap = Some(loss_diff);
        theta.copy_from_slice(&trial_theta);
        current_loss = eval_multinomial_objective_and_grad(
            design,
            n_classes,
            &theta,
            l2,
            &mut grad,
            &mut row_buf,
            &mut etas,
        )?;
        let next_max_grad = grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
        if next_max_grad < tol
            || (loss_diff < 1e-13 * (1.0 + current_loss.abs()) && next_max_grad < 1e-6)
        {
            return Ok(MultinomialFitResult {
                class_betas: unpack_class_betas(&theta, n_classes, d),
                convergence: LinearFitDiagnostics {
                    converged: true,
                    iterations: iter + 1,
                    final_objective_gap: Some(loss_diff),
                    stop_reason: "tolerance".into(),
                },
            });
        }
    }

    Ok(MultinomialFitResult {
        class_betas: unpack_class_betas(&theta, n_classes, d),
        convergence: LinearFitDiagnostics {
            converged: false,
            iterations: max_iter,
            final_objective_gap: final_gap,
            stop_reason: "iteration_limit".into(),
        },
    })
}

fn solve_multinomial_lbfgs<D: DesignMatrix>(
    design: &D,
    n_classes: usize,
    mut theta: Vec<f64>,
    l2: f64,
    max_iter: usize,
    tol: f64,
) -> Result<MultinomialFitResult, String> {
    let d = design.n_features();
    let m = n_classes - 1;
    let k_dim = m * d;
    let m_history = 10;

    let mut grad = vec![0.0; k_dim];
    let mut row_buf = vec![0.0; d];
    let mut etas = vec![0.0; m];
    let mut current_loss = eval_multinomial_objective_and_grad(
        design,
        n_classes,
        &theta,
        l2,
        &mut grad,
        &mut row_buf,
        &mut etas,
    )?;
    if !current_loss.is_finite() {
        return Err("initial multinomial objective is not finite".into());
    }

    let mut s_history: Vec<Vec<f64>> = Vec::with_capacity(m_history);
    let mut y_history: Vec<Vec<f64>> = Vec::with_capacity(m_history);
    let mut rho_history: Vec<f64> = Vec::with_capacity(m_history);
    let mut dir = vec![0.0; k_dim];
    let mut q = vec![0.0; k_dim];
    let mut alphas = vec![0.0; m_history];
    let mut trial_theta = vec![0.0; k_dim];
    let mut next_grad = vec![0.0; k_dim];
    let mut final_gap = None;

    for iter in 0..max_iter {
        let max_grad = grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
        if max_grad < tol {
            return Ok(MultinomialFitResult {
                class_betas: unpack_class_betas(&theta, n_classes, d),
                convergence: LinearFitDiagnostics {
                    converged: true,
                    iterations: iter,
                    final_objective_gap: Some(final_gap.unwrap_or(0.0)),
                    stop_reason: "tolerance".into(),
                },
            });
        }

        let k = s_history.len();
        q.copy_from_slice(&grad);
        for i in (0..k).rev() {
            let s_dot_q: f64 = s_history[i].iter().zip(&q).map(|(s, qi)| s * qi).sum();
            let alpha = rho_history[i] * s_dot_q;
            alphas[i] = alpha;
            for j in 0..k_dim {
                q[j] -= alpha * y_history[i][j];
            }
        }
        let gamma_0 = if k > 0 {
            let last_s = &s_history[k - 1];
            let last_y = &y_history[k - 1];
            let s_dot_y: f64 = last_s.iter().zip(last_y).map(|(s, y)| s * y).sum();
            let y_dot_y: f64 = last_y.iter().map(|y| y * y).sum();
            if y_dot_y > 1e-12 {
                (s_dot_y / y_dot_y).clamp(1e-6, 1e6)
            } else {
                1.0
            }
        } else {
            1.0
        };
        for j in 0..k_dim {
            dir[j] = gamma_0 * q[j];
        }
        for i in 0..k {
            let y_dot_r: f64 = y_history[i].iter().zip(&dir).map(|(y, r)| y * r).sum();
            let beta_val = rho_history[i] * y_dot_r;
            let alpha = alphas[i];
            for j in 0..k_dim {
                dir[j] += s_history[i][j] * (alpha - beta_val);
            }
        }
        for j in 0..k_dim {
            dir[j] = -dir[j];
        }

        let mut dir_deriv: f64 = grad.iter().zip(&dir).map(|(g, d)| g * d).sum();
        if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
            for j in 0..k_dim {
                dir[j] = -grad[j];
            }
            s_history.clear();
            y_history.clear();
            rho_history.clear();
            dir_deriv = grad.iter().zip(&dir).map(|(g, d)| g * d).sum();
        }

        let c1 = 1e-4;
        let mut step = 1.0;
        let mut accepted = false;
        let mut trial_loss = current_loss;
        for _ in 0..30 {
            for j in 0..k_dim {
                trial_theta[j] = theta[j] + step * dir[j];
            }
            trial_loss = eval_multinomial_objective(design, n_classes, &trial_theta, l2, &mut etas);
            if trial_loss.is_finite() && trial_loss <= current_loss + c1 * step * dir_deriv {
                accepted = true;
                break;
            }
            step *= 0.5;
        }

        if !accepted {
            if max_grad < 1e-6 {
                return Ok(MultinomialFitResult {
                    class_betas: unpack_class_betas(&theta, n_classes, d),
                    convergence: LinearFitDiagnostics {
                        converged: true,
                        iterations: iter,
                        final_objective_gap: final_gap,
                        stop_reason: "tolerance".into(),
                    },
                });
            }
            return Ok(MultinomialFitResult {
                class_betas: unpack_class_betas(&theta, n_classes, d),
                convergence: LinearFitDiagnostics {
                    converged: false,
                    iterations: iter,
                    final_objective_gap: final_gap,
                    stop_reason: "line_search_failed".into(),
                },
            });
        }

        let loss_diff = (current_loss - trial_loss).abs();
        final_gap = Some(loss_diff);
        let next_loss = eval_multinomial_objective_and_grad(
            design,
            n_classes,
            &trial_theta,
            l2,
            &mut next_grad,
            &mut row_buf,
            &mut etas,
        )?;
        let s_k: Vec<f64> = trial_theta.iter().zip(&theta).map(|(tb, b)| tb - b).collect();
        let y_k: Vec<f64> = next_grad.iter().zip(&grad).map(|(ng, g)| ng - g).collect();
        let s_dot_y: f64 = s_k.iter().zip(&y_k).map(|(s, y)| s * y).sum();
        if s_dot_y > 1e-12 {
            let rho_k = 1.0 / s_dot_y;
            if s_history.len() == m_history {
                s_history.remove(0);
                y_history.remove(0);
                rho_history.remove(0);
            }
            s_history.push(s_k);
            y_history.push(y_k);
            rho_history.push(rho_k);
        }

        theta.copy_from_slice(&trial_theta);
        grad.copy_from_slice(&next_grad);
        current_loss = next_loss;

        let next_max_grad = grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
        if next_max_grad < tol
            || (loss_diff < 1e-13 * (1.0 + current_loss.abs()) && next_max_grad < 1e-6)
        {
            return Ok(MultinomialFitResult {
                class_betas: unpack_class_betas(&theta, n_classes, d),
                convergence: LinearFitDiagnostics {
                    converged: true,
                    iterations: iter + 1,
                    final_objective_gap: Some(loss_diff),
                    stop_reason: "tolerance".into(),
                },
            });
        }
    }

    Ok(MultinomialFitResult {
        class_betas: unpack_class_betas(&theta, n_classes, d),
        convergence: LinearFitDiagnostics {
            converged: false,
            iterations: max_iter,
            final_objective_gap: final_gap,
            stop_reason: "iteration_limit".into(),
        },
    })
}

/// Fits multinomial logistic regression with class 0 as the reference class.
pub fn solve_multinomial_logit<D: DesignMatrix>(
    design: &D,
    n_classes: usize,
    solver: LeafSolver,
    l2: f64,
    max_iter: usize,
    tol: f64,
) -> Result<MultinomialFitResult, String> {
    let theta = initial_theta(design, n_classes)?;
    match solver {
        LeafSolver::Irls => solve_multinomial_newton(
            design,
            n_classes,
            theta,
            l2,
            max_iter.max(100),
            tol.min(1e-10),
        ),
        LeafSolver::Lbfgs => {
            let attempt = solve_multinomial_lbfgs(
                design,
                n_classes,
                theta.clone(),
                l2,
                max_iter.max(500),
                tol.min(1e-9),
            )?;
            if attempt.convergence.converged
                && attempt
                    .class_betas
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite())
            {
                return Ok(attempt);
            }
            let why = attempt.convergence.stop_reason.clone();
            let mut retry = solve_multinomial_newton(
                design,
                n_classes,
                theta,
                l2,
                100,
                1e-10,
            )?;
            if retry.convergence.converged {
                retry.convergence.stop_reason = format!("irls_retry_after_{why}");
                retry.convergence.iterations += attempt.convergence.iterations;
                Ok(retry)
            } else {
                Err(format!(
                    "multinomial L-BFGS did not converge ({why}) and IRLS retry stopped with {}",
                    retry.convergence.stop_reason
                ))
            }
        }
        other => Err(format!(
            "softmax multinomial linear leaves require solver=\"irls\" or solver=\"lbfgs\", got {other:?}"
        )),
    }
}
