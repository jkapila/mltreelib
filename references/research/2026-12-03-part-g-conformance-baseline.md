# Part G baseline: linear-leaf conformance and solver timing (v0.4.21)

**Date:** 2026-12-03. **Method:** measurement only, no library code changed. Scripts: `benchmarks/suites/linear_leaf_conformance.py` (run with `uv run --with statsmodels --with numpy python ...`) and `benchmarks/suites/linear_leaf_solver_timing.py`. Results: `benchmarks/results/part-g-conformance-v0.4.21.{csv,md}`, `part-g-penalty-scaling-v0.4.21.csv`, `part-g-solver-timing-v0.4.21.csv`.

## Set-up
- Single linear leaf = `ModelTree(leaf="linear", max_depth=0, leaf_family=..., solver=..., l1=, l2=, group_l2=, groups=, standardize=)`. Note the default `l2=0.5`: "none" cells set `l2=0` explicitly.
- Data: seeded, n=500, p=5 and p=30 (5 true non-zero coefficients). Scenarios: **A** unit-variance columns, `standardize=False`; **B** raw mixed-scale columns, `standardize=True` (reference fitted on sd-scaled columns, back-transformed; RMS scaling also tried); **C** raw mixed-scale columns, `standardize=False` (reference penalises raw coefficients).
- Reference: statsmodels `GLM.fit` and `fit_regularized(elastic_net)` with the intercept unpenalized. The statsmodels penalized solutions were often not true minimisers (ridge routes to a loose scipy solve), so the script also runs its own IRLS plus coordinate descent and uses whichever has the lower objective (`ref=own` in the CSV). Group cells have no statsmodels analogue: reference is a FISTA solve of `0.5*deviance + group_l2*sqrt(size)*||b_g||` (20,000 iterations; group B/C classes with a slightly negative objective gap mean the reference is not fully converged: **unverified** to 1e-8).
- Softmax has no coefficient table: compared on `predict_proba` against `MNLogit` (unpenalized, lasso) or my own multinomial ridge (full-K and K-1 parametrisations).
- Classes: AGREE (rel. coef diff < 1e-6 and objective gap < 1e-8), CLOSE (< 1e-3), DIFFER, RAISES (error text quoted in CSV), SILENT-IGNORE (penalised fit identical to the unpenalized fit although the reference moves), CRASH (none observed as a Python exception, see below). The matrix cell is the worst over p x scenario.

## Support matrix (280 cells = 8 families x 5 penalties x 7 solvers)
Cell level: AGREE 20, CLOSE 21, DIFFER 102, NO-REF 7, RAISES 85, SILENT-IGNORE 45, CRASH 0. Sub-cell level (1,680 fits): AGREE 229, CLOSE 168, DIFFER 605, NO-REF 42, RAISES 510, SILENT-IGNORE 126. Full grid in `part-g-conformance-v0.4.21.md`.

What works (AGREE at 1e-6 to 1e-15, all scenarios):
- **IRLS** for gaussian, binomial, probit, poisson, gamma, tweedie: unpenalized and ridge in every scenario; lasso and elastic net in scenario B (`standardize=True`) for every family.
- **IRLS ridge** also in scenario C (raw coefficients penalised): `standardize=False` is honoured for L2.
- **CCD** (gaussian only): unpenalized, ridge, lasso, elastic net in A and B.
- **L-BFGS**: unpenalized and ridge CLOSE (1e-6 to 1e-5; its tolerance, not a bias).

Documented RAISES (correct behaviour, needs to be in the docs table): L-BFGS with L1 ("solver Lbfgs does not support L1 penalties"); CCD for every non-gaussian family; `groups`/`group_l2` with any solver but CCD ('groups and group_l2 require solver="ccd"'). So group penalties exist for **gaussian x CCD only**.

## Problem cells
| Cell | Class | Evidence | Likely cause |
|---|---|---|---|
| IRLS + L1/EN, `standardize=False` (A, C), all GLM families and gaussian | DIFFER | Penalty acts on b scaled by the column L2 norm: effective l = l*sqrt(n) (22.36 at n=500, 14.14 at n=200, 44.7 at n=2000 for unit columns; x3 columns give 67.08); at l>=25 every coefficient is zero | `solver/mod.rs:1044` standardises only when `standardize`; the IRLS L1 path then still scales internally by the column norm (not located, **unverified** line) |
| CCD lasso/EN, scenario C (`standardize=False`, raw columns) | DIFFER (up to 1e-1) | penalty acts on b_j*sd_j, identical to scenario B: the flag has no effect | `solver/ccd.rs:250` scales every column by RMS whenever `l1>0 or group_l2>0`, ignoring `standardize` |
| CCD group_l2, gaussian | A AGREE; B CLOSE/DIFFER (2e-4, 3e-3); C DIFFER (0.28, 0.36) | same flag-ignored scaling as above (`ccd.rs:250,299`); B small gaps partly reference accuracy | as above |
| **Negative binomial L1 (lasso)**, every solver | SILENT-IGNORE | coefficients equal the unpenalized fit | `solver/mod.rs:908`: `solve_negative_binomial_regression(.., l2, ..)` takes no `l1` and no solver; elastic net therefore applies only the L2 part (DIFFER) |
| Negative binomial everything | CLOSE / DIFFER | `nb_alpha` is only the initial value; alpha is re-estimated (`glm_extra.rs:97`, `mod.rs:908`), so the fit is not the fixed-alpha GLM; ridge in C DIFFER | as stated; the user's `nb_alpha` is not honoured as fixed (**unverified** how much it moves) |
| NB / softmax + CCD + group_l2 | SILENT-IGNORE | CCD accepted, group penalty has no effect | `check_leaf_solver_compatibility` returns "not applicable" for these problem types instead of raising (`solver/mod.rs` around L380-L440) |
| **Softmax**, every penalty and solver | DIFFER | unpenalized train NLL 15 to 17 above the true multinomial optimum; max proba gap 0.14 to 0.18; solver, groups and standardize ignored | `leaf.rs:1262-1285`: softmax leaf is K independent one-vs-rest binomial fits (default solver), probabilities renormalised, not a multinomial logit. Elastic net has no reference (NO-REF); lasso and ridge DIFFER from MNLogit |
| Stochastic solvers (cmaes, shade, nes, ga), all families | DIFFER (mostly), SILENT-IGNORE for cmaes and nes at p=30 | unpenalized p=30 gaussian error 0.02 to 0.75; at p=30 ridge/lasso output equals the unpenalized output | standardisation is applied only to irls, lbfgs, ccd (`solver/mod.rs:1044`); population solvers hit their generation budget. Why the penalty vanishes exactly is **unverified** |
| Group with 0-based member indices | silent bad fit | `groups={"a":[0,1],...}` returns all-zero coefficients and intercept NaN, no error (CRASH-like) | members are design indices where 0 is the intercept (`groups.rs` `InterceptIncluded`); the error is swallowed by the fallback model in `leaf.rs` (~L1895, `intercept: f64::NAN`). Python docs should say 1-based, and the NaN fallback must raise |
| Probit, gamma, tweedie with IRLS | AGREE | all scenarios | no issue; link choices (log for gamma/tweedie, probit) match statsmodels |

CRASH: no Python exception or panic observed; the NaN-intercept fallback above is the nearest case.

## Penalty scaling: the open maintainer question
**mltreelib uses the sum form, and statsmodels `alpha = l / n` agrees to 1e-6 or better.** Evidence (`part-g-penalty-scaling-v0.4.21.csv`, effective alpha*n recovered by a line search over the reference strength): ridge for IRLS, CCD, L-BFGS gives 1.000 in A, B and C for gaussian, binomial and poisson (l = 1, 25, 100); lasso for CCD and for IRLS with `standardize=True` gives 1.000. Objective: `0.5*sum w*deviance + l1*sum|b_j s_j| + (l2/2)*sum (b_j s_j)^2` with `s_j` the population sd of column j when standardising (RMS for coordinate descent on centred data is identical), and `s_j = 1` for ridge with `standardize=False`. In glmnet/statsmodels terms: `alpha = (l1 + l2)/n`, `L1_wt = l1/(l1 + l2)` on sd-scaled columns; the intercept is never penalised. A per-observation convention (`alpha = l`) matched only in all-zero solutions. Caveat: the exception is L1 with `standardize=False` (table above), where the penalty is not on the user's scale.
Implication for the decision: keeping the sum form is consistent with glmnet only after dividing by n; if the maintainer wants glmnet-style `lambda`, document `lambda = l/n` or switch the API to per-observation.

## Timing (per-leaf `ModelTree.fit`, median of 5 after warm-up, standardize=True, ms)
Selected cells (full table in `part-g-solver-timing-v0.4.21.csv`; cmaes included only to show the cost; CCD times are gaussian only):

| Family, penalty | n, p | irls | lbfgs | ccd | cmaes |
|---|---|---|---|---|---|
| gaussian, none | 1000, 10 | 0.83 | 1.35 | 2.33 | 17.9 |
| gaussian, none | 5000, 50 | 32.1 | 43.4 | 188.7 | 496 |
| gaussian, lasso | 1000, 50 | 3.70 | n/a | 13.8 | 93.9 |
| gaussian, lasso | 5000, 50 | 33.8 | n/a | 45.9 | 532 |
| binomial, none | 200, 10 | 0.68 | 0.78 | n/a | 17.6 |
| binomial, none | 5000, 10 | 16.5 | 22.2 | n/a | 448 |
| binomial, none | 5000, 50 | 111.7 | **99.3** | n/a | 1472 |
| binomial, ridge | 1000, 50 | 13.0 | **11.6** | n/a | 302 |
| poisson, none | 1000, 50 | 19.6 | **15.8** | n/a | 307 |
| poisson, lasso | 5000, 50 | 80.8 | n/a | n/a | 1509 |

Findings: IRLS is the fastest or within 1.5x of the fastest in all 405 measured cells except GLM at p=50 with n >= 1000 and no L1, where L-BFGS wins by 0 to 25% (e.g. 99 vs 112 ms). CCD is never fastest (gaussian: 1.1x to 6x slower than IRLS, which uses the closed form). Leaves with n < p+1 (n=15 or 50 with p=50) take about 0.05 ms for every solver: they fall back to a constant leaf, so those cells are not a solver comparison (**not verified** beyond the identical timings). Timings are for the whole depth-0 fit including binning and node statistics, so absolute floor is about 0.04 ms.

## Proposed `solver="auto"` rule
The spec's plan (Newton/IRLS small, L-BFGS many columns, CCD for L1) is not supported by the numbers:
1. **Any family with L1 or elastic net: IRLS** (the only solver accepting L1 for GLMs; faster than CCD for gaussian at n >= 200 or p >= 10), after IRLS L1 is fixed to honour `standardize=False`. Gaussian group penalties: CCD (the only option today).
2. **Unpenalized or ridge, gaussian: IRLS/closed form.**
3. **Unpenalized or ridge GLM: IRLS, switching to L-BFGS only when p >= 50 and n >= 1000** (the measured crossover; gain at most 25%). Given that L-BFGS agrees only to about 1e-6 (CLOSE) and IRLS to 1e-8, a simpler defensible rule is "IRLS always" until a cached-Cholesky IRLS changes the picture.
4. Never auto-select cmaes, shade, nes or ga (10 to 70x slower, DIFFER or SILENT-IGNORE).
Thresholds come from p in {2,10,50} and n in {15..5000} only; the crossover between p=10 and 50 and between n=200 and 1000 is not resolved. Measured on one WSL2 machine with another build running intermittently earlier; timing run itself was alone.

## Not verified
- Exact line of the IRLS L1 scaling that ignores `standardize=False`; cause of exact penalty vanishing in cmaes/nes at p=30.
- Group cells: reference accuracy (FISTA) and that `sqrt(size)` is the documented weight beyond `groups.rs:54`.
- Softmax elastic net and softmax group (no reference); penalised softmax reference parametrisation (best candidate recorded in the CSV `mapping` column).
- Effect of NB alpha re-estimation on every NB cell.
- Convergence flags (G4) were not collected: ModelTree exposes no tolerance or converged field for a leaf through the Python API used here.
