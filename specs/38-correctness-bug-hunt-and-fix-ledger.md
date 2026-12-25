# Spec 38: Correctness Bug Hunt and Fix Ledger

Status: Active

Scope boundary: this spec owns finding and closing correctness defects in shipped behaviour, user guides, blog posts and examples. It also owns the gates that stop those defects from coming back. Each defect is a GitHub issue; this spec is the single ledger that shows its state. New capability belongs to its own spec, even when a bug report triggers it (for example Hosmer-Lemeshow goes into the metrics family). Spec 36 Part E (summary contract) and Spec 37 (discoverability) are neighbours.

## Problem Statement

The 2026-12-02 audit (`references/research/2026-12-02-blog-and-guides-audit.md`) ran every guide code block against v0.4.20 and reviewed each claim (verified):

1. **Every run block passes and every printed output is current, yet five of fifteen guides need major fixes.** The errors sit in prose, hand-written tables and API claims, which `run_snippets.py --check` cannot see. Only 20 of 33 Python fences in the first half of the guides are opted in to the gate.
2. **Product defects surfaced through docs.**
   - Default ridge leaves print no summary statistics (#48).
   - Advertised metrics do not exist (#49).
   - The anomaly example builds the wrong kind of tree (#50).
   - The DOT export lacks leaf models (#51).
   - The example-script hunt found Rust defects that no test caught:
     - the unsupervised random forest never splits (#52)
     - MDL pruning does nothing on regression targets (#53)
     - survival trees change with the time unit (#54)
     - rule extraction invents its statistics (#55)
     - varimax does not converge to the criterion (#56)
3. **Nobody could tell what was fixed, tested and documented,** because fixes were spread across sessions and specs.

## Solution

One ledger, one row per defect, and three columns that must each be ticked before a row closes: **fixed**, **tested** (a behaviour test that would have caught it) and **docs** (the page that taught the wrong thing shows real output). Hunts run on the guides, the blog and the example scripts, because the examples are where users meet the models.

## Ledger

Status values: Open, In progress, Fixed. A row is Done only when Fixed, Tested and Docs are all ticked.

| ID | Issue | Area | Defect | Status | Tested | Docs | Commit |
|---|---|---|---|---|---|---|---|
| B-01 | #48 | core summary | Ridge/lasso linear leaves print estimates only; default `l2=0.5` hides inference | Fixed | ☑ | ☑ | see #48 |
| B-24 | — | core summary | Follow-up to #48: penalized GLM leaves and the Ccd/Lbfgs/genetic solvers still print "Inference unavailable"; ridge leaves print no F-statistic; fits with missing-value indicator terms never report SE or p-values (`model_tree.rs` around L3124), so the credit stump scorecard shows estimates only | Open | ☐ | ☐ | |
| B-02 | #49 | metrics | Hosmer-Lemeshow advertised but absent; MedAE, pinball, decile Brier unverified; Brier mislabelled | Fixed | ☑ | ☑ | 9412f62, 92f0990, ee38c26 |
| B-03 | #50 | anomaly | `extension_level=1` is axis-aligned; `"isolation"` is an EIF alias; EIF and `det` wording; Shuttle example exists in `examples/guides/anomaly_shuttle_evaluation.py` but is not wired into the guide | Fixed | ☑ | ☑ | 2ae6d11 |
| B-04 | #51 | inspection | DOT export lacks leaf equations; categorical splits print codes; rule cover differs from leaf sizes | Open (docs fixed; DOT leaf equations are a later feature) | ☐ | ☑ | 3936129 |
| B-05 | — | survival guide | Competing-risks snippet omits `risk_scores=`, so the cause-specific C-index silently reports 0.5; the snippet is not runnable | Fixed | ☑ | ☑ | 3e9e0a8, e602d4d |
| B-06 | #57 | metrics API | Competing-risk reports require risk scores for every reported or observed cause instead of silently returning 0.5 | Fixed | ☑ | ☑ | e602d4d, f721ed7 |
| B-07 | #57 | clustering | Explicit unused `n_clusters` now warns for PCT/CLTree/HDBSCAN and aliases; remaining guide `rules()` claim is item 13 | Fixed | ☑ | ☑ | c7aa2d8, a390be0 |
| B-08 | — | classification | String-label demo collapses to one leaf; report shows `n_leaves: 1` with `n_nodes: 5`; objective text says deviance under gini | Fixed | ☑ | ☑ | 43b94dd |
| B-09 | — | guides (minor) | uplift, evaluation, serving-contract, visualization, real-data and index fixes listed in the audit | Fixed | ☑ | ☑ | e0a355a, cb503aa, bbe9a44 |
| B-10 | — | blog | No post names explainable AI; no question headings; review-queue keyword mismatch (Spec 37) | Open | ☐ | ☐ | |

**From the example-script hunt (half A, 2026-12-02):**

| ID | Issue | Area | Defect | Status | Tested | Docs | Commit |
|---|---|---|---|---|---|---|---|
| B-11 | #52 | clustering (Rust) | URF degenerate: exact column permutation gives zero split gain, so proximity is all 1.0 and outlier scores are all 0 | Fixed | ☑ | ☑ | see #52 |
| B-12 | #53 | pruning (Rust) | Classification-only MDL rejects regression targets, including explicit regression with a classification gain; BIC/CP remain supported | Fixed | ☑ | ☑ | 6979ec5 |
| B-13 | #57 | missing values | `missing_routing` §3 claims NA-indicator coefficients, but the default `leaf_na_policy` is `DropFallback` (`na_coef=[]`, unstable missing-row predictions); needs `leaf_na_policy="indicator"` or a retitle | Fixed | ☑ | ☑ | 22a1077 |
| B-14 | — | honesty | `leaves()['n']` appears to report structure-sample counts, not estimation counts (unconfirmed); example compares a 4-leaf tree with a 3-leaf tree | Fixed: `n` = structure rows; stats from estimation rows (Rust test model_tree.rs:1328) | ☑ | ☑ | 7e3be87, 4d7d4f1 |
| B-15 | #57 | anomaly API | `AnomalyModel(kind="nmf", solver=...)` now passes the solver to the component model; the example also runs without that argument | Fixed | ☐ | ☑ | 13d8536 |
| B-16 | #57 | examples | Credit scoring no longer imports scipy; clustering rule keys are fixed; CLTree region boxes remain unchecked | Open (partial: CLTree boxes unchecked) | ☐ | ☐ | a19201a |
| B-17 | — | criteria naming | `gain="tobit"` is a hurdle criterion, not a censored likelihood; the Tobit check uses a fixed-scale likelihood; the Tweedie "exact" check is not exact | Open (Tweedie exact check remains) | ☐ | ☑ | ff0f8d9 |

**From the example-script hunt (half B, 2026-12-02):**

| ID | Issue | Area | Defect | Status | Tested | Docs | Commit |
|---|---|---|---|---|---|---|---|
| B-18 | #54 | survival (Rust) | Tree structure changes with the time unit (7 → 3 → 1 leaves at ×100, ×1, ×0.01); short-duration data collapses to the root; two-stage survival comparison is partly a strawman | Fixed | ☑ | ☑ | see #54 |
| B-25 | — | survival defaults | Default `gain` for `leaf_family="survival"` is a martingale-residual SSE, not log-rank. **Decided 2026-12-02: keep the default.** Single-stage survival splitting is not sufficient by design; the recommended path is the two-stage workflow (segment tree on aggregates, then survival retrain per leaf, B-23). Log-rank stays available through `gain=` | Decided | — | ☐ | |
| B-26 | — | survival-like families | AFT, Cure and Spline leaves still prune on squared error of raw time, so they are probably time-scale dependent like #54 | Fixed | ☑ | ☑ | c6b2c6c |
| B-27 | #58 | task detection | Explicit task selection preserves integer/bool class labels; auto warns on low-cardinality integer targets, including missing values | Fixed | ☑ | ☑ | 981967f |
| B-19 | #55 | rules (Rust) | Rule stats hard-coded (confidence 0.95, errors 0); default rule 0.0; linear leaves reduced to intercepts; overlapping rules disagree with `predict`; `cf_to_z` non-monotonic | Fixed | ☑ | ☑ | see #55 |
| B-20 | #56 | components | Varimax rotates the canonical eigenvector basis, matches a NumPy criterion reference, and reports a consistent rotation matrix; example factor labels corrected | Fixed | ☑ | ☑ | df71b88 |
| B-21 | #57 | API footguns | Fixed survival/deviance validation, documented Brier table access and repaired example, required competing-risk scores, warned on unused cluster counts, guarded near-zero anomaly labels; NMF solver access remains item 16 | Open (partial) | ☑ | ☐ | e602d4d, c7aa2d8, 44cb6cd |
| B-22 | #57 | examples | `plot_sklearn_comparisons.py` imports scikit-learn (credit_scoring.py fixed in e8478a5: stump scorecard vs trees, no scikit-learn) (rule violation; credit also uses `SimpleImputer`, which goes against the no-imputation rule, so its baselines must be rebuilt with mltreelib, e.g. a depth-0 binomial ModelTree as the logistic scorecard); `credit_scoring.py` imports scipy; wrong rule keys; cause-2 scoring; `missing_routing` policy; label printing | Fixed (script deleted) | ☑ | ☑ | 47f7d87 |

| B-28 | — | blog numbers | Predictive-maintenance post single-seed figures were stale (cost $14,040 → $12,330, FP 1,004 → 533, AUROC 0.9785 → 0.9840); inventory post verified (22 figures, 0 mismatches) | Fixed | ☑ | ☑ | 154feb2 |
| B-29 | #59 | leaf solver | Binomial logistic leaf on raw, unscaled features returns all-zero coefficients (silent intercept-only model). Root cause: the default L-BFGS solver discards its convergence reason (`solver/mod.rs` around L1122) and returns the start point; fix = convergence check + internal standardization with back-transform (scaling knob); credit example works around it by clipping and standardizing | Fixed | ☑ | ☑ | see #59 |
| B-30 | #60 | penalties | Non-CCD group controls now error before fitting/retraining; L1 scaling unified with `standardize` across solvers in Spec 36 Part G (v0.4.22) | Fixed | ☑ | ☑ | 5cb1161, 31672c4, 2007e95 |
| B-31 | #61 | leaf missing values | Rust default `Indicator` vs Python default `drop_fallback` (breaks the one-defaults rule); `impute_local` imputes, against the docs' promise | Fixed | ☑ | ☑ | see #61 |
| B-32 | — | rules (survival) | Rule text reports the stored KM median or not reached, with an honest weighted default label; numeric predictions remain unchanged | Fixed | ☑ | ☑ | 4aad5e9 |
| B-33 | — | API consistency | `ModelTree.fit` returns the fitted model, consistent with other models (Spec 36 Part E2 consistency) | Fixed | ☑ | ☑ | |
| B-34 | — | anomaly (Rust) | Default full-extension EIF ranks poorly on unscaled sparse count columns (APSFailure 6 cols: ROC-AUC 0.56 vs 0.82 at `extension_level=1`); likely oblique normals dominated by the largest-scale column. Investigate standardising before cuts | Fixed | ☑ | ☑ | f372bc0 |
| B-35 | — | cluster (Python) | Loading a saved cluster model created with an unused `n_clusters` (kinds other than `urf`) warns again on load: `python/mltreelib/_unsupervised_snapshot.py:97` re-passes the configuration | Fixed | ☑ | ☑ | ecd5eff |
| B-37 | — | clustering (Spec 22) | PCT numeric split scoring poisoned by NaN targets and missing features, all-missing leaf prototypes coerce to `0.0`, and Python `y` rejects `None`; verified PCT/CLTree/URF/HDBSCAN route or exclude missing natively without `0.0` coercion | Fixed | ☑ | ☑ | 6a4b40d |
| B-38 | — | rules | `rule_ladder` reports fidelity below 1.0 for a tree's own path rules (depth 3: 0.983) because rule class probabilities are cut at 0.5 while `predict` breaks ties differently; `simplify="none"` rules must agree with `predict` exactly (#55) | Open | ☐ | ☐ | |
| B-23 | — | churn example and post | `two_stage_survival.py` and the churn post do not show the intended design. They fit a classifier on the churn event and then retrain survival on the same one-row-per-customer data. Intended design: stage 1 is a tree on ID-level aggregated features; stage 2 retrains survival on each segment's own spell data. The engine supports this (verified 2026-12-02: 752 spell rows routed by their ID's aggregated columns, 0 mismatches, segment survival curves match truth), so the example needs rebuilding on longitudinal data. Chosen data: UCI Online Retail II (id 502, CC BY 4.0, about 1.07M invoice lines, 2009-12 to 2011-12). Its two-year window leaves room for an early feature window plus a 90-day no-purchase churn definition. It needs a pinned-hash loader in `datasets.py`, modelled on the Online Retail (352) download in `scripts/prescriptive_replenishment.py`. The single-stage baseline is also affected by B-18 | Fixed | ☑ | ☑ | 43749d5 |
| B-36 | — | leaf solver guards | Unsupported solver/penalty pairs (NB L1/elastic net with non-IRLS solvers, NB/softmax group penalties) and 0-based/out-of-range group member indices silently ignored penalties or produced NaN-intercept all-zero fits | Fixed | ☑ | ☑ | 78cb3f3, 9fec8ff, ab7f403 |
| B-39 | — | leaf penalty scaling | IRLS L1 and CCD L1/group penalties ignored `standardize=False` by scaling penalties by column norms/RMS instead of using the given columns | Fixed | ☑ | ☑ | 2007e95, 31672c4 |
| B-40 | — | negative binomial | Negative binomial linear leaves ignored `l1` penalties; replaced guard with penalized IRLS at unpenalized alternating/fixed shape | Fixed | ☑ | ☑ | Batch 2 |
| B-41 | — | stochastic solvers | Stochastic linear leaf solvers (CMA-ES, SHADE, NES, GA) dropped penalties at higher `p`; added shared penalized IRLS warm-start and full penalized objective | Fixed | ☑ | ☑ | Batch 2 |
| B-42 | — | leaf diagnostics | Linear leaf convergence (`converged`, `iterations`, `final_objective_gap`, `stop_reason`) missing from summaries, reports, `leaves()`, and `training_log()` | Fixed | ☑ | ☑ | Batch 2 |
| B-43 | — | solver default | Default leaf solver varied or used L-BFGS indiscriminately; unified `solver="auto"` across Rust, Python, and docs with timing regression check | Fixed | ☑ | ☑ | 753b8fd |
| B-44 | — | softmax leaf | Softmax linear leaves fitted K one-vs-rest binomials and ignored solver choice; replaced with true multinomial logit (class 0 reference, Newton/IRLS and L-BFGS, ridge, absent-class fallback) | Fixed | ☑ | ☑ | Batch 3 |
| B-45 | — | grouped CCD | Negative correlations could make the solver diverge and report convergence; non-finite fits now fall back with a reason. The maintainer files the issue | Fixed | ☑ | ☐ | |
| B-46 | #62 | tree growth | `max_depth=None` removes the depth guard while other stopping rules remain active | Fixed | ☑ | ☑ | |
| B-47 | — | grouped CCD | `group_l2 > 0` without coefficient groups now raises an error | Fixed | ☑ | ☑ | |
| B-48 | — | grouped CCD | `solver="auto"` with group controls could fit Gaussian loss for a non-Gaussian linear leaf; it now raises an error | Fixed | ☐ | ☑ | |
| B-49 | — | Tobit scale | Tobit linear leaves fix sigma at 1. Estimate sigma as a future option. With target noise about 5, 15 of 298 fits reported convergence at an objective 2–14 units worse than the true maximum; 2 of 300 failed to fit. The 1e-12 CDF floor is a likely cause. v0.4.22 behaves the same. | Open | ☐ | ☐ | |
| B-50 | — | deep trees | `extract_rules` can crash near depth 1200; saving rejects depth above 512. Both also occur in v0.4.22 with large integer `max_depth`. Ordinary data reached depth 66 at most. | Open | ☐ | ☐ | |
| B-51 | — | Shapley | `shapley` and Shapley importance are wrong for linear, MARS and k-NN leaves; they now warn that they are experimental (Spec 39) | Open | ☐ | ☑ | |
| B-52 | — | Shapley, oblique | `shapley` was wrong with oblique splits; the Python API now raises ValueError; the Rust core still returns them (correct values: Spec 39) | Fixed | ☑ | ☑ | |
| B-53 | — | rules, oblique | `extract_rules` returned rules that disagreed with `predict` for oblique splits; the Python API now raises ValueError, the Rust core does not | Fixed | ☑ | ☑ | |
| B-54 | — | quantile leaf | Quantile linear leaves stopped far from the optimum on large or small scales (absolute smoothing and steps); replaced with MM-IRLS on standardized data | Fixed | ☑ | ☑ | Spec 27 |
| B-55 | — | huber leaf | Huber linear leaves depended on the units of the data (absolute floors and convergence checks); IRLS on standardized data | Fixed | ☑ | ☑ | Spec 27 |
| B-56 | — | negative binomial | `cdf` on NB leaves returned the Poisson CDF; uses each leaf's alpha | Fixed | ☑ | ☑ | Spec 27 |
| B-57 | — | leaf options | `nb_alpha`/`beta_phi` on other families, and `l1`/constraints on quantile, Huber and beta leaves (constraints on NB), were silently ignored; now errors. `tau`, `huber_delta` on other families and expectile `l1` are still ignored | Fixed | ☑ | ☑ | Spec 27 |
| B-58 | — | showcase benchmark | Regression showcase passed intercept index 0 in groups (crashed) and fed expectile predictions into the quantile crossing check | Fixed | ☑ | ☑ | Spec 27 |
| B-59 | — | non_negative | `non_negative=True` on poisson, binomial, gamma and expectile linear leaves silently fits Gaussian NNLS (poisson and gamma give identical coefficients); it was also ignored on heteroscedastic leaves. Now an error that points to `leaf_monotone` | Fixed | ☑ | ☑ | Spec 27 |
| B-60 | — | categorical columns | Linear, MARS and k-NN leaves read level codes as numbers, and codes and split ties followed row order, so row order changed predictions. Linear and k-NN leaves now encode (`leaf_encoding`, default contrasts); MARS leaves leave categorical columns out and warn; codes follow sorted names | Fixed | ☑ | ☑ | Spec 27 |
| B-61 | — | categorical columns | `AnomalyModel(kind="eif")` cut level codes as numbers, so scores followed the order levels were seen; other methods failed with raw errors or ignored columns silently. Each method now uses, warns or refuses (`tests/test_categorical_policy.py`) | Fixed | ☑ | ☑ | Spec 27 |
| B-62 | — | categorical splits | The default category order counted rows, ignoring sample weights, so weights and repeated rows gave different trees (gap 9.6); zero-weight-only levels entered the split and the ctree degrees of freedom | Fixed | ☑ | ☑ | Spec 27 |
| B-63 | — | leaf encoding | `target`, `m_estimate`, `count` and `woe` leaf encodings ignored sample weights (depth 0 gap to repeated rows: target 0.26, count 4.0) | Fixed | ☑ | ☑ | Spec 27 |
| B-64 | — | permutation importance | Text columns raised `must be real number, not str` | Fixed | ☑ | ☑ | Spec 27 |
| B-65 | — | model leaves | A linear, MARS or k-NN leaf that could not be trained predicted a constant with no warning and no reason | Fixed | ☑ | ☑ | Spec 27 |

New hunt findings become rows only after a reproduction or an independent check. A hunt finding becomes a row only after a reproduction or an independent check.

## Implementation Decisions

- **One issue per defect, one row per issue.** Small doc-only defects may share an umbrella issue but keep separate rows.
- **A row closes only with all three ticks.** "Fixed" without a behaviour test, or without the page that taught it showing real output, stays In progress.
- **Silent wrong answers are worse than errors.** An argument that is ignored, or a metric that falls back to 0.5, gets an explicit error or warning.
- **Gate hardening (the structural fix):**
  - Every Python fence in `docs/guides/` is opted in to `<!-- run -->`, using synthetic data where real data is heavy.
  - A check flags numbers in prose that do not appear in the run output of the same page.
  - Example scripts run in CI against a scratch copy, so they never write into tracked assets during checks.
- No scikit-learn, no new runtime dependency, missing values never imputed or dropped, seeded determinism: the shared principles apply to every fix.

## Testing Decisions

- Each fix ships with a test that fails before the fix and passes after it. The test checks the behaviour the user saw (a summary line, a metric value, an exception), not internal wiring.
- Statistical outputs are checked against an independent closed-form or reference computation to about 12 significant digits.

## Out of Scope

- New model families or methods (their own specs).
- Blog rewrites beyond correctness and the Spec 37 heading and explainable-AI rules.

## Decisions Recorded

- 2026-12-02: maintainer asked for every bug to be filed and fixed promptly, and for one place that shows fixed, tested and documented state.
- 2026-12-02: the maintainer keeps the default survival split criterion (B-25). The two-stage aggregate-then-survival design exists because single-stage survival splitting is not enough, so tuning the single-stage default would defeat its purpose. The survival docs should point to the two-stage workflow and to `gain="logrank"`.
- 2026-12-02 (leaf audit decisions):
  - **Standardization.** Leaf models standardize features internally by default (`LeafControl` standardize = true) and report coefficients in original units, with a knob to opt out. The API docs must state every leaf default.
  - **Missing values in leaves.** The single default on every surface is `drop_fallback`, with this intended behaviour for linear-type leaves:
    - the primary model fits on the leaf's complete rows;
    - when many rows were dropped, a secondary model is fitted without the missing column(s) on the rows that have them;
    - at predict time, complete rows use the primary model and rows with missing values use the secondary model (no more than two or three models);
    - a column that is (almost) entirely missing in a leaf logs a warning.
  - **Indicator** stays an opt-in knob and is not recommended: indicator terms inflate small-leaf linear models.
  - **`impute_local`** is never the default.
  - Survival, causal and other non-linear leaves need their own stated behaviour; verify it.
- 2026-12-02: maintainer considers summary statistics for penalized linear leaves basic functionality, so #48 is treated as a bug, not a feature.
