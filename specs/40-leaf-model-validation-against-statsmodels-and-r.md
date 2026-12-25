# Spec 40: Leaf Model Validation Against statsmodels and R

Status: Proposed

Scope boundary: this spec owns the evidence that every leaf model computes what its name says, on the kinds of data people really have: categorical columns, missing values, weights, and columns of very different sizes. It adds no models. The contrast coding and row-order fixes land first and separately (Spec 38 ledger). Spec 39 owns Shapley values. Tree-level accuracy comparisons stay with the arena benchmarks.

## Problem Statement

Found on 2026-12-25 and verified:

1. **Linear leaves used category codes as numbers.** A text column received integer codes in the order its values first appeared, and the leaf multiplied that code by one coefficient. On diamonds (price from carat and clarity, 53,940 rows) a flawless 1-carat stone was priced at 5,147 and the worst grade at 5,013. Contrast coding gives 7,042 and 1,528.
2. **Row order changed the model.** Reshuffling the same rows changed linear-leaf predictions, and changed the splits of the default tree on credit-g in 7 of 7 reshuffles, for up to 42% of rows. Ties between categories were broken by the same codes.
3. **Other silent errors surfaced in the same week:** quantile leaves far from the optimum on some scales, `non_negative` fitting least squares under a Poisson link, and wrong Shapley values for linear leaves.

**Why the earlier comparison missed this.** A conformance suite against statsmodels already exists. It covers 8 families, 5 penalties and 7 solvers, and it is a good check of the solvers. Every case uses seeded numeric columns. None has a categorical column, a missing value or a weight, none changes the row order, and none uses R. It tested the optimiser, not the path from a user's table to a coefficient.

On numeric data the core holds: gaussian, binomial and Poisson coefficients agree with statsmodels to a relative 1e-13, 3e-12 and 2e-9.

## Solution

A user can open one page and see, for each leaf model, what it was compared with, on which kinds of data, and how closely it agreed. A leaf that has not passed is marked experimental in the documentation. The same comparison runs before a release, so a later change cannot break a leaf unnoticed.

## User Stories

1. As an analyst, I want a linear leaf with a text column to give the same coefficients as R's `lm`, so that I can trust and explain it.
2. As an analyst, I want the coefficient table to name each category and its baseline, so that I can read it like an R or statsmodels summary.
3. As an analyst, I want the same model whatever the order of my rows, so that I can reproduce a result.
4. As a risk reviewer, I want standard errors, t values and p values checked against a reference, so that I can cite them.
5. As a user with weights, I want weighted fits checked, so that survey or exposure weights are honoured.
6. As a user with missing values, I want each missing-value policy compared with an equivalent reference fit, so that I know what the model did with those rows.
7. As a user of any leaf model, I want to know whether it is validated or experimental, so that I can choose with open eyes.
8. As a user of columns with large or tiny values, I want results that do not depend on the units, so that rescaling a column does not change predictions.
9. As a maintainer, I want a new leaf model to be refused by the checks until it has a reference comparison, so that this gap cannot reopen.
10. As a maintainer, I want known disagreements listed with a reason, so that a difference in definition is not mistaken for a bug.

## Implementation Decisions

- **Reference tools only.** statsmodels and R run outside the package in a separate environment. Neither becomes a dependency. scikit-learn is not used. Reference numbers are stored with the tool, version, call and data they came from, so the normal test suite runs without either tool.
- **Start from the data table, as a user does.** Each case passes raw values and column types through the public Python surface. The reference receives the same table through its own formula interface. No case prepares a design matrix for mltreelib by hand.
- **Every leaf model and family is crossed with the same data conditions:** numeric only; one text column; several text columns; numeric and text; a text column with a rare level; a level absent from a leaf; an unseen level at prediction; missing numeric values; missing categories; weights; columns differing in size by a factor of a million; and reshuffled rows. A combination that is refused must raise a clear error, which is itself checked.
- **What is compared:** coefficients by name, standard errors and test statistics where they are valid, log-likelihood or deviance, dispersion or scale, and predictions. Predictions are compared even when the parameters differ in form.
- **Tolerance is set by the kind of solver.** Closed-form fits agree to about 1e-10 relative, iterative likelihood fits to 1e-6, and quantile fits by their loss, because the best coefficients may not be unique.
- **Two references where possible.** When statsmodels and R disagree with each other, the case records both and states which definition mltreelib follows.
- **Every `leaf_encoding` option is checked** against the matching reference coding: treatment and sum contrasts against both tools, the others against their formula.
- **Validated or experimental.** A leaf that has not passed is marked experimental in its documentation. Whether it should also warn when used is open.

### References

| Leaf model or family | statsmodels | R |
|---|---|---|
| Gaussian linear | `OLS`, `WLS` | `lm` |
| Binomial, probit, Poisson, gamma, Tweedie | `GLM` | `glm`; `statmod` for Tweedie |
| Negative binomial | `NegativeBinomial` | `MASS::glm.nb` |
| Beta | `BetaModel` | `betareg` |
| Softmax | `MNLogit` | `nnet::multinom` |
| Quantile | `QuantReg` | `quantreg::rq` |
| Expectile | asymmetric least squares, by formula | `expectreg` |
| Huber | `RLM` | `MASS::rlm` |
| Tobit | by likelihood | `survival::survreg` |
| Heteroscedastic | by likelihood | `nlme::gls` or by likelihood |
| Survival families | where available | `survival::survreg` |
| Ordinal logit and probit | `OrderedModel` | `MASS::polr` |
| LDA and RDA | by formula | `MASS::lda`; `klaR::rda` |
| Naive Bayes | by formula | `e1071::naiveBayes` |
| MARS | none | `earth` |
| Mean, median, k-NN | by formula | by formula |

On the development machine R 4.3.3 has `MASS`, `survival`, `mgcv` and `nnet`. The other packages must be installed first.

### Categorical data study

Diamonds is the main worked example, because its clarity, cut and colour grades have a known quality order that no model is told. Healthcare expenses and credit-g join it: healthcare has few levels, and credit-g has 13 text columns on 1,000 rows, where contrasts overfit in small leaves.

The study compares ways to use a category on held-out rows, and reports the overall error and the predicted price of the best and worst clarity grade at about 1 carat.

First results on diamonds (2026-12-25; all 53,940 rows, all columns, means of 5 random 70/30 splits, default settings unless named). The last two columns are average predictions for held-out stones of 0.98 to 1.02 carats; the actual averages are 2,763 and 10,178. The contrast rows were built outside the library, with one contrast-coded model per leaf.

| Method | RMSE | MAE | Worst grade (I1) | Best grade (IF) |
|---|---:|---:|---:|---:|
| One line, codes as numbers | 1,471 | 890 | 5,057 | 5,746 |
| One line, average-price encoding | 1,316 | 812 | 5,236 | 6,655 |
| One line, contrasts | 1,146 | 743 | 1,185 | 7,153 |
| One line, contrasts that vary with carat | 853 | 480 | 2,420 | 8,737 |
| One line, log price on log carat, contrasts | 803 | 403 | 2,384 | 8,213 |
| Mean tree, depth 6, categories ordered by frequency | 1,057 | 576 | 3,192 | 10,508 |
| Mean tree, depth 6, categories ordered by target mean | 863 | 485 | 3,936 | 9,342 |
| Linear tree, depth 3, codes as numbers | 2,253 | 628 | 5,901 | 7,580 |
| Linear tree, depth 3, contrasts | 1,875 | 348 | 2,181 | 10,312 |
| Linear tree, depth 6, contrasts | 2,450 | 298 | 2,707 | 10,305 |
| LightGBM random forest | 989 | 533 | 4,032 | 7,619 |
| LightGBM boosting, 300 rounds | 536 | 273 | 2,698 | 10,319 |
| CatBoost, 500 rounds | 530 | 279 | 2,836 | 10,114 |

The linear-tree RMSE comes from records with impossible sizes (a dimension of 0, or a width or depth above 20 mm): 23 of 53,940 rows. With those rows left out of the scoring only, the contrast trees score 635 (depth 3) and 559 (depth 6), against 531 for LightGBM boosting. The predictions are not limited; the leaf warning is what points a user to such rows.

Questions the study still has to answer: whether an interaction between a category and a numeric column belongs in the leaf or should be left to splits; merging categories with similar coefficients; shrinking category coefficients towards each other when a leaf has few rows; and whether the gain that scores splits should use the contrast-coded leaf model.

### Order of work

1. Contrast coding, `leaf_encoding` and the row-order fix (in progress, outside this spec).
2. The comparison harness and the gaussian, binomial and Poisson families over all data conditions.
3. The remaining linear families.
4. Ordinal, discriminant and naive Bayes leaves, then MARS, k-NN and survival leaves.
5. The results page, the experimental labels and the check that refuses an unvalidated leaf.

Each wrong answer found is fixed, with its own ledger row, before the next step starts.

Known before this work starts: **MARS depends on the units of a column.** With `earth` as the reference (same settings, held-out rows), MARS matches closely on number columns of ordinary size. Dividing every column of the Friedman test data by 100 raises the error from 1.01 to 1.69, and by 100,000 to 4.86. A fixed ridge penalty explains part of it, fixed numerical cut-offs probably the rest. The maintainer decided on 2026-12-25 to fix it in this spec, not before.

## Testing Decisions

- The stored reference numbers are ordinary tests. The full comparison against live tools is a separate command, run before a release.
- Row-order, unit-change and category-renaming tests need no reference tool and cover every leaf: shuffling rows, multiplying a column by a constant, or renaming categories must not change predictions beyond rounding, apart from documented penalty effects.
- Each comparison case must be shown to fail on a deliberately broken input, such as codes used as numbers, so that a passing case means something.
- Prior art: the linear leaf conformance suite, which stays as the solver check.

## Out of Scope

- New leaf models, and `ModelMeta`, `ModelBoost` and `BayesModel`.
- Matching the default settings of statsmodels or R. Cases set the options that make the two definitions equal.
- Speed comparisons.

## Further Notes

Open questions for the maintainer:

1. Should an experimental leaf also warn when used, as Shapley does, or is the documentation label enough?
2. Should `ModelMeta` wait for the whole spec, or only for steps 1 to 3?

## Split of the work

**Changed later on 2026-12-25:** the maintainer put the release first. The newer leaves (and tobit) ship in v0.4.23 marked experimental, with the fixes found so far. The remaining checks and the rows-per-leaf measurement move to the next version. The original split follows.

Decided on 2026-12-25. **v0.4.23** covers step 4 for ordinal, LDA, RDA, naive Bayes, MARS (with the units fix), k-NN and survival leaves, and measures how many rows per leaf each needs. **The next version** covers the comparison of the main linear leaves with statsmodels and R, together with the Shapley fix (Spec 39).

## Open points and checks not done

Kept here so that none is lost. Each stays until it is fixed, decided or dropped by the maintainer.

### Open points

| # | Point | Evidence | Where it goes |
|---|---|---|---|
| O1 | The default `min_rows=15` is thin for a leaf model with several inputs. One set of defaults does not suit every leaf type. | Sales forecast example, 140 rows with noise: median error 7.57 at 15 rows per leaf, 2.26 at 40, 2.21 with no split. | Later spec: measure per leaf type, then the maintainer decides the defaults |
| O2 | Default splits are scored on averages even when leaves fit lines. A better-scoring split can give worse lines. | Same example. Splits scored on lines (`split_eval="exhaustive"`) gave 3.22, against 7.57. | Later spec |
| O3 | A few linear-leaf predictions land far outside the target range. | Protein data with added gaps: at most 4 of 3,600 rows raise the error from 5.08 to 6.28. More rows per leaf did not cure it. Never clipped, by decision. | Later spec |
| O4 | A category split needs `min_rows` on each side before the missing rows are added; a number split needs them after. | 7 of 104 test nodes passed over a better category split. Same rule in all three category scans. | Later spec; the maintainer decides which rule is right |
| O5 | Linear-leaf failures on concrete and Miami housing were not investigated. | Found in the single-tree comparison. | Later spec |
| O6 | Tobit leaves can stop far from the best fit. | Spec 38 ledger, B-49. | Later spec; marked experimental in v0.4.23 |
| O7 | `split_test="mob"` ignores sample weights. | Found in review. | Later spec; documented in v0.4.23 |
| O8 | Python gain functions stop responding from 20,000 cells, and hide exceptions. | Reproduced. | After v0.4.23, by decision |
| O9 | Spline survival leaves are never fitted: `gamma` stays `[-1, 1, 0]` and every coefficient 0, so the curve does not depend on the data's shape. | `ModelTree(max_depth=0, leaf_family="spline")` on any data: `leaf_summary(0)` shows these values. Not currently implemented. Two different datasets give the same curve, S(t) = exp(-t / e): 0.692, 0.159, 0.00064 at t = 1, 5, 20. | Refused in v0.4.23; next version |
| O10 | AFT linear leaves are least squares on log time. Censored times count as events, and `aft_dist` changes the curve but not the fit. | `leaf.rs`, AFT branch: `events` is never read there. With half of 400 rows marked censored, the fit is identical: intercept 0.9180, slope 0.5225, scale 0.3146. | Fixed in v0.4.23 |
| O11 | `predict` on AFT and cure leaves returns the Kaplan-Meier median of the leaf, not the model's. | AFT, `time = exp(1 + 0.8 x)`: `predict` gives 2.749 for x = 0 and x = 1. | Fixed in v0.4.23 for AFT; cure refused |
| O12 | A `cure_fraction` that you set is mixed with the curve of all subjects, so long-term survival is above the fraction you set. | 6 events at times 1 to 6, 4 censored at 9, `cure_fraction=0.25`: S(8) = 0.25 + 0.75 * 0.4 = 0.55. | Refused in v0.4.23; next version |
| O13 | The naive Bayes variance floor is a share of the largest variance in the leaf, so one large column changes the others. | Two normal columns, one times 1e6: probabilities move by up to 0.55. With `bayes_var_smoothing=0` they agree to 1e-15. | Documented setting; maintainer decides |
| O14 | `split_precision=0.001` rounds thresholds, so a column in small units splits differently or not at all. This affects every leaf type. | `max_depth=2` on a column times 1e-5: one leaf instead of four. With `split_precision=None` results agree. | Documented default; maintainer decides |
| O15 | k-NN distances are not scaled, and `k` counts rows, not weight. Integer weights therefore do not equal repeated rows. | Columns times 100, or weights 1 to 3 against repeated rows: predictions move. | Maintainer decides |
| O16 | The `distance` k-NN variant adds 1e-4 to every distance, so it depends on units when distances are small. | All columns times 1e-5: predictions move by up to 4. | Later |
| O17 | `MarsRegressor` in Python has `fast_k=10` and `quantile_knots=False`. The MARS leaf and the Rust core use 20 and `True`. | `PyMarsRegressor` signature in `mltreelib-py/src/lib.rs`. | Maintainer: one set of defaults |
| O18 | MARS counts `endspan` in distinct values, not in rows, for columns with more than `2 * endspan` values. | `mars.rs`, knot selection. | Later |
| O19 | MARS cross-validation pruning compares the target with the linear predictor, without the link, and takes folds in row order. The leaf does not use it. | `prune_by_cv` in `mars.rs`. | Later |
| O20 | MARS is behind `earth` on concrete strength (held-out RMSE 7.05 against 6.62, degree 1; 6.70 against 6.38, degree 2). | Same 70/30 split and settings. It was so before the units fix. | Later |
| O21 | Weighted survival trees with splits differ from trees on repeated rows. The cause was not examined. | `max_depth=2, min_rows=40`, weights 1 to 3; `max_depth=0` agrees. Possibly `min_rows` counting rows. | To examine |
| O22 | Survival times are compared with an absolute 1e-9 tolerance. | `leaf.rs` and `split.rs`. Not tested with tiny time units. | Later |
| O23 | AFT leaves read a missing value in a training row as 0 when they compute `scale`. The fix of this version covers prediction only. | 10% of x missing, x about N(3, 1): `scale` 0.605, against 0.310 on the complete rows. | Fixed in v0.4.23 |
| O24 | MARS knot spacing now follows the total weight, so weights times a constant can give another model. This is new with the integer-weight fix; the GCV score used the total weight before. | 300 rows, weights 1 to 3, all times 0.1: predictions move by up to 0.043. | Maintainer: keep, or normalise for spacing |
| O25 | With three or more classes, `gain="ctree"` and `gain="maxstat"` use the class numbers as numbers, so renumbering the classes changes the tree. | 600 rows, 3 classes, one text column: the tree differs over three renumberings. Older than v0.4.23. | Maintainer decides: class indicators or refuse |
| O26 | `mob` with three or more classes still depends on the numbering when a text column is a candidate: levels are ordered by a projection that depends on which class is left out. | Same data, `gain="mob"`. Numeric columns are invariant. | Next version |
| O27 | `gain="deviance"` with three or more classes is refused except on linear leaves with `split_eval="exhaustive"`. | It panicked in `split.rs` before v0.4.23. | Next version: build the scan |

### Checks not done

| # | Check | Why it was not done |
|---|---|---|
| C1 | `credit_scoring.py`, `two_stage_survival.py`, `churn_risk_timing.py` before and after the missing-value gain fix | Passed the 400-second limit |
| C2 | `visualization.py` after the fix | `pygraphviz` missing from that environment |
| C3 | `real_tree_studies.py` | Needs a study name |
| C4 | `categorical_gap.py` | Needs CatBoost; three datasets were also missing earlier |
| C5 | Category trees with linear leaves, row weights, class gains, three or more classes, and forests against an independent grower | Outside the benchmark session's check |
| C6 | The missing-value gain on data with natural gaps in a regression target | The regression datasets used have none; gaps were added |
| C7 | The tuning examples (`hpo_*`) | Run once, before the release |
| C8 | RDA against `klaR::rda` itself. Ordinal (`MASS::polr`), LDA (`MASS::lda`), RDA (Friedman's formula, `MASS::qda` and `MASS::lda` at its ends) and naive Bayes (`e1071`) were compared at `max_depth=0` on two datasets each and agree to 2e-8 or better, with `l2=0`, `lda_shrinkage=0`, `standardize=False`, `bayes_var_smoothing=0`, and `e1071` set to the variance divisor n and smoothed priors. The defaults differ from those references by design. | `klaR` did not install: its `stringi` dependency failed to build |
| C9 | k-NN leaf against the formula computed outside the library; survival, AFT, cure leaves against `survfit`, `survreg` and `coxph` Done since for survival: Kaplan-Meier against `survfit` (1e-15) and AFT against `survreg` (1e-9). k-NN and `coxph` not done. | Same |
| C10 | A stored-reference file and a live comparison script in `benchmarks/suites/` for all seven leaf types; MARS against `earth` as an ordinary test | Same. MARS and the four classifier leaves were compared by scratch scripts only |
| C11 | Rows per leaf for every leaf type, including the linear and mean baselines | Skipped entirely, by decision. When run: depth 3, then depths 6 and 9 and large data |
| C12 | Missing categories, unseen and absent levels for the new fixes; a column times 1e6 against text columns | Only the generic unit, order, weight and missing checks were run |
| C13 | Docs and examples for the changed MARS, AFT, cure and k-NN behaviour; experimental labels; docs gates | Briefed separately by the maintainer |

## Next version: survival leaf models

**Main workflow.** The maintainer grows a classification tree on one row per ID, then refits its leaves with survival models on all rows of those IDs (`tree.fit`, then `tree.retrain(rows, (time, event), leaf_family=...)`). Survival trees grown from scratch come second. Every item below must keep `retrain` correct for this workflow first.

- **Spline leaves (Royston-Parmar).** Restricted cubic spline in `ln t` for the log cumulative hazard, with predictors, fitted by censored maximum likelihood. References: R `flexsurv::flexsurvspline`, or the spline baseline of `lifelines`.
- **Cure leaves (mixture, with predictors).** A cured share and a latency model that both read the leaf's columns. References: R `smcure` or `flexsurvcure`.
- **Compare leaf survival models.** Grow one tree, refit it with each leaf model (Kaplan-Meier, AFT in three distributions, spline, cure) and compare held-out Brier score and concordance.
- **`gain="aft_deviance"`.** It computes no AFT likelihood. On a numeric column it scores `(O - E)^2 (1/w_L + 1/w_R)` from the log-rank sums, and on a categorical column the variance reduction of martingale residuals, as every survival gain does. Refuse or rename it, or build the likelihood gain.
- **Faster survival splits.** `scan_column_survival` and `scan_column_categorical_survival` in `split.rs` rescan all rows for every event time and every threshold, so the cost is cubic (250, 500 and 1,000 rows with distinct times: 0.38, 2.0 and 17.3 s; the same 1,000 rows rounded to 50 times: 1.1 s). Proposal: give each row the index of its event time once; keep left-side deaths and at-risk weight per event time and update them as rows move left, so that a threshold costs one pass over event times; then grow with the existing histogram bins, and optionally bin the event times. Acceptance: the same splits and gains as today to 1e-9 on data without exact ties, weights and missing values included. Lower priority than the leaf models.

## Next version: fitting cost and class splits

- **Fit leaf models once.** Today every node of a non-gaussian tree gets a full model for the pruning score, final leaves twice and the root once more. Two candidates to test for yes/no, count and other families: (a) score nodes from simple node statistics and fit models only in the final leaves (in a first test `qsar-biodeg` got worse, log-loss 0.411 to 0.516 at depth 6, five other datasets about equal); (b) the maintainer's rule: prune upward from the leaves and stop on a branch as soon as a parent is not worth cutting, so that nodes near the root are never fitted. Also reuse a leaf's fitted model for its score.
- **Explicit `leaf_family="softmax"` keeps `gain="sse"`**, which splits on class numbers. Decide between a gini default and a refusal.
- **Smoothing for two classes.** Bench result for the same class smoothing on yes/no targets: average leaves 16 of 16 better at depths 6 and 9, linear leaves 13 of 16 and 16 of 16. It needs a check of odds, log-odds and explanations first.
- **Class smoothing left out.** LDA, RDA, ordinal and naive Bayes leaves are not smoothed (`class_smooth` refuses them). Zero probabilities are still possible there.
- **MARS softmax leaves are refused.** `leaf="mars"` with the softmax family only ever fitted class shares (identical to `leaf="mean"` in 54 of 54 fits). It now raises "not currently implemented". Next version: fit a MARS class model.
- **Class codes still read as numbers.** `majority_class`, `entropy`, `gini`, `to_dot`, k-NN leaf names, `break_down` and `shapley` (both refused) are dealt with. Still from the codes on softmax trees: `mean`, `std`, quantiles, `prob`, `odds` and `log_odds` in `leaves()` and `leaf_stats()`; `yval` of inner nodes and `deviance` in the printed tree; `dev` in `to_dot`. Inner nodes store no class shares, which a fix for the last three needs, and `break_down` and `shapley` too.
