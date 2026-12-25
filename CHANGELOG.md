# Changelog

This file records user-visible changes. [GitHub Releases](https://github.com/jkapila/mltreelib/releases) provides source archives. Tags under `archive/` mark historical snapshots. [PyPI](https://pypi.org/project/mltreelib/#history) lists published Python packages.

## v0.4.23

### Summary

A correctness release. Many default trees and predictions change, so refit saved models and compare before you replace them. This is a patch number with breaking changes; pin `mltreelib==0.4.22` to keep the old behaviour.

What changes for you:

- **Text or categorical columns:** linear and k-NN leaves encode the categories instead of reading their codes as numbers, and row order no longer changes the result.
- **Columns with missing values:** splits on them are scored against all rows of the node, so they are chosen more fairly.
- **Three or more classes:** pruning no longer depends on how the classes are numbered, trees are usually larger, and probabilities are smoothed (`class_smooth=0` turns that off).
- **Uplift trees:** new defaults test the difference in effect, and `ModelTree(gain="causal")` can return one leaf when it finds no reliable difference.
- **Survival:** AFT leaves now handle censored rows. `cure` and `spline` leaves, which gave wrong curves, raise "not currently implemented".
- **New:** `ModelForest`, `ModelStump`, classifier leaves, leaf data checks and `fit_quantiles`. Classifier leaves, `ModelForest` and Shapley values are the newest parts; the documentation says what has been checked against a reference.

Methods that used to give an arbitrary result for some input now raise an error that says so. Each one is listed below.

### Changes

- **Fix:** softmax trees read class numbers as numbers in places. `majority_class`, `entropy` and `gini` in `leaves()` and `leaf_stats()` now come from the leaf's class shares (natural logarithm, as for yes/no leaves); k-NN leaves name their most frequent class, not the mean class number, in the printed tree and rules; `to_dot` prints `class=` instead of `yval=`. Saved models keep the statistics they stored. Predictions do not change. Yes/no and number trees do not change.
- **Breaking:** `shapley` and `feature_importance(method="shapley")` on a softmax tree now raise "not currently implemented": they averaged class numbers.
- **Breaking:** `break_down` on a softmax tree now raises "not currently implemented": it started from the mean class number. **Rust API break:** `ModelTree::break_down` returns a `Result`.
- **Breaking:** `leaf="mars"` with `leaf_family="softmax"`, which `task="classification"` picks for three or more classes, now raises "not currently implemented". Such leaves only ever reported the class shares; use `leaf="mean"` for the same result. Saved models still load and predict.
- **Breaking default change for three or more classes:** softmax leaves now report `p = (n*p + share)/(n + 1)`, `n` the training weight in the leaf and `share` the class shares of all training rows, so a class a leaf never saw no longer gets probability exactly 0. Probabilities, and now and then the predicted class, change; the tree does not. New setting `class_smooth` on `ModelTree`, `ModelStump`, `ModelForest`, `LeafControl` and `retrain`: the strength (default 1), `0` for the earlier numbers. Classifier leaves and two-class trees do not change, nor do saved models. **Rust API break:** `ModelTreeParams`, `LeafControl` and `LeafModel` have a new field.
- **Fix:** `gain="deviance"` with three or more classes raised an internal panic. It now raises "not currently implemented", except on linear leaves with `split_eval="exhaustive"`, where it works.
- **Breaking fix:** pruning of trees for three or more classes (`prune="cp"`, the default, and `"bic"`) scored each node from the class *numbers*, not the classes: the same data numbered differently gave another tree, sometimes a single leaf. Nodes are now scored from their class counts, so default trees change and are usually larger. Larger trees give more zero probabilities, so held-out log-loss can rise where accuracy does not fall. Naive Bayes leaves keep their own score. `gain="mob"`/`split_test="mob"` on numeric columns and `gain="deviance"` on linear leaves with exhaustive search had the same fault. Refit such models.
- **Fix:** `retrain` with survival leaves gave every later person another person's event flag when it skipped a row (missing time or zero weight). Refit such models. An event list of the wrong length now raises.
- **Breaking:** a leaf that receives no rows in `retrain` no longer stays as it was in silence. With the same leaf kind and family it keeps its model and gives a `LeafFallbackWarning`; with a new kind or family `retrain` raises and changes nothing.
- **Fix:** `retrain` no longer warns that survival or mean leaves "predict their mean instead of a linear model", and a classification tree fitted on text labels can take survival leaves.
- **Breaking fix:** AFT leaves (`leaf_family="aft"`) are now fitted by censored maximum likelihood, and agree with R's `survreg` for `weibull`, `lognormal` and `loglogistic`. Before, they were least squares on log time: censored rows counted as events, a linear leaf paired each time with another row's predictors, `predict` returned the Kaplan-Meier median, and missing values were read as 0. Refit AFT models. `predict` now returns the model's median and can differ within a leaf. A leaf without events, or whose likelihood has no maximum, keeps its Kaplan-Meier curve and gives a `LeafFallbackWarning`. `l1`, `leaf_monotone`, groups, `non_negative`, `shrinkage`, other `leaf_na_policy` values, an explicit `leaf_solver` and leaves other than `"linear"` and `"mean"` now raise: not currently implemented. Saved models load and predict as before.
- `ModelTree.retrain` accepts `aft_dist`.
- **Breaking:** `leaf_family="cure"` and `leaf_family="spline"`, and non-default `cure_fraction` or `spline_knots`, now raise "not currently implemented" from constructors, `fit` and `retrain`. Saved models of either still load and predict. Both are planned again for the next version.
- **Fix:** a k-NN leaf row that shares no observed column with the query is no longer a neighbour. Before, it counted as distance 0, so a training row with every column missing was nearest to every query.
- **Fix:** weighted MARS fits space their knots from the total weight, not the row count, and ignore zero-weight rows when placing them, so an integer weight gives the same model as repeating the row. Unweighted fits are unchanged.
- **Fix:** MARS no longer silently ignores a numeric column with few distinct values, such as a 0/1 flag. A two-valued column enters as a linear term. Models with such columns change.
- **Breaking fix:** MARS leaves and `MarsRegressor` no longer depend on the units of a column. A fixed ridge penalty and fixed numerical cut-offs made a rescaled column give a different, sometimes much worse, model. `ridge_lambda` now applies to basis columns scaled to unit mean square, in binomial and Poisson fits too. MARS predictions can change slightly on columns of ordinary size.
- **Breaking fix:** squared-error gains (`gain="sse"`, `"sdr"`, and `"deviance"` for gaussian trees) now measure a split against all rows of the node. Before, the parent left out what the missing rows contribute, so a column with missing values got too small a gain: it could lose to a weaker column, or not be split at all. Default trees change when a split column has missing values, and so can their predictions; trees on complete data do not change. With few rows per leaf, linear leaves on trending lag columns can now split on the lags and predict worse; raise `min_rows` there.
- Add `min_level_rows` (rows a level needs in a node to go left; rarer levels go right) and `cat_smooth` (smoothed level order for `cat_order="target_mean"`) to `ModelTree`, `ModelForest` and `GrowthControl`. The default order is still `"frequency_desc"` and default trees are unchanged. **Under `cat_order="target_mean"` both now default to 10**, LightGBM's values for the same purpose, not tuned here; set `min_level_rows=0, cat_smooth=0` for the earlier trees. With the minimum on, smoothing rarely changes the tree.
- **Breaking:** `cat_order="target_mean"` on a categorical column now raises for more than two unordered classes and for vector, survival and causal targets: not currently implemented. The order was arbitrary or ignored there.
- `extract_rules()` shows level names instead of codes, `splits()` and `root_split()` add `levels` to category splits, rule sets accept rows with level names, boolean categories print as `False` and `True`, and ambiguous names are quoted in every print. **Rust API break:** `ModelTreeParams`, `RuleCondition` and `ModelTree` have new fields.
- **Breaking default changes for uplift trees** (`gain="causal"` only; other trees fit as before, and saved causal models load and predict as before). Defaults are now `split_test="effect"` (a test of the difference in effect, corrected for the split search), `leaf="mean"`, `prune="none"`, at least 20 treated and 20 control rows per child (`min_arm_rows`) and, for two-valued outcomes, 5 events and non-events per arm (`min_arm_events`). Before, the default tree reported segments that did not exist. A tree can now be a single leaf where it used to split. To get the old behaviour set `leaf="linear", split_test="none", prune="cp", min_arm_rows=0, min_arm_events=0`.
- **Breaking:** `split_test="chow"`, `"mob"` and `"ctree"` raise for causal trees: they test the outcome, not the effect. Causal `retrain` raises: not currently implemented. A causal fit with only one arm raises.
- Uplift leaves report treated rows, control rows, effect and standard error in `leaves()`, `summary()` and the printed tree, with a 95% interval only for `honesty=True`.
- Add `correction="doubly_robust"`, `overlap_limits` and `fit(..., propensity=)` for treatment not given at random, and `UpliftWarning`. **Rust API break:** `ModelTreeParams`, `LeafControl`, `CausalStats` and `ModelTree` have new fields.
- Add leaf data checks to `ModelTree`, `ModelStump` and `ModelForest`: `fit` and prediction report values that do not fit their leaf and levels a leaf never saw, and `data_checks(x)` lists them. New settings `data_check` (`"warn"`, the default, `"error"`, `"off"`), `data_check_k` and `input_limit`. New `LeafDataWarning`; `LeafExtrapolationWarning` is now its subclass and carries both reports in one message. Default predictions do not change. Fits with default settings can now warn. Models saved by older versions skip the check and say so once. Rust: `ModelTreeParams` has three new fields.
- `config()` now reports `gain`, `cat_order`, `cat_search`, `leaf_na_policy`, `preselect` and the other constructor settings that are plain read-outs.
- `leaf_solver="auto"` now uses the direct IRLS solve for encoded categorical leaves of every family except tobit, as it already did for gaussian ones. They had switched to L-BFGS past 20 terms, which was slower and agreed with the direct solve to only a few digits.
- **Breaking fix:** linear and k-NN leaves no longer read a categorical column's level codes as numbers. The new `leaf_encoding` parameter (default `"contrast"`, treatment contrasts; also `"one_hot"`, `"sum"`, `"target"`, `"m_estimate"`, `"count"`, `"woe"`) encodes it inside each leaf. Before, predictions depended on the row order of the training data. Default predictions change for every model with categorical columns and such leaves; saved models keep their old predictions. Unseen, absent and missing levels follow `leaf_na_policy`.
- **Breaking fix:** string levels are now coded in sorted name order, not first-seen order, so row order no longer changes categorical splits. Splits and predictions of models with string columns can change, including unsupervised ones. A `cat_order` list of level codes refers to the new codes.
- **Breaking:** MARS leaves no longer use categorical columns (they ignored most of them already, and read the rest as numbers). MARS, ordinal, LDA and RDA leaves now warn once at `fit` and name the columns.
- **Breaking fix:** `AnomalyModel(kind="eif")` and `ExtendedIsolationTree` cut categorical codes as numbers, so scores followed the order in which levels were seen. They now raise `ValueError` for text or declared categorical columns: not currently implemented.
- `AnomalyModel` (`hst`, `rct`, `active`, `pca`, `nmf`), `ClusterModel` (`cltree`, `hdbscan`, `urf`, and `pct` with neither `y` nor a numeric column), `ComponentModel`, `RuleModel`, `MarsRegressor`, `GamRegressor` and their core classes raise the same clear error. `ComponentModel.fit`, `RuleModel.fit`, `MarsRegressor.fit` and `GamRegressor.fit` accept `dtypes` for that check.
- Printed and Graphviz trees show level names in categorical splits.
- **Fix:** k-NN leaves keep every neighbour tied at the k-th distance, so row order no longer picks among them. Before, numeric-only leaves changed with the row order when distances tied, as they do on integer columns. Predictions change where there are ties.
- **Fix:** categorical splits order levels by total sample weight, not row count, so an integer weight now gives the same tree as repeating the row. Levels seen only on zero-weight rows no longer take part. Unweighted fits are unchanged.
- **Fix:** the `target`, `m_estimate`, `count` and `woe` leaf encodings now use sample weights. Unweighted fits are unchanged.
- **Fix:** `ModelTree.permutation_importance` and `feature_importance(method="permutation")` accept the rows that `predict` accepts, text columns included.
- `fit` and `retrain` give one `LeafFallbackWarning` when linear, MARS, k-NN or classifier leaves predict a constant instead of their model. `summary`, `report` and `leaves()` (`constant_reason`) say why. Predictions are unchanged.
- `retrain` now raises the same categorical warnings as `fit`.
- **Breaking:** `leaf_monotone` and `non_negative` raise when the leaf model uses a categorical column.
- Add `ModelForest`: bagging (`kind="bagging"`, the default) and random forest (`kind="rf"`) over complete `ModelTree` members, for regression and binary or multiclass classification, with out-of-bag scores, parallel fitting and save/load. Members use `ModelTree` defaults except `split_eval="histogram"` (the Rust `ModelTreeParams` default stays `Fast`). `feature_importances` sums to 1 when any member split.
- `col_sample` now applies to the MOB and ctree split searches too. They previously ignored it, so fits that set both can change.
- Add classifier leaves for class labels (Spec 23): `leaf="ordinal_logit"`, `"ordinal_probit"`, `"lda"`, `"rda"` and `"naive_bayes"`, with the settings `lda_shrinkage`, `rda_lambda`, `rda_gamma`, `bayes_smoothing` and `bayes_var_smoothing`. They work in `ModelTree` and `ModelStump`; `predict_label` also works for three or more classes with them. `leaves()` returns their fitted parameters under `classifier`.
- **Fix:** quantile linear leaves now reach the optimal pinball loss in any units. The earlier solver could stop far from it when inputs or targets were very large or very small, sometimes with predictions that were useless. Expect different predictions.
- **Fix:** Huber linear leaves no longer depend on the units of the data; small-scale targets gave wrong coefficients. Predictions change slightly.
- **Fix:** `cdf` on negative binomial leaves used the Poisson distribution; it now uses each leaf's dispersion.
- **Breaking:** `nb_alpha` and `beta_phi` raise for other leaf families, and `l1`, monotone or non-negative constraints raise for quantile, Huber and beta linear leaves (negative binomial: constraints). They were silently ignored. A negative binomial or beta leaf with too few rows to estimate its dispersion now falls back to a constant and says why.
- **Breaking fix:** `non_negative` and `non_negative_intercept` raise for linear leaves that are not gaussian. They fitted plain least squares, so Poisson and gamma predictions could be many times too large. For non-negative slopes set `leaf_monotone` to 1 for each feature. Monotone constraints on expectile linear leaves, which were ignored, also raise.
- **Rust API breaks:** `solve_quantile_lbfgs` is replaced by `solve_quantile_mm`; `solve_huber_regression` takes one iteration limit; `LinearModel` has a `dispersion_info` field.
- `cdf` on a negative binomial leaf without a dispersion estimate (mean or fallback leaf) raises unless `nb_alpha` is set.
- Add `fit_quantiles` (several taus in one call, crossing report, optional monotone rearrangement) and `enforce_quantile_order`.
- `leaves()` gains `family_fit`: pinball loss, Huber constant and scale, negative binomial dispersion with a Poisson test, or beta precision. Summaries print dispersion and the reason a leaf has no linear fit.
- `predict` emits one `LeafExtrapolationWarning` per call when a linear or MARS regression leaf predicts farther from the leaf's target mean than the leaf's target range, and names the column outside the leaf's training range. Predictions are unchanged. New snapshots store the column ranges; older snapshots still load.
- Mark Shapley values experimental: `shapley` and `feature_importance(method="shapley")` emit `UnstableAPIWarning`. They are wrong for linear, MARS and k-NN leaves (Spec 39).
- **Breaking:** `extract_rules`, `shapley` and Shapley importance now raise `ValueError` for trees with oblique splits. They returned wrong results.
- Add `ModelStump`: one leaf model fitted to all rows, with no splits. It is the same model as `ModelTree(max_depth=0)` with the same leaf options, and it refuses tree growth options such as `min_rows` or `gain`. `ModelStump.load` reads its own snapshots and refuses trees with splits.
- **Breaking:** Group controls with `solver="auto"` or `"ccd"` and any non-Gaussian linear leaf now raise an error. Previously, auto could select CCD and silently fit Gaussian loss. Explicit CCD also accepted quantile, huber, expectile, beta, survival, heteroscedastic, aft, cure and spline groups. Use a Gaussian linear leaf for groups.
- **Rust API breaks:** `max_depth` is now `Option<usize>` and `fit_leaf_model` returns `Result`. Snapshots saved with `max_depth=None` cannot be read by v0.4.22.
- Stabilize grouped CCD fits and report non-finite objectives as failures. Very strongly correlated groups can converge more slowly.
- Allow `max_depth=None` to remove the tree depth limit while retaining the other stopping rules.
- Return the model from `ModelTree.fit` for chaining.
- Reject `group_l2 > 0` when no coefficient groups are supplied.
- Allow NMF anomaly models to select the `hals`, `als`, or `mu` solver.
- Remove SciPy from the credit scoring example and report paired differences with standard errors.
- Repair the pruning example and fix slow convergence in the fixed-scale Tobit leaf solver.
- Speed up opt-in histogram splits for SSE, deviance, Friedman MSE, and SDR with per-bin moments. Python whole-fit medians for list-of-lists input, 50,000 or 200,000 rows, 20 Gaussian features, depth 6 or 10, mean leaves, and SSE gain show histogram speedups of about 3.5x–4x on 1 thread, 2.1x–2.9x on 4, and 1.6x–1.9x on 16; histogram fits were slower on 16 threads than on 4 in these runs. The default remains `"fast"`.
- Allow ExtraTrees with `split_eval="histogram"` through the grouped-value scan; v0.4.22 raised an error.

- Missing-indicator coefficients inherit their source feature's coefficient group in tree fits. Adding one indicator raises its default group weight from sqrt(k) to sqrt(k+1).
- Coefficient groups support reduced leaf designs, including path leaves and missing-value fallback models.
- Reject `max_bins` values below 2 instead of silently clamping them.
- Report repeated members within a coefficient group separately from overlapping groups.

## v0.4.22

### Summary

A linear-leaf solver release. Every linear leaf family now minimises one penalized objective, and unsupported solver and penalty pairs raise instead of being ignored. The default solver changed, so fits that used it can differ; the old value for each change is listed below.

- Linear-leaf conformance against statsmodels and glmnet references: 128 cells agree, up from 20 in v0.4.21, and silent ignores drop from 45 to 0 (`benchmarks/results/part-g-conformance-v0.4.21-partg.md`). One cell (Gaussian group penalty with CCD) reaches a lower objective than the FISTA reference and is recorded, not a bug.
- Rule ladder: `RuleModel(kind="zeror")` and `"oner"`, rule metrics, `explain_rules` and `rule_ladder` (Spec 36 Part F).
- Fixed defaults and errors on every surface: the solver default is `"auto"`, and each old value is listed below so you can pin it.

### Behaviour changes

- **Default `solver` / `leaf_solver` is `"auto"`.** Old: Rust `LeafControl::default()` used `irls` (`crates/mltreelib-core/src/leaf.rs:569` at v0.4.21); Python `leaf_solver=None` used IRLS for Gaussian, quantile, Huber, expectile, negative binomial and beta, and L-BFGS for every other family (`crates/mltreelib-py/src/lib.rs` near line 4557 at v0.4.21). New: IRLS, except L-BFGS when `p >= 20` and `n >= 200` with no L1 or group term, and coordinate descent for group penalties. To keep the old fit, pass `solver="irls"` for Gaussian-type families or `solver="lbfgs"` for the others.
- **Softmax linear leaves fit a true multinomial logit.** `leaf_family="softmax"` with `leaf="linear"` used to fit K one-vs-rest binomial models and ignore `solver` (B-44). Now class 0 is the reference and the solver is used. No switch restores the one-vs-rest fit; pin v0.4.21 to keep those numbers.
- **Unsupported solver and penalty pairs raise `ValueError`.** Old: these were accepted and the penalty was dropped, or the fit returned an all-zero, NaN-intercept model (B-36).
  - `groups` or `group_l2 > 0` with an explicit solver other than `"ccd"` (#60). Explicit `"ccd"` rejects binomial, probit, poisson, gamma, tweedie and tobit. Negative binomial and softmax reject group penalties. Explicit CCD accepted groups with quantile, huber, expectile, beta, survival, heteroscedastic, aft, cure and spline and fitted those families. In v0.4.22, `"auto"` can select CCD for other non-Gaussian families and fit Gaussian loss instead of the requested family.
  - Group member indices that are 0-based or out of range.
  - `leaf_family="negative_binomial"` with a solver other than `"irls"`, including L1 or elastic net. Old: under IRLS the L1 and elastic-net terms were not applied (the v0.4.21 branch passed only `l2`). Now they are applied; to keep the old fit, set `l1=0`.
  - `leaf_family="softmax"` with `leaf="linear"` and a solver other than `"irls"` or `"lbfgs"`, with `l1 > 0`, or with monotone or non-negative constraints. Old: accepted, and the solver was ignored.
- **`standardize=False` penalizes raw coefficients.** Old: L1 and group penalties in CCD and IRLS acted on the standardized-scale coefficient even when `standardize=False`. Penalized fits with `standardize=False` now give different numbers; unpenalized fits and all `standardize=True` fits are unchanged (checked against v0.4.21). Under `solver="ccd"` the old `standardize=False` numbers equal `standardize=True`, so pass that to keep them; the old IRLS L1 result with `standardize=False` has no switch.
- **Stochastic linear solvers start from penalized IRLS** (`cmaes`, `shade`, `nes`, `ga`). Old: cold start from the default point, so their results differ. There is no switch; pin v0.4.21 for the old numbers.
- **All-missing PCT clustering prototypes are `NaN`** (B-37). Old: `0.0`. Treat `NaN` as missing in downstream code; there is no switch.
- **Extended Isolation Trees standardize continuous columns** by training mean and standard deviation, and project missing rows consistently at fit and predict (B-34). Old: unstandardized scores; the APSFailure default ROC-AUC moved from 0.5614 to 0.9373. Refit saved EIF models; there is no switch.
- **AFT, Cure and Spline survival pruning uses the exponential deviance** (B-26), as `leaf_family="survival"` already did. Old: the pruned tree depended on the time unit, so structures may change. Refit; there is no switch.

### Other changes

- `RuleModel(kind="zeror")` and `RuleModel(kind="oner")` (Holte 1993; missing values form their own bucket; regression variant is an extension), with a new `task`, `min_bucket` and `categorical` option. Neither can be saved yet.
- `RuleSet.metrics(x, y, task)` and `RuleModel.rule_metrics(x, y)`: per-rule and overall coverage, precision, rule length and the ZeroR floor.
- `explain_rules(model, X)`: rules fitted to any fitted model's predictions, with fidelity. `rule_ladder(X, y)`: ZeroR, OneR, depth 1-3 trees and C5.0-style rules on one held-out split (Spec 36 Part F).
- Loading a saved non-URF `ClusterModel` created with `n_clusters` no longer re-emits the unused-parameter `UserWarning`, and subsample stability refits do not emit duplicate warnings (B-35).
- Clustering missing values (Spec 22): PCT numeric splits route missing values left without NaN target poisoning, and Python `y` accepts `None`/`pd.NA`. All-missing prototypes are `NaN` (see Behaviour changes) (B-37).
- Binary `MetricsReport("classification", ..., proba=...)` and `Metrics.hosmer_lemeshow` now compute the Hosmer-Lemeshow goodness-of-fit test (`hosmer_lemeshow_stat`, `hosmer_lemeshow_df`, `hosmer_lemeshow_p`, and `hosmer_lemeshow` decile table; documented in `docs/guides/metrics-plots.md`) (#49, B-02).

## v0.4.21

### Summary

A correctness release. It fixes places where v0.4.20 returned a silently wrong answer. Some of those places now raise an error or warning instead, so code that ran on v0.4.20 can fail; see the table below.

- Ridge and lasso linear leaves now print inference: ridge leaves show standard errors, t, p, effective degrees of freedom and R²; lasso and elastic-net leaves show the active set without p-values (#48).
- Survival tree pruning uses the exponential deviance, so the tree no longer changes with the time unit (#54).
- Unsupervised random forests draw synthetic rows from independent marginals, so clusters and proximities work (#52).
- `extract_rules(simplify="none" | "pessimistic")`: `"none"` reproduces `predict` exactly; rule statistics are computed, not invented; survival rules show the median survival time (#55).
- L-BFGS leaves that do not converge retry IRLS and otherwise raise; they never return all-zero coefficients (#59).
- `drop_fallback` leaves fit a secondary model without the missing columns when enough rows allow it, and log warnings for mostly-missing columns in `training_log()` (#61).
- Integer class labels: new `task="auto" | "regression" | "classification"`; classification preserves the original label type, including NumPy scalars and booleans (#58).
- ±inf targets are dropped like NaN for Gaussian leaves, with the existing warning, instead of panicking in debug builds. Other families still reject them.
- Varimax rotation maximises the varimax criterion on the reported PCA basis (#56).
- PCA/NMF anomaly models no longer flag rows against a zero threshold when training residuals are only numerical noise.

### Behaviour changes

| Change | v0.4.20 | v0.4.21 | What to do |
|---|---|---|---|
| Linear leaves `standardize` default | raw columns | `True`; coefficients back-transformed to original units | Penalized fits give different numbers. Pass `standardize=False` for the old fit |
| `leaf_na_policy` default | Rust default `indicator`, Python `drop_fallback` | `drop_fallback` on every surface | Pass `leaf_na_policy="indicator"` for indicator terms |
| Integer targets with few distinct values | silently regression | still regression, with a warning | Pass `task="classification"` for class labels or `leaf_family="poisson"` for counts |
| `groups` / `group_l2` with an explicit solver other than CCD | silently ignored | `ValueError` | Pass `solver="ccd"` with Gaussian leaves. The v0.4.22 `auto` exception is described above. |
| `prune="mdl"` on numeric targets | no-op | `ValueError` | Use `prune="bic"` or `"cp"` |
| `MetricsReport("competing_risks", ...)` without `risk_scores` | C-index 0.5 | `ValueError` | Pass `risk_scores={cause: scores}` for every cause |
| `n_clusters` with a cluster kind that does not use it | ignored | warning | Remove the argument |
| `gain="deviance"` with `leaf_family="survival"` | panic | `ValueError` | Use the default gain or `gain="logrank"` |
| `rotation="varimax"` | wrong rotation | different, correct components | Refit saved component models |
| Survival trees, URF models, extracted rules | results above were wrong | different, correct results | Refit and re-extract |

### Documentation and examples

- Anomaly, survival, metrics, model-inspection, clustering, classification, uplift, evaluation, serving-contract and visualization guides corrected against the code; removed metrics that do not exist (Hosmer-Lemeshow, MedAE, pinball, decile Brier).
- `gain="tobit"` is documented as a hurdle criterion.
- Removed `plot_sklearn_comparisons.py`; fixed the clustering, anomaly, stump, competing-risks, missing-routing and honesty examples.
- New credit-scoring, customer-segmentation and churn guides (Online Retail II loader `load_online_retail_ii`).

## v0.4.20

### Summary

- Complete family summaries and model reports with fitted-loss, solver-status, and effective-control details. Report coefficient inference only for supported unpenalized fits.
- Include categorical cluster profiles, validity and stability metrics, and anomaly review queues in model reports. Preserve these reports and model metadata through unsupervised save/load. Validate PCA/NMF anomaly snapshots with a shared versioned envelope.
- Add Kaplan–Meier policy summaries, Greenwood intervals, event-capture and cost reporting, and survival threshold optimization with shared validation.
- Keep causal linear leaves aligned with shared design preparation and explicit solver controls. Support string labels in one-vs-rest metrics and plots, and reset inferred fit metadata between fits.

### Documentation and examples

- Expand clinical, survival, uplift, forecasting, anomaly, clustering, and model-inspection guides with runnable examples and refreshed figures.
- Stamp guide publication metadata from Git history and check it in documentation CI.

## v0.4.16

### Summary

- Added `Dataset` (`mltreelib.data`) with role tracking, profiling, splitting, and direct `ModelTree.fit(ds)` / `ModelTree.predict(ds)` hand-off.
- Added `MetricsReport` (`regression`, `classification`, `time_series`, `survival`, `competing_risks`, `uplift`) with `on_missing="drop" | "error"`, uplift policy table, `uplift_threshold`, and uplift-by-decile reporting.
- Added `mltreelib.data` helpers for profiling, association screening, exact-DP binning/IV, scaling, and deterministic splits without altering missing values.
- Hardened model input boundary: native `polars.DataFrame` and `pyarrow.Table` support as `X`, `ModelTree.predict(..., on_missing_columns="warn" | "error" | "allow")`, `ModelTree.fit(..., y_missing="warn" | "error")`, strict `id_col`/`group_col`/`protected_attribute` resolution, and clearer errors for 1-D inputs, unequal column lengths, and unencoded string class labels.
- Fixed NaN handling in `Metrics` (including `competing_risks` total-order / loop fixes) and removed `MetricsReport` missing-value refusals.
- Repaired survival/uplift dataset registry entries (`flchain`, `pbc`, `mgus2`, `gbsg2`, `veteran`, `colon`, `rott2`, `nsw`, `jobs_ii`, `hillstrom_email`), added `load_survival_dataset` / `load_uplift_dataset`, SHA-256 verification, and `MLTREELIB_OFFLINE=1` mode.
- Removed the `cvx` optional dependency from the package (`tests/cvx_reference.py` is test-only); moved `pygraphviz` to the `docs` group only.
- Scale-free `cp` cost-complexity pruning (`prune="cp", cp=0.01`), deterministic categorical gate statistics, and byte-identical model serialization (no timings stored).

### Python versions and CI

- Python 3.10 is dropped (`requires-python >=3.11`); CI tests 3.11 to 3.15 (3.15 may fail without blocking). Tests that need the downloaded dataset suite now skip unless that exact dataset is present (they failed on CI checkouts that only have the bundled dataset).

### Defaults and metrics

- Per-family defaults: `ClusterModel`, `RuleModel` and `AnomalyModel` use `min_rows=20` (was 5, 5, 10); `AnomalyModel` uses `max_depth=10` (was unset, with a per-kind fallback). `ModelTree` is unchanged (6, 15, 0.5).
- `MetricsReport(..., on_missing="drop" | "error")`: `"drop"` (default) scores complete rows and shows the missing counts; `"error"` raises when any input has a missing value.
- New `tests/test_sanity_basics.py`: a small cross-task matrix (inputs, missing values, edge sizes, determinism, save/load, defaults, metrics).

## v0.4.15

### Spec 27 regression methods expansion

- Implement cardinality-adaptive binned histogram split routing for accelerated continuous regression tree partitioning.
- Implement multivariate linear quantile regression leaves with smoothed pinball loss and L-BFGS Quasi-Newton optimization, non-crossing diagnostics, and 0D median fallback.
- Implement robust Huber hyperplane regression with median absolute deviation (MAD) scale estimation ($\hat{\sigma} = 1.4826 \cdot \text{MAD}(r)$) and outlier rejection.
- Implement asymmetric expectile regression with squared loss routing for continuous risk envelopes.
- Implement Non-Negative Least Squares (NNLS) with active set Lawson-Hanson updates for sign-constrained physical modeling.
- Implement Group Lasso and Sparse-Group Lasso via Proximal Block Coordinate Descent (BCD) with soft-thresholding for structured multi-collinear groupings.
- Implement Negative Binomial and Beta Generalized Linear Model (GLM) leaves for overdispersed count and bounded rate distributions.
- Implement Penalized B-Spline Generalized Additive Models (GAM) with adaptive quantile-spaced knot placement.
- Evaluate hierarchical shrinkage between parent and child leaves for variance reduction across deep tree splits.

### Documentation and example consolidation

- Consolidate 27 fragmented example pages into 11 flagship guides organized across Data & Metrics, Regression & Continuous Models, Causal & Unsupervised, and Architecture, Inspection & Tuning.
- Standardize all public example code on high-level unified facades (`AnomalyModel`/`AnomalyTree`, `ClusterModel`, `ComponentModel`, `ModelTree`, `optimize`/`AskTell`).
- Add publication-grade SVG visual assets for multi-study regression benchmarks, optimization trajectories, and factor analysis rotation biplots.
- Relocate Field Notes into the Benchmarks navigation section and streamline top-level documentation structure.


## v0.4.14

### Standalone optimization solvers and multi-objective algorithms

- Implement exact shallow optimal decision tree (OCT) solver for depth-1 and depth-2 trees using pure-Rust branch-and-bound integer formulations.
- Formulate sparse ensemble pruning and rule selection solvers using Mixed-Integer Linear Programming (MILP) with HiGHS and native branch-and-cut fallback.
- Extend `mltreelib.solvers.AskTell` multi-objective optimizer with MOEA/D decomposition, NSGA-III reference points, and Island migration topology.
- Add batch evaluations and matrix whitening fixes in black-box optimizers and CMA-ES.
- Remove legacy `get_params` in favor of native `.config()` across `ModelTree` and `GrowthControl`.

### Benchmark suites restructuring and empirical rigor

- Move all 11 core modeling suites to a dedicated `/suites/` directory (`docs/suites/`) with clean routing and navigation decoupled from `/examples/`.
- Enrich all 11 benchmark suites with formal mathematical loss formulations, link functions, first-order conditions, and operational failure mode analysis.
- Add top-level suite orchestrator `examples/suites/run_all.py` validating all 11 suites end-to-end.
- Constrain Mermaid diagram heights with horizontal pipelines (`flowchart LR`) and viewport-preserving CSS rules.

### Production blog case studies

- Curate blog to 5 core business case studies with 20-seed empirical benchmarks, reproducible standalone scripts, and publication SVGs/PNGs:
  - Prescriptive inventory replenishment with Lagrangian dual search.
  - Two-stage hierarchical survival trees using native `tree.retrain()`.
  - Glass-box credit scoring with monotone constraints and reject inference.
  - Causal uplift modeling with honest causal trees and Qini curves.
  - Zero-imputation predictive maintenance on Scania APS telemetry.

## v0.4.13

### Unified component analysis, factor analysis, and rotations

- Decompose continuous features using pure Rust core `ComponentModel`: PCA, SVD, Whitening (ZCA and PCA variants preserving Mahalanobis geometry), FastICA, Non-Negative Matrix Factorization (NMF), and Exploratory Factor Analysis (Principal Axis Factoring / Minres). [Spec 25](specs/25-unified-model-surface-components-and-diagnostics.md)
- Support iterative communality estimation ($h_i^2 = 1 - \psi_i$), squared multiple correlation (SMC) initializations, Thomson-Bartlett factor scores, and Schmid-Leiman hierarchical bifactor orthogonalization for oblique multi-factor solutions.
- Resolve rotational indeterminacy via R-aligned factor rotations: orthogonal Varimax, Quartimax, Equamax, Parsimax, Biquartimax, the generalized Orthomax family ($\gamma \in [0, 1]$), and oblique Promax ($m = 4.0$) with inter-factor correlation matrix output.
- Support multiple NMF solver kernels: Lee-Seung Multiplicative Updates (MU), Alternating Least Squares (ALS with projected Cholesky), and Hierarchical Alternating Least Squares (HALS coordinate descent with exact NNLS updates and L1/L2 soft thresholding penalties).
- Inspect decomposition diagnostics with unified `ModelReport` exposing condition number, singular value decay ratio, Frobenius reconstruction error, and Thurstone simple structure loading sparsity.

### Unified task facades and model modernization

- Unify anomaly detection under `AnomalyModel` facade supporting tree engines (EIF, DET, HST, RCT, Active, Context) alongside low-rank PCA and additive NMF reconstruction errors.
- Unify clustering under `ClusterModel` facade supporting predictive clustering trees (PCT), density bounding trees (CLTree), mutual reachability hierarchies (HDBSCAN), and unsupervised proximity forests (URF) with decision rule extraction (`rules()`).
- Extract transparent Quinlan propositional rule sets from fitted `ModelTree` with pessimistic error pruning using `RuleModel`.
- Deprecate scikit-learn-specific `get_params` / `set_params` conventions in favor of native `.config()` and snapshot serialization.

### Standalone solver surface

- Fit a weighted Gaussian or generalized linear model without growing a tree. Use `mltreelib.solvers.fit` with `sample_weight`. The result exposes coefficients, predictions, convergence, and the solver stop reason.
- Share one solver dispatch across standalone fits and leaf fitting. CCD, L-BFGS, and the evolutionary solvers now run through the same options, status, and convergence contract.

### Generic optimization seam

- Add the shared generic optimization seam in the Rust core. One objective, bounds, constraint, budget, request, and result contract now backs every optimizer method. [Spec 26](specs/26-generic-global-and-constrained-optimizers.md)
- Minimize a callable scalar objective with `mltreelib.solvers.optimize`. Pass one `(lower, upper)` pair per parameter. The optional `gradient` callable supplies exact derivatives, and smooth methods fall back to central differences.
- Pass nonlinear inequality constraints to `cobyla` with the `constraints` callable. Other methods reject nonlinear constraints instead of ignoring them.
- Run local, global, and constrained methods through one entry point. CMA-ES, SHADE, sNES, and GA share population kernels with standalone and leaf fits.
- Report the best point, best objective, iterations, evaluations, termination status, and optional history from every optimization run. Budget exhaustion never reports success.
- Count every objective call in one shared budget, including the calls a finite-difference gradient makes.
- Choose basin hopping's inner solver with `local_method`. Keep the best evaluated point when an L-BFGS-B gradient exceeds the remaining budget.

### Benchmarks and educational guides

- Add Suite 10 ([`examples/suites/component_benchmarks.py`](examples/suites/component_benchmarks.py)): Benchmarks PCA rotations, whitening geometry, NMF solvers, and subspace reconstruction outlier triage.
- Add educational guide on PCA rotations ([`docs/examples/pca-rotations.md`](docs/examples/pca-rotations.md) & [`examples/pca_rotations_educational.py`](examples/pca_rotations_educational.py)): Cognitive aptitude battery case study illustrating Thurstone's simple structure.
- Upgrade comparative anomaly and clustering suites with execution latency, throughput, score distributions, and Crosstab Sparsity (CSP) benchmarking.

[Changes](https://github.com/jkapila/mltreelib/compare/v0.4.12...v0.4.13)

## v0.4.12

### Python model behavior

- Fix multiclass split scoring when feature values are missing. Numeric and categorical scans now account for missing class mass in candidate gains. [Issue #10](https://github.com/jkapila/mltreelib/issues/10)
- Use `split_eval="histogram"` to opt into at most 256 bins per numeric feature. This mode supports Gini, entropy, gain ratio, and twoing without ExtraTrees. The default remains `"fast"`.
- Fit a binary isotonic calibrator with `mltreelib.calibration.IsotonicCalibrator`. Fit on held-out or out-of-fold scores and evaluate on separate test data.
- Preserve missing numeric values in anomaly and clustering workflows. Save and reload fitted DET, half-space, random cut, active anomaly, context anomaly, CLTree, HDBSCAN, and unsupervised proximity forest models as versioned JSON.

### R source package

- Build and install the first R source package from the repository. It exposes ModelTree fitting and prediction. Ubuntu 24.04 with R 4.3.3 is the checked platform. Installation requires a Rust toolchain and a C compiler.
- Run the `airquality` example for an ozone holdout with missing predictors. The example compares the tree with a training-mean baseline.

[Classification results](https://github.com/jkapila/mltreelib/blob/v0.4.12/references/research/2026-11-21-real-classification-results.md) · [Unsupervised results](https://github.com/jkapila/mltreelib/blob/v0.4.12/references/research/2026-11-21-real-unsupervised-results.md) · [R results](https://github.com/jkapila/mltreelib/blob/v0.4.12/references/research/2026-11-21-r-airquality-results.md) · [Changes](https://github.com/jkapila/mltreelib/compare/v0.4.11...v0.4.12)

## v0.4.11

### Model controls and JSON persistence

- Configure tree growth with `GrowthControl` and leaf fitting with `LeafControl`. Both accept structured options through `ModelTree`, and existing flat keywords still work.
- Choose a compatible optimizer through `LeafControl(solver=...)`. Use `predict(kind=...)` for intervals, adjusted predictions, and class labels.
- Save and reload fitted models as versioned JSON. The release supports `ModelTree`, predictive clustering trees (PCT), and extended isolation trees (EIF). Python pickle uses the same saved state.
- Start from the guided example suites for regression, classification, survival, clustering, anomaly detection, and time series.
- Install the mltreelib agent skill for task selection, runnable recipes, model evaluation, and serving guidance.

```sh
npx skills add jkapila/mltreelib --skill mltreelib
```

[Example suites](https://jkapila.github.io/mltreelib/examples/) · [Model persistence](https://jkapila.github.io/mltreelib/guides/serving-contract/) · [Agent skill](https://github.com/jkapila/mltreelib/tree/v0.4.11/skills/mltreelib) · [Changes](https://github.com/jkapila/mltreelib/compare/v0.4.10...v0.4.11)

## v0.4.10

### Frontier survival trees

- Fit accelerated failure time leaves with Weibull, log-normal, or log-logistic distributions.
- Use mixture cure leaves for populations with long-term survivors and spline leaves for flexible survival curves.
- Grow survival trees with pseudo-value, restricted mean survival time, and AFT deviance split criteria.
- Assess survival calibration with D-calibration and the Integrated Calibration Index.

This is the package version designated for Spec 19. The v0.4.9 tag already contains the implementation.

[Survival guide](https://jkapila.github.io/mltreelib/examples/survival-trees/) · [PyPI](https://pypi.org/project/mltreelib/0.4.10/) · [Changes](https://github.com/jkapila/mltreelib/compare/v0.4.9...v0.4.10)

## v0.4.9

- Added survival and competing-risk trees with weighted log-rank and Gray split tests, a streaming martingale split scan, and Aalen–Johansen cumulative incidence predictions.
- Added statistical and metric split criteria, Equalized Odds splitting, ExtraTrees split search, and EBM FAST interaction screening.
- Reworked the documentation around nine example suites. Added solver benchmarks, a two-stage survival guide, and leaf-level survival plots.

[PyPI](https://pypi.org/project/mltreelib/0.4.9/) · [Changes](https://github.com/jkapila/mltreelib/compare/v0.4.8...v0.4.9)

## v0.4.8

- Added practical modeling guides and streamlined the Elo arena examples.
- Documented softmax classification, survival, and heteroscedastic stump leaves with examples.
- Expanded benchmark coverage for ModelTree variants and measured solver performance at up to 250,000 rows.

[PyPI](https://pypi.org/project/mltreelib/0.4.8/) · [Changes](https://github.com/jkapila/mltreelib/compare/v0.4.7...v0.4.8)

## v0.4.7

- Added the `DropFallback` and `ImputeLocal` policies for missing values in leaf estimation.
- Added a tuned `ModelTree(opt)` entry to the Elo arena and documented HPO defaults.

Source archive only. The tagged package metadata declares v0.4.6.

[Changes](https://github.com/jkapila/mltreelib/compare/v0.4.6...v0.4.7)

## v0.4.6

- Added a streaming scan for multiclass splits.
- Added hierarchical leaf shrinkage and model presets.

[Changes](https://github.com/jkapila/mltreelib/compare/v0.4.5...v0.4.6)

## v0.4.5

- Added live training progress with three verbosity levels.
- Unified GLM and evolutionary leaf solver selection. Added benchmarks for evolutionary solvers.

[Changes](https://github.com/jkapila/mltreelib/compare/v0.4.4...v0.4.5)

## v0.4.4

- Added Leaf-KNN and distance-weighted KNN prediction, with distance metrics and a benchmark showcase.
- Extended retry budgets for slow Elo runs. Added overall, regression, and classification arena views.

[PyPI](https://pypi.org/project/mltreelib/0.4.4/) · [Changes](https://github.com/jkapila/mltreelib/compare/archive/v0.4.3...v0.4.4)

## v0.4.3

- Optimized the GLM leaf solver and documented the roadmap for split telemetry.
- Added examples for distributional split criteria and research notes on frontier tree methods.

Source archive only. The `archive/v0.4.3` tag keeps this snapshot out of the package publishing workflow.

[Changes](https://github.com/jkapila/mltreelib/compare/v0.4.2...archive/v0.4.3)

## v0.4.2

- Added Tweedie, heteroscedastic, Tobit, cross-validation, and martingale split criteria.
- Fixed math rendering and refreshed the README.

[PyPI](https://pypi.org/project/mltreelib/0.4.2/) · [Changes](https://github.com/jkapila/mltreelib/compare/v0.4.1...v0.4.2)

## v0.4.1

- Extract independent C5.0 rules with `extract_rules()`. The rule extractor simplifies feature intervals and prunes conditions with Quinlan’s pessimistic error bound.
- Inspect linear leaves with `leaf_summary(leaf_id)` and `summary()`. The summaries report coefficient estimates, standard errors, test statistics, and fit diagnostics.
- Adjust predictions with Cubist-style neighbor residuals using `predict_adjusted(X, neighbors=5)`.
- Added GitHub Actions builds for Python packages.

[PyPI](https://pypi.org/project/mltreelib/0.4.1/) · [Changes](https://github.com/jkapila/mltreelib/compare/archive/v0.4.0...v0.4.1)

## v0.4.0

- Added honest causal trees and uplift prediction with benchmark examples.
- Published technical articles, tree diagrams, and metrics plots. Organized the examples into three tracks.

Source archive only.

[Changes](https://github.com/jkapila/mltreelib/compare/archive/v0.3.3...archive/v0.4.0)

## v0.3.3

- Added the unified `ClusterTree` and `AnomalyTree` interfaces.
- Exposed estimator parameters and MARS leaf details. Updated softmax leaf and pruning logic.

Source archive only.

[Changes](https://github.com/jkapila/mltreelib/compare/archive/v0.3.2...archive/v0.3.3)

## v0.3.2

- Added tree-structured MARS leaves and a standalone MARS regressor.
- Added sample weights, forced linear predictors, GLM fitting, Fast MARS, and cross-validation pruning to the MARS implementation.
- Added the cross-validation purity gate and tail quantile protection.

Source archive only.

[Changes](https://github.com/jkapila/mltreelib/compare/archive/v0.3.0...archive/v0.3.2)

## v0.3.0

- Exposed algorithm parameters across the clustering and anomaly detection APIs.

Source archive only.
