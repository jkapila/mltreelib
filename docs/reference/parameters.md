# Parameters Reference

Comprehensive documentation for all hyperparameters, knobs, and training controls in `mltreelib`.

Inspired by the parameter architecture of **CatBoost** and **LightGBM**, every knob in `mltreelib` is typed, deterministic, and mapped directly to the underlying `mltreelib-core` Rust engine.

---

## Quick Navigation
- [1. Core Tree Architecture & Sizing](#1-core-tree-architecture-sizing)
- [2. Splitting & Search Space Controls](#2-splitting-search-space-controls)
- [3. Regularization, Purity Gates & Split Penalties](#3-regularization-purity-gates-split-penalties)
- [4. Statistical Hypothesis Stopping & Pre-Selection](#4-statistical-hypothesis-stopping-pre-selection)
- [5. Categorical Handling & Monotonicity Constraints](#5-categorical-handling-monotonicity-constraints)
- [6. Pruning, Honesty & Missing Value Routing](#6-pruning-honesty-missing-value-routing)
- [7. Leaf Models, GLM Families & Penalized Solvers](#7-leaf-models-glm-families-penalized-solvers)
- [8. Growth and Leaf Controls](#8-growth-and-leaf-controls)
- [9. Telemetry & Execution Controls](#9-telemetry-execution-controls)

---

## 1. Core Tree Architecture & Sizing

Controls how deep and wide the tree can grow before termination.

Set the classification class count with `GrowthControl(n_classes=...)`. Existing calls can supply `n_classes` as a flat constructor keyword, a fit keyword, or a legacy `LeafControl` setting.

`task="auto"` is the default. It detects string, boolean and categorical labels as classification. Float targets remain regression. Integer targets with at most 20 distinct values remain regression and emit a warning naming `task="classification"` for classes and `leaf_family="poisson"` for counts. Explicit `task="regression"` disables inference. Use `task="classification"` to preserve integer class labels.

| Parameter | Type | Default | Valid Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`max_depth`** | `int \| None` | `6` | Non-negative integer or `None` | Maximum tree depth. `0` creates a single leaf. `None` removes the depth limit. Other stopping rules still apply. |
| **`max_leaf_nodes`** | `int \| None` | `None` | `[2, \infty)` | Maximum number of terminal leaf nodes. If set, growth follows best-first priority queue until leaf limit is reached. |
| **`min_rows`** | `int` | `15` | `[1, \infty)` | Minimum rows in each child of a split (`minbucket` in R / `min_child_samples` in LightGBM), unless `minbucket` is set. `minprob` can raise the floor. |
| **`minsplit`** | `int \| None` | `None` | `[2, \infty)` | Minimum number of samples required to attempt a split. If `None`, defaults to `2 * min_rows`. |
| **`minprob`** | `float` | `0.02` | `[0.0, 0.5)` | Minimum share of the rows in the node being split (not of the training rows) that each child must hold. The floor is the larger of `ceil(minprob × node rows)` and `minbucket`, or `min_rows` when `minbucket` is `None`. |
| **`min_gain`** | `float` | `1e-9` | `[0.0, \infty)` | Minimum impurity reduction required to justify creating child nodes. Analogous to `min_split_gain` in LightGBM or `gamma` in XGBoost. |
| **`task`** | `str` | `"auto"` | `"auto"`, `"regression"`, `"classification"` | Target handling policy. Classification preserves string, boolean and integer labels. Auto warns for small-cardinality integer targets and names the classification and Poisson alternatives. |

---

## 2. Splitting & Search Space Controls

Governs candidate generation, feature subsampling, and candidate evaluations.

| Parameter | Type | Default | Options | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`gain`** | `str \| callable \| None` | `None` | `"sse"`, `"deviance"`, `"friedman_mse"`, `"absolute_error"`, `"huber"`, `"poisson"`, `"entropy"`, `"gini"`, `"gain_ratio"`, `"sdr"`, `"twoing"`, `"tweedie"`, `"tobit"`, `"heteroscedastic"` (`"gaussian_nll"`, `"ngboost"`), `"causal"` (`"uplift"`), `"logrank"`, `"tarone_ware"`, `"peto"`, `"gray"`, `"survival_brier"`, `"pseudo_value"`, `"rmst"`, `"aft_deviance"`, `"cv"`, `"martingale"`, `"mob"`, `"ctree"`, `"maxstat"`, `"hellinger"`, `"energy_distance"`, `"mmd"`, `"wasserstein"`, `"fair"` | Split rule. `None` is `"sse"`. With `task="classification"`, a gaussian leaf switches to a binomial or softmax leaf and `"sse"` becomes `"gini"`. `config()["gain"]` shows the rule in use. |
| **`split_eval`** | `str` | `"fast"` | `"fast"`, `"histogram"`, `"exhaustive"` | Split evaluation engine. `"histogram"` is opt-in and uses cardinality-adaptive numeric bins. SSE, deviance, Friedman MSE, and SDR use per-bin moments. Absolute error, Huber, Poisson, and classification gains group values by bin. ExtraTrees and protected-column fits also use grouping. Unsupported gains use the raw scan. Categorical features keep partition search. |
| **`max_bins`** | `int` | `256` | `[2, ∞)` | Maximum numeric histogram bins per feature. Values below 2 raise an error. Low-cardinality features use exact unique-value boundaries. High-cardinality features use quantile cuts. The per-bin moment scan applies only to the gains listed under `split_eval`. |
| **`min_bin_rows`** | `int` | `1` | `[1, ∞)` | Minimum rows per high-cardinality quantile bin. |
| **`retained_split_paths`** | `list[str]` | fitted diagnostic | `"raw"`, `"histogram"`, `"categorical_partition"`, `"oblique"`, `"exhaustive"` | Paths represented by retained splits. This does not claim that unselected candidate scans ran. The configured `split_eval` remains separate. |
| **`scan_paths`** | `list[str]` | fitted diagnostic | `"raw"`, `"histogram"`, `"categorical_partition"`, `"exhaustive"` | Column-scan paths executed, including rejected candidates. Oblique projections are reported through `retained_split_paths` when retained. |
| **`realized_bin_counts`** | `list[int]` | fitted diagnostic | non-negative integers | Maximum non-empty numeric histogram-bin count observed per feature. Zero means raw or categorical scanning. Missing values count as a separate bin. |
| **`split_precision`** | `float \| None` | `0.001` | `> 0` | Grid step for numeric split thresholds: candidates are rounded to multiples of this value. `None` scans the exact unique values. Integer columns ignore it. |
| **`split_cols`** | `list[int] \| list[str] \| None` | `None` | Feature subset | Whitelist of features permitted to form splits. Useful when reserving specific features solely for leaf linear models. |
| **`col_sample`** | `float \| None` | `None` | `(0.0, 1.0]` | Fraction of features randomly subsampled at each split decision (`colsample_bytree` in XGBoost / `mtry` ratio). Injects stochastic decorrelation across ensemble trees. It applies to the default, MOB and ctree split searches. `ModelForest(kind="rf")` sets it from `max_features`. |
| **`col_weights`** | `list[float] \| None` | `None` | Non-negative weights | Prior weights determining the sampling probability of each feature during candidate selection. Higher weights bias search toward key business drivers. |
| **`interaction_groups`** | `list[list[int \| str]] \| None` | `None` | Feature sets | Enforces interaction constraints: features may only appear on the same root-to-leaf path if they belong to a shared interaction group. Prevents disallowed cross-variable leakage. |
| **`presort`** | `bool` | `False` | `True`, `False` | Whether to pre-sort continuous features at the root. Reduces per-node sort overhead at the cost of initial fit memory. |

---

## 3. Regularization, Purity Gates & Split Penalties

Structural regularization mechanisms designed to suppress noisy split boundaries.

| Parameter | Type | Default | Valid Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`purity_gate`** | `float \| None` | `None` | `>= 0` | A node becomes a leaf when the weighted spread of its target is at most this value. The value is absolute: with `"sd"` it is in target units, with `"cv"` it is the standard deviation divided by the absolute mean. It is not a share of the root's spread. Nodes that hold a tail row (see `tail_quantile`) are not stopped. |
| **`purity_gate_metric`**| `str` | `"sd"` | `"sd"`, `"cv"` | How `purity_gate` measures spread: weighted standard deviation (`"sd"`) or coefficient of variation (`"cv"`). |
| **`tail_quantile`** | `float \| None` | `None` | `(0.0, 0.25)` | Extrema protection threshold. Penalizes splits that isolate extreme target quantiles into tiny leaves. |
| **`imbalance_penalty`**| `float` | `0.0` | `[0.0, 1.0]` | Penalizes asymmetric splits where $|N_{\text{left}} - N_{\text{right}}| \gg 0$. Smooths partition tree balance. |
| **`alpha`** | `float` | `0.0` | `[0.0, 0.5]` | Least share of the node's total sample weight that each child of a split must hold (the `alpha` of grf). `0` turns it off. It does not change the gain. Not used by the `"mob"` and `"ctree"` searches or the vector-target gains. |

---

## 4. Statistical Hypothesis Stopping & Pre-Selection

Replaces heuristic gain thresholds with formal statistical hypothesis testing (analogous to CHAID and `partykit::ctree`).

| Parameter | Type | Default | Options | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`split_test`** | `str` | `"none"`; `"effect"` for `gain="causal"` | `"none"`, `"effect"`, `"chow"`, `"mob"`, `"ctree"` | A statistical stopping rule; a node with no passing split becomes a leaf. `"chow"` tests the split that the search chose: an F test of the two child fits against the parent fit (Gaussian leaves only; a split is kept when the test cannot be computed). `"mob"` and `"ctree"` replace the split search: they test each column, take the one with the smallest p-value and stop unless it is below `split_alpha`; `gain` and `alpha` are not used. `"effect"` tests the difference in treatment effect between the children and needs `gain="causal"`; the other three tests raise for causal trees. `split_test="mob"` does not currently use sample weights as row counts: a weight scales the row's score, but the sample size and the minimum rows count rows, so weight 3 is not the same as three copies of the row. |
| **`split_alpha`** | `float` | `0.05` | `(0.0, 1.0)` | Significance level threshold ($p < \alpha$) required to accept a split candidate. |
| **`bonferroni`** | `bool` | `False` | `True`, `False` | Corrects the `split_test` level for multiple tests. `"chow"` divides `split_alpha` by the number of candidate splits tried in the node. `"mob"` and `"ctree"` multiply each column's p-value by the number of columns tested. It does nothing with `"none"`, and `"effect"` refuses it. |
| **`preselect`** | `str` | `"none"` | `"none"`, `"winnow"`, `"boruta"`, `"shadowmax"`, `"variance"`, `"mutual_info"`, `"unitree"` | Screens columns once, before the split search. `"winnow"`: absolute weighted correlation with the target. `"boruta"` and `"shadowmax"`: correlation must beat shuffled copies of the column. `"variance"`: weighted variance above the threshold. `"mutual_info"`: normalized mutual information. `"unitree"`: R² of a small tree on that column alone. The threshold is `min_relevance` (0 when unset). If no column passes, one column is still kept. |
| **`min_relevance`** | `float \| None` | `None` | `>= 0` | Threshold of the `preselect` screen. Its scale depends on the screen: a correlation, a variance, a mutual information or an R². Setting it with `preselect="none"` turns on `"winnow"`. |

### Uplift trees (`gain="causal"`)

With `gain="causal"` some defaults differ from other trees. A setting you pass always wins, and `config()` shows the values in use. A saved model keeps the settings it was fitted with.

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `split_test` | `"effect"` | Welch z of the difference between the children's effects, corrected for the number of cut points searched and for the number of columns, at `split_alpha`. `"none"` turns the test off. |
| `leaf` | `"mean"` | Treated mean minus control mean. |
| `prune` | `"none"` | The test is the stopping rule. The default `cp_alpha` would remove most splits of a two-valued outcome. |
| `honesty` | `False` | `True` gives each leaf a 95% interval and costs power. |
| `min_arm_rows` | `20` | Least treated rows and least control rows in each child. |
| `min_arm_events` | `5` | For a two-valued outcome, least rows of each value in each arm of each child. |
| `correction` | `"none"` | `"doubly_robust"`: cross-fitted augmented inverse-probability scores, for treatment that was not given at random. Needs average leaves. |
| `overlap_limits` | `(0.05, 0.95)` | With the correction, rows whose treatment probability is outside are left out of the effect estimate, and counted in a warning. |
| `propensity` (argument of `fit`) | `None` | Known treatment probability per row; implies the correction. |

A causal fit warns with `UpliftWarning`, once per kind: leaves with few treated or control rows or events; treatment related to the columns (a logistic model on all columns, or a cut of one column, each at level 0.01); no reliable difference in effect found; rows outside the overlap limits. `retrain` is not currently implemented for causal trees.

---

## 5. Categorical Handling & Monotonicity Constraints

Native handling of categorical variables and directional domain knowledge.

| Parameter | Type | Default | Options | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`cat_order`** | `str \| list \| None` | `None` | `"frequency_desc"` (same as `None`), `"target_mean"`, or a list of level codes | Order in which levels are scanned for a split. The default, `"frequency_desc"`, puts the levels with the most rows (sample weight) first; `"target_mean"` puts the highest smoothed target mean first (see `cat_smooth`). Ties go to the lower code. String levels are coded 0, 1, 2 in sorted name order. `"target_mean"` is not currently implemented for more than two unordered classes, or for vector, survival or causal targets; `split_test="mob"` and `"ctree"` order levels their own way. |
| **`min_level_rows`** | `int \| None` | `None` | `0` (off) or a row count | A level with fewer rows than this **in the node** (rows, not weight) cannot go left; it goes right and still counts in that side's rows and sums. A column with no level that can go left has no split there. `None` means 10 with `cat_order="target_mean"` and off otherwise. Not currently implemented for `split_test="mob"`, `"ctree"` or the vector-target gains. |
| **`cat_smooth`** | `float` | `10.0` | `[0.0, \infty)` | Used by `cat_order="target_mean"` only: levels are ordered by `(sum_y + m * node_mean) / (n + m)`. `0` is the plain mean. Only the order changes, never a gain. Setting it with another order warns at `fit`. |
| **`cat_search`** | `str` | `"cumulative"` | `"cumulative"`, `"single_vs_rest"`, `"both"` | Which partitions of the ordered levels are tried: consecutive subsets from the start of the order, each level against the rest, or both. With the squared-error gains (`"sse"`, `"friedman_mse"`, `"sdr"`, Gaussian `"deviance"`), `"single_vs_rest"` stops at the first level in `cat_order` whose split is acceptable (gain above `min_gain`), so a later level with a larger gain is not tried. With `"gini"`, `"entropy"`, `"gain_ratio"`, `"absolute_error"`, `"huber"`, `"poisson"` and causal trees, every level is tried and the best wins. |
| **`monotone`** | `list[int] \| None` | `None` | `[-1, 0, +1]` | Monotonicity constraints per feature: `+1` forces non-decreasing target response, `-1` forces non-increasing, `0` unconstrained. |
| **`tree_monotone`** | `list[int] \| None` | `None` | `[-1, 0, +1]` | Enforces monotonic split step direction across parent-child tree partitions. |
| **`leaf_monotone`** | `list[int] \| None` | `None` | `[-1, 0, +1]` | Enforces non-negative/non-positive sign constraints on leaf GLM linear coefficients. |

Both values of 10 are LightGBM's defaults for the same purpose (`min_data_per_group` and `cat_smooth`); they were not tuned here. With the minimum on, smoothing rarely changes the tree. See [category splits](../concepts/data-matrix-and-routing.md#category-splits-order-rare-levels-and-smoothing).

---

## 6. Pruning, Honesty & Missing Value Routing

Controls post-fit pruning, missing value handling, and sample splitting.

| Parameter | Type | Default | Options | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`prune`** | `str` | `"cp"` | `"cp"`, `"bic"`, `"mdl"`, `"none"` | Post-pruning, bottom-up with one penalty. `"cp"` is cost-complexity pruning in the CART/rpart family; `"bic"` and `"mdl"` use encoding-cost criteria. MDL supports classification only. Regression fits with `prune="mdl"` raise `ValueError`; use `"bic"`, `"cp"`, or `"none"`. There is no cross-validated choice of the penalty. |
| **`cp_alpha`** | `float` | `5.0` | `[0.0, \infty)` | Absolute per-leaf penalty for `prune="cp"`, in target units (squared-error or deviance units). A split is kept only if its error reduction exceeds the penalty, so the effect depends on the target's scale. Overridden by `cp`. |
| **`cp`** | `float` | `None` | `[0.0, \infty)` | Scale-free penalty for `prune="cp"` as a fraction of the root cost (rpart's `cp`). When set it overrides `cp_alpha`. `cp=0.01` means a split must reduce the total error by at least 1% of the root error. |
| **`honesty`** | `bool` | `False` | `True`, `False` | Enables honest estimation (Wager & Athey 2018). Tree splits are learned on a training sub-sample, while leaf models are fitted on a held-out estimation sub-sample. Guarantees asymptotic normality. |
| **`honesty_fraction`** | `float` | `0.5` | `(0.0, 1.0)` | Proportion of rows allocated to the split-learning sub-sample when `honesty=True`. |
| **`maxsurrogate`** | `int` | `0` | `[0, 10]` | Number of surrogate split variables stored per node (CART style). When a primary split feature is missing during prediction, the highest-agreement surrogate variable routes the sample. |

---

## 7. Leaf Models, GLM Families & Penalized Solvers

Defines the parametric or non-parametric local model fitted within each terminal leaf.

| Parameter | Type | Default | Options | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`leaf`** | `str` | `"linear"` | `"linear"`, `"mean"`, `"median"`, `"quantile"`, `"huber"`, `"mars"`, `"knn"`, `"ordinal_logit"`, `"ordinal_probit"`, `"lda"`, `"rda"`, `"naive_bayes"` | Mathematical formulation of the leaf model: piecewise linear OLS (`"linear"`), constant mean (`"mean"`), median (`"median"`), Huber robust regression (`"huber"`), adaptive splines (`"mars"`), or non-parametric nearest neighbors (`"knn"`). The last five are [classifier leaves](model.md#classifier-leaves) and need class labels. `"mars"`, `"knn"`, `"ordinal_logit"`, `"ordinal_probit"`, `"lda"`, `"rda"` and `"naive_bayes"` are experimental. Experimental: not yet fully validated against a reference implementation. Check the results before you rely on them. `"mars"` with `leaf_family="softmax"` (three or more classes) is not currently implemented. |
| **`class_smooth`** | `float \| None` | `None` | `[0, \infty)` | Pulls a softmax leaf's [class probabilities](model.md#class-probabilities-in-softmax-leaves) toward the class shares of all training rows: `p = (n*p + m*share)/(n + m)`. `None` is `m = 1` for three or more classes and off otherwise; `0` turns it off. The tree does not change. |
| **`lda_shrinkage`** | `float \| None` | `None` | `[0, 1]` | Shrinkage of the pooled covariance toward the scaled identity for `leaf="lda"`. `None` uses the Ledoit-Wolf estimate. With `standardize=True`, `1.0` is diagonal LDA. |
| **`rda_lambda`** | `float` | `0.5` | `[0, 1]` | `leaf="rda"`: `0` keeps one covariance per class (QDA), `1` pools them (LDA). |
| **`rda_gamma`** | `float` | `0.1` | `[0, 1]` | `leaf="rda"`: shrinkage of each covariance toward the scaled identity. |
| **`bayes_smoothing`** | `float` | `1.0` | `[0, \infty)` | `leaf="naive_bayes"`: additive (Laplace) smoothing of class priors and category counts. |
| **`bayes_var_smoothing`** | `float` | `1e-9` | `[0, \infty)` | `leaf="naive_bayes"`: variance floor, as a share of the largest variance in the leaf. |
| **`knn_k`** | `int` | `5` | `[1, \infty)` | Number of nearest neighbors queried at leaf inference time. |
| **`knn_variant`** | `str` | `"uniform"` | `"uniform"`, `"distance"`, `"exponential"`, `"dual"`, `"double"` | Weighting scheme for leaf KNN: `"uniform"` (unweighted), `"distance"` (inverse distance $1/(d+\epsilon)^p$), `"exponential"` ($\exp(-\gamma d)$), `"dual"` (distance $\times$ compactness), or `"double"` (DW-KNN: distance consistency $\times$ neighbor reliability $v_i$). |
| **`knn_metric`** | `str` | `"euclidean"` | `"euclidean"`, `"manhattan"`, `"chebyshev"`, `"minkowski"`, `"cosine"`, `"correlation"`, `"canberra"`, `"braycurtis"`, `"gower"`, `"mahalanobis"` | Distance proximity metric across leaf feature coordinates. `"gower"` normalizes mixed continuous/categorical features and handles missing entries; `"mahalanobis"` applies diagonal variance scaling. |
| **`knn_k_validity`** | `int` | `5` | `[1, \infty)` | Secondary neighborhood size for precomputing neighbor reliability $v_i$ (DW-KNN) or local compactness during `fit()`. |
| **`knn_gamma`** | `float \| None` | `None` | `(0.0, \infty)` | Exponential spatial decay rate parameter. If `None`, automatically calibrated by the inverse median neighbor distance within the queried leaf. |
| **`knn_p`** | `float` | `2.0` | `(0.0, \infty)` | Power parameter $p$ for Minkowski metric or inverse distance weighting ($1 / (d + \epsilon)^p$). |
| **`leaf_family`** | `str` | `"gaussian"` | `"gaussian"`, `"binomial"`, `"poisson"`, `"tweedie"`, `"tobit"`, `"softmax"`, `"quantile"`, `"huber"`, `"expectile"`, `"negative_binomial"`, `"beta"`, `"survival"`, `"aft"` | Target distribution family for Generalized Linear Model (GLM) leaves. `"gaussian"` uses identity link, `"binomial"` uses logit link, `"poisson"` uses log link. `"survival"` gives Kaplan-Meier leaves and `"aft"` a parametric model fitted by censored maximum likelihood (`aft_dist`). `"cure"` and `"spline"` are not currently implemented. `"tobit"` is experimental. Experimental: not yet fully validated against a reference implementation. Check the results before you rely on them. For `tobit`, the fit can also stop short of the best likelihood on some data. |
| **`leaf_solver`** | `str` | `"auto"` | `"auto"`, `"irls"`, `"lbfgs"`, `"ccd"`, `"cmaes"`, `"shade"`, `"nes"`, `"ga"` | Local optimization solver for leaf regression models. The default `"auto"` uses IRLS, L-BFGS for supported smooth fits with at least 20 predictors and 200 rows, and CCD for Gaussian group penalties. A leaf that encodes categorical columns keeps the direct IRLS solve whatever its number of terms, for every family except tobit. Explicit choices: Iteratively Reweighted Least Squares / exact normal Cholesky (`"irls"`), Quasi-Newton L-BFGS with Armijo line search (`"lbfgs"`), Cyclic Coordinate Descent with active set (`"ccd"`), or SOTA continuous evolutionary algorithms: Covariance Matrix Adaptation Evolution Strategy (`"cmaes"`), Success-History Adaptive Differential Evolution (`"shade"`), Separable Natural Evolution Strategies (`"nes"`), or Real-Coded Genetic Algorithm with SBX crossover (`"ga"`). |
| **`leaf_cols`** | `str` | `"all"` | `"all"`, `"path_used"` | Feature policy for leaf linear models. `"all"` fits over all features (with L1/L2 shrinkage); `"path_used"` restricts the leaf model strictly to features split along that leaf's ancestry path (winnowing). |
| **`leaf_encoding`** | `str` | `"contrast"` | `"contrast"`, `"one_hot"`, `"sum"`, `"target"`, `"m_estimate"`, `"count"`, `"woe"` | How linear and k-NN leaves encode categorical columns. k-NN leaves use one indicator per level for `"contrast"` and `"sum"`. MARS leaves do not use them. See [Categorical columns in linear leaves](../concepts/piecewise-linear-and-cubist.md#categorical-columns-in-linear-leaves). |
| **`l1`** | `float` | `0.0` | `[0.0, \infty)` | Lasso regularization penalty on leaf linear coefficients. Drives irrelevant leaf weights strictly to zero. |
| **`l2`** | `float` | `0.5` | `[0.0, \infty)` | Ridge regularization penalty on leaf linear coefficients. Stabilizes collinear inversion matrices in high-dimensional leaves. |
| **`groups`** | `dict[str, list[int \| str]] \| None` | `None` | Disjoint coefficient groups | Group declarations for CCD group penalties. Groups require a Gaussian linear leaf with `solver="auto"` or `solver="ccd"`; non-Gaussian linear leaves raise an error. Members can use design indices (including `1` for the first feature after the intercept) or feature names supplied to `fit(col_names=...)`. The intercept is excluded and overlapping groups fail before fitting. |
| **`group_l2`** | `float` | `0.0` | `[0.0, \infty)` | Group penalty multiplier. A positive value requires coefficient groups and a Gaussian linear leaf. Explicit non-CCD solvers reject group controls. |
| **`tau`** | `float` | `0.5` | `(0.0, 1.0)` | Quantile level when `leaf="quantile"` or `leaf_family="quantile"`. |
| **`huber_delta`** | `float` | `1.345` | `> 0` | Huber tuning constant for `leaf_family="huber"`, in units of the MAD scale. |
| **`nb_alpha`** | `float` | `None` | `>= 0` | Fixed dispersion for `leaf_family="negative_binomial"`; estimated when `None`. An error for other families. |
| **`beta_phi`** | `float` | `None` | `> 0` | Fixed precision for `leaf_family="beta"`; estimated when `None`. An error for other families. |
| **`tweedie_p`** | `float` | `1.5` | `[1.0, 2.0]` | Power parameter $p$ for Tweedie exponential dispersion modeling. Ideal for zero-inflated insurance claims ($1 < p < 2$). |
| **`tobit_threshold`** | `float` | `0.0` | $\mathbb{R}$ | Censoring threshold $y_c$ when `leaf_family="tobit"`. Models left-censored Gaussian variables with error standard deviation fixed at 1. Also the threshold used by the `gain="tobit"` split criterion, which is a hurdle criterion (see [splitting criteria](../concepts/statistical-and-metric-splitting.md#the-tobit-gain-is-a-hurdle-criterion)). |
| **`leaf_digest`** | `bool` | `True` | `True`, `False` | Maintains streaming $t$-digests in leaves. Enables fast empirical prediction intervals (`predict_interval(coverage=0.9)`) without distributional assumptions. |
| **`mars_degree`** | `int` | `1` | `[1, 3]` | Maximum interaction degree for MARS spline hinge functions within leaves. |
| **`mars_terms`** | `int` | `10` | `[2, 50]` | Maximum number of basis terms retained in leaf spline models. |
| **`mars_penalty`** | `float` | `2.0` | `[0.0, 10.0]` | Generalized cross-validation (GCV) penalty per knot for MARS leaf models. |
| **`data_check`** | `str` | `"warn"` | `"warn"`, `"error"`, `"off"` | What to do with a value that does not fit its leaf. `"warn"` gives one warning per call. `"error"` also refuses such rows at prediction; `fit` still only warns. `"off"` skips the check. See [leaf data checks](model.md#leaf-data-checks). |
| **`data_check_k`** | `float` | `10.0` | `> 0` | A value is reported when it is more than this many scales from the leaf's median. |
| **`input_limit`** | `float \| None` | `None` | `>= 0` | Holds a value within this many scales of the leaf's median before the leaf model reads it. This changes predictions. Every held row is reported. |

---

## 8. Growth and Leaf Controls

Use the growth settings in sections 1–6 to configure the partition. Use the leaf settings in section 7 to configure the model fitted in each region. Under constraints, `tree_monotone` governs splits and `leaf_monotone` governs leaf coefficients. Supply data, feature names, types, and row weights to `fit`.

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| **`growth_control`** | `GrowthControl \| dict \| None` | `None` | Groups split search, stopping, feature sampling, honesty, and pruning settings. |
| **`leaf_control`** / **`control`** | `LeafControl \| dict \| None` | `None` | Groups the leaf form, family, solver, penalties, and other leaf settings. |
| **`train_groups`** | `bool` | `True` | Whether to preserve grouped hierarchical entities during leaf retraining. |
| **`train_ids`** | `bool` | `False` | Whether to index training entity row keys in leaf sample caches (`leaf_samples()`). |

For solver selection inside a leaf control, use `solver="lbfgs"` or another compatible solver. Flat callers can continue to use `leaf_solver`. Some leaf models use a dedicated fitting method. See the [model reference](model.md#configure-growth-and-leaves) for typed, dictionary, and flat examples.

| Leaf model | Compatible explicit solver choices |
| --- | --- |
| Gaussian linear | `irls`, `lbfgs`, `ccd`, `shade`, `cmaes`, `ga`, `nes` |
| Linear binomial, probit, Poisson, Gamma, Tweedie, or Tobit | `irls`, `lbfgs` |
| Leaves with a dedicated estimator | Use the estimator selected by the leaf form and family. |

Use L-BFGS with zero L1 penalty and no monotone leaf constraints. It supports ridge penalties. Specialized estimators reject explicit `solver` selections.

---

## 9. Telemetry & Execution Controls

| Parameter | Type | Default | Options | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`verbose`** | `int` | `0` | `0`, `1`, `2`, `3` | Training verbosity. `0` = silent; `1` = live depth progress, per-depth summaries, and fit complete summary; `2` = stream per-node split candidates, winning features, threshold, gain, and leaf reasons; `3` = stream leaf solver optimization (GLM convergence iterations, deviance step, linear fit stats). |
| **`seed`** | `int` | `42` | `int` | Deterministic random seed controlling feature subsampling (`col_sample`) and honest partition splits. |
