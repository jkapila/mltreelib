# API reference — Model

`ModelTree` finds partitions using the selected split criterion and fits a local model in each leaf. It supports raw categorical values and routes missing predictors through the fitted tree.

!!! note "Scikit-Learn Compatibility"
    `ModelTree` provides familiar `fit`, `predict`, and `predict_proba` methods following standard Python estimator conventions. However, it is **not fully scikit-learn compatible**: it does not inherit from `sklearn.base.BaseEstimator`, does not implement `get_params`, `set_params`, or `score`, and does not pass `sklearn.base.clone` or `sklearn.utils.estimator_checks.check_estimator`.

## Constructor

See the [generated API reference](api/model-tree.md) for the constructor signature and the [parameter reference](parameters.md) for available settings.

### Configure growth and leaves

Use `GrowthControl` for partitioning, stopping, and pruning. Use `LeafControl` for the models fitted inside those partitions.

```python
from mltreelib import GrowthControl, LeafControl, ModelTree

model = ModelTree(
    growth_control=GrowthControl(max_depth=4, min_rows=8),
    leaf_control=LeafControl(leaf="linear", solver="lbfgs", l2=0.01),
)

from_config = ModelTree(
    growth_control={"max_depth": 4, "min_rows": 8},
    leaf_control={"leaf": "linear", "solver": "lbfgs", "l2": 0.01},
)

from_flat = ModelTree(max_depth=4, min_rows=8, leaf="linear", leaf_solver="lbfgs", l2=0.01)
```

These calls show three ways to supply explicit settings. Dictionaries inherit the defaults of `ModelTree` for omitted keys. A typed `LeafControl` uses its own defaults. Existing flat keywords and the `control=` alias for `leaf_control=` are supported. Use `solver` inside a leaf control and `leaf_solver` in flat calls. Supply each setting once.

The leaf model and family determine which solvers can fit it. The built-in linear and GLM paths offer the choices listed in the [parameter reference](parameters.md). Specialized leaves can use their own fitting methods. See [persist a fitted model](../guides/serving-contract.md#3-persist-a-fitted-model) for JSON, file, byte, and pickle examples.

The gain family is **sample-weight aware end to end**: weighted class
masses for entropy/gini/gain_ratio/twoing, weighted moments for sdr/SSE,
fitted deviance for binomial/Poisson, and a custom `gain_fn(left, right)`
receives lazy `(y, w)` pair slices of the two sides (higher = better).
`gain="deviance"` scores the fitted leaf-family likelihood and is
recommended for binomial and Poisson leaves.

Defaults are the arena bake-off winner (see [Benchmarks](../benchmarks/elo.md))
— linear leaves at shallow depth with a small **ridge** (`l2`) penalty. `l1`
(lasso/elastic) is available but off by default: coordinate descent is slow
inside the split scan and the accuracy gain over ridge is marginal. Turning
regularization fully off (`l1=l2=0`) on raw scales is a known blowup mode —
keep the ridge unless you standardize your inputs.

!!! warning "Leaf status"
    These leaves are experimental: ordinal, LDA, RDA, naive Bayes, MARS, k-NN and tobit (`leaf_family="tobit"`). Experimental: not yet fully validated against a reference implementation. Check the results before you rely on them. For `tobit`, the fit can also stop short of the best likelihood on some data.

    Survival leaves are not in this list: Kaplan-Meier leaves agree with R's `survfit` to 1e-15, and AFT leaves (`leaf_family="aft"`) agree with R's `survreg`. `"cure"` and `"spline"` leaves are not currently implemented.

## Split search — per dtype, raw data in

Categorical columns are **levels as-is** (`dtypes` declares `"categorical"`;
string values and numeric level codes enter directly — identity, never order),
NAs route as-is. Raw strings are ingested directly: the tree builds an internal
identity dictionary on the fly without requiring an external encoder. Binary
level partitions (`cat_search`) are built along `cat_order` (`"frequency_desc"`,
`"target_mean"`, or custom; `min_level_rows` keeps rare levels out of the left
side, see [parameters](parameters.md#5-categorical-handling-monotonicity-constraints)); multiway partitions are reserved for a later build.
`gain` picks the split-quality function: built-ins scan on summary stats or
deviance; a custom `gain_fn(left_y, right_y) -> float` receives lazy y-slices
per candidate. Numeric columns scan candidates on the `split_precision` grid
(thresholds are grid values; prediction compares raw values), `None` restores
the exact unique-value scan.

```python
# Raw strings ingested directly in categorical columns. These four rows are far
# below the default minimum of 10 rows per level under target_mean, so turn it off:
m = ModelTree(max_depth=2, min_rows=2, cat_order="target_mean", min_level_rows=0)
m.fit([["paris", 1.0], ["tokyo", 2.0], ["paris", 3.0], ["london", 4.0]],
      [10.0, 20.0, 15.0, 30.0], dtypes=["categorical", "numeric"])
m.predict([["paris", 1.5], ["london", 3.5]])
```

## Significance gates & Honesty

Uplift trees (`gain="causal"`) use their own test by default, `split_test="effect"`, and report treated rows, control rows, effect and standard error for every leaf; an interval only with `honesty=True`. See [uplift-tree settings](parameters.md#uplift-trees-gaincausal). The outcome tests below raise for them.


- **`split_test="chow"`**: A Chow structural break F-test gates node splitting.
  The candidate split must demonstrate statistically significant parameter
  heterogeneity over the pooled node model at `split_alpha` (e.g. 0.05),
  optionally adjusted with `bonferroni=True` across evaluated split candidates.
- **`honesty=True`**: GRF-style sample splitting partition. `honesty_fraction`
  (default 0.5) of rows select tree structure and splits; the held-out estimation
  rows fit leaf parameters, yielding unbiased honest predictions.

## Distributional leaves — binomial & Poisson

`leaf_family` switches the leaf distribution and link function:
- `"gaussian"` (default): Identity link, least squares regression.
- `"binomial"`: Logit link for 0/1 binary targets. Coefficients are on the log-odds
  scale; `predict` and `predict_proba` return response probabilities `P(Y=1)`.
- `"poisson"`: Log link for nonnegative counts or rates. Coefficients are on the
  log-rate scale; `predict` returns expected counts.

Pair with `gain="deviance"` so split search maximizes deviance reduction under the family.

## Categorical columns

Each model either uses a categorical column, warns that it leaves it out, or refuses it. A column is categorical when it holds text or when `dtypes` declares it. "Not currently implemented" marks a gap that may close after further research.

| Model, kind or leaf | Categorical columns |
|---|---|
| Tree splits (`ModelTree`, `ModelStump`, `ModelForest`, all gains) | Used: levels are grouped |
| Linear leaves, every `leaf_family` | Used: encoded per leaf (`leaf_encoding`, default treatment contrasts). AFT `response`, `risk` and `survival` follow the category inside the leaf. Survival leaves read no columns there, so categories act through the splits |
| k-NN leaf | Used: one indicator per level. All neighbours tied at the k-th distance are kept |
| Constant leaves (mean, median, quantile, expectile, Huber, prob, odds, log-odds) | Used through the splits |
| `naive_bayes` leaf | Used: smoothed counts per level |
| `mars`, `ordinal_logit`, `ordinal_probit`, `lda`, `rda` leaves | Ignored inside the leaf with one warning at `fit`: not currently implemented. The tree can still split on them |
| `AnomalyModel(kind="det")`, `DensityEstimationTree` | Used: levels are groups |
| `AnomalyModel(kind="context")`, `ContextAnomalyTree` | Integer symbol ids are used; text is not currently implemented |
| `AnomalyModel` kinds `eif`, `hst`, `rct`, `active`, `pca`, `nmf` | Not currently implemented (`fit` raises) |
| `ExtendedIsolationTree`, `HalfSpaceTree`, `RandomCutTree`, `ActiveAnomalyTree` | Not currently implemented |
| `ClusterModel(kind="pct")`, `PredictiveClusteringTree` | Used as split groups. Without `y`, clustering is on the numeric columns and at least one is needed |
| `ClusterModel` kinds `cltree`, `hdbscan`, `urf`, and `CLTree`, `HDBSCAN`, `UnsupervisedRandomForest` | Not currently implemented |
| `ComponentModel`, every kind | Not currently implemented |
| `RuleModel` on a feature matrix | Not currently implemented. `kind="oner"` takes integer codes named in `categorical`. A fitted tree passed in keeps the tree's handling |
| `MarsRegressor`, `GamRegressor` | Not currently implemented |
| `TrieKNN` | Used: each level combination is its own group |
| `GritBot` | Used: levels are groups |

See [Categorical columns in linear leaves](../concepts/piecewise-linear-and-cubist.md#categorical-columns-in-linear-leaves).

## Leaf data checks

At `fit`, `ModelTree`, `ModelStump` and `ModelForest` record what each leaf normally sees in every column. The check reads your data. It does not repair, drop, fill or recode it, and with the default settings it changes no prediction.

**A value is reported** when `|value - leaf median| / scale > data_check_k` (default 10). The scale is the largest of the leaf's interquartile range, half its 10% to 90% range, and a tenth of the column's interquartile range. A leaf whose interquartile range is 0 uses the range of the nearest node above it, then the column's standard deviation. Only columns that the leaf's model or path reads are checked. Missing values are never reported. Sample weights do not weight these quantiles; rows with weight 0 are left out. A forest reports a cell when at least half of the members that use the column report it.

**Levels** that a leaf never saw are reported too. Prediction for them does not change.

**At `fit`** the warning also names columns to look at: one value repeated among the far values (at least 20 rows and 0.1% of the column), or at least 5% of a column far out. This column check uses the whole column, with the interquartile range as scale.

| Setting | Effect |
|---|---|
| `data_check="warn"` | One `LeafDataWarning` per call. At prediction it merges with the [extrapolation warning](../guides/regression.md#check-predictions-far-from-the-leafs-data) into one `LeafExtrapolationWarning`, a subclass of `LeafDataWarning`. |
| `data_check="error"` | Prediction raises `ValueError` for far values. Unseen levels are not refused, and `fit` only warns. |
| `data_check="off"` | No data check. The extrapolation warning stays. |
| `input_limit=L` | The leaf model reads the value held at `L` scales from the median. Rows still follow the split their own value selects. `extract_rules` is refused. |

`predict(x, data_check=...)` overrides the setting for one call. `data_checks(x)` returns `{"rows": [...], "columns": [...]}` with one record per cell, and `all_columns=True` also checks columns the leaf does not read.

**Limits.** A wrong value that is common looks normal: 10% of planted zeros in an area column of a housing table are within 10 scales and are not reported. Long-tailed columns report many honest rows. With a 30% holdout on the Taiwanese bankruptcy data, 29% of rows are reported, so `"error"` refuses 29% of them. Snapshots saved by older versions load and predict as before; they skip the check and say so once.

## Leaves that cannot train their model

A linear, MARS, k-NN or classifier leaf can be too thin to fit: every training row has the same target value, there are too few rows for the number of terms (a categorical column counts one term per level, less the baseline), no column is usable, or the solver fails. Such a leaf predicts the weighted mean of its training target (classifier leaves: class frequencies; quantile and Huber leaves: their own location estimate).

`fit` and `retrain` then give one `LeafFallbackWarning` that counts the leaves by reason. A forest gives one for all its members. `summary()` states the reason in the leaf's section, `leaves()` returns it as `constant_reason`, and it is saved with the model. To silence the warning: `warnings.filterwarnings("ignore", category=mltreelib.LeafFallbackWarning)`.

## Class probabilities in softmax leaves

A tree for three or more classes reports each leaf's probabilities pulled toward the class shares of all training rows:

`p = (n*p + m*share) / (n + m)`

`n` is the training weight in the leaf and `m` is `class_smooth`. The default is `m = 1`, so a class that the leaf never saw gets a small probability, not exactly 0. `class_smooth=0` turns it off. The tree does not change: splits, pruning and leaf ids are the same. Only the reported probabilities, and the predicted class that follows from them, change. It applies to `"mean"`, `"linear"` and `"knn"` leaves with the softmax family, not to classifier leaves. `"mars"` leaves with the softmax family, which includes every `"mars"` tree for three or more classes, are not currently implemented: `fit` raises. Models saved before still load and predict. A two-class softmax tree takes an explicit value. A model saved before this setting predicts as it did.

`leaves()` and `leaf_stats()` give `majority_class`, `entropy` (natural logarithm) and `gini` from the leaf's own class shares, without smoothing. `break_down` is not currently implemented for softmax trees.

Here the first leaf holds 15, 5 and 0 rows of three classes, and the training shares are 0.5, 0.3 and 0.2.

<!-- run -->
```python
from mltreelib import ModelTree

x = [[0.0]] * 20 + [[1.0]] * 20
y = [0] * 15 + [1] * 5 + [0] * 5 + [1] * 7 + [2] * 8
for class_smooth in (0, None):
    tree = ModelTree(task="classification", leaf="mean", prune="none", min_rows=5,
                     class_smooth=class_smooth)
    tree.fit(x, y)
    print([round(p, 4) for p in tree.predict_proba([[0.0]])[0]])
```

<!-- output -->
```text
[0.75, 0.25, 0.0]
[0.7381, 0.2524, 0.0095]
```

## Classifier leaves

!!! warning "Leaf status"
    Experimental: not yet fully validated against a reference implementation. Check the results before you rely on them.

For class labels, `leaf` also takes a classical classifier. It is fitted on the rows of each leaf, returns class probabilities through `predict_proba`, and works the same in `ModelStump`. Passing one of these names turns on `task="classification"`.

| `leaf` | Model | Columns |
|---|---|---|
| `"ordinal_logit"`, `"ordinal_probit"` | Cumulative link: one latent score `x'b` and increasing thresholds. It assumes proportional odds (one slope for every threshold) and does not test it. | numeric |
| `"lda"` | Gaussian classes with one pooled covariance, shrunk by `lda_shrinkage` | numeric |
| `"rda"` | Friedman's regularized discriminant analysis between QDA and LDA (`rda_lambda`, `rda_gamma`) | numeric |
| `"naive_bayes"` | Independent columns given the class: Gaussian for numeric, smoothed counts for categorical, both for mixed data | numeric and categorical |

- **Categorical columns.** The ordinal, LDA and RDA leaves do not currently use them: `fit` warns, and `summary()` and `report()` name what was left out. The tree can still split on them.
- **Missing values.** Naive Bayes skips a missing value's term. The other leaves fit on complete rows and give a row with a missing value the leaf's class frequencies. `leaf_na_policy="impute_local"` fills the leaf mean instead.
- **Class order** for ordinal leaves is the numeric order of the labels. String labels are refused.
- **Fallbacks.** If the model cannot be fitted on the whole training set, `fit` raises `ValueError`. A deeper leaf that cannot fit it predicts its class frequencies (ordinal needs 2 rows of every class). For LDA, a singular pooled covariance falls back to diagonal LDA. RDA does not switch models: a singular class covariance is a failure, so raise `rda_gamma` or `rda_lambda`. `summary()` shows the reason, and `report()` lists it under warnings.
- `l1`, groups, monotone constraints and `shrinkage` are not supported.

<!-- run -->
```python
from mltreelib import ModelStump

x = [[1.0, 2.0], [2.0, 1.0], [2.0, 3.0], [3.0, 2.0],
     [6.0, 5.0], [7.0, 7.0], [8.0, 6.0], [7.0, 4.0]]
y = [0, 0, 0, 0, 1, 1, 1, 1]
model = ModelStump(leaf="lda").fit(x, y, col_names=["a", "b"])
print([round(p, 4) for p in model.predict_proba([[4.0, 3.0], [5.0, 4.0]])])
print(model.leaf_summary(0))
```

<!-- output -->
```text
[0.0003, 0.9975]
======================================================================
Leaf Node 0 (Leaf ID 0) [n=8]
----------------------------------------------------------------------
lda leaf model (n=8, classes=2)

Class                 Frequency        Prior
0                        0.5000       0.5000
1                        0.5000       0.5000

Covariance shrinkage: 1.000000

Class means:
column                              0            1
a                              2.0000       7.0000
b                              2.0000       5.5000
======================================================================
```

## Fitting & predicting

| method | returns | notes |
|---|---|---|
| `fit(x, y, w=None, dtypes=None, ...)` | `self` | rows of `float`/`str`/`None` (`None` = missing); `w` / `sample_weight` / `row_weights` = row weights; `col_weights` = column split priority; `dtypes` = per column `"numeric"`/`"categorical"` |
| `predict(x, kind="response")` | `list[float]` or `list[dict]` | `kind="response"` (default), `kind="prob"`, `kind="odds"`, `kind="log_odds"`, `kind="median"`, or `kind="stats"` (full 0D stats dict per row) |
| `predict_proba(x)` | `list[float]` or `matrix` | response probability P(Y=1) for binomial/probit, or (N, C) probability matrix for softmax |
| `cdf(x, value)` | `list[float]` | conditional fitted-distribution CDF P(Y <= value) for binomial/Poisson |
| `quantile(x, tau)` | `list[float]` | empirical conditional τ-quantile from leaf t-digests (`leaf_digest=True`) |

## Reading the model & 0D Leaf Formulations

| method | returns | notes |
|---|---|---|
| `__repr__()` | `str` | rpart-style text (`print(model)`); refuses to print an unfitted tree |
| `to_dot()` | `str` | Graphviz DOT — render with pygraphviz/graphviz (layout is graphviz's job) |
| `splits()` | `list[dict]` | `{col, threshold, missing_left, gain}` per split (`col` is the column **name**) |
| `leaves()` | `list[dict]` | one flat dict per leaf: `cols, coef, na_coef, intercept, n, mean, std, var, median, mad, iqr, min, max, skew, kurtosis, prob, odds, log_odds, majority_class, entropy, gini, zero_fraction, dispersion, stats, quantiles` |
| `leaf_stats()` | `list[dict]` | list of 0D stats dictionaries across all leaves: `{mean, std, var, median, mad, iqr, min, max, skew, kurtosis, prob, odds, log_odds, majority_class, entropy, gini, zero_fraction, dispersion}` |
| `split_paths()` | `list[list[str]]` | split column names per root→leaf path (constraint verification) |
| `n_leaves()` | `int` | terminal node count |
| `profile()` | `list[dict]` | per-**depth** fit diagnostics: `depth, nodes, rows, cols, candidates, group_ns, scan_ns, leaf_ns` |

## Constraints & Weights

- **Dual Monotonicity**:
  - `tree_monotone`: Enforces directional ordering on split child target means across tree splits: $(\bar{y}_L - \bar{y}_R) \cdot m \le 0$.
  - `leaf_monotone` (or in `LeafControl`): Enforces sign bounds on local linear leaf slopes ($\beta_j \ge 0$ for $+1$, $\le 0$ for $-1$).
  - `monotone`: Sets both tree and leaf monotonicity simultaneously.
- **Interaction Constraints (`interaction_groups`)**:
  - Restricts root-to-leaf paths to features within the same group (LightGBM-style).
  - Supports column names (e.g. `[["age", "income"], ["city", "zip"]]`) as well as numeric column indices.
- **Weights (Row & Column)**:
  - **Row weights**: Pass via `w`, `sample_weight`, or `row_weights` to `fit()` or `retrain()`.
  - **Column weights**: `col_weights` scales candidate split gains ($gain \times W_j$) and weights random feature subset sampling during `col_sample`.

Both are validated against reference implementations in
`benchmarks/suites/constraints_check.py` (R `gbm`'s `var.monotone`, LightGBM's
`interaction_constraints`).

## Standalone regressors and k-NN

These three are models of their own, not tree leaves. `MarsRegressor` and `GamRegressor` refuse category columns: not currently implemented. `TrieKNN` groups rows by them.

<!-- run -->
```python
from mltreelib import GamRegressor, MarsRegressor, TrieKNN

xs = [[i / 10] for i in range(60)]
ys = [abs(row[0] - 3.0) for row in xs]  # a V shape with its corner at 3

for regressor in (MarsRegressor(), GamRegressor()):
    regressor.fit(xs, ys)
    print(type(regressor).__name__, [round(v, 2) for v in regressor.predict([[1.0], [5.0]])])

knn = TrieKNN(task="regression", k=3)
knn.fit(xs, ys)
print("TrieKNN", [round(v, 2) for v in knn.predict([[1.0], [5.0]])])
```

<!-- output -->
```text
MarsRegressor [2.0, 2.0]
GamRegressor [2.04, 2.04]
TrieKNN [2.0, 2.0]
```

## Inspection via text output

`print(model)` reproduces rpart's print byte-for-byte: binary-heap node
numbering, `2·depth` indent, `x< t` / `x>=t` labels, `format(signif(x,7))`
columns, `*` terminal markers. Node ids in `to_dot()` match the text print.

Next: [Metrics](metrics.md) to evaluate, or the
[examples](../concepts/tree-architecture-and-knobs.md) to see it all run.
