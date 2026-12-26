# Uplift modeling in Python: the Hillstrom email experiment

Decide whether to send a campaign email to everyone, a subset, or nobody. Compare incremental visits on a randomized holdout.

## 1. Get the data and define the evaluation

The [Hillstrom email experiment](https://www.tensorflow.org/datasets/catalog/hillstrom) randomly assigned 64,000 customers to a men's email, women's email or no email. This example compares **women's email versus no email**, using a website visit within two weeks as the outcome. It excludes the men's arm and uses only pre-treatment features. A visit is not a purchase or profit.

`dataset_path("hillstrom_email")` downloads the CSV from the [publisher's MineThatData page](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) on first use and caches it under `~/.cache/mltreelib/datasets/` (or `MLTREELIB_DATA_DIR`). The publisher's HTTPS endpoint fails certificate validation, so the file is fetched over plain HTTP and checked against SHA-256 `0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece`.

```bash
uv run python examples/guides/real_survival_uplift.py uplift
```

**Next:** fit a causal tree on the randomized training rows from step 1, and use the validation rows to choose the email threshold while the test outcomes stay sealed.

## 2. Fit a causal tree and choose an email policy

Use treatment as part of the target. The columns below describe customers before the campaign. Use validation to choose a threshold. Keep the randomized test outcomes sealed until after the policy is fixed.

```mermaid
flowchart LR
    subgraph HonestSplit["Honest Causal Partitioning (Athey & Imbens 2016)"]
        direction LR
        Sample["Randomized Trial Data (Y, W, X)"] --> Partition{"Random Subsample Split"}
        Partition -->|"Structure Sample S_tr"| TreeStructure["Tree Split Optimization\nmax Delta tau(s)"]
        Partition -->|"Estimation Sample S_est"| LeafEstimator["Leaf CATE Estimation\ntau_hat = E[Y | W=1] - E[Y | W=0]"]
        TreeStructure --> FixedNodes["Fixed Partition Topology"]
        FixedNodes & LeafEstimator --> UnbiasedModel["Unbiased Honest Causal Tree"]
    end

    classDef dataBox fill:#1e293b,stroke:#475569,stroke-width:2px,color:#ffffff;
    classDef gateBox fill:#b45309,stroke:#d97706,stroke-width:2px,color:#ffffff;
    classDef treeBox fill:#4338ca,stroke:#6366f1,stroke-width:2px,color:#ffffff;
    classDef leafBox fill:#065f46,stroke:#059669,stroke-width:2px,color:#ffffff;
    classDef causalBox fill:#0f766e,stroke:#14b8a6,stroke-width:2px,color:#ffffff;

    class Sample dataBox;
    class Partition gateBox;
    class TreeStructure,FixedNodes treeBox;
    class LeafEstimator leafBox;
    class UnbiasedModel causalBox;
```

This snippet loads the Hillstrom CSV, wraps it in a `Dataset` with `outcome="visit"` and `treatment="treat"`, and makes a stratified 60% / 20% / 20% split (`train`, `val`, `test`). It fits an honest causal tree at `max_depth=4` (`min_rows=250`, `prune="none"`, `honesty=True`, `seed=42`). With `leaf="mean"`, each leaf estimates the difference of means ($\bar{Y}_1 - \bar{Y}_0$); with `leaf="linear"`, each leaf fits covariate-adjusted treated and control linear models on the honest estimation sample so $\hat{\tau}(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x)$ varies smoothly across covariates. A split is also kept only if the children's effects differ by more than chance allows (`split_test="effect"`, the default for uplift trees; see [section 6](#6-how-far-to-trust-a-leaf)), so this tree has fewer leaves than its depth allows. It then calls `uplift_threshold` on `val` to pick the score cutoff and prints `MetricsReport("uplift", ...)` on `test`.

<!-- run -->
```python
import pandas as pd
from mltreelib import MetricsReport, ModelTree, dataset_path, uplift_threshold
from mltreelib.data import Dataset

df = pd.read_csv(dataset_path("hillstrom_email"))
df = df[df["segment"].isin(["Womens E-Mail", "No E-Mail"])].copy()
df["treat"] = (df["segment"] == "Womens E-Mail").astype(int)
features = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]

ds = Dataset(
    {k: df[k].tolist() for k in [*features, "treat", "visit"]},
    outcome="visit",
    treatment="treat",
    features=features,
    name="hillstrom_women",
)
train, val, test = ds.split(val_size=0.2, test_size=0.2, stratify=True, seed=2026)
print(f"Rows: train {train.n_rows}, validation {val.n_rows}, test {test.n_rows}")

tree = ModelTree(
    gain="causal", leaf="mean", max_depth=4, min_rows=250,
    prune="none", honesty=True, seed=42,
)
tree.fit(train)

val_scores = tree.predict(val, kind="uplift")
threshold = uplift_threshold(val.y, val.treatment, val_scores)
test_scores = tree.predict(test, kind="uplift")
rep = MetricsReport(
    "uplift",
    y_true=test.y,
    treatment=test.treatment,
    tau_pred=test_scores,
    threshold=threshold,
)
print(rep)
```

<!-- output -->
```text
Rows: train 25615, validation 8539, test 8539
Metrics report: uplift
======================

Inputs
------
  threshold  -0.9885

Rows per argument (n_missing = None/NaN):
  argument      n  n_missing
  y_true     8539          0
  treatment  8539          0
  tau_pred   8539          0

Overview
--------
  n_total                 8539
  n_treated               4278
  n_control               4261
  ate                  0.05314
  qini_coef              43.14
  qini_norm            0.08614
  auuc                   311.8
  top_decile_uplift    0.08808
  top_quintile_uplift  0.09918

Qini curve points:
  population_fraction    qini
                    0       0
            0.0001171       0
            0.0002342       1
            0.0003513       1
            0.0004684       1
            0.0005855       1
            0.0007027       1
            0.0008198    0.25
            0.0009369     0.4
             0.001054     0.5
             0.001171  0.5714
             0.001288   1.429
             0.001405     1.5
             0.001522   1.375
              0.00164   1.444
             0.001757   1.333
             0.001874   1.222
             0.001991   1.111
             0.002108       1
             0.002225     1.1
  ... 8515 rows omitted; full table in .tables['qini_curve']
               0.9995   226.9
               0.9996     227
               0.9998   227.1
               0.9999   227.2
                    1   227.3

Cumulative gain points:
  population_fraction    gain
                    0       0
            0.0001171       0
            0.0002342       1
            0.0003513     1.5
            0.0004684       2
            0.0005855   1.667
            0.0007027       2
            0.0008198  0.5833
            0.0009369   1.067
             0.001054     1.5
             0.001171   1.905
             0.001288   3.929
             0.001405     4.5
             0.001522   3.575
              0.00164   4.044
             0.001757   3.333
             0.001874   2.794
             0.001991   2.361
             0.002108       2
             0.002225   2.322
  ... 8515 rows omitted; full table in .tables['cumulative_gain']
               0.9995   452.7
               0.9996     453
               0.9998   453.2
               0.9999   453.5
                    1   453.7

Policy
------
  threshold  -0.9885

Policy comparison (selected: tau_pred > threshold; 95% normal CI):
  policy      n_selected  n_treated  n_control    value   ci_low  ci_high
  selected          8539       4278       4261  0.05314  0.03914  0.06714
  treat_all         8539       4278       4261  0.05314  0.03914  0.06714
  treat_none           0          0          0        0      n/a      n/a

Uplift by decile
----------------
Uplift by predicted-effect decile (decile 1 = highest):
  decile    n  n_treated  n_control  mean_tau_pred  mean_treated  mean_control    uplift
       1  853        418        435        0.07272         0.189        0.1011   0.08785
       2  854        460        394        0.07272         0.213        0.1041     0.109
       3  854        424        430        0.07272        0.1722           0.1   0.07217
       4  854        429        425        0.07272        0.1772        0.1059   0.07127
       5  854        426        428        0.07272        0.1925        0.1028   0.08968
       6  854        406        448        0.03638        0.1453       0.09821   0.04711
       7  854        417        437        0.01152        0.1055       0.08009   0.02542
       8  854        439        415        0.01152        0.1162       0.08916   0.02702
       9  854        447        407        0.01152       0.09843        0.1155  -0.01705
      10  854        412        442        0.01152        0.1068       0.09276   0.01404
```

**What to read in the output:** `MetricsReport("uplift", ...)` reports four sections. `Overview` gives the overall ATE, Qini coefficient, normalized Qini, AUUC, top-decile uplift, and top-quintile uplift. `Policy` compares the validation-selected cutoff (`tau_pred > threshold`) against `treat_all` and `treat_none` by multiplying the treated-minus-control difference in the selected group by the selected population fraction, with approximate 95% normal confidence intervals. `Uplift by decile` ranks customers from highest predicted effect (decile 1) to lowest (decile 10) and shows the observed treated and control visit rates in each decile. If treatment has a cost, pass `cost=...` to both `uplift_threshold` and `MetricsReport`.

The tree gives few distinct predictions, so many customers tie and the order inside a tie carries no information. The five highest deciles show observed uplift from 0.071 to 0.109; the five lowest, from -0.017 to 0.047. Each decile has about 430 treated and 430 control customers, so neighbouring differences are sampling noise. Read this as two or three groups, not ten ordered segments.

![Hillstrom Qini curve and decile uplift](../assets/guides/real-uplift-qini.svg)

To plot the Qini curve and decile uplift directly from `mltreelib.plots`, call `plots.plot_qini(y_true, treatment, tau_pred)` and `plots.plot_uplift_deciles(y_true, treatment, tau_pred)`.

**Next:** report the held-out policy values for the threshold chosen in step 2, next to treat-all and treat-none.

## 3. Interpret the held-out results

The stratified seeded split contains 25,615 training, 8,539 validation and 8,539 test rows. An honest causal tree at depth 4 ranks customers. `uplift_threshold` selects the policy threshold (`-0.9885`, below every score) on validation data, and `MetricsReport` estimates incremental visits on the randomized test set. This example assumes zero treatment cost because campaign costs are not in the data.

| Test policy | Selected | Treated / control | Incremental visits per eligible customer | Approximate 95% interval |
|---|---:|---:|---:|---:|
| Validation-selected policy | 8,539 | 4,278 / 4,261 | 0.05314 | 0.03914 to 0.06714 |
| Treat all | 8,539 | 4,278 / 4,261 | 0.05314 | 0.03914 to 0.06714 |
| Treat none | 0 | 0 / 0 | 0 | — |

![Hillstrom randomized held-out policy comparison](../assets/guides/real-uplift.svg)

The validation-selected policy is treat-all: every estimated effect is positive, so validation finds no group worth leaving out at zero treatment cost. This run supplies **no evidence that targeting improves on treat-all**. The interval is a normal approximation conditional on the selected population and excludes model-selection uncertainty. The data is from a historical campaign; repeat evaluation in a new experiment, include costs and use the outcome the business actually values before applying a policy.

**Next:** check the same kind of policy comparison on a simulated trial, because the Hillstrom data cannot show both potential outcomes for each customer.

## 4. Controlled check with synthetic truth

The [survival and uplift evaluation script](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_uplift_evaluation.py) simulates a randomized trial. It uses 3,000 training, 1,000 validation and 2,000 independent test observations. It selects a threshold on validation data and evaluates the fixed policy on test data. The example assigns a treatment cost of 0.5 outcome units per treated person.

```bash
uv run python examples/guides/survival_uplift_evaluation.py
```

| Test policy | Selected | Treated / control among selected | Estimated net outcome per person |
|---|---:|---:|---:|
| Selected policy | 967 | 471 / 496 | 0.7072 |
| Treat all | 2,000 | 972 / 1,028 | -0.0478 |
| Treat none | 0 | 0 / 0 | 0 |

![Held-out randomized policy comparison](../assets/guides/uplift-evaluation.svg)

Within the selected subgroup, the script compares observed treated and control outcomes. It subtracts the cost and multiplies by the selected fraction to report value per person in the whole test population. The selected policy's approximate 95% interval is [0.6438, 0.7706]. It uses a normal approximation conditional on the selected fraction; it does not include model-selection uncertainty. Randomized assignment and independent test data support this comparison. Check arm counts and use a suitable uncertainty method for the actual design.

Synthetic truth is available here: the selected policy's true net value is 0.7252 per person and PEHE is 0.2063. Real records do not reveal both potential outcomes, so individual-effect error and PEHE cannot be calculated directly from ordinary real-world outcomes. For real-world evaluation, `MetricsReport("uplift", ...)` and `uplift_threshold(...)` provide the policy table and decile breakdown directly.

**Next:** the worked example also uses a simulation with a known effect, to check numerical effect recovery, which real Hillstrom outcomes cannot provide.

---

## 5. Worked example: recovering a known treatment effect

Use simulation to check numerical effect recovery. The Hillstrom sections above show how to evaluate a real randomized policy when individual effects are unknown.

![Expected net outcome of three policies in the controlled randomized simulation](../assets/guides/uplift-evaluation.svg)

Standard machine learning models optimize predictive accuracy: $\hat{Y} = E[Y | X]$. In decision sciences, personalized medicine, and targeted marketing, the central quantity is not outcome prediction but **intervention effect**:
$$\tau(x) = E[Y | X=x, W=1] - E[Y | X=x, W=0]$$

`ModelTree` provides native Rust-accelerated **Causal Trees** that split directly on treatment effect divergence without external meta-learners or propensity weighting loops.

Script:
- [`benchmarks/suites/causal_benchmark.py`](https://github.com/jkapila/mltreelib/blob/main/benchmarks/suites/causal_benchmark.py) (`python3 benchmarks/suites/causal_benchmark.py`)

```text
======================================================================
1. CAUSAL TREE ON NIE & WAGER (2021) / CAUSALML SETUP B
======================================================================
Dataset Size: N_train=2000, N_test=1000, P=6 features
Causal Tree: Leaves=9, Max Depth=4
True Average Treatment Effect (ATE):     0.8177
Estimated Average Treatment Effect (ATE):0.8161
ATE Absolute Error:                      0.0015
PEHE (Heterogeneity Precision):          0.5244
  [Pass] Exact Leaf Arithmetic Assertion: All leaf CATEs match raw group differences within 1e-9.

======================================================================
2. STRUCTURAL CATE STEP RECOVERY & SLEEPING DOG IDENTIFICATION
======================================================================
Left regime (x0 < 0) - True tau = +10.0 | Estimated tau = +10.0095
Right regime (x0 >= 0) - True tau = -5.0 | Estimated tau = -5.0751
  [Pass] Exact Leaf Arithmetic Assertion: All leaf CATEs match raw group differences within 1e-9.
  [Pass] Successfully differentiated persuasive units (+10.0) from sleeping dogs (-5.0).
```

---

### 5.1 The Tuple Target Contract

Causal inference requires both the observed response $Y_i$ and the binary treatment indicator $W_i \in \{0, 1\}$. Rather than bloating the covariate space $X$, `ModelTree` accepts target tuples:

```python
from mltreelib import ModelTree

# X: predictive covariates only
# y: 2-tuple (outcomes, treatments)
y_tuple = (outcomes, treatments)

tree = ModelTree(gain="causal", max_depth=3, min_rows=20, leaf="mean")
tree.fit(X, y_tuple)
```

---

### 5.2 $O(1)$ Causal Splitting Criterion

Standard regression trees minimize variance: $\text{Gain} = \Delta \text{SSE}$. Causal trees maximize the squared difference in treatment effects between children (Athey & Imbens 2016):

$$\text{Gain}_{\text{Causal}} = \frac{W_L \cdot W_R}{W_L + W_R} (\hat{\tau}_L - \hat{\tau}_R)^2$$

where:
$$\hat{\tau}_L = \bar{Y}_{L, \text{treated}} - \bar{Y}_{L, \text{control}}, \quad \hat{\tau}_R = \bar{Y}_{R, \text{treated}} - \bar{Y}_{R, \text{control}}$$

The split search maintains running sums of $(W_i, W_i Y_i)$ for treated and control rows separately. Evaluated in $O(1)$ scalar updates per candidate threshold with zero vector allocations.

#### Which splits are admissible and kept
By default each child needs at least 20 treated and 20 control rows (`min_arm_rows`) and, for a two-valued outcome, 5 rows of each value in each arm (`min_arm_events`). The split with the largest gain must then pass the effect test, or the node becomes a leaf. These are floors against noise; they do not establish a causal effect.

A causal interpretation requires assumptions about the data and intervention. Random treatment assignment supports exchangeability. Observational data requires conditional exchangeability given pre-treatment covariates, treatment overlap, and a defensible account of confounding. Consistency and the absence of relevant interference also matter. Honesty reduces reuse of outcomes for split selection and estimation, but it does not remove confounding. See [Athey and Imbens (2016)](https://www.pnas.org/doi/10.1073/pnas.1510489113).

Evaluate a targeting policy on an independent randomized holdout. Report treated and control counts by segment, uncertainty, incremental outcomes and treatment costs. Individual treatment effects and PEHE are known in the synthetic benchmark below; they are not observed for real individuals.

---

### 5.3 Unified Uplift Predictions

Predictions remain unified through `predict(X, kind=...)`:

```python
# Predict Individual Treatment Effect (CATE / Uplift)
cate_preds = tree.predict(X_test, kind="uplift")  # or kind="cate"

# Predict baseline response
baseline_preds = tree.predict(X_test, kind="response")
```

---

### 5.4 Benchmark & Numerical Validation

On the standard **Nie & Wager (2021) / CausalML Setup B** benchmark:
- **Precision in Estimating Heterogeneous Effects (PEHE)**:
  $$\text{PEHE} = \sqrt{\frac{1}{N}\sum_{i=1}^N (\hat{\tau}_i - \tau_i)^2} = 0.5244$$
- **ATE Estimation Error**: $|0.8177 - 0.8161| = 0.0015$.
- **Exact Leaf Verification**: For every terminal leaf, the predicted CATE matches the raw sample difference $\bar{Y}_{1} - \bar{Y}_{0}$ to machine precision ($< 10^{-9}$).

---

Honest survival partitioning, a research-track prognostic (not uplift) topic, is covered in the [survival guide](survival.md#honest-survival-partitioning-research-track).

---

### 5.5 Customer IDs, Group Columns, and Leaf Membership

Pass `id_col` or `group_col` to `fit` (or set `group=` on `Dataset` for grouped splits) so identifiers are excluded from splitting (`train_ids=False`, `train_groups=False` by default). After fitting, `tree.leaf_samples(x, id_col=...)` maps each terminal leaf back to the customer IDs assigned to it.

<!-- run -->
```python
from mltreelib import ModelTree

rows = [
    ["c1", 25.0, 1.0], ["c2", 30.0, 0.0], ["c3", 45.0, 1.0], ["c4", 50.0, 0.0],
    ["c5", 22.0, 1.0], ["c6", 28.0, 0.0], ["c7", 48.0, 1.0], ["c8", 55.0, 0.0],
]
y = [12.0, 10.0, 20.0, 11.0, 11.5, 9.5, 21.0, 10.5]
arm = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]

# Eight rows only show the bookkeeping: the floors and the test are switched off.
tree = ModelTree(gain="causal", max_depth=2, min_rows=3, min_arm_rows=1, split_test="none")
tree.fit(rows, (y, arm), id_col="customer_id", col_names=["customer_id", "age", "active"])
print("Split columns:", [s["col"] for s in tree.splits()])
print("Leaf samples:", tree.leaf_samples(rows, id_col="customer_id", col_names=["customer_id", "age", "active"]))
```

<!-- output -->
```text
Split columns: ['age']
Leaf samples: {0: ['c1', 'c2', 'c5', 'c6'], 1: ['c3', 'c4', 'c7', 'c8']}
```

## 6. How far to trust a leaf

An uplift tree is used to decide whom to treat, so it should say nothing when there is nothing to say. With `gain="causal"` a split is kept only when the children's treatment effects differ by more than the search over cut points and columns can produce by chance (`split_test="effect"`, level `split_alpha=0.05`). The test is on the effect, not on the outcome.

The case that shows the difference is a campaign that helps one half of the customers and hurts the other half by the same amount. The second half are the "sleeping dogs": they were fine until contacted. The average effect and the average outcome of both halves are the same, so a tree that looks at outcomes, or prunes by squared error, sees nothing.

<!-- run -->
```python
import random

from mltreelib import ModelTree

rng = random.Random(0)
x = [[rng.random(), rng.random()] for _ in range(4000)]
treated = [int(rng.random() < 0.5) for _ in x]
outcome = [(1.0 if a <= 0.5 else -1.0) * (t - 0.5) + rng.gauss(0, 1) for (a, _), t in zip(x, treated)]

old = {"split_test": "none", "prune": "cp", "leaf": "linear", "min_arm_rows": 0, "min_arm_events": 0}  # before this release
for name, settings in (("earlier defaults", old), ("defaults", {})):
    tree = ModelTree(gain="causal", **settings).fit(x, (outcome, treated), col_names=["age", "other"])
    print(f"{name}: {tree.n_leaves()} leaves")

tree = ModelTree(gain="causal", honesty=True).fit(x, (outcome, treated), col_names=["age", "other"])
print(tree.leaf_summary(0))
```

<!-- output -->
```text
earlier defaults: 1 leaves
defaults: 2 leaves
======================================================================
Leaf Node 0 (Leaf ID 0) [n=968]
----------------------------------------------------------------------
Causal leaf model
  treated rows 484, control rows 514 (estimation rows 998; 968 other rows chose the splits)
  mean_treated=0.5468, mean_control=-0.4795
  effect: tau=1.0263, standard error=0.0636, 95% interval [0.9016, 1.1510]
  standard error: unequal variances (Welch)
  interval: Welch t, from rows that did not choose the splits
======================================================================
```

Every leaf reports its treated and control rows, the effect and the standard error, in `leaves()` (`n_treated`, `n_control`, `effect`, `effect_se`, `effect_ci`), in `summary()` and under the printed tree. The standard error allows the two arms different variances (Welch); with sample weights it is the weighted sandwich version. A **95% interval is given only with `honesty=True`**, using Student's t. Without it the same rows chose the split and estimate the effect, and in simulation such "95%" intervals held the true effect in only 35% to 87% of leaves. Honesty costs power: fewer rows choose the splits.

What the default does not promise, all measured by [`benchmarks/suites/uplift_designs.py`](https://github.com/jkapila/mltreelib/blob/main/benchmarks/suites/uplift_designs.py):

- The level of 0.05 applies to each node. About 1 tree in 20 splits when there is no difference at all, and a tree with one real split gets further chances below it: in simulation 3% to 11% of such trees also held a false split.
- It misses real differences that are small for the sample size. The test needs more rows than the old default, which split nearly always, real or not.

### When treatment was not given at random

If the fit warns that *treatment is related to* some column, the customers who were treated differ from those who were not, and the leaf effects can be biased. `correction="doubly_robust"` replaces each row's outcome by a cross-fitted doubly robust score (our own logistic model for the treatment probability and regression trees for the outcome, seeded) and applies the same test to the scores. Known probabilities can be passed as `fit(..., propensity=p)`.

<!-- run -->
```python
import warnings

rng = random.Random(1)
x = [[rng.random(), rng.random()] for _ in range(4000)]
treated = [int(rng.random() < 0.2 + 0.6 * b) for _, b in x]  # the campaign targeted high spend
outcome = [3 * b + t + rng.gauss(0, 1) for (_, b), t in zip(x, treated)]  # true effect: 1 for everyone

for correction in (None, "doubly_robust"):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model = ModelTree(gain="causal", correction=correction, max_depth=0)
        model.fit(x, (outcome, treated), col_names=["age", "spend"])
    leaf = model.leaves()[0]
    print(f"correction={correction}: effect {leaf['effect']:.2f} (standard error {leaf['effect_se']:.3f})")
    for warning in seen:
        print("  ", warning.message)
```

<!-- output -->
```text
correction=None: effect 1.61 (standard error 0.040)
   treatment is related to spend: the effects can be biased. If these columns explain who was treated, fit with correction='doubly_robust' or pass propensity= to fit
correction=doubly_robust: effect 1.04 (standard error 0.033)
```

Rows with a treatment probability outside `overlap_limits` (default 0.05 to 0.95) are left out of the **effect estimate**, counted in a warning, and still predicted. The effect then describes the remaining customers, not all of them.

Two limits matter more than the method:

- **The correction is only as good as its two models.** In simulation, with a wrong model for who was treated (and a right one for the outcome), the average stayed unbiased but false segments rose to 15%. With both models wrong the bias returned.
- **Nothing corrects for a cause that is not in the data.** If a salesperson chose whom to contact by something you did not record, no setting here removes that bias. Run a randomised holdout.

## Next steps and references

[Athey and Imbens (2016)](https://www.pnas.org/doi/10.1073/pnas.1510489113)
