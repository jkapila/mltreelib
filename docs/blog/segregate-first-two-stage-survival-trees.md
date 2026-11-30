---
title: "Customer Churn: Readable Segments First, Survival Curves Second"
description: "A bank churn case study using ModelTree.retrain(): readable customer segments, a tenure-based survival demonstration, and the evidence needed before retention deployment."
keywords:
  - customer churn survival analysis
  - customer retention segmentation
  - two stage survival tree
  - Kaplan Meier tree stratification
  - model tree retrain
date: "2026-11-19"
updated: "2026-11-29"
version: "0.4.16"
---

# Customer Churn: Readable Segments First, Survival Curves Second

A retention team can act on “customers above this age with more than two products.” A falling survival curve adds a different question: when does the risk emerge? Connecting those views is useful. Confusing a churn label with a recorded departure date is expensive.

This case study uses 10,000 Bank Customer Churn records to demonstrate a two-stage model: learn readable customer segments, freeze their boundaries, then fit a Kaplan–Meier curve inside each segment. The package keeps routing and leaf predictions in one `ModelTree` through `retrain()`.

There is a decisive limit. This benchmark supplies tenure and a churn label, not verified event dates and a documented follow-up protocol. Using tenure as duration makes this a **surrogate survival exercise**. Its curves are not established probabilities that a bank customer remains active for another five years. For a retention decision today, the observed churn labels support a classification problem more directly.

## 1. Start with the business decision and the observation clock

A churn prediction can support a service review, a retention call, or a capacity forecast. Those uses need different evidence. Ranking customers by a label is not the same job as estimating departures during a future quarter. Neither tells us whether contacting a customer prevents departure.

For genuine survival analysis, define a starting point, an event, and the last date when each subject is known to remain event-free. A customer who remains active at the study cutoff contributes partial information: their event time exceeds their observed follow-up. That is right censoring. A churn flag alone does not reconstruct this history.

The following distinction determines whether the rest of the workflow answers the intended question:

```mermaid
flowchart TD
    A["Retention question: who leaves, and when?"] --> B{"What outcomes exist?"}
    B --> C["Snapshot tenure and churn label"]
    C --> D["Churn classification or an explicitly labelled survival demonstration"]
    B --> E["Start date, departure date, last observed date"]
    E --> F["Duration plus event indicator"]
    F --> G["Survival evaluation with censoring assumptions"]
    D --> H["Do not interpret tenure as observed follow-up"]
    G --> I["Check leakage, censoring, and future performance"]
```

The bank example follows the left path. Its `tenure` column ranges from zero to ten, but that range does not establish a ten-year longitudinal study. An active account's tenure and an exited account's tenure can reflect different recording processes. We cannot resolve that uncertainty by choosing a better tree.

With operational data, also freeze predictors at the scoring date. Current balance and current product count can contain information accumulated after the proposed prediction origin. Retrospective segmentation can still be informative, but it is not automatically a deployable forecast.

## 2. Separate the segment definition from the leaf model

The first stage fits a small supervised tree to the churn indicator. Calling this “profile discovery” does not make it unsupervised: the observed outcome selects the boundaries. The result is a segmentation whose rules describe differences in that training label.

The second stage routes training rows through those fixed boundaries and replaces the leaf models with survival estimators. The number and location of splits stay fixed. A single object can then return either leaf assignments or survival predictions; there is no separate Python routing registry to maintain.

```mermaid
flowchart LR
    A["Training customer features"] --> B["Stage 1: fit tree using churn labels"]
    C["Training churn labels"] --> B
    B --> D["Freeze split boundaries"]
    D --> E["Stage 2: route rows to existing leaves"]
    F["Tenure and churn pairs: surrogate durations here"] --> E
    E --> G["Fit a Kaplan–Meier curve per leaf"]
    H["Held-out customer features"] --> I["Same routing, fitted leaf curve"]
    G --> I
```

Inside leaf $k$, the Kaplan–Meier estimator multiplies conditional survival fractions at observed event times:

$$
\widehat S_k(t)=\prod_{t_j\leq t}\left(1-\frac{d_{jk}}{n_{jk}}\right).
$$

Here, $d_{jk}$ counts events at time $t_j$ and $n_{jk}$ counts subjects at risk immediately before that time. When the event-time data are valid, the product gives a non-increasing survival estimate. The staircase is a mathematical property, not evidence that the underlying timing data are valid.

A curve per leaf does not impose one proportional hazard ratio across all segments. That flexibility can help when subgroup trajectories differ. It does not establish that a Cox model fails on this dataset, nor that a direct survival tree is biased. Those are empirical questions requiring valid outcomes and a fair comparison.

## 3. A compact implementation on bank churn records

The page uses [Bank Customer Churn, OpenML 46911](https://www.openml.org/d/46911). Five features describe the customer profile: credit score, age, balance, product count, and estimated salary. The code explicitly maps the dataset's churn labels to event indicators; that mapping is an analytical choice, not a data-helper default.

The block below fits the segmentation on the training portion, retrains its leaves, then scores held-out rows. Its file-order split is a compact demonstration. It is not a calendar backtest: `time=True` without a selected ordering column uses row order, and file position has no established business meaning here.

<!-- run -->
```python
import pyarrow.parquet as pq
from mltreelib import ModelTree, dataset_path
from mltreelib.data import Dataset

# 1. Load benchmark dataset
table = pq.read_table(dataset_path("Bank_Customer_Churn"))
cols = table.to_pydict()
# Event coding is this page's choice: churn labels map to 1.0, everything else to 0.0
cols["churn"] = [1.0 if str(v).lower() in ("1", "yes", "true") else 0.0 for v in cols["churn"]]

feature_cols = ["credit_score", "age", "balance", "products_number", "estimated_salary"]
ds = Dataset(cols, time="tenure", event="churn", features=feature_cols)

# 70/30 split in file order (no shuffling): first 70% train, last 30% test
train, test = ds.split(test_size=0.3, time=True)

# Stage 1: Cohort Segmentation Tree (depth=2, 4 cohorts)
tree = ModelTree(max_depth=2, min_rows=50)
tree.fit(train.x, train.event, col_names=feature_cols)

# Stage 2: In-place leaf retraining with non-parametric Kaplan-Meier curves
tree.retrain(train.x, (train.time, train.event), leaf_family="survival")

# Stage 3: Low-latency inference on held-out customers
tenure_grid = [1.0, 3.0, 5.0, 8.0, 10.0]
surv_curves = tree.predict(test, kind="survival", times=tenure_grid)
risk_scores = tree.predict(test, kind="risk")
```

Read `surv_curves` as predictions from the fitted tenure-based exercise. Each row contains survival estimates at the requested grid points. `risk_scores` supplies a scalar ranking for evaluation. Neither output changes the benchmark's outcome definition.

The complete [supporting script](https://github.com/jkapila/mltreelib/blob/main/examples/guides/two_stage_survival.py) produces the measured figure and the historical comparison below. It uses a seed-0 shuffled split for the representative figure and twenty shuffled splits for the benchmark. Those are different partitions from this page's file-order block. The script also expects the local benchmark parquet file and optional plotting packages; it is not the same portable loading path as the snippet.

## 4. Read the existing benchmark without upgrading its claim

The recorded comparison uses the full 10,000-customer dataset, with a 70/30 train/test partition for each of twenty seeds. The table preserves the published results. The values after ± are standard deviations across the script's repeated splits, not confidence intervals.

| Method | Harrell's C-index | Integrated Brier score | Fitted structure |
| :--- | :--- | :--- | :--- |
| Marginal Kaplan–Meier | 0.5000 ± 0.0000 | 0.1282 ± 0.0034 | One population curve |
| Direct survival tree | 0.5031 ± 0.0084 | 0.1282 ± 0.0033 | Survival tree, depth limit 3 |
| Two-stage tree | 0.6854 ± 0.0087 | 0.1163 ± 0.0030 | Churn tree, depth limit 2, then leaf retraining |

Harrell's C-index compares risk ordering among comparable subjects. A value of 0.5 gives no ordering advantage. The integrated Brier score measures survival-probability error over a time grid, with lower values preferred. Their survival interpretation depends on the duration and censoring construction; a favorable score cannot repair a questionable endpoint.

The recorded two-stage result beats the direct tree on C-index in all twenty splits. Its Brier score is about 9.3% lower than the marginal baseline: $(0.1282-0.1163)/0.1282$. This arithmetic describes the table, not a measured reduction in bank losses or customer departures.

There are two reasons to resist a larger conclusion. First, the two-stage tree learns the churn flag directly before the same training outcomes enter its leaf estimates. That objective can favor the label structure in this particular surrogate task. Second, the comparison changes depth and other settings between methods. It does not isolate retraining as the only cause of the difference.

Repeated random splits also reuse customers across runs. Twenty wins are useful robustness evidence for this setup, not twenty independent trials of a deployed retention system. The table cannot establish that administrative censoring caused the direct tree's weak result, because the dataset does not document that censoring process.

## 5. What the customer segments can teach the business

![Recorded bank churn segments and tenure-based leaf curves](../assets/two_stage_survival_cohorts.svg)

The existing figure comes from `examples/guides/two_stage_survival.py`. Its left panel shows observed churn-label rates within the fitted training segments. The right panel shows curves fitted from training tenure/event pairs and assigned to held-out customers. Assigning a fitted curve to a test customer does not turn it into an independently estimated test-cohort curve.

Age and product count make the segmentation readable. A relationship with more products can coincide with higher churn labels, which is a useful prompt for investigation: different product combinations, account closures, service problems, or recording rules can produce that pattern. The tree does not identify which explanation is correct.

In particular, product count is not an intervention estimate. Removing a product from an account need not reduce churn. Nor does an age threshold establish a lawful or appropriate targeting rule. A bank needs a separate review of the intended use, protected attributes, and treatment of customers.

The figure's cohort names are script annotations, not audited segment definitions. The script hard-codes an age boundary in those names, while the old article quoted a different boundary. Use the fitted model's actual split and rule output for operational documentation. A friendly label cannot substitute for the artifact it describes.

Small segments deserve special attention. A dramatic curve based on few at-risk customers can move sharply after one event. Inspect leaf support, event counts, and uncertainty before deciding that a visually steep line represents a stable customer segment. Tail estimates are especially fragile when few subjects remain under observation.

## 6. A retention evaluation that answers the operational question

A useful next study starts with a time origin and ends with an action budget. Keep customer identity consistent across splits, build predictors from information available at the origin, and hold out a later period. If one customer contributes repeated records, random row splitting can leak that customer's history across training and evaluation.

```mermaid
flowchart TD
    A["Define departure, time origin, and observation cutoff"] --> B["Build features available at the scoring date"]
    B --> C["Separate customers and hold out a later period"]
    C --> D["Fit candidate models on training data"]
    D --> E["Choose horizon and operating rule on validation data"]
    E --> F["Check held-out ranking, calibration, and uncertainty"]
    F --> G["Test the retention action with a randomized holdout"]
```

For a real survival dataset, compare a population curve, a direct survival tree, and the two-stage construction under comparable tuning budgets. Check calibration at the actual planning horizon, not only a global ranking score. Track censoring by cohort and acquisition period. An apparently accurate model can still be unsuitable if the target horizon lies beyond reliable support.

Training the segmentation and estimating its curves on the same observations introduces selection effects. A separate estimation sample, cross-fitting, or an explicit post-selection analysis can address different parts of that problem. `retrain()` freezes topology; it does not by itself make the estimation sample independent.

Finally, evaluate the intervention. A churn model finds customers likely to leave. A retention campaign needs customers whose behavior the proposed action changes enough to justify its cost. Randomized contact and no-contact groups can measure that increment. Until then, prioritizing expensive offers by churn risk alone can reward customers who would stay anyway.

## Limits and the next evidence to collect

Kaplan–Meier estimation requires a defensible censoring assumption within the group being estimated. Missing departures, selective loss of observation, and business-driven account removal can violate it. Multiple reasons for leaving also need an explicit outcome definition; competing events cannot simply be renamed censoring without changing the question.

The package mechanism remains useful: one readable partition, replaceable leaf models, one serving artifact. The bank benchmark demonstrates that mechanism and a recorded advantage on its constructed task. The next evidence to collect is a genuine follow-up dataset with departure dates, a documented observation cutoff, and a retention action that can be tested against a holdout.
