# Binary classification in Python: predict financial distress

Use the Give Me Some Credit dataset to estimate financial distress within two years. The tutorial fits a decision tree classifier, then uses validation data to decide which scores enter a review queue.

## 1. Get the data and define the decision

Download [OpenML 46929](https://www.openml.org/d/46929) to `datasets/GiveMeSomeCredit.parquet`. The target is `FinancialDistressNextTwoYears`. The published table has 150,000 labeled rows. This example uses a seeded 12,000-row subset, split into 8,000 training, 2,000 validation and 2,000 test rows. The test rows are held back for the final report.

Use observed values as supplied. In the sample, monthly income and number of dependents can be missing. Pass them through to the tree. The input schema is numeric and needs no encoder.

**Next:** fit the tree on the 8,000 training rows, use the 2,000 validation rows to choose a threshold, and score the 2,000 test rows for the final report.

## 2. Fit and choose a threshold

This snippet loads a seeded 12,000-row sample of `GiveMeSomeCredit` into a `Dataset`, splits it into 8,000 training, 2,000 validation, and 2,000 test rows, fits a binomial-logit tree, picks a cost-minimizing threshold on validation probabilities, and scores the test set with `MetricsReport`.

<!-- run -->
```python
import pandas as pd
from mltreelib import MetricsReport, ModelTree, dataset_path
from mltreelib.data import Dataset

df = pd.read_parquet(dataset_path("GiveMeSomeCredit"))
target = "FinancialDistressNextTwoYears"
cols = df.to_dict("list")
cols[target] = [1 if v == "Yes" else 0 for v in cols[target]]

ds = Dataset(cols, target=target, name="GiveMeSomeCredit")
sub, _ = ds.split(test_size=ds.n_rows - 12000, seed=2026)
train, val, test = sub.split(val_size=2000, test_size=2000, seed=2026)

tree = ModelTree(
    leaf="mean", leaf_family="binomial", gain="deviance",
    max_depth=3, min_rows=100, prune="none",
)
tree.fit(train)

val_scores = tree.predict_proba(val)
def cost(threshold):
    return sum(
        5 if y and p < threshold else 1 if not y and p >= threshold else 0
        for y, p in zip(val.y, val_scores)
    )

threshold = min([.02, .05, .10, .20, .40, 1.01], key=cost)
scores = tree.predict_proba(test)
alerts = [int(score >= threshold) for score in scores]

rep = MetricsReport("classification", y_true=test.y, y_pred=alerts, proba=scores)
base = MetricsReport(
    "classification",
    y_true=test.y,
    y_pred=[0] * test.n_rows,
    proba=[sum(train.y) / train.n_rows] * test.n_rows,
)
prevalence = sum(test.y) / test.n_rows
print(f"Validation threshold: {threshold:.2f}; flagged test rows: {sum(alerts)} of {len(alerts)}")
print(rep.tables["confusion"])
print(f"Average precision: {rep['average_precision']:.4f} (test prevalence {prevalence:.4f})")
print(f"Brier score: {rep['brier']:.4f} (constant training rate {base['brier']:.4f})")
print(f"Root split: {tree.root_split()['col']}; split columns: {[s['col'] for s in tree.splits()]}")
miss = train.missing()["per_column"]
print(f"Training missing: MonthlyIncome {miss['MonthlyIncome']['n_missing']}, NumberOfDependents {miss['NumberOfDependents']['n_missing']}")
```

<!-- output -->
```text
Validation threshold: 0.10; flagged test rows: 200 of 2000
[{'actual': 0, 'pred 0': 1727, 'pred 1': 138}, {'actual': 1, 'pred 0': 73, 'pred 1': 62}]
Average precision: 0.2647 (test prevalence 0.0675)
Brier score: 0.0542 (constant training rate 0.0629)
Root split: RevolvingUtilizationOfUnsecuredLines; split columns: ['RevolvingUtilizationOfUnsecuredLines', 'NumberOfTime60-89DaysPastDueNotWorse', 'NumberOfTime30-59DaysPastDueNotWorse', 'RevolvingUtilizationOfUnsecuredLines', 'NumberOfTimes90DaysLate', 'RevolvingUtilizationOfUnsecuredLines']
Training missing: MonthlyIncome 1578, NumberOfDependents 205
```

**What to read in the output:** check the validation-chosen threshold, the confusion matrix at that cutoff, average precision against the test prevalence baseline, and Brier score against the constant training-rate baseline. Missing values in `MonthlyIncome` and `NumberOfDependents` stay intact and are routed natively by the tree.

The costs are illustrative. A missed event costs five units and a false alert costs one. A threshold above 1 represents no alerts. The [full script](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_tree_studies.py) also compares probability error with the training event rate.

```bash
uv run python examples/guides/real_tree_studies.py credit
```

![Credit distress test precision–recall and probability calibration](../assets/guides/real-credit.svg)

**Next:** read the test confusion matrix from step 2 at the validation threshold of 0.10, and compare the tree's average precision and Brier score with the reference values.

## 3. Read the result

The validation threshold was **0.10**. It flagged 200 of 2,000 test rows. Of the 135 observed distress events, 62 were flagged and 73 were missed. The remaining 138 alerts were false positives.

| Test metric | Tree | Reference |
|---|---:|---:|
| Average precision | 0.2647 | 0.0675 event prevalence |
| Brier score | 0.0542 | 0.0629 constant training rate |

The root uses revolving utilization. A later split uses the count of payments 60 to 89 days past due. The training sample contains 1,578 missing income values and 205 missing dependent counts.

Average precision measures how well the scores rank the positive cases. Compare it with test prevalence as a reference. Brier score measures squared probability error. Compare it with the constant training-rate model. The probability plot is a diagnostic. Review bin counts and treat sparsely populated bins with care.

**Next:** review the splits and leaf support behind these alerts, because the metrics in step 3 come from one random historical split.

## 4. Review the model before acting

Use `tree.splits()` to see the original feature names and `tree.leaves()` to check support. Evaluate calibration, decision cost and review volume on realistic future records. This random historical split demonstrates a workflow. An underwriting decision needs time-based validation, group analysis, documented data provenance and governance.

## Class labels, `summary()` and `report()`

`ModelTree` accepts string, boolean and integer class labels directly. Pass
`task="classification"` for integer labels. `classes_` preserves the label
type, and `summary()` / `report()` expose per-leaf models alongside the
four-section model report.

<!-- run -->
```python
import random
from mltreelib import ModelTree

rng = random.Random(42)
x = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(60)]
y = ["high" if r[0] + 0.5 * r[1] > 0 else "low" for r in x]

tree = ModelTree(
    gain="gini", leaf="linear", family="binomial",
    max_depth=2, min_rows=15, prune="none",
)
tree.fit(x, y, col_names=["f0", "f1", "f2"])
print("Classes:", tree.classes_)
print("Sample predictions:", tree.predict(x[:4], kind="class"))
print(tree.report())
```

<!-- output -->
```text
Classes: ['high', 'low']
Sample predictions: ['low', 'high', 'high', 'high']
==============================================================================
Model Report: ModelTree Report
==============================================================================
1. OBJECTIVE
------------------------------------------------------------------------------
  Target Goal:       Gini split + Linear Binomial leaf
  Direction:         minimize
  Final Loss/Value:  11.617876 deviance

2. LEARNER
------------------------------------------------------------------------------
  Family:            ModelTree
  Method:            ModelTree(leaf=Linear, family=Binomial)
  Representation:    Decision tree with parametric or nonparametric leaves
  Nominal Complexity: 3
  Structure:
    - active_features: 3
    - max_depth: 2
    - n_leaves: 3
    - n_nodes: 5
  Capabilities:      predict, summary, leaf_summary, extract_rules, to_json

3. CONTROLLER
------------------------------------------------------------------------------
  Selected Kind:     Auto
  Random Seed:       42
  Missing Policy:    native_routing
  Fallback Reason:   1 of 3 leaves predict their mean instead of a linear model: 1 have one target value (leaves 2)
  Knobs:
    - alpha: 0
    - bonferroni: false
    - cat_order: FrequencyDesc
    - cat_search: Cumulative
    - cp_alpha: 5
    - ebm_fast: false
    - extratrees: false
    - family: Binomial
    - gain: Gini
    - honesty: false
    - imbalance_penalty: 0
    - l1: 0
    - l2: 0.5
    - leaf: Linear
    - leaf_cols: All
    - leaf_encoding: contrast
    - leaf_na_policy: DropFallback
    - leaf_solver: Auto
    - max_bins: 256
    - max_depth: 2
    - maxsurrogate: 0
    - min_bin_rows: 1
    - min_gain: 0.000000001
    - min_rows: 15
    - minprob: 0.02
    - non_negative: false
    - non_negative_intercept: false
    - prune: None
    - retained_split_paths: raw
    - shrinkage: 0
    - split_alpha: 0.05
    - split_eval: Fast
    - split_eval_eligible: raw
    - split_precision: 0.001
    - split_test: None

4. DIAGNOSTICS
------------------------------------------------------------------------------
  Stop Reason:       Tree growth and leaf fitting completed
  Quality Metrics:
    - n_leaves            : 3.000000
    - n_nodes             : 5.000000
    - n_train_rows        : 60.000000
  Warnings:
    [WARNING] Leaf 2 constant: every training row has the same target value

==============================================================================
```

Pass `prune="none"` here. With the default cost-complexity pruning (`prune="cp"`, shown as `Cp` in the report), this small, cleanly separable demo can collapse to a single leaf, which makes the report uninformative. The report separates two things: the split criterion (`gain="gini"` scores candidate splits) and the reported "Final Loss/Value", which is the deviance of the fitted binomial leaves, so the two numbers measure different objectives. `n_nodes` counts every node, internal and leaf, while `n_leaves` counts only the terminal ones; here 3 leaves in 5 nodes (a full depth-2 tree would have 4 leaves in 7 nodes).

## Next

Read the [credit article](../blog/why-credit-scoring-needs-glass-box-trees.md) for a deeper walkthrough of explanation and threshold choice. Use the [evaluation guide](evaluation.md) for the differences between probability, ranking and decision metrics.

## Choosing a leaf

!!! warning "Leaf status"
    The ordinal, LDA, RDA and naive Bayes leaves are experimental. Experimental: not yet fully validated against a reference implementation. Check the results before you rely on them.

A constant leaf reports the class share. A linear binomial leaf fits a logistic regression. The [classifier leaves](../reference/model.md#classifier-leaves) add linear and quadratic discriminant analysis, naive Bayes and ordinal regression. Which one wins depends on the data, so compare them on held-out rows. This block uses the `churn` dataset and five random 70/30 splits.

<!-- run -->
```python
import math
import random

from mltreelib import ModelTree, load_dataset

data = load_dataset("churn")
cols = data["columns"]
target = "CustomerChurned"
names = [c for c in cols if c != target]
x = [list(row) for row in zip(*(cols[c] for c in names))]
y = [int(v == "Yes") for v in cols[target]]
dtypes = [data["dtypes"][c] for c in names]

print(f"{'leaf':<14} {'depth':>5} {'log loss':>9} {'accuracy':>9}")
for leaf in ["prob", "linear", "ordinal_logit", "lda", "rda", "naive_bayes"]:
    for depth in (0, 2):
        loss = hits = count = 0
        for seed in range(5):
            order = list(range(len(y)))
            random.Random(seed).shuffle(order)
            train, test = order[:3500], order[3500:]
            tree = ModelTree(task="classification", leaf=leaf, max_depth=depth)
            tree.fit([x[i] for i in train], [y[i] for i in train], dtypes=dtypes)
            for i, p in zip(test, tree.predict_proba([x[i] for i in test])):
                loss -= math.log(max(p if y[i] else 1 - p, 1e-15))
                hits += (p >= 0.5) == y[i]
                count += 1
        print(f"{leaf:<14} {depth:>5} {loss / count:>9.4f} {hits / count:>9.4f}")
```

<!-- output -->
```text
leaf           depth  log loss  accuracy
prob               0    0.4063    0.8593
prob               2    0.3165    0.8799
linear             0    0.3135    0.8676
linear             2    0.2263    0.9189
ordinal_logit      0    0.3429    0.8657
ordinal_logit      2    0.2541    0.9205
lda                0    0.3445    0.8624
lda                2    0.2579    0.9167
rda                0    0.3196    0.8737
rda                2    0.2537    0.9184
naive_bayes        0    0.3000    0.8891
naive_bayes        2    0.2610    0.9211
```

On these splits the linear leaf has the lowest log loss at depth 2. The classifier leaves follow, and the constant leaf is last. With no splits (depth 0), naive Bayes has the lowest log loss. The comparison is not like for like: the linear leaf encodes the 4 categorical columns as contrasts, naive Bayes reads them as categories, and the other classifier leaves skip them.
