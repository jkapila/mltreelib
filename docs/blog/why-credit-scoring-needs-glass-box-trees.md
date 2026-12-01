---
title: "Why Credit Scoring Needs Glass-Box Trees: Asymmetric Cost Minimization and Monotonic Rules"
description: "Build an auditable credit review policy under a 5:1 error-cost assumption. Compare tree rules, scorecard diagnostics and validation-selected thresholds without leaking test outcomes."
keywords:
  - credit scoring decision tree
  - glass box credit model
  - asymmetric misclassification cost
  - monotone decision trees
  - adverse action notice machine learning
  - Give Me Some Credit benchmark
  - credit risk probability calibration
date: "2026-11-16"
updated: "2026-11-29"
version: "0.4.20"
---

# Why Credit Scoring Needs Glass-Box Trees: Asymmetric Cost Minimization and Monotonic Rules

A borrower crosses a utilization threshold and moves into a higher-risk cohort. The underwriter can inspect that boundary, but still needs to decide whether it justifies a review.

That distinction matters. A probability estimates distress. A review policy combines that estimate with the costs of missed distress and unnecessary checks. Neither automatically supplies a compliant denial reason.

Here, a shallow tree learns risk cohorts, then a validation set selects the review cutoff under an illustrative **5:1 error-cost ratio**. The reported multi-seed tree result improves on a constant-risk baseline, while logistic regression and boosting remain stronger comparators. The business question is whether a small, inspectable rule set earns its accuracy trade-off.

The source script for the recorded benchmark lives at [`examples/guides/credit_scoring.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/credit_scoring.py):

The historical script still imports an external baseline that violates the repository's current dependency rule. Its baseline needs migration before that benchmark becomes a supported reproduction path. The runnable package-native snippets below provide the current evidence.

---

## 1. The Asymmetric Economics of Credit Underwriting

Credit defaults are rare and expensive. In consumer credit, approving a borrower who defaults within 24 months creates severe write-offs, while sending a solvent borrower to manual secondary review creates a modest operational handling cost.

```mermaid
flowchart LR
    A["Borrower records"] --> B["Training: learn risk cohorts"]
    A --> C["Validation: choose review cutoff"]
    A --> D["Test: untouched until policy is fixed"]
    B --> C
    C --> E["Freeze tree and cutoff"]
    E --> D
    D --> F["Report missed distress, false alerts and queue size"]
```

Let $y_i \in \{0, 1\}$ represent two-year financial distress, and $\hat{p}_i$ represent its estimated probability. Calibration means that predicted probabilities agree with observed event rates on new borrowers; it needs checking. An applicant enters the review queue if $\hat{p}_i \ge \tau$.

Under an illustrative **5:1 cost matrix**:
- **Cost of False Negative ($C_{\text{FN}} = \$5$)**: A distressed borrower is approved without review, resulting in loan default and capital charge-offs.
- **Cost of False Positive ($C_{\text{FP}} = \$1$)**: A solvent borrower is flagged, requiring underwriter document verification.
- **Cost of True Positive / True Negative ($C_{\text{TP}} = C_{\text{TN}} = \$0$)**: Correct automated routing.

These are loss units written as dollars for comparison, not measured loan losses. The formula charges for false reviews, not every reviewed application. A production budget must also include successful reviews, loan exposure, recoveries and reviewer capacity. Flagging a borrower is a triage decision, not evidence that review prevents default.

The theoretical optimal Bayes decision cutoff satisfies:

$$\tau^* = \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}} = \frac{1}{5 + 1} \approx 0.1667$$

Standard classifiers default to $\tau = 0.50$, missing the vast majority of high-risk applicants in imbalanced portfolios. In practice, because empirical score distributions have discrete probability masses at terminal leaves, the threshold $\tau^*$ is chosen empirically over a validation split $\mathcal{D}_{\text{val}}$:

$$\tau^* = \arg\min_{\tau \in (0, 1)} \frac{1}{|\mathcal{D}_{\text{val}}|} \sum_{i \in \mathcal{D}_{\text{val}}} \left[ 5 \cdot \mathbb{I}(y_i = 1, \hat{p}_i < \tau) + 1 \cdot \mathbb{I}(y_i = 0, \hat{p}_i \ge \tau) \right]$$

---

## 2. Dataset and Native Missing-Value Handling

We evaluate on the full 150,000 labeled borrower records from [Give Me Some Credit (OpenML 46929)](https://www.openml.org/d/46929).
- **Target**: `FinancialDistressNextTwoYears` (10,026 positive events, 6.68% prevalence).
- **Predictors**: 10 financial attributes including revolving credit line utilization, borrower age, delinquency frequency across aging buckets (30–59 days, 60–89 days, 90+ days past due), debt ratio, monthly income, and dependent count.
- **Missing Data**: 29,731 applicants (19.82%) have unrecorded monthly income, and 3,924 applicants (2.62%) have missing dependent counts.

`mltreelib.ModelTree` learns a direction for missing values at each split. It does not require filling missing income with a median. This example uses that learned direction, not an auxiliary surrogate model. Missing income can reflect a collection process rather than financial distress, so its meaning needs checking before deployment.

The split happens **before fitting**. Only the training applicants teach the tree; validation and test applicants stay outside the fit.

<!-- run -->
```python
import pandas as pd
from mltreelib import ModelTree, dataset_path
from mltreelib.data import Dataset

df = pd.read_parquet(dataset_path("GiveMeSomeCredit"))
target = "FinancialDistressNextTwoYears"
cols = df.to_dict("list")
cols[target] = [1 if v == "Yes" else 0 for v in cols[target]]
ds = Dataset(cols, target=target)
train, validation, test = ds.split(val_size=25000, test_size=25000, seed=42)

# Define domain monotonicity:
# Utilization (+1), Age (-1), 30-59 DPD (+1), DebtRatio (+1), Income (-1),
# OpenLines (0), 90 DPD (+1), RealEstate (0), 60-89 DPD (+1), Dependents (0)
monotone_vec = [1, -1, 1, 1, -1, 0, 1, 0, 1, 0]

tree = ModelTree(
    leaf="mean",
    leaf_family="binomial",
    gain="deviance",
    max_depth=3,
    min_rows=100,
    prune="none",
    monotone=monotone_vec,
)
tree.fit(train)
```

---

## 3. White-Box Rule Extraction

The depth limit allows up to eight risk cohorts. The following rules describe the **training** population, not held-out outcomes. Read each leaf's support alongside its distress estimate: a small cohort needs more caution than a large one.

<!-- run -->
```python
rules = tree.extract_rules()
for r in rules.rules:
    print(f"Leaf {r.leaf_id} (n={r.cover}): IF {' AND '.join(r.conditions)} -> P(Distress) = {r.prediction:.4f}")
```

<!-- output -->
```text
Leaf 0 (n=63832): IF RevolvingUtilizationOfUnsecuredLines <= 0.5000 AND NumberOfTime30-59DaysPastDueNotWorse <= 0.0000 AND NumberOfTimes90DaysLate <= 0.0000 -> P(Distress) = 0.0163
Leaf 2 (n=17547): IF RevolvingUtilizationOfUnsecuredLines > 0.5000 AND NumberOfTime30-59DaysPastDueNotWorse <= 0.0000 AND NumberOfTimes90DaysLate <= 0.0000 -> P(Distress) = 0.0816
Leaf 1 (n=7341): IF RevolvingUtilizationOfUnsecuredLines <= 0.5000 AND NumberOfTime30-59DaysPastDueNotWorse > 0.0000 AND NumberOfTimes90DaysLate <= 0.0000 -> P(Distress) = 0.0800
Leaf 3 (n=5781): IF RevolvingUtilizationOfUnsecuredLines > 0.5000 AND NumberOfTime30-59DaysPastDueNotWorse > 0.0000 AND NumberOfTimes90DaysLate <= 0.0000 -> P(Distress) = 0.2235
Leaf 5 (n=2358): IF RevolvingUtilizationOfUnsecuredLines > 0.5120 AND NumberOfTimes90DaysLate > 0.0000 AND NumberOfTimes90DaysLate <= 1.0000 -> P(Distress) = 0.4054
Leaf 4 (n=1094): IF RevolvingUtilizationOfUnsecuredLines <= 0.5120 AND NumberOfTimes90DaysLate > 0.0000 AND NumberOfTimes90DaysLate <= 1.0000 -> P(Distress) = 0.2002
Leaf 6 (n=1057): IF NumberOfTimes90DaysLate > 1.0000 AND NumberOfTime60-89DaysPastDueNotWorse <= 0.0000 -> P(Distress) = 0.4910
Leaf 7 (n=990): IF NumberOfTimes90DaysLate > 1.0000 AND NumberOfTime60-89DaysPastDueNotWorse > 0.0000 -> P(Distress) = 0.6253
```

![Archived credit tree illustration with named splits and leaf probabilities](../assets/credit_scoring_tree.svg)

The figure is an earlier structural illustration from the standalone study. Its leaf counts and thresholds are not the output of the runnable snippet above. Use the generated rule table for the current fit.

### What an underwriter can learn from a path

A utilization split asks a different question from a delinquency split. Utilization describes current credit pressure; delinquency records past payment behavior. A tree can combine them, so the same utilization can imply different risk within different delinquency cohorts. That interaction is the reason to inspect the whole path rather than turn one threshold into a universal lending rule.

A leaf probability is a cohort average. It does not prove why one borrower will default. Nor does the absence of age or income from a particular path prove that those fields lack predictive value elsewhere.

### Where a scorecard still helps: WOE and information value

A traditional scorecard groups each variable into bands, assigns each band evidence about distress, and combines those contributions in a fitted model. The tree groups borrowers jointly across variables instead. Both approaches need support counts, stable definitions and an honest evaluation split.

**Weight of evidence (WOE)** compares a band's share of distress events with its share of non-events. Here the convention is `log(event share / non-event share)`: positive WOE means the band contains relatively more distress. Some scorecard implementations reverse that sign, so copying coefficients across conventions is unsafe.

**Information value (IV)** adds the bands' separation contributions for one feature. It is a training diagnostic, not a measure of causal importance or held-out model quality. Correlated delinquency variables can each show strong IV without adding independent information to a model. A suspiciously high value also deserves a leakage check.

This diagnostic uses training rows only. `iv_bins` reports monthly income bands and a separate missing bin; it does not fill income values or change `train`.

<!-- run -->
```python
from mltreelib.data import iv_bins

income = iv_bins(train.columns["MonthlyIncome"], train.y, n_bins=5)
print("Monthly income: training-only diagnostic")
print("Band | Applicants | Distress rate | WOE")
for band in income["bins"]:
    print(f"({band['lo']:.0f}, {band['hi']:.0f}] | {band['n']} | {band['event_rate']:.4f} | {band['woe']:.4f}")
missing = income["missing_bin"]
print(f"Missing income | {missing['n']} | {missing['event_rate']:.4f} | {missing['woe']:.4f}")
print(f"Income IV, including missing: {income['iv']:.4f}")
```

<!-- output -->
```text
Monthly income: training-only diagnostic
Band | Applicants | Distress rate | WOE
(-inf, 3000] | 16767 | 0.0914 | 0.3428
(3000, 4533] | 15360 | 0.0863 | 0.2806
(4533, 6300] | 16120 | 0.0692 | 0.0404
(6300, 9095] | 16000 | 0.0534 | -0.2342
(9095, inf] | 16062 | 0.0443 | -0.4320
Missing income | 19691 | 0.0570 | -0.1664
Income IV, including missing: 0.0748
```

Look for populated bands with different distress rates, then inspect the missing group separately. Smoothing keeps WOE finite when a cell has no events. A monotone trend can be requested for domain review, but it does not establish fairness or make a variable safe to use.

```mermaid
flowchart LR
    A["Training income and distress labels"] --> B["Observed-income bands"]
    A --> C["Separate missing-income group"]
    B --> D["Counts, event rates and WOE"]
    C --> D
    D --> E["Review support and leakage"]
    E --> F["Freeze approved bands before later evaluation"]
```

The diagram shows a scorecard preparation step, not a fitted points-based scorecard. This article does not convert WOE into points or compare a WOE model against the tree. The logistic benchmark below uses clipped, standardized inputs instead.

---

## 4. Empirical Diagnostics: Thresholds and Calibration

On a single held-out evaluation split (100k train, 25k validation, 25k test; Seed 42), we evaluate the trade-off between review capacity and misclassification loss.

<!-- run -->
```python
def evaluate_cost(y_true, y_prob, threshold, c_fp=1.0, c_fn=5.0):
    fn = sum(1 for yt, yp in zip(y_true, y_prob) if yt == 1 and yp < threshold)
    fp = sum(1 for yt, yp in zip(y_true, y_prob) if yt == 0 and yp >= threshold)
    return (c_fp * fp + c_fn * fn) / len(y_true)

# Split 150k borrowers: 100k train, 25k validation, 25k test (Seed 42)
X_val, y_val = validation.x, validation.y
X_te, y_te = test.x, test.y
p_val = tree.predict_proba(X_val)
p_te = tree.predict_proba(X_te)

# Evaluate threshold sweep
cutoff_candidates = [0.02, 0.05, 0.08, 0.09, 0.10, 0.12, 0.15, 0.167, 0.20, 0.25, 0.30, 0.40]
best_cutoff = min(cutoff_candidates, key=lambda c: evaluate_cost(y_val, p_val, c))
test_cost = evaluate_cost(y_te, p_te, best_cutoff)
print(f"Optimal validation cutoff: {best_cutoff:.3f} | Test expected cost: ${test_cost:.4f} / applicant")
```

<!-- output -->
```text
Optimal validation cutoff: 0.090 | Test expected cost: $0.2233 / applicant
```

The printed test cost comes from applicants that did not teach the tree or select its cutoff. It is an **error-cost estimate**, not an observed change in loan profitability. The grid is deliberately explicit: the best candidate is not necessarily the exact optimum over every possible cutoff.

![Archived misclassification cost, queue volume, and probability calibration](../assets/credit_scoring_calibration_queue.png)

This diagnostic figure belongs to the earlier standalone study, with its own tree settings and cutoff grid. Its cost curve and queue curve show why a lower cutoff can capture more distress while consuming more review capacity. The calibration panel is a visual check, not proof that recalibration is unnecessary. Its plotted x-coordinates use band midpoints rather than each band's actual mean prediction, so do not read it as a precise calibration estimate.

For an operating decision, report the queue size next to the loss. If a cheaper threshold overwhelms reviewers, the nominal loss improvement is not deliverable. Choose capacity and cost assumptions on validation data, then evaluate the fixed policy once on test data.

---

## 5. Multi-Seed Rigorous Benchmark (20 Seeds)

The following recorded study evaluates sensitivity to 20 seeded splits. These splits reuse borrowers, so they are not independent replications of lending performance. Each seed draws a partition of 100,000 training, 25,000 validation, and 25,000 test applicants.

We compare five distinct architectures:
1. **Constant Rate Baseline**: Predicts training prevalence rate $\bar{y}_{\text{train}} \approx 0.0668$. Under the 5:1 loss and optimal Bayes threshold $\tau^* = 0.1667$, no applicants are flagged ($\text{Queue} = 0\%$), incurring full default losses ($0.3349 / applicant).
2. **Standardized Clipped Logistic Regression**: A linear logistic comparator with median imputation for missing values, 1st/99th percentile clipping on ratio outliers, and standard scaling.
3. **Unconstrained Glass-Box Tree (Depth 4)**: Pure piecewise-constant decision tree with up to 16 terminal leaves and deviance split gains.
4. **Monotone Glass-Box Tree (Depth 4)**: Enforces domain-specified directional constraints (`monotone=[1, -1, 1, 1, -1, 0, 1, 0, 1, 0]`) to ensure risk never decreases when debt or delinquencies rise.
5. **LightGBM GBDT (50 Trees, Depth 4)**: Unconstrained gradient-boosted decision tree ensemble for comparison.

### Recorded benchmark results across 20 seeds ($N_{\text{test}} = 25,000$):

| Architecture | Expected Cost ($ / app) | Review Queue (%) | Brier Score | AUROC | Avg Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Constant Rate Baseline** | $0.3349 ± $0.0083 | 0.0% ± 0.0% | 0.0625 ± 0.0014 | 0.5000 ± 0.0000 | 0.0670 ± 0.0017 |
| **Standardized Clipped Logistic** | $0.2241 ± $0.0051 | 9.0% ± 0.9% | 0.0507 ± 0.0010 | 0.8524 ± 0.0053 | 0.3773 ± 0.0138 |
| **Unconstrained Tree (Depth 4)** | $0.2255 ± $0.0051 | 12.4% ± 0.4% | 0.0509 ± 0.0010 | 0.8370 ± 0.0052 | 0.3317 ± 0.0120 |
| **Monotone Glass-Box Tree (Depth 4)** | $0.2255 ± $0.0051 | 12.4% ± 0.4% | 0.0509 ± 0.0010 | 0.8370 ± 0.0052 | 0.3318 ± 0.0121 |
| **LightGBM GBDT (50 Trees)** | **$0.2155 ± $0.0049** | **10.5% ± 0.5%** | **0.0493 ± 0.0010** | **0.8636 ± 0.0048** | **0.3999 ± 0.0128** |

The reported ± values are standard deviations across seeds, not confidence intervals. This table is retained from the earlier study; the snippets above do not rerun its external comparators.

### Head-to-head interpretation:
- **Same-Depth Monotone vs Unconstrained (Depth 4)**: Comparing the monotone tree against the unconstrained tree at the *same* depth across all 20 seeds reveals **0 wins, 20 ties, and 0 losses** on expected cost ($0.000000 difference) and an AUROC difference of $+0.000000 ± 0.000001$ ($t=1.00, p=0.33$). These runs produce virtually identical partitions. That is evidence about this comparison, not proof that utilization and delinquency always increase risk in every population. Prior claims of cost advantages attributed to monotonicity were actually driven by comparing depth 4 against depth 3.
- **Glass-Box Tree vs Linear Scorecard**: The 16-leaf glass-box tree ($0.2255) is competitive with standardized logistic regression ($0.2241), trading a slight cost difference of $0.0014 / applicant for native non-linear interaction rules and zero reliance on offline median imputation or percentile clipping pipelines.
- **Glass-Box Tree vs Gradient Boosting (GBDT)**: The LightGBM ensemble achieves lower cost ($0.2155 vs $0.2255) and higher ranking power (AUROC 0.8636 vs 0.8370). The shallow glass-box tree deliberately accepts this 0.0266 AUROC performance gap in exchange for 16 exact, inspectable IF-THEN rules and a short path to inspect. A compliant adverse-action explanation still needs review and reason mapping.

---

## 6. Regulatory and Operational Limitations

While shallow model trees offer transparent credit decisions, real-world deployment requires addressing specific compliance boundaries:

1. **Adverse Action Reason Codes (FCRA / ECOA)**:
   A tree path gives an inspectable decision boundary. It does not by itself establish the legally sufficient principal reasons for a denial. Map model explanations to the lender's actual decision process and review the notice requirements for the relevant jurisdiction before using them in adverse-action communications.
2. **Reject Inference and Survivor Selection Bias**:
   The Give Me Some Credit dataset consists of historical loan performance records. Rejected loan applicants whose repayment performance was unobserved are not tracked in the dataset. Fitting models on observed loan accounts can create survivor bias, which credit risk teams mitigate in production using parceling or reject inference adjustments.
3. **Macroeconomic Shocks and Threshold Drift**:
   A decision tree's leaf probabilities reflect empirical rates observed during the training window. Under macroeconomic contractions (e.g., benchmark rate hikes), portfolio default prevalence shifts upward without individual applicant behavior changing. Credit risk teams must dynamically recalculate the operational cutoff $\tau^*$ on rolling validation windows rather than fixing static probability thresholds.

---

## Reproduce the package-native examples

The marked snippets on this page load the dataset, split before fitting, print the fitted rules, inspect income WOE/IV, and evaluate the validation-selected cutoff. They do not rerun the archived multi-seed comparison.

The [historical comparator script](https://github.com/jkapila/mltreelib/blob/main/examples/guides/credit_scoring.py) records the original comparison design and figure generation. It is not a dependency-free reproduction path: its external baseline requires migration before the benchmark becomes supported under the current repository rules. A fresh supported run is needed before claiming exact reproduction on a later package version.
