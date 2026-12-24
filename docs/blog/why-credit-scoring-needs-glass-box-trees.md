---
title: "Why Credit Scoring Needs Glass-Box Trees: Asymmetric Cost Minimization and Monotonic Rules"
description: "Explainable AI for a credit scoring model: a logistic scorecard stump versus readable glass-box trees under a 5:1 error cost, over 20 seeds, no imputation."
keywords:
  - credit scoring decision tree
  - glass box credit model
  - asymmetric misclassification cost
  - monotone decision trees
  - adverse action notice machine learning
  - Give Me Some Credit benchmark
  - credit risk probability calibration
date: "2026-11-16"
updated: "2026-12-24"
version: "0.4.22"
---

# How Do You Build a Credit Scoring Model Underwriters Can Read? Glass-Box Trees Under a 5:1 Error Cost

A borrower crosses a utilization threshold and moves into a higher-risk cohort. The underwriter can inspect that boundary, but still needs to decide whether it justifies a review.

That distinction matters. A probability estimates distress. A review policy combines that estimate with the costs of missed distress and unnecessary checks. Neither automatically supplies a compliant denial reason.

Here the comparison for a credit scoring model stays inside one model family. The baseline is a **stump**: a depth-0 `ModelTree` with a logistic leaf, which is a single logistic regression, the classic scorecard. The challengers are trees of the same binomial family, with probability leaves or with a logistic scorecard inside each segment. A validation set selects the review cutoff under an illustrative **5:1 error-cost ratio**, and 20 seeded splits show what the tree buys you. The stump is the scorecard. The tree adds readable segments. Whether that earns its place is a question the numbers answer, and they don't all point the same way.

The script that produced every benchmark number lives at [`examples/guides/credit_scoring.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/credit_scoring.py). It uses no scikit-learn and imputes nothing; the command to run it is at the end of this page.

---

## What are the asymmetric economics of credit underwriting?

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

## How does the model handle missing values natively?

We evaluate on the full 150,000 labeled borrower records from [Give Me Some Credit (OpenML 46929)](https://www.openml.org/d/46929).
- **Target**: `FinancialDistressNextTwoYears` (10,026 positive events, 6.68% prevalence).
- **Predictors**: 10 financial attributes including revolving credit line utilization, borrower age, delinquency frequency across aging buckets (30–59 days, 60–89 days, 90+ days past due), debt ratio, monthly income, and dependent count.
- **Missing Data**: 29,731 applicants (19.82%) have unrecorded monthly income, and 3,924 applicants (2.62%) have missing dependent counts.

`mltreelib.ModelTree` learns a direction for missing values at each split. It does not require filling missing income with a median. This example uses that learned direction, not an auxiliary surrogate model. Missing income can reflect a collection process rather than financial distress, so its meaning needs checking before deployment.

The split happens **before fitting**. Only the training applicants teach the model; validation and test applicants stay outside the fit. The scorecard in the next section handles the same gaps differently: with a missing-value indicator term, not a routing direction.

??? example "Code: load the data and fit the monotone tree"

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

## What rules can an underwriter read from the tree?

This is explainable AI in its plainest form: every applicant lands in exactly one cohort, and the cohort is described by a short IF-THEN rule. The depth limit allows up to eight risk cohorts. The following rules describe the **training** population, not held-out outcomes. Read each leaf's support alongside its distress estimate: a small cohort needs more caution than a large one.

??? example "Code: extract the rules"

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

![Credit tree with named splits and leaf probabilities](../assets/credit_scoring_tree.svg)

The figure is drawn by the benchmark script from the same seed-42 split and the same monotone depth-3 settings as the snippet above, so its leaf counts and thresholds match the rule table.

### What an underwriter can learn from a path

A utilization split asks a different question from a delinquency split. Utilization describes current credit pressure; delinquency records past payment behavior. A tree can combine them, so the same utilization can imply different risk within different delinquency cohorts. That interaction is the reason to inspect the whole path rather than turn one threshold into a universal lending rule.

A leaf probability is a cohort average. It does not prove why one borrower will default. Nor does the absence of age or income from a particular path prove that those fields lack predictive value elsewhere.

### The stump: the same family as a scorecard

Before asking what a tree adds, fit what it replaces. Set `max_depth=0` and the tree has one leaf. Give that leaf a binomial `linear` model and you have a logistic regression, a scorecard whose coefficients can be read, audited and signed off. Missing values are not imputed. With `leaf_na_policy="indicator"` each feature gets a missing-value indicator term, and the model learns how much the gap itself moves the odds, as classic scorecards do with a "missing" band.

The logistic leaf needs conditioned inputs, because debt ratio reaches 329,664 and utilization reaches 50,708. The snippet clips each column at the training 1st and 99th percentiles and standardizes it. `NaN` passes straight through both steps, so a missing income stays missing.

??? example "Code: logistic scorecard summary"

    <!-- run -->
    ```python
    import numpy as np

    X_tr = np.array(train.x, dtype=float)
    lo, hi = np.nanpercentile(X_tr, [1, 99], axis=0)
    clipped = np.clip(X_tr, lo, hi)
    mu, sd = np.nanmean(clipped, axis=0), np.nanstd(clipped, axis=0)

    stump = ModelTree(max_depth=0, leaf="linear", leaf_family="binomial", leaf_na_policy="indicator")
    stump.fit(((clipped - mu) / sd).tolist(), train.y, col_names=train.names)
    text = stump.summary()
    print(text[text.index("Binomial Linear"):])
    ```

<!-- output -->
```text
Binomial Linear leaf model (link=logit, response_scale=probability P(Y=1|X), n=100000)

                       Estimate
(Intercept)             -3.3222
RevolvingUtilizationOfUnsecuredLines       0.7173
age                     -0.2359
NumberOfTime30-59DaysPastDueNotWorse       0.2821
DebtRatio               -0.1280
MonthlyIncome           -0.2013
NumberOfOpenCreditLinesAndLoans       0.2174
NumberOfTimes90DaysLate       0.3144
NumberRealEstateLoansOrLines       0.1053
NumberOfTime60-89DaysPastDueNotWorse       0.1875
NumberOfDependents       0.0569
is_na(RevolvingUtilizationOfUnsecuredLines)       0.0000
is_na(age)              -0.0000
is_na(NumberOfTime30-59DaysPastDueNotWorse)      -0.0000
is_na(DebtRatio)         0.0000
is_na(MonthlyIncome)       0.2963
is_na(NumberOfOpenCreditLinesAndLoans)      -0.0000
is_na(NumberOfTimes90DaysLate)       0.0000
is_na(NumberRealEstateLoansOrLines)      -0.0000
is_na(NumberOfTime60-89DaysPastDueNotWorse)      -0.0000
is_na(NumberOfDependents)      -0.2203

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================
Solver: converged=true iterations=37 final_objective_gap=5.847341526533e-6 stop_reason=tolerance
```

The table is the explainable scorecard: one coefficient per feature, in log-odds per standard deviation. Higher utilization and more past-due events raise risk; age and income lower it. The negative debt-ratio sign is not what a credit officer expects, and a signal worth a review: debt ratio is heavily skewed and correlated with income, and a coefficient read alone can mislead. The `is_na(MonthlyIncome)` term says that, given everything else, an applicant with no recorded income sits higher in log-odds than the observed-income baseline, and `is_na(NumberOfDependents)` sits lower. Those are associations with the way the data was collected, not facts about borrowers. The zero rows are indicator terms for columns with no missing values.

One gap, stated plainly: this summary prints estimates but not standard errors or p-values. The summary reports inference only for fits without missing-value indicator terms, and the default fit carries a small ridge penalty too. If your review process needs coefficient p-values today, fit the same model in a statistics package and compare coefficients. The stump here is a fair scorecard comparator, not yet a full audit table.

### Where a scorecard still helps: WOE and information value

A traditional scorecard groups each variable into bands, assigns each band evidence about distress, and combines those contributions in a fitted model. The tree groups borrowers jointly across variables instead. Both approaches need support counts, stable definitions and an honest evaluation split.

**Weight of evidence (WOE)** compares a band's share of distress events with its share of non-events. Here the convention is `log(event share / non-event share)`: positive WOE means the band contains relatively more distress. Some scorecard implementations reverse that sign, so copying coefficients across conventions is unsafe.

**Information value (IV)** adds the bands' separation contributions for one feature. It is a training diagnostic, not a measure of causal importance or held-out model quality. Correlated delinquency variables can each show strong IV without adding independent information to a model. A suspiciously high value also deserves a leakage check.

This diagnostic uses training rows only. `iv_bins` reports monthly income bands and a separate missing bin; it does not fill income values or change `train`.

??? example "Code: monthly income bands and WOE"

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

The diagram shows a scorecard preparation step, not a fitted points-based scorecard. This article does not convert WOE into points. The stump above uses clipped, standardized inputs and indicator terms instead.

---

## Are the thresholds and calibration sound?

On a single held-out evaluation split (100k train, 25k validation, 25k test; Seed 42), we evaluate the trade-off between review capacity and misclassification loss.

??? example "Code: validation cutoff and test cost"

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

![Misclassification cost, queue volume, and probability calibration](../assets/credit_scoring_calibration_queue.png)

The benchmark script draws this figure from the seed-42 monotone depth-3 tree, with a 40-point cutoff grid between 0.01 and 0.40. Its cost curve and queue curve show why a lower cutoff can capture more distress while consuming more review capacity. The calibration panel is a visual check, not proof that recalibration is unnecessary. Its plotted x-coordinates use band midpoints rather than each band's actual mean prediction, so do not read it as a precise calibration estimate.

For an operating decision, report the queue size next to the loss. If a cheaper threshold overwhelms reviewers, the nominal loss improvement is not deliverable. Choose capacity and cost assumptions on validation data, then evaluate the fixed policy once on test data.

---

## What does a 20-seed benchmark show?

The benchmark evaluates sensitivity to 20 seeded splits. These splits reuse borrowers, so they are not independent replications of lending performance. Each seed draws a partition of 100,000 training, 25,000 validation, and 25,000 test applicants, fits every model on the training rows, picks its own review cutoff on validation, and scores the test rows once.

All the mltreelib models share the binomial family, so the comparison isolates one thing: what a tree adds to a logistic scorecard.
1. **Constant Rate Baseline**: Predicts the training prevalence. Under the 5:1 loss and Bayes cutoff $\tau^* = 0.1667$ nobody is flagged, so every missed distress is paid for.
2. **Stump Scorecard (depth 0)**: `ModelTree(max_depth=0, leaf="linear", leaf_family="binomial", leaf_na_policy="indicator")`. One logistic regression on clipped, standardized inputs with missing-value indicator terms.
3. **Tree, probability leaves (depth 4)**: Up to 16 segments, each predicting its training distress rate. Missing values follow the learned routing direction. No imputation.
4. **Monotone Tree, probability leaves (depth 4)**: The same tree with `monotone=[1, -1, 1, 1, -1, 0, 1, 0, 1, 0]`, so risk never falls when debt or delinquencies rise.
5. **Tree, logistic leaves (depth 2 and 3)**: Four or eight segments, each with its own scorecard (`leaf="linear"`, `min_rows=1000`, indicator terms). Splits route missing values natively, and leaf models handle the rest with indicators.
6. **LightGBM GBDT (50 Trees, depth 4)**: Gradient boosting, the black-box ceiling.

### Recorded benchmark results across 20 seeds ($N_{\text{test}} = 25,000$):

| Model | Expected cost ($ / app) | Review queue | Recall | Brier | AUROC | Avg precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Constant Rate Baseline | $0.3383 ± $0.0074 | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0631 ± 0.0013 | 0.5000 ± 0.0000 | 0.0677 ± 0.0015 |
| **Stump Scorecard (depth 0)** | $0.2235 ± $0.0051 | 8.9% ± 0.4% | 50.1% ± 1.4% | 0.0510 ± 0.0011 | 0.8524 ± 0.0049 | 0.3817 ± 0.0108 |
| Tree, probability leaves (depth 4) | $0.2258 ± $0.0048 | 12.5% ± 0.4% | 58.6% ± 1.5% | 0.0512 ± 0.0009 | 0.8360 ± 0.0062 | 0.3345 ± 0.0096 |
| Monotone Tree, probability leaves (depth 4) | $0.2258 ± $0.0048 | 12.5% ± 0.4% | 58.6% ± 1.5% | 0.0512 ± 0.0009 | 0.8360 ± 0.0062 | 0.3347 ± 0.0096 |
| Tree, logistic leaves (depth 2) | $0.2190 ± $0.0047 | 10.1% ± 0.5% | 54.3% ± 1.6% | 0.0501 ± 0.0010 | 0.8577 ± 0.0046 | 0.3842 ± 0.0091 |
| Tree, logistic leaves (depth 3) | $0.2184 ± $0.0050 | 10.3% ± 0.7% | 54.9% ± 2.1% | 0.0499 ± 0.0010 | 0.8596 ± 0.0045 | 0.3910 ± 0.0096 |
| LightGBM GBDT (50 Trees) | **$0.2160 ± $0.0044** | 10.5% ± 0.5% | 55.9% ± 1.5% | **0.0495 ± 0.0010** | **0.8637 ± 0.0045** | **0.4040 ± 0.0100** |

The reported ± values are standard deviations across seeds, not confidence intervals. Recall is the share of distress events inside the review queue at the validation-selected cutoff. Every number comes from `examples/guides/credit_scoring.py`; the snippets above do not rerun it.

### What the tree buys you
- **A probability-leaf tree does not beat the scorecard.** The depth-4 tree costs $0.2258 against the stump's $0.2235. The paired difference is +$0.0023 ± $0.0027 per applicant (standard deviation across seeds), and the stump is cheaper on 14 of 20 seeds. Tree AUROC is lower by 0.0165 on all 20 seeds. What the tree does give is reach: it flags 12.5% of applicants and catches 58.6% of distress, where the stump flags 8.9% and catches 50.1%. Cost per applicant decides the winner here, and the winner is the stump.
- **Put a scorecard inside each segment and the tree wins.** The depth-2 tree with logistic leaves costs $0.2190, which is $0.0046 ± $0.0022 below the stump on all 20 seeds, and lifts AUROC by 0.0053 on all 20. Depth 3 costs $0.2184, $0.0052 below the stump (lower on 19 of 20 seeds) with AUROC up by 0.0072 on all 20. Four or eight readable segments, each with its own coefficients, recover most of the gap to boosting.
- **Monotone constraints change nothing at depth 4.** Against the unconstrained tree at the same depth the cost difference is exactly $0.000000 on all 20 seeds, and the AUROC difference is +0.000003 ± 0.000013 (standard deviation across seeds). Greedy deviance splits already respect domain direction on this data, so the constraint is a guarantee, not an accuracy gain. That is evidence about this dataset, not proof that every population behaves that way.
- **Boosting is still ahead.** LightGBM costs $0.2160, below the depth-3 logistic-leaf tree by $0.0023 ± $0.0018 (lower on 17 of 20 seeds), with AUROC higher by 0.0041 on all 20. The depth-3 tree gives up that margin for eight segments you can read, each a scorecard you can audit. A compliant adverse-action explanation still needs review and reason mapping.

### What was dropped
The earlier version of this study used scikit-learn for a median imputer, a scaler and its logistic regression. mltreelib forbids scikit-learn, and a median imputer breaks the no-imputation rule, so that baseline is gone. The stump replaces it, with missing values as indicator terms and the same clipping and scaling done in plain NumPy. The old median-imputed logistic regression cannot be reproduced without scikit-learn and is not reported. The paired comparisons report each seed difference, its mean and standard error. LightGBM provides the boosting comparator and loads for a single run.

### Does the leaf's missing-value policy matter?
Two columns have real gaps: `MonthlyIncome` (19.82% missing) and `NumberOfDependents` (2.62%), so nothing was injected. The same depth-3 tree (`min_rows=1000`, binomial deviance, scorecard inputs with NaN passing through) was fitted three ways on the same 20 splits. `impute_local` fills a missing leaf column with the leaf's fit-time mean, so it is model-internal imputation, opt-in. `drop_fallback` is the default: a primary model on complete rows plus a secondary model for the rows with gaps. The third row keeps the tree's native routing and uses constant leaves, so no leaf policy applies.

| Missing-value handling (depth 3, 20 seeds) | AUROC | Log-loss | Brier |
| :--- | :---: | :---: | :---: |
| `impute_local` (leaf-mean fill at fit time) | 0.8594 ± 0.0046 | 0.1814 ± 0.0034 | 0.0500 ± 0.0010 |
| `drop_fallback` (default) | 0.8595 ± 0.0045 | 0.1815 ± 0.0034 | 0.0500 ± 0.0010 |
| Native routing only (constant leaves) | 0.8183 ± 0.0060 | 0.1917 ± 0.0032 | 0.0520 ± 0.0009 |

The two leaf policies are indistinguishable on this data to four decimals. The constant-leaf tree is worse on all three metrics, but it also differs in leaf type (a rate per segment instead of a scorecard), so the gap is not a pure missing-value effect.

### Does a bigger LightGBM help?
Same ten features, LightGBM defaults except `seed=42` and one thread, 20 versus 200 boosting rounds, same splits.

| LightGBM (20 seeds) | AUROC | Log-loss | Brier |
| :--- | :---: | :---: | :---: |
| 20 trees | 0.8618 ± 0.0044 | 0.1822 ± 0.0031 | 0.0500 ± 0.0010 |
| 200 trees | 0.8614 ± 0.0041 | 0.1810 ± 0.0034 | 0.0500 ± 0.0010 |

Ten times the trees changes AUROC by -0.0004 and log-loss by -0.0012, both well inside one seed-to-seed standard deviation. On this data, 20 trees already do what 200 do.

---

## What are the regulatory and operational limits?

While shallow model trees offer transparent credit decisions, real-world deployment requires addressing specific compliance boundaries:

1. **Adverse Action Reason Codes (FCRA / ECOA)**:
   A tree path gives an inspectable decision boundary. It does not by itself establish the legally sufficient principal reasons for a denial. Map model explanations to the lender's actual decision process and review the notice requirements for the relevant jurisdiction before using them in adverse-action communications.
2. **Reject Inference and Survivor Selection Bias**:
   The Give Me Some Credit dataset consists of historical loan performance records. Rejected loan applicants whose repayment performance was unobserved are not tracked in the dataset. Fitting models on observed loan accounts can create survivor bias, which credit risk teams mitigate in production using parceling or reject inference adjustments.
3. **Macroeconomic Shocks and Threshold Drift**:
   A decision tree's leaf probabilities reflect empirical rates observed during the training window. Under macroeconomic contractions (e.g., benchmark rate hikes), portfolio default prevalence shifts upward without individual applicant behavior changing. Credit risk teams must dynamically recalculate the operational cutoff $\tau^*$ on rolling validation windows rather than fixing static probability thresholds.

---

## Reproduce the examples

The marked snippets on this page load the dataset, split before fitting, print the fitted rules and the stump scorecard, inspect income WOE/IV, and evaluate the validation-selected cutoff. The full 20-seed benchmark, the figures and the paired comparisons come from one script. LightGBM loads just for that run, without touching the project environment:

```sh
uv run --with lightgbm python examples/guides/credit_scoring.py
```

The script reads `datasets/GiveMeSomeCredit.parquet`, which `dataset_path("GiveMeSomeCredit")` fetches on first use. Numbers on a later package version can differ, so rerun before quoting them.
