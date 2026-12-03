---
title: "Metrics, Diagnostics & Probability Calibration"
description: "Comprehensive model evaluation guide: ROC, Precision-Recall, Calibration curves, Population Stability Index (PSI), Double-Lift charts, and Residual analysis."
keywords:
  - machine learning evaluation metrics
  - probability calibration
  - ROC PR curves
  - PSI drift detection
  - double lift chart
---

# Metrics, Diagnostics & Probability Calibration

A model score without diagnostic verification is an operational liability. A high AUC can disguise severe probability miscalibration, and an acceptable test RMSE can hide heteroscedastic residual explosions or catastrophic drift.

`mltreelib.Metrics` and `mltreelib.plots` provide an evaluation and visualization engine implemented with pure numeric precision, with the numeric metrics computed in the Rust core. The chart functions in `mltreelib.plots` and the code example below need matplotlib, which is an optional extra (`pip install mltreelib[plotting]`); the metrics themselves do not.

```mermaid
flowchart LR
    A["Fitted Model Predictions\nScores y_hat vs Truth y"] --> B{"Task Type"}

    B -- "Classification / Risk" --> C["Discrimination\nROC AUC, PR AUC, KS Statistic"]
    B -- "Regression / Amounts" --> D["Loss Surface & Residuals\nRMSE, MAE, MAPE, R2"]

    C --> E["Reliability Calibration\nBrier Score, Log Loss, Calibration Curve"]
    E --> F["Operational Triage\nCumulative Gain & Lift @ Budget"]
    F --> G["Stability & Drift\nPopulation Stability Index (PSI)"]

    D --> H["Heteroscedasticity\nResidual Variance vs Fitted"]

    classDef blueBox fill:#1e3a8a,stroke:#3b82f6,stroke-width:2px,color:#ffffff;
    classDef greenBox fill:#14532d,stroke:#22c55e,stroke-width:2px,color:#ffffff;
    classDef grayBox fill:#334155,stroke:#64748b,stroke-width:2px,color:#ffffff;

    class A,B grayBox;
    class C,D blueBox;
    class E,F,G,H greenBox;
```

---

## 1. Multi-Panel Diagnostic Surface

Every chart in `mltreelib.plots` operates on native Matplotlib `Axes`, allowing multi-metric dashboards in a single figure:

```bash
uv run python examples/guides/metrics_showcase.py
```

![Evaluation Metrics Multi-Panel Diagnostic Surface](../assets/metrics_panels.png)

**Next:** section 2 lists the classification charts to place on these axes, starting with ROC, PR and calibration.

---

## 2. Classification Diagnostics & Probability Calibration

In credit triage, fraud detection, and medical diagnosis, ranking alone is insufficient. Underwriters make decisions based on expected dollar loss, which demands calibrated probabilities $P(y=1 \mid \mathbf{x})$.

| Diagnostic Chart | Core Question Answered | Failure Mode Diagnosed |
| :--- | :--- | :--- |
| **`plot_roc`** / **`plot_pr`** | Can the model rank positive instances ahead of negatives? | High ROC with low PR indicates severe false-positive flooding under class imbalance. |
| **`plot_calibration`** | Does a predicted score of 0.20 correspond to exactly 20% empirical event rate? | A curve flatter than the diagonal suggests over-confident scores and a steeper one under-confident scores. Read it with the bin counts, since sparse bins are noisy. |
| **`plot_ks`** | What is the maximum separation distance between default and non-default distributions? | Identifies the optimal cutoff threshold $\tau^*$ maximizing operational divergence. |
| **`plot_double_lift`** | When comparing Model A vs Model B, which model captures more true events across deciles? | Reveals regions where a challenger model outperforms a production champion. |
| **`plot_psi`** | Did the score distribution shift between training (baseline) and inference (current)? | Common rules of thumb read PSI below 0.10 as stable and above 0.25 as a large shift worth investigating; they are conventions, not tests, and depend on the binning. Check the cause before deciding to retrain. |

### Visual Examples

| Reliability Calibration Curve | Double-Lift Model Comparison |
| :---: | :---: |
| ![Probability Calibration Curve](../assets/plots/calibration.png) | ![Double Lift Chart Comparison](../assets/plots/double_lift.png) |

**Next:** section 3 covers the regression branch, which swaps the probability charts from section 2 for residual charts drawn on the same Axes.

---

## 3. Regression & Residual Diagnostics

For continuous pricing, demand forecasting, and risk models:

| Diagnostic Chart | Core Question Answered | Failure Mode Diagnosed |
| :--- | :--- | :--- |
| **`plot_residuals`** | Are residual errors mean-zero and homoscedastic across all response levels? | Funnel-shaped residual spread signals heteroscedasticity, calling for `gain="heteroscedastic"` or Tweedie. |
| **`plot_importance`** | Which features drove the split deviance reduction across the tree? | Over-reliance on single surrogate features or leakage columns. |
| **`plot_breakdown`** | Why did this individual loan applicant receive this exact predicted rate? | DALE-style waterfall attribution decomposed by tree split paths. |

![Regression Residual Error Analysis](../assets/plots/residuals.png)

**Next:** section 4 runs the classification side in one script, computing the ROC, PR, Brier, KS and PSI values from section 2 and plotting calibration and double-lift charts, without the regression charts from section 3.

---

## 4. Code Example: Computing the Full Metrics Suite

<!-- run -->
```python
import numpy as np
from mltreelib import Metrics, MetricsReport, plots
import matplotlib.pyplot as plt

# 1. Generate realistic credit default probabilities and observed labels
rng = np.random.default_rng(2026)
n_cases = 1000

# True baseline event probability
true_risk = rng.beta(a=0.8, b=4.0, size=n_cases)
y_true = rng.binomial(1, true_risk).tolist()

# Predicted risk probabilities from champion model and noisy challenger
y_prob_champ = np.clip(true_risk + rng.normal(0, 0.08, n_cases), 0.001, 0.999).tolist()
y_prob_chal = np.clip(true_risk + rng.normal(0, 0.15, n_cases), 0.001, 0.999).tolist()

# 2. Compute Discrimination and Calibration Metrics
rep = MetricsReport("classification", y_true=y_true, proba=y_prob_champ)

print("Champion Model Performance:")
print(f"  ROC-AUC: {rep['auc']:.4f}")
print(f"  Average Precision (PR-AUC): {rep['average_precision']:.4f}")
print(f"  Brier score (total proper score, lower is better): {rep['brier']:.4f}")
print(f"  Kolmogorov-Smirnov (KS): {rep['ks']:.4f} (Score @ KS cutoff = {rep['score_at_ks']:.3f})")

# 3. Population Stability Index (PSI) Drift Check against subsequent test cohort
metrics = Metrics()
y_prob_subsequent = np.clip(true_risk * 1.15 + rng.normal(0, 0.08, n_cases), 0.001, 0.999).tolist()
psi_res = metrics.stability_index(y_prob_champ, y_prob_subsequent, 10)
psi_val = psi_res["psi"]
print(f"  Population Stability Index (PSI): {psi_val:.4f} ({'Stable' if psi_val < 0.10 else 'Shift Detected'})")

# 4. Render Calibration and Double Lift Curves Side-by-Side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
plots.plot_calibration(y_true, y_prob_champ, ax=ax1)
plots.plot_double_lift(y_true, y_prob_chal, y_prob_champ, ax=ax2)
plt.tight_layout()
# In a script or notebook, call plt.show() to display the figure.
plt.close(fig)
```

<!-- output -->
```text
Champion Model Performance:
  ROC-AUC: 0.7700
  Average Precision (PR-AUC): 0.4528
  Brier score (total proper score, lower is better): 0.1196
  Kolmogorov-Smirnov (KS): 0.4392 (Score @ KS cutoff = 0.175)
  Population Stability Index (PSI): 0.0273 (Stable)
```

---

## 5. Hosmer-Lemeshow Goodness-of-Fit

For binary probabilities, `MetricsReport("classification", ..., proba=...)` also computes the **Hosmer-Lemeshow goodness-of-fit test** (`hosmer_lemeshow_stat`, `hosmer_lemeshow_df`, `hosmer_lemeshow_p`) and exposes the decile group table (`rep.tables["hosmer_lemeshow"]`). Observations are sorted by predicted probability into quantile groups ($g = 10$ deciles by default, without splitting tied probabilities), comparing observed vs expected events and non-events with $\text{df} = g - 2$.

<!-- run -->
```python
print(
    f"Hosmer-Lemeshow chi2 = {rep['hosmer_lemeshow_stat']:.4f} "
    f"(df={rep['hosmer_lemeshow_df']}, p={rep['hosmer_lemeshow_p']:.4f})"
)
print("Group   n   MeanProb  ObsEvents  ExpEvents    Chi2")
for row in rep.tables["hosmer_lemeshow"]:
    print(
        f"{row['group']:>5d} {row['n']:>3d} {row['mean_prob']:>10.4f} "
        f"{row['observed_events']:>10.1f} {row['expected_events']:>10.2f} "
        f"{row['chi2_component']:>7.3f}"
    )
```

<!-- output -->
```text
Hosmer-Lemeshow chi2 = 168.4170 (df=8, p=0.0000)
Group   n   MeanProb  ObsEvents  ExpEvents    Chi2
    1 100     0.0010        4.0       0.10 152.252
    2 100     0.0073        3.0       0.73   7.164
    3 100     0.0405        2.0       4.05   1.083
    4 100     0.0866        9.0       8.66   0.015
    5 100     0.1267       11.0      12.67   0.252
    6 100     0.1632       17.0      16.32   0.034
    7 100     0.2062       19.0      20.62   0.161
    8 100     0.2697       30.0      26.97   0.465
    9 100     0.3640       27.0      36.40   3.818
   10 100     0.5585       47.0      55.85   3.174
```

**What to read in the table:** the overall statistic ($\chi^2 = 168.4170$, $\text{df} = 8$, $p < 0.0001$) flags miscalibration driven by group 1, where clipping noisy predictions at `0.001` yielded `0.10` expected events against `4` observed events.

!!! tip "Related Guides"
    - [Why Credit Scoring Needs Glass-Box Trees](../blog/why-credit-scoring-needs-glass-box-trees.md) for asymmetric cost optimization using KS cutoffs.
    - [Model Inspection & Quinlan Rules](model-inspection-and-rules.md) for white-box split path audits.
