---
title: "Customer Segmentation: Which RFM Segments Hold Up, and When Do They Churn?"
description: "Build customer segments from RFM, attach a churn curve to each, and test which segmentation stays stable over time. Real retail data, rules a manager can read."
keywords:
  - customer segmentation
  - rfm segmentation
  - customer segmentation model
  - customer segmentation machine learning
  - explainable AI
  - customer churn survival analysis
date: "2026-11-19"
updated: "2026-12-24"
version: "0.4.22"
---

# Customer Segmentation: Which RFM Segments Hold Up, and When Do They Churn?

**Customer segmentation** is useful only if the segments are still there next month. This case study builds eight segments two ways on a real online retailer's customers, puts a churn curve on each segment, and tests which version you can reuse.

The honest result is mixed. The two segmentations predict churn equally well. The unsupervised one is more stable across snapshot dates (ARI 0.58 against 0.34) and only slightly more across training splits (0.90 against 0.83). It also has more even sizes and states its rules in natural units, so it is still the better base for reusable segments. The supervised one suits tiers defined by spend. If you only want the best churn prediction, skip segmenting and fit a single survival tree. Everything here is an association in past data, not a cause.

Companion post: [Customer churn prediction: who leaves, and when](churn-prediction-who-leaves-and-when.md) treats churn alone.

!!! note "Numbers updated 2026-12-26: a split score was corrected"
    The split score for columns with missing values was corrected. The spend tree with all features now splits on `avg_gap_days`, which has gaps, so its rules and results changed. The stability gap between the two methods is smaller than first reported. The RFM-only spend tree and the clustering tree did not change.

## What are we building, and on which data?

We build two **customer segmentation models** and give each segment a survival curve (the share of customers still buying by day 30, 60, 90 and 180). The data is UCI Online Retail II (CC BY 4.0): 1,067,371 invoice lines from a UK online gift retailer, 2009-12-01 to 2011-12-09.

- **Cleaning.** Cancellations (invoices starting with "C"), non-positive quantity or price and lines without a customer ID (243,007 lines) are dropped from purchases. Nothing is imputed. Cancellations of known customers feed only a return-share feature.
- **Snapshot.** 2011-03-01. The population is every customer with at least one purchase in the 365 days up to that day: 4,276 customers.
- **Features** look back from the snapshot only (recency, frequency, active days, monetary value, basket size, distinct products, return share, gap between purchases, tenure, orders in the last 90 days, UK flag). A unit test checks that adding future purchases changes no feature.
- **Evaluation.** Customer-level split, 30% held out, repeated over 20 seeds. Stability is also checked across four snapshot dates (2010-12-01, 2011-01-10, 2011-02-05, 2011-03-01).

## How is "churned" defined?

A customer churns after 90 consecutive days without a purchase, with the clock starting at the snapshot for everyone. Duration is the days from the snapshot to the last purchase before the first 90-day gap, and 0 if there is no purchase within 90 days of the snapshot. Customers with no gap observed before the data ends are censored at 193 days.

In this population 3,786 customers (88.5%) churn, 490 (11.5%) are censored, and 2,710 (63.4%) have duration 0. This is a high-churn, mostly one-off-buyer population. The [churn post](churn-prediction-who-leaves-and-when.md) explains why the clock starts at the snapshot and not at each customer's last purchase.

## How does unsupervised customer segmentation on RFM work (Seg-U)?

Seg-U is a clustering tree fitted on three RFM columns only: recency, frequency and monetary value. It never sees churn or spend. `ClusterModel(kind="pct")` splits on variance reduction, so the inputs must be on comparable scales. Seg-U needed log and z-scored RFM: frequency and monetary value are log-transformed (`log1p`), and all three are standardised. With raw features the tree split only on recency, the column with the largest variance. The back-transformed thresholds are exact, so the rules read in natural units.

??? example "Code: fit the clustering tree"

    ```python
    cm = ClusterModel(kind="pct", max_depth=3, min_rows=100).fit(rfm_scaled, col_names=["recency_days", "frequency", "monetary"])
    ```

This **explainable AI** table is the fitted model's own rule output (seed 0, all 4,276 customers routed; curves fitted on training customers). S(h) is the fitted share of customers still active at day h. Monetary value is the money spent in the 12 months before the snapshot, in the retailer's currency.

| Seg | Rule | Share | Median recency | Median orders | S(90) | S(180) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | frequency <= 3.47 AND recency_days <= 189 AND monetary <= 452 | 22.3% | 110 | 1 | 0.053 | 0.018 |
| 1 | monetary > 452 AND frequency <= 3.47 AND recency_days <= 189 | 24.1% | 104 | 2 | 0.093 | 0.044 |
| 2 | recency_days > 189 AND frequency <= 3.47 AND monetary <= 256 | 8.5% | 285 | 1 | 0.012 | 0.004 |
| 3 | recency_days > 189 AND monetary > 256 AND frequency <= 3.47 | 10.7% | 264 | 1 | 0.057 | 0.015 |
| 4 | 3.47 < frequency <= 9.49 AND recency_days <= 62 | 12.1% | 27 | 6 | 0.370 | 0.246 |
| 5 | 3.47 < frequency <= 9.49 AND recency_days > 62 | 13.8% | 100 | 5 | 0.174 | 0.099 |
| 6 | frequency > 9.49 AND monetary <= 7048 | 5.2% | 26 | 12 | 0.686 | 0.579 |
| 7 | frequency > 9.49 AND monetary > 7048 | 3.3% | 14 | 20 | 0.850 | 0.770 |

A manager can read "4 to 9 orders AND last order within 62 days" without a data scientist. Segment 7 (143 customers) keeps 85% active at day 90. Segment 2 keeps 1.2%.

## How does supervised customer segmentation work (Seg-S)?

Seg-S is a shallow `ModelTree` whose target is the customer's spend in the following 180 days, on a log scale because spend has a very long tail. The leaves are value tiers. Spend is the target, not churn, so the survival step is not fitted twice to the same outcome. A second version uses only the three RFM features so that the feature set is not what separates the two methods.

??? example "Code: spend tree, then survival retrain"

    ```python
    tree = ModelTree(max_depth=3, min_rows=100, prune="none")
    tree.fit(features, log_spend, col_names=names)
    tree.retrain(features, (duration, event), leaf_family="survival")
    ```

`retrain()` keeps the split boundaries and replaces each leaf with a Kaplan-Meier survival curve. For Seg-U, each cluster gets its own Kaplan-Meier curve through a depth-0 survival `ModelTree`. Seg-S rules (all features, seed 0):

| Seg | Rule | Share | Mean 6-month spend | S(90) | S(180) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 0 | monetary <= 1233 AND avg_gap_days <= 12.5 AND tenure_days <= 46 | 3.7% | 283 | 0.136 | 0.045 |
| 1 | tenure_days > 46 AND monetary <= 1233 AND avg_gap_days <= 12.5 | 32.9% | 89 | 0.026 | 0.008 |
| 2 | avg_gap_days > 12.5 AND recency_days <= 36 AND monetary <= 1233 | 4.9% | 360 | 0.219 | 0.123 |
| 3 | recency_days > 36 AND avg_gap_days > 12.5 AND monetary <= 1233 | 24.5% | 167 | 0.079 | 0.030 |
| 4 | 1233 < monetary <= 4329 AND recency_days <= 74 | 12.3% | 962 | 0.442 | 0.327 |
| 5 | monetary > 4329 AND recency_days <= 74 | 6.2% | 6,259 | 0.783 | 0.672 |
| 6 | recency_days > 74 AND monetary > 1233 AND avg_gap_days <= 25.44 | 3.5% | 516 | 0.146 | 0.087 |
| 7 | recency_days > 74 AND monetary > 1233 AND avg_gap_days > 25.44 | 12.0% | 812 | 0.186 | 0.106 |

The rules mix the gap between purchases, tenure, recency and monetary value. `avg_gap_days` has gaps, and the tree routes those rows without filling them. The largest segment (32.9% of customers) has a median of one order and a mean 6-month spend of 89.

## What does a survival curve per segment show?

It shows how fast each segment stops buying, not only whether it will. Segments 6 and 7 of Seg-U (the most frequent buyers) keep 69% and 85% of customers active at day 90; segments 0 to 3 keep 1% to 9%. Both segmentations separate high and low retention far better than a single curve (integrated Brier score 0.115 to 0.118 against 0.1557 for one curve, Table 1).

![Held-out survival curves per customer segment: Seg-U left, Seg-S right](../assets/two_stage_survival_cohorts.svg)

Held-out calibration per segment is similar for all segmentations: the mean absolute gap between predicted and observed churn by day h is 0.02 to 0.03 at every horizon. Small segments (43 to 64 test customers) wander by up to 0.11, so check segment size before trusting one line.

## Do the segmentations predict churn equally well?

Yes. Accuracy ties, and none of the three beats the single survival tree on every measure. Table 1 gives held-out means and standard deviations over 20 seeds. C-index is Harrell's concordance (higher is better); IBS is the integrated Brier score over days 1 to 180 (lower is better).

**Table 1.** Held-out results, mean +/- sd over 20 seeds (main snapshot).

| Method | C-index | IBS (days 1-180) | Cal. err. 30d | Cal. err. 90d | Cal. err. 180d |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Seg-U: clustering tree on RFM | 0.7357 +/- 0.0117 | 0.1152 +/- 0.0046 | 0.0271 | 0.0233 | 0.0190 |
| Seg-S: spend tree, all features | 0.7416 +/- 0.0089 | 0.1172 +/- 0.0043 | 0.0284 | 0.0219 | 0.0202 |
| Seg-S: spend tree, RFM only | 0.7371 +/- 0.0094 | 0.1180 +/- 0.0039 | 0.0297 | 0.0235 | 0.0190 |
| Reference: single-stage log-rank survival tree | 0.7392 +/- 0.0127 | 0.1133 +/- 0.0047 | 0.0274 | 0.0245 | 0.0209 |
| Reference: one Kaplan-Meier curve | 0.5000 +/- 0.0000 | 0.1557 +/- 0.0046 | 0.0115 | 0.0100 | 0.0092 |

Paired by seed, Seg-U has a lower IBS in 13 of 20 seeds against all-feature Seg-S and 16 of 20 against RFM-only Seg-S, by 0.002 to 0.003. Seg-U has the higher C-index in only 6 of 20 seeds against all-feature Seg-S and 9 of 20 against RFM-only Seg-S. The C-index means differ by 0.001 to 0.006. Both gaps are smaller than the spread across seeds. The one-curve row looks best on calibration error only because it is one group; that column does not compare across group counts. Seg-S built on spend does not add churn accuracy over Seg-U, and restricting it to RFM does not change that.

## Which customer segmentation stays stable when the data change?

Seg-U, by a smaller margin than first reported. The adjusted Rand index (ARI) measures whether two fits assign customers to the same segments: 1 is identical, 0 is chance.

| Method | Segments | Effective segments | Smallest segment | Conditions per rule | ARI across seeds | ARI across snapshots |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seg-U | 8.0 | 6.06 | 3.4% | 2.5 | 0.900 +/- 0.128 | 0.578 |
| Seg-S, all features | 8.0 | 5.04 | 3.8% | 2.7 | 0.833 +/- 0.068 | 0.340 |
| Seg-S, RFM only | 8.0 | 5.23 | 3.9% | 2.2 | 0.597 +/- 0.162 | 0.306 |
| Single-stage survival tree | 8.0 | 4.21 | 3.5% | 2.7 | 0.614 +/- 0.139 | 0.355 |

Across training splits Seg-U reaches an ARI of 0.90 (sd 0.13) against 0.83 (sd 0.07) for the all-feature spend tree, so the two are close. The RFM-only spend tree stays at 0.60. Across snapshot dates the figures are 0.58 for Seg-U, 0.34 for all-feature Seg-S and 0.31 for RFM-only Seg-S. Seg-U holds up better when the date moves, although 0.58 is still far from 1. Seg-U also has more even sizes (6.1 effective segments against 5.0 to 5.2), and its rules use only recency, frequency and monetary value, in natural units.

## Which customer segmentation model should you use?

Use Seg-U when segments must be stable, explainable and reused across campaigns and months. Attach survival curves to them and refit the curves as new data arrive.

- **Seg-U (RFM clustering tree):** reusable segments. Same accuracy, higher stability across snapshot dates, even sizes, rules in natural units.
- **Seg-S (spend tree):** tiers defined by a value target, or segments that adapt to a particular outcome. Accept that they move more across snapshot dates.
- **A single survival tree:** if the only goal is the best churn prediction, skip segmenting. It has the lowest IBS in Table 1, and its C-index is within one standard deviation of the best.

## What are the limits?

- One retailer, one snapshot day (plus three more for stability), one churn definition. A high-churn, mostly one-off-buyer population.
- Segments describe past behaviour. A segment with a low survival curve does not show that a retention offer would change anything; that needs a randomised test.
- Small segments give noisy curves (43 to 64 test customers).
- The Seg-U clusters depend on the log and z-score choice above.
- Cancellations and missing customer IDs are handled by dropping rows from purchases, not by imputing. Customers without IDs are not in any segment.

## How do I reproduce it?

```bash
uv run --with openpyxl --with matplotlib python examples/guides/two_stage_survival.py
```

The script downloads UCI Online Retail II once, through `mltreelib.datasets.load_online_retail_ii`, which returns the rows unchanged and checks a pinned SHA-256. Matplotlib only draws the figure. Cleaning, snapshot, features and the churn rule are in `examples/guides/retail_snapshot.py`. `references/research/2026-12-02-churn-segmentation-experiments.md` holds the output of the first run, before the correction. Source: [two_stage_survival.py](https://github.com/jkapila/mltreelib/blob/main/examples/guides/two_stage_survival.py).

Next: [Customer churn prediction: who leaves, and when](churn-prediction-who-leaves-and-when.md).
