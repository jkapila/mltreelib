# Churn segmentation and churn-risk experiments (results for the two blog posts)

Date: 2026-12-02. Scripts: `examples/guides/retail_snapshot.py` (shared pipeline), `examples/guides/two_stage_survival.py` (post 1), `examples/guides/churn_risk_timing.py` (post 2). Run with `uv run --with openpyxl --with matplotlib python examples/guides/<script>.py`. Everything below the "Raw output" headings is the unedited script output. Associations in past data, not causes.

## Design in plain words

- Data: UCI Online Retail II (id 502, CC BY 4.0), 1,067,371 invoice lines, 2009-12-01 to 2011-12-09. Loader `datasets.load_online_retail_ii` returns rows unchanged (pinned SHA-256).
- Cleaning (in the example): drop cancellations (invoices starting with "C"), non-positive quantity or price, and rows without a customer ID (243,007 lines). Nothing imputed. Cancellations of known customers feed only the return-share feature.
- Snapshot day: 2011-03-01 (rolling check: 2010-12-01, 2011-01-10, 2011-02-05, 2011-03-01). Population: every customer with at least one purchase in the 365 days up to and including the snapshot: 4,276 customers.
- Features (look-back only): recency, frequency (invoices), active days, monetary, average basket value, average basket items, distinct products, return share, average gap between purchase days, tenure (since first purchase ever seen up to the snapshot), invoices in the last 90 days, UK flag. A unit test checks that adding future purchases changes no feature.
- Churn = 90 consecutive days with no purchase. The clock starts AT THE SNAPSHOT for everybody: the walk is the snapshot day followed by purchases after it. Duration = days from the snapshot to the last purchase before the first 90-day gap (0 if there is no purchase within 90 days after the snapshot). Censored if no gap is observed before the data end: duration = data end - 90 - snapshot = 193 days at the main snapshot. Because every censored customer is censored at the same 193 days, "churned by day h" is exactly observed for h up to 180.
- Design decision worth explaining to readers: an earlier version started the clock at each customer's last purchase before the snapshot. With a 12-month population that made about 83 percent of customers "churn at day 0" (anyone quiet for 90 days at the snapshot), so recency alone gave the answer. Starting at the snapshot keeps the question open for all.
- Numbers: 4,276 customers; churned 3,786 (88.5%); censored 490 (11.5%); duration 0 for 2,710 (63.4%). Share whose life ended within 30/60/90/120/180 days: 69.8/75.4/82.4/85.2/88.3%. This is a high-churn, mostly one-off-buyer population; say so. Classes 0-30/31-60/61-90/>90: 69.8/5.6/7.0/17.6%.
- Split: customer-level (one row per customer), 30 percent test, 20 seeds (0-19). Metrics: Harrell C (risk = minus the restricted mean lifetime over days 1-180 for every curve model; 90-day probability for the classifiers), IBS over days 1-180, calibration error at 30/60/90/180 (share-weighted mean |mean predicted - observed| over groups of equal prediction, or deciles when more than 20 distinct values).
- All trees: depth 3, min_rows 100, prune none. The ModelTree default leaf for a regression target is linear, so stage-one trees set `leaf="mean"`.
- Argument names verified: `honesty=True, honesty_fraction=0.5` (ModelTree), `gain="logrank"` for survival trees, `leaf_family="softmax"` for multiclass, `tree.retrain(x, (t, e), leaf_family="survival")`.
- Retrain check: after `retrain`, each leaf's S(90) equals the empirical share not churned of the rows used (max difference 3e-16), with and without the honesty flag.

## Headline findings (post 1: segmentation)

1. Predictive quality is a tie. C-index: Seg-U 0.7357, Seg-S (all features) 0.7396, Seg-S (RFM only) 0.7371, single-stage log-rank survival tree 0.7392; sd across seeds about 0.01. IBS: Seg-U 0.1152, Seg-S 0.1169/0.1180, single-stage tree 0.1133, one KM curve 0.1557. Paired by seed Seg-U has lower IBS in 13/20 (vs all-feature Seg-S) and 16/20 (vs RFM-only Seg-S) seeds, a gap of 0.002-0.003; Seg-S has higher C in 13/20 and 11/20 seeds, gap 0.001-0.004. Both are far better than one curve; none is clearly better than the others on accuracy, and the single-stage tree that sees churn is best on IBS.
2. Calibration per segment is similar (errors 0.02-0.03 at all horizons for all segmentations); small segments (43-64 test customers) wander by up to 0.1.
3. Stability is where they differ. ARI across seeds: Seg-U 0.900 (sd 0.128) vs Seg-S 0.62 (all features), 0.60 (RFM only), single-stage tree 0.61. ARI across snapshot dates: Seg-U 0.58, Seg-S 0.30-0.31, single-stage tree 0.36. The unsupervised clusters re-appear when the data change; the spend-supervised leaves move around.
4. Readability: both 8 segments, 2.2-2.5 conditions per rule; Seg-U has more even sizes (effective number of segments 6.1 vs 5.0-5.2; smallest segment 3.4% vs 3.8%). Seg-U rules use only recency/frequency/monetary and can be stated in natural units (for example "4 to 9 orders AND last order within 62 days"). Seg-S rules mix active_days, tenure, distinct products and basket items.
5. Practical reading: use Seg-U when the segments must be stable, explainable and re-used across campaigns and months, and attach survival curves to them; use Seg-S when a value target (spend) should define the tiers, or when you want the segments to adapt to a particular outcome, accepting that they move more. If the only goal is the best churn prediction, skip segmenting and fit the single-stage survival tree. Seg-S built on spend does not add churn accuracy over Seg-U (it is not built for churn), and restricting it to RFM features does not change that.
6. Caveat to state: Seg-U's rules and clusters come from a variance-reduction tree on standardised log(frequency), log(monetary) and recency (raw features made the tree split only on recency). The back-transformed thresholds are exact. One Kaplan-Meier curve looks best on calibration error only because it is one group; that column is not comparable across group counts.

## Headline findings (post 2: pure churn)

1. Every two-stage variant ties with the single-stage log-rank survival tree. C-index 0.736-0.740 for all three stage-one targets without honesty (B 0.7361, multiclass A 0.7398, ordinal 0.7385) vs three classifiers 0.7354 vs survival tree 0.7392; IBS 0.1129-0.1135 vs tree 0.1133 vs KM 0.1557. Multiclass A has the best mean C and IBS but the margin is within one sd across seeds (no paired test run between A and the baseline). Honest summary: the gain of the two-stage design is not accuracy over a survival tree, it is (a) one model giving the whole curve from the 30/60/90 view to the long tail, (b) coherence, (c) a readable risk-first split.
2. Incoherence: the three separate classifiers give 30/60/90-day probabilities that do not rise with the horizon for 18.4% (sd 7.6 points over seeds) of held-out customers. Survival curves cannot do this.
3. Classifiers have no 180-day answer and no IBS; their C-index (0.7354) is on par.
4. Long tail: for the low-risk leaves the 90-day number hides a lot. Example (seed 0, B, no honesty): leaf "frequency > 10 AND active_days > 5 AND recency <= 15": S(90) 0.909 but only 91.0% of the customers still active at 90 days are still active at 180; leaf "recency > 15 AND frequency > 10 AND active_days > 5": S(90) 0.693, 84.3% still active at 180. See the raw output for the leaf tables.
5. Honesty (paired by seed, variant minus none): the honesty flag and the split-sample version both worsen IBS by 0.0017-0.0025 (worse in 16-19 of 20 seeds in each case) and C by 0.003-0.007. Calibration at 90 days improves with the flag for the multiclass and ordinal trees (16/20 seeds, -0.004 and -0.006) and is a coin flip for the binary tree (11/20); the split-sample version is no better than none on calibration (8-11/20) because the leaf curves rest on half the customers. Honest trees are also smaller (about 6 leaves vs 7.6). Reading: in this data (about 3,000 training customers, strong signal) honesty is a small calibration gain at best, paid for in discrimination. State it as unflattering, not as a win.
6. Leaf curves with honesty: in seed 0 the honest leaf "active_days > 5 AND recency <= 43" has stage-one churn estimate 0.256 (structure half), retrained survival says 0.384 churned by 90 days, held-out observed 0.294: the structure-half estimate was optimistic, the estimation-half one noisy. Use this as the illustration of why honest estimates exist.
7. The three stage-one targets pick almost the same splits (active_days, recency, frequency, tenure); the ordinal variant uses the order and not only a class label, but the retrained curves wash differences out.

## Library observations

- No silent wrong answers found in the survival path: leaf survival after `retrain` matches the empirical curve; the log-rank tree, softmax tree and honesty options run and are deterministic per seed.
- `ModelTree.fit` returns None while `ClusterModel.fit` returns self (chaining fails on ModelTree; cosmetic API inconsistency).
- A regression `ModelTree` defaults to a linear leaf, so `predict` per leaf is not one number; set `leaf="mean"` for a leaf estimate (documented behaviour, easy to trip over).
- `extract_rules()` on a survival tree prints `THEN prediction = 0.0000` for every leaf (cosmetic and misleading; the rule conditions are right).
- ClusterModel `kind="cltree"` on RFM (unscaled) found 2 clusters (a tiny low-monetary one and the rest): not useful here. `kind="pct"` on unscaled RFM split only on recency (largest variance); standardising is needed. No URF run.

## Figures

`docs/assets/two_stage_survival_cohorts.png/.svg` (held-out survival curves per segment, Seg-U left, Seg-S right) and `docs/assets/churn_risk_timing_leaves.png/.svg` (B tree leaf curves). The first overwrites the figure the old bank-churn post used; that post must be rewritten.

---

# Raw output: script 1, `two_stage_survival.py`

```text
==============================================================================
mltreelib: segmentation + churn on UCI Online Retail II
==============================================================================
Raw lines: 1,067,371; lines without customer ID (not used): 243,007; last data day: 2011-12-09

Main snapshot 2011-03-01: 4,276 customers with a purchase in the 12 months before
Churned (90-day gap observed): 3,786 (88.5%); censored: 490 (11.5%)
Duration 0 (no purchase in the 90 days after the snapshot): 2,710 (63.4%); median duration 0; censored at 193 days
Snapshots for the stability check: 2010-12-01: 4,265 customers, churn 92.2%, 2011-01-10: 4,240 customers, churn 90.6%, 2011-02-05: 4,252 customers, churn 89.4%, 2011-03-01: 4,276 customers, churn 88.5%

Seed 0: train 2,993, held-out 1,283 customers

--- Seg-U  ClusterModel pct on RFM: segments (all 4,276 customers routed; curves fitted on training customers) ---
| Seg | Rule | n | share | median recency | median frequency | median monetary | mean 6-month spend | S(30) | S(60) | S(90) | S(120) | S(180) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | frequency <= 3.47 AND recency_days <= 189 AND monetary <= 452 | 952 | 22.3% | 110 | 1 | 248 | 97 | 0.134 | 0.091 | 0.053 | 0.040 | 0.018 |
| 1 | monetary > 452 AND frequency <= 3.47 AND recency_days <= 189 | 1,030 | 24.1% | 104 | 2 | 838 | 380 | 0.212 | 0.160 | 0.093 | 0.069 | 0.044 |
| 2 | recency_days > 189 AND frequency <= 3.47 AND monetary <= 256 | 365 | 8.5% | 285 | 1 | 146 | 51 | 0.085 | 0.031 | 0.012 | 0.004 | 0.004 |
| 3 | recency_days > 189 AND monetary > 256 AND frequency <= 3.47 | 456 | 10.7% | 264 | 1 | 469 | 176 | 0.156 | 0.117 | 0.057 | 0.048 | 0.015 |
| 4 | 3.47 < frequency <= 9.49 AND recency_days <= 62 | 516 | 12.1% | 27 | 6 | 1,960 | 954 | 0.564 | 0.481 | 0.370 | 0.312 | 0.246 |
| 5 | 3.47 < frequency <= 9.49 AND recency_days > 62 | 591 | 13.8% | 100 | 5 | 1,587 | 578 | 0.367 | 0.280 | 0.174 | 0.130 | 0.099 |
| 6 | frequency > 9.49 AND monetary <= 7048 | 223 | 5.2% | 26 | 12 | 3,856 | 1,509 | 0.836 | 0.774 | 0.686 | 0.623 | 0.579 |
| 7 | frequency > 9.49 AND monetary > 7048 | 143 | 3.3% | 14 | 20 | 12,178 | 9,310 | 0.880 | 0.870 | 0.850 | 0.830 | 0.770 |

Held-out calibration per segment (predicted vs observed share churned by day h), Seg-U  ClusterModel pct on RFM
| Seg | n test | 30d pred | 30d obs | 60d pred | 60d obs | 90d pred | 90d obs | 180d pred | 180d obs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 295 | 0.866 | 0.861 | 0.909 | 0.902 | 0.947 | 0.956 | 0.982 | 0.980 |
| 1 | 322 | 0.788 | 0.720 | 0.840 | 0.776 | 0.907 | 0.882 | 0.956 | 0.935 |
| 2 | 106 | 0.915 | 0.896 | 0.969 | 0.934 | 0.988 | 0.981 | 0.996 | 0.991 |
| 3 | 122 | 0.844 | 0.893 | 0.883 | 0.918 | 0.943 | 0.967 | 0.985 | 0.992 |
| 4 | 154 | 0.436 | 0.390 | 0.519 | 0.500 | 0.630 | 0.630 | 0.754 | 0.747 |
| 5 | 177 | 0.633 | 0.633 | 0.720 | 0.712 | 0.826 | 0.819 | 0.901 | 0.915 |
| 6 | 64 | 0.164 | 0.141 | 0.226 | 0.172 | 0.314 | 0.219 | 0.421 | 0.359 |
| 7 | 43 | 0.120 | 0.186 | 0.130 | 0.186 | 0.150 | 0.209 | 0.230 | 0.302 |

--- Seg-S  ModelTree on 6-month spend, all features: segments (all 4,276 customers routed; curves fitted on training customers) ---
| Seg | Rule | n | share | median recency | median frequency | median monetary | mean 6-month spend | S(30) | S(60) | S(90) | S(120) | S(180) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | active_days <= 1 AND monetary <= 1233 AND tenure_days <= 46 | 154 | 3.6% | 15 | 1 | 218 | 290 | 0.248 | 0.183 | 0.138 | 0.092 | 0.046 |
| 1 | tenure_days > 46 AND active_days <= 1 AND monetary <= 1233 | 1,350 | 31.6% | 165 | 1 | 249 | 89 | 0.098 | 0.059 | 0.025 | 0.017 | 0.008 |
| 2 | active_days > 1 AND monetary <= 419 | 306 | 7.2% | 118 | 2 | 311 | 85 | 0.163 | 0.129 | 0.077 | 0.072 | 0.024 |
| 3 | active_days > 1 AND 419 < monetary <= 1233 | 1,011 | 23.6% | 102 | 3 | 773 | 226 | 0.245 | 0.177 | 0.106 | 0.076 | 0.050 |
| 4 | 1233 < monetary <= 4329 AND recency_days <= 74 | 525 | 12.3% | 25 | 6 | 2,295 | 962 | 0.638 | 0.558 | 0.442 | 0.373 | 0.327 |
| 5 | monetary > 4329 AND recency_days <= 74 | 266 | 6.2% | 15 | 15 | 7,643 | 6,259 | 0.862 | 0.820 | 0.783 | 0.751 | 0.672 |
| 6 | recency_days > 74 AND monetary > 1233 AND distinct_products <= 99 | 428 | 10.0% | 117 | 4 | 1,807 | 592 | 0.287 | 0.232 | 0.135 | 0.114 | 0.073 |
| 7 | recency_days > 74 AND monetary > 1233 AND distinct_products > 99 | 236 | 5.5% | 102 | 6 | 2,429 | 1,023 | 0.472 | 0.380 | 0.252 | 0.196 | 0.153 |

Held-out calibration per segment (predicted vs observed share churned by day h), Seg-S  ModelTree on 6-month spend, all features
| Seg | n test | 30d pred | 30d obs | 60d pred | 60d obs | 90d pred | 90d obs | 180d pred | 180d obs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 45 | 0.752 | 0.711 | 0.817 | 0.756 | 0.862 | 0.889 | 0.954 | 0.911 |
| 1 | 395 | 0.902 | 0.881 | 0.941 | 0.916 | 0.975 | 0.967 | 0.992 | 0.980 |
| 2 | 97 | 0.837 | 0.845 | 0.871 | 0.876 | 0.923 | 0.938 | 0.976 | 0.990 |
| 3 | 305 | 0.755 | 0.725 | 0.823 | 0.774 | 0.894 | 0.872 | 0.950 | 0.954 |
| 4 | 152 | 0.362 | 0.414 | 0.442 | 0.513 | 0.558 | 0.592 | 0.673 | 0.678 |
| 5 | 77 | 0.138 | 0.104 | 0.180 | 0.169 | 0.217 | 0.234 | 0.328 | 0.338 |
| 6 | 139 | 0.713 | 0.662 | 0.768 | 0.734 | 0.865 | 0.827 | 0.927 | 0.906 |
| 7 | 73 | 0.528 | 0.452 | 0.620 | 0.534 | 0.748 | 0.699 | 0.847 | 0.808 |

--- Seg-S  ModelTree on 6-month spend, RFM only: segments (all 4,276 customers routed; curves fitted on training customers) ---
| Seg | Rule | n | share | median recency | median frequency | median monetary | mean 6-month spend | S(30) | S(60) | S(90) | S(120) | S(180) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | recency_days <= 46 AND frequency <= 1 AND monetary <= 1233 | 169 | 4.0% | 18 | 1 | 218 | 254 | 0.223 | 0.165 | 0.124 | 0.083 | 0.041 |
| 1 | recency_days > 46 AND frequency <= 1 AND monetary <= 1233 | 1,274 | 29.8% | 166 | 1 | 246 | 88 | 0.101 | 0.060 | 0.026 | 0.017 | 0.008 |
| 2 | frequency > 1 AND monetary <= 419 | 342 | 8.0% | 123 | 2 | 301 | 90 | 0.154 | 0.120 | 0.068 | 0.064 | 0.021 |
| 3 | frequency > 1 AND 419 < monetary <= 1233 | 1,036 | 24.2% | 102 | 3 | 769 | 227 | 0.240 | 0.174 | 0.105 | 0.076 | 0.050 |
| 4 | 1233 < monetary <= 4329 AND recency_days <= 74 | 525 | 12.3% | 25 | 6 | 2,295 | 962 | 0.638 | 0.558 | 0.442 | 0.373 | 0.327 |
| 5 | monetary > 4329 AND recency_days <= 74 | 266 | 6.2% | 15 | 15 | 7,643 | 6,259 | 0.862 | 0.820 | 0.783 | 0.751 | 0.672 |
| 6 | 74 < recency_days <= 135 AND monetary > 1233 | 455 | 10.6% | 96 | 5 | 2,094 | 771 | 0.412 | 0.327 | 0.198 | 0.154 | 0.116 |
| 7 | recency_days > 135 AND monetary > 1233 | 209 | 4.9% | 173 | 3 | 1,922 | 690 | 0.216 | 0.187 | 0.127 | 0.119 | 0.067 |

Held-out calibration per segment (predicted vs observed share churned by day h), Seg-S  ModelTree on 6-month spend, RFM only
| Seg | n test | 30d pred | 30d obs | 60d pred | 60d obs | 90d pred | 90d obs | 180d pred | 180d obs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 48 | 0.777 | 0.729 | 0.835 | 0.771 | 0.876 | 0.896 | 0.959 | 0.917 |
| 1 | 375 | 0.899 | 0.885 | 0.940 | 0.923 | 0.974 | 0.971 | 0.992 | 0.981 |
| 2 | 108 | 0.846 | 0.843 | 0.880 | 0.870 | 0.932 | 0.935 | 0.979 | 0.991 |
| 3 | 311 | 0.760 | 0.723 | 0.826 | 0.772 | 0.895 | 0.871 | 0.950 | 0.952 |
| 4 | 152 | 0.362 | 0.414 | 0.442 | 0.513 | 0.558 | 0.592 | 0.673 | 0.678 |
| 5 | 77 | 0.138 | 0.104 | 0.180 | 0.169 | 0.217 | 0.234 | 0.328 | 0.338 |
| 6 | 137 | 0.588 | 0.518 | 0.673 | 0.620 | 0.802 | 0.752 | 0.884 | 0.861 |
| 7 | 75 | 0.784 | 0.720 | 0.813 | 0.747 | 0.873 | 0.840 | 0.933 | 0.893 |

Held-out results, mean +/- sd over 20 seeds (main snapshot)
| Method | C-index | IBS (days 1-180) | cal err 30d | cal err 60d | cal err 90d | cal err 180d |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seg-U  ClusterModel pct on RFM | 0.7357 +/- 0.0117 | 0.1152 +/- 0.0046 | 0.0271 +/- 0.0074 | 0.0270 +/- 0.0061 | 0.0233 +/- 0.0057 | 0.0190 +/- 0.0052 |
| Seg-S  ModelTree on 6-month spend, all features | 0.7396 +/- 0.0103 | 0.1169 +/- 0.0048 | 0.0295 +/- 0.0071 | 0.0269 +/- 0.0068 | 0.0231 +/- 0.0072 | 0.0206 +/- 0.0045 |
| Seg-S  ModelTree on 6-month spend, RFM only | 0.7371 +/- 0.0094 | 0.1180 +/- 0.0039 | 0.0297 +/- 0.0092 | 0.0280 +/- 0.0090 | 0.0235 +/- 0.0087 | 0.0190 +/- 0.0055 |
| Reference: survival tree (log-rank), single stage | 0.7392 +/- 0.0127 | 0.1133 +/- 0.0047 | 0.0274 +/- 0.0079 | 0.0277 +/- 0.0074 | 0.0245 +/- 0.0069 | 0.0209 +/- 0.0061 |
| Reference: one Kaplan-Meier curve | 0.5000 +/- 0.0000 | 0.1557 +/- 0.0046 | 0.0115 +/- 0.0075 | 0.0114 +/- 0.0083 | 0.0100 +/- 0.0074 | 0.0092 +/- 0.0072 |
(cal err = share-weighted mean |mean predicted - observed| over segments, or over deciles of predicted risk when there are more than 20 distinct predictions; lower is better. One curve for everybody is one group, so its error is only calibration in the large and cannot be compared with methods that have many groups)
Paired by seed, Seg-U minus [Seg-S  ModelTree on 6-month spend, all features]: C-index -0.0039 (Seg-U higher in 7/20 seeds); IBS -0.0017 (Seg-U lower in 13/20 seeds)
Paired by seed, Seg-U minus [Seg-S  ModelTree on 6-month spend, RFM only]: C-index -0.0014 (Seg-U higher in 9/20 seeds); IBS -0.0028 (Seg-U lower in 16/20 seeds)

Segment shape and stability, mean over 20 seeds (training customers)
| Method | segments | effective segments | smallest share | conditions per rule | ARI across seeds | ARI across snapshots |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seg-U  ClusterModel pct on RFM | 8.0 | 6.06 | 3.4% | 2.5 | 0.900 +/- 0.128 | 0.578 |
| Seg-S  ModelTree on 6-month spend, all features | 8.0 | 5.04 | 3.8% | 2.5 | 0.624 +/- 0.189 | 0.302 |
| Seg-S  ModelTree on 6-month spend, RFM only | 8.0 | 5.23 | 3.9% | 2.2 | 0.597 +/- 0.162 | 0.306 |
| Reference: survival tree (log-rank), single stage | 8.0 | 4.21 | 3.5% | 2.7 | 0.614 +/- 0.139 | 0.355 |
| Reference: one Kaplan-Meier curve | 1.0 | 1.00 | 100.0% | 0.0 | 1.000 +/- 0.000 | n/a |
(ARI: adjusted Rand index, 1 = identical segments, 0 = no better than chance; across seeds = all 190 pairs of training splits, labels applied to all customers; across snapshots = the 6 pairs of the four snapshot dates, customers present in both)

Saved docs/assets/two_stage_survival_cohorts.png and .svg
```

# Raw output: script 2, `churn_risk_timing.py`

```text
==============================================================================
mltreelib: churn risk, then churn timing, on UCI Online Retail II
==============================================================================
Snapshot 2011-03-01: 4,276 customers with a purchase in the 12 months before; churned 3,786 (88.5%), censored 490 (11.5%) at 193 days
  share whose life ended within  30 days: 69.8%
  share whose life ended within  60 days: 75.4%
  share whose life ended within  90 days: 82.4%
  share whose life ended within 120 days: 85.2%
  share whose life ended within 180 days: 88.3%
  four classes 0-30 / 31-60 / 61-90 / >90: 69.8% / 5.6% / 7.0% / 17.6%

Seed 0: train 2,993, held-out 1,283 customers

--- Stage 1 B  binary churn <= 90 days, honesty none: leaves (held-out customers; curves from survival retrain) ---
| Leaf | Rule | Stage-1 estimate | n test | S(30) pred | S(60) pred | S(90) pred | S(120) pred | S(180) pred | obs churned <=90 | obs churned <=120 | obs churned <=180 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | frequency > 10 AND active_days > 5 AND recency_days <= 15 | P(churn<=90d) 0.091 | 43 | 0.945 | 0.918 | 0.909 | 0.882 | 0.827 | 0.116 | 0.140 | 0.209 |
| 7 | recency_days > 15 AND frequency > 10 AND active_days > 5 | P(churn<=90d) 0.307 | 48 | 0.802 | 0.772 | 0.693 | 0.624 | 0.584 | 0.312 | 0.312 | 0.438 |
| 5 | active_days > 5 AND avg_basket_items > 196 AND frequency <= 10 | P(churn<=90d) 0.461 | 52 | 0.708 | 0.636 | 0.539 | 0.500 | 0.351 | 0.481 | 0.500 | 0.596 |
| 2 | 2 < active_days <= 5 AND recency_days <= 26 | P(churn<=90d) 0.672 | 62 | 0.496 | 0.427 | 0.328 | 0.244 | 0.191 | 0.613 | 0.694 | 0.710 |
| 4 | active_days > 5 AND frequency <= 10 AND avg_basket_items <= 196 | P(churn<=90d) 0.684 | 84 | 0.540 | 0.444 | 0.316 | 0.257 | 0.219 | 0.667 | 0.702 | 0.762 |
| 0 | active_days <= 2 AND tenure_days <= 74 | P(churn<=90d) 0.829 | 64 | 0.264 | 0.207 | 0.171 | 0.121 | 0.071 | 0.891 | 0.906 | 0.906 |
| 3 | recency_days > 26 AND 2 < active_days <= 5 | P(churn<=90d) 0.858 | 276 | 0.313 | 0.237 | 0.142 | 0.103 | 0.077 | 0.841 | 0.895 | 0.935 |
| 1 | tenure_days > 74 AND active_days <= 2 | P(churn<=90d) 0.965 | 654 | 0.126 | 0.081 | 0.035 | 0.027 | 0.012 | 0.956 | 0.974 | 0.985 |
  long tail, leaf 6: S(90) 0.909; of customers still active at 90 days, 97.0% are still active at 120 and 91.0% at 180
  long tail, leaf 7: S(90) 0.693; of customers still active at 90 days, 90.0% are still active at 120 and 84.3% at 180

--- Stage 1 B  binary churn <= 90 days, honesty split: leaves (held-out customers; curves from survival retrain) ---
| Leaf | Rule | Stage-1 estimate | n test | S(30) pred | S(60) pred | S(90) pred | S(120) pred | S(180) pred | obs churned <=90 | obs churned <=120 | obs churned <=180 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | active_days > 5 AND recency_days <= 43 | P(churn<=90d) 0.256 | 136 | 0.750 | 0.686 | 0.616 | 0.576 | 0.523 | 0.294 | 0.324 | 0.412 |
| 5 | recency_days > 43 AND active_days > 5 | P(churn<=90d) 0.654 | 91 | 0.591 | 0.505 | 0.376 | 0.301 | 0.194 | 0.670 | 0.681 | 0.758 |
| 2 | 2 < active_days <= 5 AND recency_days <= 44 | P(churn<=90d) 0.736 | 102 | 0.472 | 0.380 | 0.287 | 0.222 | 0.185 | 0.706 | 0.784 | 0.794 |
| 3 | recency_days > 44 AND 2 < active_days <= 5 | P(churn<=90d) 0.881 | 236 | 0.336 | 0.247 | 0.140 | 0.089 | 0.066 | 0.839 | 0.890 | 0.936 |
| 0 | active_days <= 2 AND tenure_days <= 98 | P(churn<=90d) 0.846 | 109 | 0.220 | 0.173 | 0.110 | 0.087 | 0.031 | 0.936 | 0.945 | 0.945 |
| 1 | tenure_days > 98 AND active_days <= 2 | P(churn<=90d) 0.969 | 609 | 0.123 | 0.083 | 0.036 | 0.029 | 0.012 | 0.952 | 0.972 | 0.984 |
  long tail, leaf 4: S(90) 0.616; of customers still active at 90 days, 93.4% are still active at 120 and 84.9% at 180
  long tail, leaf 5: S(90) 0.376; of customers still active at 90 days, 80.0% are still active at 120 and 51.4% at 180

--- Stage 1 A  multiclass 0-30/31-60/61-90/>90, honesty none: leaves (held-out customers; curves from survival retrain) ---
| Leaf | Rule | Stage-1 estimate | n test | S(30) pred | S(60) pred | S(90) pred | S(120) pred | S(180) pred | obs churned <=90 | obs churned <=120 | obs churned <=180 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | active_days > 8 AND frequency_last_90d > 2 | classes 0.08/0.02/0.04/0.86 | 66 | 0.920 | 0.896 | 0.859 | 0.816 | 0.755 | 0.152 | 0.152 | 0.227 |
| 6 | active_days > 8 AND frequency_last_90d <= 2 | classes 0.24/0.09/0.09/0.58 | 44 | 0.762 | 0.673 | 0.584 | 0.525 | 0.455 | 0.386 | 0.432 | 0.568 |
| 5 | 5 < active_days <= 8 AND avg_basket_items > 171 | classes 0.31/0.07/0.11/0.51 | 56 | 0.688 | 0.619 | 0.506 | 0.463 | 0.344 | 0.571 | 0.589 | 0.679 |
| 2 | frequency > 2 AND recency_days <= 44 AND active_days <= 5 | classes 0.53/0.08/0.11/0.28 | 103 | 0.471 | 0.388 | 0.275 | 0.208 | 0.162 | 0.709 | 0.786 | 0.796 |
| 4 | 5 < active_days <= 8 AND avg_basket_items <= 171 | classes 0.55/0.09/0.12/0.25 | 61 | 0.453 | 0.367 | 0.250 | 0.195 | 0.164 | 0.689 | 0.721 | 0.770 |
| 3 | recency_days > 44 AND frequency > 2 AND active_days <= 5 | classes 0.72/0.07/0.09/0.12 | 268 | 0.283 | 0.215 | 0.123 | 0.088 | 0.062 | 0.847 | 0.899 | 0.944 |
| 0 | recency_days <= 85 AND frequency <= 2 AND active_days <= 5 | classes 0.77/0.06/0.06/0.12 | 126 | 0.227 | 0.171 | 0.115 | 0.084 | 0.045 | 0.905 | 0.937 | 0.944 |
| 1 | recency_days > 85 AND frequency <= 2 AND active_days <= 5 | classes 0.89/0.04/0.04/0.03 | 559 | 0.111 | 0.068 | 0.029 | 0.022 | 0.011 | 0.962 | 0.975 | 0.984 |

--- Stage 1 A  multiclass 0-30/31-60/61-90/>90, honesty split: leaves (held-out customers; curves from survival retrain) ---
| Leaf | Rule | Stage-1 estimate | n test | S(30) pred | S(60) pred | S(90) pred | S(120) pred | S(180) pred | obs churned <=90 | obs churned <=120 | obs churned <=180 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | active_days > 5 AND recency_days <= 44 | classes 0.13/0.06/0.08/0.74 | 137 | 0.747 | 0.678 | 0.609 | 0.569 | 0.517 | 0.292 | 0.321 | 0.409 |
| 5 | recency_days > 44 AND active_days > 5 | classes 0.51/0.05/0.10/0.35 | 90 | 0.593 | 0.516 | 0.385 | 0.308 | 0.198 | 0.678 | 0.689 | 0.767 |
| 2 | 2 < active_days <= 5 AND recency_days <= 42 | classes 0.53/0.08/0.12/0.26 | 98 | 0.461 | 0.373 | 0.275 | 0.206 | 0.167 | 0.704 | 0.776 | 0.786 |
| 3 | recency_days > 42 AND 2 < active_days <= 5 | classes 0.76/0.05/0.07/0.12 | 240 | 0.343 | 0.253 | 0.148 | 0.097 | 0.076 | 0.838 | 0.892 | 0.938 |
| 0 | recency_days <= 84 AND active_days <= 2 | classes 0.75/0.06/0.06/0.13 | 129 | 0.221 | 0.166 | 0.104 | 0.080 | 0.037 | 0.899 | 0.930 | 0.946 |
| 1 | recency_days > 84 AND active_days <= 2 | classes 0.88/0.05/0.04/0.03 | 589 | 0.117 | 0.080 | 0.033 | 0.028 | 0.010 | 0.961 | 0.976 | 0.985 |

--- Stage 1 A-ordinal  capped duration (regression), honesty none: leaves (held-out customers; curves from survival retrain) ---
| Leaf | Rule | Stage-1 estimate | n test | S(30) pred | S(60) pred | S(90) pred | S(120) pred | S(180) pred | obs churned <=90 | obs churned <=120 | obs churned <=180 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | active_days > 10 | mean capped duration 150.1 | 73 | 0.900 | 0.867 | 0.833 | 0.800 | 0.744 | 0.192 | 0.205 | 0.301 |
| 4 | 5 < active_days <= 10 AND recency_days <= 56 | mean capped duration 101.1 | 95 | 0.718 | 0.634 | 0.521 | 0.462 | 0.374 | 0.463 | 0.495 | 0.589 |
| 5 | recency_days > 56 AND 5 < active_days <= 10 | mean capped duration 57.5 | 59 | 0.463 | 0.396 | 0.284 | 0.231 | 0.164 | 0.729 | 0.746 | 0.797 |
| 3 | frequency > 2 AND avg_basket_items > 207 AND active_days <= 5 | mean capped duration 51.7 | 159 | 0.438 | 0.359 | 0.243 | 0.195 | 0.149 | 0.767 | 0.824 | 0.862 |
| 2 | frequency > 2 AND active_days <= 5 AND avg_basket_items <= 207 | mean capped duration 27.6 | 212 | 0.272 | 0.204 | 0.117 | 0.076 | 0.053 | 0.840 | 0.901 | 0.934 |
| 0 | recency_days <= 85 AND frequency <= 2 AND active_days <= 5 | mean capped duration 24.8 | 126 | 0.227 | 0.171 | 0.115 | 0.084 | 0.045 | 0.905 | 0.937 | 0.944 |
| 1 | recency_days > 85 AND frequency <= 2 AND active_days <= 5 | mean capped duration 9.7 | 559 | 0.111 | 0.068 | 0.029 | 0.022 | 0.011 | 0.962 | 0.975 | 0.984 |

--- Stage 1 A-ordinal  capped duration (regression), honesty split: leaves (held-out customers; curves from survival retrain) ---
| Leaf | Rule | Stage-1 estimate | n test | S(30) pred | S(60) pred | S(90) pred | S(120) pred | S(180) pred | obs churned <=90 | obs churned <=120 | obs churned <=180 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | active_days > 5 AND recency_days <= 44 | mean capped duration 137.2 | 137 | 0.747 | 0.678 | 0.609 | 0.569 | 0.517 | 0.292 | 0.321 | 0.409 |
| 5 | recency_days > 44 AND active_days > 5 | mean capped duration 66.9 | 90 | 0.593 | 0.516 | 0.385 | 0.308 | 0.198 | 0.678 | 0.689 | 0.767 |
| 2 | 2 < active_days <= 5 AND recency_days <= 42 | mean capped duration 54.6 | 98 | 0.461 | 0.373 | 0.275 | 0.206 | 0.167 | 0.704 | 0.776 | 0.786 |
| 3 | recency_days > 42 AND 2 < active_days <= 5 | mean capped duration 27.5 | 240 | 0.343 | 0.253 | 0.148 | 0.097 | 0.076 | 0.838 | 0.892 | 0.938 |
| 0 | recency_days <= 84 AND active_days <= 2 | mean capped duration 26.3 | 129 | 0.221 | 0.166 | 0.104 | 0.080 | 0.037 | 0.899 | 0.930 | 0.946 |
| 1 | recency_days > 84 AND active_days <= 2 | mean capped duration 10.4 | 589 | 0.117 | 0.080 | 0.033 | 0.028 | 0.010 | 0.961 | 0.976 | 0.985 |

Held-out results, mean +/- sd over 20 seeds (main snapshot)
| Method | leaves | C-index | IBS (days 1-180) | cal err 30d | cal err 60d | cal err 90d | cal err 180d |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B  binary churn <= 90 days, honesty none | 7.6 | 0.7361 +/- 0.0133 | 0.1135 +/- 0.0043 | 0.0276 +/- 0.0068 | 0.0241 +/- 0.0081 | 0.0252 +/- 0.0091 | 0.0197 +/- 0.0044 |
| B  binary churn <= 90 days, honesty flag | 6.0 | 0.7306 +/- 0.0123 | 0.1152 +/- 0.0045 | 0.0247 +/- 0.0088 | 0.0237 +/- 0.0091 | 0.0234 +/- 0.0095 | 0.0180 +/- 0.0076 |
| B  binary churn <= 90 days, honesty split | 6.0 | 0.7319 +/- 0.0146 | 0.1160 +/- 0.0048 | 0.0334 +/- 0.0083 | 0.0316 +/- 0.0093 | 0.0276 +/- 0.0075 | 0.0207 +/- 0.0059 |
| A  multiclass 0-30/31-60/61-90/>90, honesty none | 7.8 | 0.7398 +/- 0.0128 | 0.1129 +/- 0.0046 | 0.0298 +/- 0.0078 | 0.0284 +/- 0.0077 | 0.0269 +/- 0.0065 | 0.0210 +/- 0.0046 |
| A  multiclass 0-30/31-60/61-90/>90, honesty flag | 6.0 | 0.7356 +/- 0.0114 | 0.1147 +/- 0.0046 | 0.0267 +/- 0.0078 | 0.0266 +/- 0.0065 | 0.0228 +/- 0.0088 | 0.0173 +/- 0.0050 |
| A  multiclass 0-30/31-60/61-90/>90, honesty split | 5.9 | 0.7369 +/- 0.0146 | 0.1154 +/- 0.0046 | 0.0324 +/- 0.0096 | 0.0317 +/- 0.0091 | 0.0258 +/- 0.0086 | 0.0210 +/- 0.0068 |
| A-ordinal  capped duration (regression), honesty none | 7.5 | 0.7385 +/- 0.0129 | 0.1134 +/- 0.0044 | 0.0280 +/- 0.0081 | 0.0272 +/- 0.0098 | 0.0256 +/- 0.0073 | 0.0214 +/- 0.0050 |
| A-ordinal  capped duration (regression), honesty flag | 5.5 | 0.7319 +/- 0.0108 | 0.1151 +/- 0.0047 | 0.0239 +/- 0.0082 | 0.0224 +/- 0.0061 | 0.0196 +/- 0.0080 | 0.0174 +/- 0.0050 |
| A-ordinal  capped duration (regression), honesty split | 5.8 | 0.7337 +/- 0.0153 | 0.1155 +/- 0.0048 | 0.0301 +/- 0.0085 | 0.0310 +/- 0.0096 | 0.0261 +/- 0.0063 | 0.0196 +/- 0.0056 |
| Three classifiers (30/60/90) | 3 x 8 | 0.7354 +/- 0.0129 | n/a | 0.0317 +/- 0.0088 | 0.0285 +/- 0.0082 | 0.0252 +/- 0.0091 | n/a |
| Single-stage survival tree (logrank) | - | 0.7392 +/- 0.0127 | 0.1133 +/- 0.0047 | 0.0274 +/- 0.0079 | 0.0277 +/- 0.0074 | 0.0245 +/- 0.0069 | 0.0209 +/- 0.0061 |
| One Kaplan-Meier curve | - | 0.5000 +/- 0.0000 | 0.1557 +/- 0.0046 | 0.0115 +/- 0.0075 | 0.0114 +/- 0.0083 | 0.0100 +/- 0.0074 | 0.0092 +/- 0.0072 |
(cal err = share-weighted mean |mean predicted - observed| over groups of equal prediction, or deciles of predicted risk when more than 20 distinct predictions; lower is better. The classifiers have no curve: C-index uses the 90-day probability as risk, no IBS, no 180-day value. Leaves counted on held-out routing.)

Honesty, paired by seed (variant minus no honesty; IBS and 90-day calibration error lower is better)
  B  binary churn <= 90 days, flag: IBS +0.0017 (better in 3/20 seeds), cal err 90d -0.0018 (better in 11/20), C-index -0.0055
  B  binary churn <= 90 days, split: IBS +0.0025 (better in 2/20 seeds), cal err 90d +0.0024 (better in 8/20), C-index -0.0042
  A  multiclass 0-30/31-60/61-90/>90, flag: IBS +0.0018 (better in 2/20 seeds), cal err 90d -0.0041 (better in 16/20), C-index -0.0042
  A  multiclass 0-30/31-60/61-90/>90, split: IBS +0.0025 (better in 1/20 seeds), cal err 90d -0.0011 (better in 11/20), C-index -0.0030
  A-ordinal  capped duration (regression), flag: IBS +0.0017 (better in 4/20 seeds), cal err 90d -0.0061 (better in 16/20), C-index -0.0066
  A-ordinal  capped duration (regression), split: IBS +0.0020 (better in 1/20 seeds), cal err 90d +0.0005 (better in 9/20), C-index -0.0048

Three classifiers: customers whose 30/60/90-day probabilities do not rise with the horizon: 18.4% +/- 7.6% (mean +/- sd over 20 seeds). Survival curves cannot do this by construction.

Saved docs/assets/churn_risk_timing_leaves.png and .svg
```
