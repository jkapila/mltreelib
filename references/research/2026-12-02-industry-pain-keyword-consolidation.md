# Industry-pain keyword consolidation and frozen topic list

**Date:** 2026-12-02
**Purpose:** freeze the blog and docs topics before any further content or SEO work (Spec 37).
**Sources merged:**
- Measured volumes (Serpstat via treg, 2026-11-16): `2026-11-16-tree-use-cases-prediction-explanation-intervention.md`, `2026-11-16-global-regional-search-volumes-and-commercial-pockets.md`, `2026-11-16-seo-keyword-volume-and-search-intent.md`.
- Capability verdicts: `2026-11-26-business-topic-coverage-map.md`.
- Search-result sampling, 2026-12-01: an inferred industry-pain list. No volume data; used only to name topics, never to rank them.
- Existing posts in `docs/blog/` (read 2026-12-02).

**Honesty note:** volumes are dated estimates for Google US unless a region is named. Volumes for topics marked "not measured" must be measured before titles are final; one DataForSEO call is about $0.09 for up to 1,000 keywords.

## Frozen topics (10)

| # | Topic (industry pain) | Primary keyword, measured volume | Secondary keywords | Existing post | Action |
|---|---|---|---|---|---|
| 1 | Credit scoring with explainable models | `credit scoring model` 320 US / 110 IN (KD 22) | probability of default model (110); credit risk scoring model (10). The India `credit scoring` 201,000 is mostly consumer intent; do not use it | `why-credit-scoring-needs-glass-box-trees` | Optimise |
| 2 | Uplift: who a discount or campaign actually changes | `uplift modeling` 480 (KD 5, CPC $233) | uplift model (390), heterogeneous treatment effects (320), causal machine learning (260) | `uplift-modeling-with-causal-trees` | Optimise |
| 3 | Customer churn timing | `churn prediction` 320 (KD 15) | customer churn prediction (260, KD 6, CPC $7.8), survival analysis machine learning (30) | `segregate-first-two-stage-survival-trees` | Optimise |
| 4 | Fraud and anomaly review at a fixed budget | `fraud detection machine learning` 590 (KD 8) | anomaly detection machine learning (390); UK `fraud detection` CPC $229 | `review-queue-instead-of-a-score` | Optimise |
| 5 | Predictive maintenance with missing telemetry | `predictive maintenance machine learning` 210 (KD 7) | Germany `predictive maintenance` 2,900 (CPC $168); decision tree missing values (10) | `zero-imputation-predictive-maintenance` | Optimise |
| 6 | Demand forecasting and replenishment | **`safety stock calculation` 1,600 US / 2,400 IN (KD 27)** | reorder point calculation (720 / 480), retail demand forecasting (260), demand forecasting machine learning (170), inventory optimization machine learning (70) | `prescriptive-inventory-replenishment` | Optimise; retarget to safety stock |
| 7 | Clinical decision support with missing labs | `clinical decision support` 1,900 (KD 23) | clinical decision tree (40), medical decision tree (20) | `clinical-triage-rules-with-missing-labs` | Optimise |
| 8 | Insurance claims pricing (many zeros, heavy tail) | no measurable volume (insurance claims prediction, tweedie regression insurance, actuarial machine learning all empty) | — | none | **Backlog**: write only for a client case, not for search |
| 9 | Customer segmentation a business can read | **`customer segmentation` 3,600 US / 2,400 IN (KD 40)** | rfm segmentation (260, KD 5), customer segmentation model (170, KD 13), customer segmentation machine learning (140, KD 4) | none | New post (largest measured topic); after the cluster summary work |
| 10 | Customer lifetime value | `customer lifetime value prediction` 70 US / 40 IN (KD 4) | clv model (empty) | none | Low; fold into the segmentation post as an RFM/CLV section |

**Across all posts:** `explainable ai` (US 2,400, KD 10; India 8,100) and `interpretable machine learning` (320, KD 4) are the umbrella terms. Every post should name them, because every post is in fact an explainable-AI case. **No current post mentions "explainable" (checked 2026-12-02).**

## Long-tail volume check (Serpstat via treg, 2026-12-02)

57 business-intent phrases were measured for the US and India ($0.034 in total). Raw data: `2026-12-02-long-tail-keyword-volumes.csv`. Key outcomes:
- **Customer segmentation (3,600 US) is the largest business topic**, ahead of clinical decision support (1,900).
- **Safety stock calculation (1,600 US / 2,400 IN)** is a much better target for the inventory post than "demand forecasting machine learning" (170).
- **The India figure of 201,000 for "credit scoring" is consumer intent.** The business phrase "credit scoring model" is 320 US / 110 IN. No measured phrase has an India volume above five times its US volume.
- About 20 phrases returned no volume at all: insurance pricing terms, "explainable fraud detection", "incrementality modeling", "reason codes credit decision" and others. Insurance moves to the backlog.
- CPC values are unreliable (e.g. $247 for "predictive maintenance model") and some rows carry wrong language tags. Spot-check in Keyword Planner before spending money on ads.

## Autosuggest check (Google + Bing, 2026-12-02)

About 170 business-language seed phrasings were run across 14 topics. "Demand" is the number of distinct suggestions returned. It shows that people type a phrase, not how many do.

| Topic | Demand | Real phrasings people type (verbatim) | Effect on the frozen list |
|---|---|---|---|
| Segmentation | 31 | user segmentation model, market segmentation model, segmentation rules | Confirms #9 |
| Fraud / anomaly | 28 | **explainable ai fraud detection**, **explainable anomaly detection**, unsupervised anomaly detection | Confirms #4; use the XAI phrasing |
| Time to failure | 27 | remaining useful life formula, what is mean time to failure, accelerated time to failure model | Adds a survival angle to #5 |
| Treatment effects | 23 | heterogeneity of treatment effect, individual treatment effect | Secondary terms for #2 |
| Credit reason codes | 16 | **fico score reason codes**, credit report reason codes, credit risk scoring model | Secondary terms for #1 |
| Safety stock | 16 | safety stock calculation, safety stock analysis, quantile regression example | Secondary terms for #6 |
| Readmission | 12 | hospital readmission prediction model, hospital readmission risk prediction | Secondary terms for #7 |
| Churn | 9 | will a customer churn, customer churn rate formula | #3 stays on its measured volume |
| Insurance claims | 7 | insurance pricing models, frequency vs severity insurance | #8 has a weak signal; measure before writing |
| Missing data in credit | 0 | none | Not a topic of its own; a section inside #1 and #5 |

Raw data from this check was kept only in the session scratchpad.

## Deliberately not chosen

- Developer-name queries (`partykit python`, `cubist model` 20, `c4.5 algorithm` 40): too little volume, and they bring no clients. Keep them as docs metadata only.
- Saturated topics with weak fit: market basket, HR attrition.
- Route optimisation: out of scope (see the coverage map).

## Regional angle (for later posts or LinkedIn targeting)

- India: credit scoring, explainable AI.
- Germany (DACH): predictive maintenance.
- UK: fraud detection.
- UAE: predictive maintenance and demand forecasting.
