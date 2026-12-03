---
title: "Technical Articles & Case Studies"
description: "Real-data business case studies: credit review, predictive maintenance, causal uplift, customer segmentation, customer churn, clinical missingness, anomaly queues, and constrained retail replenishment."
keywords:
  - decision tree case studies
  - glass box credit scoring
  - zero imputation predictive maintenance
  - causal trees uplift modeling
  - model trees vs GBDT
  - distributional decision trees
  - two stage survival trees
date: "2026-11-16"
updated: "2026-12-02"
version: "0.4.21"
---

# Technical Articles & Case Studies

Eight business questions, with real records, runnable examples, and visual explanations. Each case separates the model's output from the action a team takes. Read the evaluation design and limitations alongside the results: historical benchmark evidence, surrogate outcomes, and assumed business costs are identified where they appear.

---

## Featured Case Studies

<div class="grid cards" markdown>

-   :lucide-package-check: __Prescriptive Analytics: Predict-then-Optimize Inventory Replenishment__

    ---

    Observed retail sales, training-only SKU selection, chronological evaluation, and approximate allocation under explicitly assumed resource limits.

    **Dataset**: UCI Online Retail; 12 products and 28 held-out days

    [:octicons-arrow-right-24: Read Case Study](prescriptive-inventory-replenishment.md)

-   :lucide-users: __Customer Segmentation: Which RFM Segments Hold Up?__

    ---

    Two ways to segment customers on RFM, a churn curve per segment, and a test of which segmentation stays stable. Explainable rules in natural units.

    **Dataset**: UCI Online Retail II (4,276 customers)

    [:octicons-arrow-right-24: Read Case Study](segregate-first-two-stage-survival-trees.md)

-   :lucide-hourglass: __Customer Churn Prediction: Who Leaves, and When?__

    ---

    Why three separate 30, 60 and 90 day classifiers contradict each other, and what one risk tree with a survival curve per leaf adds. Honest about ties and about honesty.

    **Dataset**: UCI Online Retail II (4,276 customers)

    [:octicons-arrow-right-24: Read Case Study](churn-prediction-who-leaves-and-when.md)

-   :lucide-shield-alert: __Decision Trees for Credit Scoring__

    ---

    Training-only scorecard diagnostics, inspectable rules, validation-selected cutoffs, and the limits of interpreting a path as a lending reason.

    **Dataset**: Give Me Some Credit (150,000 borrowers)

    [:octicons-arrow-right-24: Read Case Study](why-credit-scoring-needs-glass-box-trees.md)

-   :lucide-heart-handshake: __Uplift Modeling with Causal Trees__

    ---

    Separate response propensity from incremental effect. Read Qini alongside policy value, uncertainty, and an honest negative result.

    **Dataset**: Hillstrom Randomized Trial (42,693 analyzed after Women's E-Mail vs No E-Mail filter; 64,000 raw)

    [:octicons-arrow-right-24: Read Case Study](uplift-modeling-with-causal-trees.md)

-   :lucide-truck: __Zero-Imputation Predictive Maintenance__

    ---

    Industrial sensor feeds: native missing-data routing and surrogate splits under severe asymmetric misclassification costs.

    **Dataset**: Scania Truck APS Failure (76,000 vehicles)

    [:octicons-arrow-right-24: Read Case Study](zero-imputation-predictive-maintenance.md)

-   :lucide-stethoscope: __Clinical Triage Rules with Missing Lab Values__

    ---

    A training-only imputation comparison on real readmission records, with measured missingness and discharge-time limitations. Not clinically validated.

    **Dataset**: Diabetes130US; 71,518 encounters

    [:octicons-arrow-right-24: Read Case Study](clinical-triage-rules-with-missing-labs.md)

-   :lucide-list-ordered: __A Review Queue Instead of a Score__

    ---

    Compare held-out queue yield and missed hazards at a fixed capacity. Distinguish standardized deviations from model attribution.

    **Dataset**: seismic-bumps; 646 held-out shifts

    [:octicons-arrow-right-24: Read Case Study](review-queue-instead-of-a-score.md)

</div>

---

## Quick Problem Navigator

| Business & Modeling Question | Case Study | Benchmark Dataset |
| :--- | :--- | :--- |
| How do forecasts translate into feasible orders under assumed resource limits? | [Prescriptive inventory replenishment](prescriptive-inventory-replenishment.md) | UCI Online Retail |
| Which customer segmentation stays stable, and how fast does each segment churn? | [Customer segmentation and RFM](segregate-first-two-stage-survival-trees.md) | UCI Online Retail II |
| Who is likely to leave, and when, with one consistent answer per risk group? | [Customer churn prediction](churn-prediction-who-leaves-and-when.md) | UCI Online Retail II |
| How do I audit a classifier and choose an operating threshold? | [Decision trees for credit scoring](why-credit-scoring-needs-glass-box-trees.md) | Give Me Some Credit |
| Does an uplift model improve targeting without waking sleeping dogs? | [Causal trees for uplift modeling](uplift-modeling-with-causal-trees.md) | Hillstrom randomized trial (42,693 analyzed; 64,000 raw) |
| Can a tree score industrial telemetry with missing sensor values without imputation? | [Decision trees and missing sensor data](zero-imputation-predictive-maintenance.md) | Scania APS Failure |
| How can I compare native missing routing with training-only imputation? | [Readmission and missing clinical fields](clinical-triage-rules-with-missing-labs.md) | Diabetes130US |
| Which detector finds more hazards within my review capacity? | [A review queue instead of a score](review-queue-instead-of-a-score.md) | seismic-bumps |
| How do Quinlan's M5 and Cubist rule sets translate to high-speed Rust? | [Cubist-style model trees](../concepts/piecewise-linear-and-cubist.md) | UCI concrete strength |
| What changes when I use Tweedie and Tobit distributional split criteria? | [Distributional tree splits](../concepts/distributional-leaves.md) | Miami home sales |
| When do piecewise linear leaves outperform gradient boosted trees? | [Regression trees with linear leaves](../concepts/piecewise-linear-and-cubist.md) | Diamonds |

---

## Next Steps

- For procedural recipes and execution workflows, see the **[Practical Modeling Pathways](../guides/index.md)**.
- For focused operation scripts, browse the **[Example Library](../guides/index.md)**.
- For complete parameter definitions and methods, inspect the **[API Reference](../reference/model.md)**.
