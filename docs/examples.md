---
title: Examples
description: Runnable example scripts for mltreelib, one per topic.
date: "2026-11-25"
updated: "2026-12-25"
version: "0.4.22"
---

# Examples

Short, runnable scripts. Each one finishes quickly and prints what to look for. For explanation, use the [Guides](guides/index.md) (do a task) or the [Concepts](concepts/core-tree-architecture.md) (how it works).

Run any script from the repository root:

```bash
uv run python examples/quickstart.py
```

Timings use mltreelib 0.4.22 (commit 58c3bac, with local changes) on AMD Ryzen 9 5900HS with Radeon Graphics (Linux 6.18.58.1-microsoft-standard-WSL2, Python 3.12.3).

| Script | What it shows | Run | Time |
| :--- | :--- | :--- | ---: |
| [`anomaly_comparison.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/anomaly_comparison.py) | Comprehensive Comparison of Anomaly & Outlier Detection in mltreelib | `uv run python examples/guides/anomaly_comparison.py` | 0.96 s |
| [`anomaly_shuttle_evaluation.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/anomaly_shuttle_evaluation.py) | UCI Statlog Shuttle anomaly proxy, using the provided train/test split | `uv run python examples/guides/anomaly_shuttle_evaluation.py` | 1.31 s |
| [`anomaly_suite_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/anomaly_suite_showcase.py) | Comprehensive Showcase of mltreelib Base Anomaly Trees on Real Benchmark Data | `uv run python examples/guides/anomaly_suite_showcase.py` | 0.55 s |
| [`anomaly_workflow.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/anomaly_workflow.py) | Synthetic anomaly review workflow through AnomalyTree | `uv run python examples/guides/anomaly_workflow.py` | 1.66 s |
| [`causal_uplift.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/causal_uplift.py) | Causal Uplift Modeling Case Study: Honest Causal Trees vs Adaptive Trees and T-Learners | `uv run python examples/guides/causal_uplift.py` | 15.66 s |
| [`churn_demo.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/churn_demo.py) | End-to-end churn walkthrough on the bundled Bank Customer Churn dataset | `uv run python examples/guides/churn_demo.py` | 0.64 s |
| [`churn_risk_timing.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/churn_risk_timing.py) | When will a customer churn? Supervised stage one on churn risk, then a survival curve per leaf | `uv run --with openpyxl --with matplotlib python examples/guides/churn_risk_timing.py` | not timed |
| [`clinical_triage_missing_labs.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/clinical_triage_missing_labs.py) | Clinical triage rules with native missing-value routing on Diabetes130US | `uv run python examples/guides/clinical_triage_missing_labs.py` | 8.40 s |
| [`clustering_comparison.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/clustering_comparison.py) | Comprehensive Comparison of Tree-Based Clustering Methods in mltreelib | `uv run python examples/guides/clustering_comparison.py` | 1.46 s |
| [`clustering_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/clustering_showcase.py) | Comprehensive Showcase of mltreelib Tree-Based Clustering & TrieKNN | `uv run python examples/guides/clustering_showcase.py` | 0.85 s |
| [`clustering_workflow.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/clustering_workflow.py) | A reproducible clustering workflow using the unified ClusterTree API | `uv run python examples/guides/clustering_workflow.py` | 1.03 s |
| [`components_and_rotations.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/components_and_rotations.py) | Component Analysis, R-Aligned Factor Rotations, and Matrix Factorization Showcase | `uv run python examples/guides/components_and_rotations.py` | 0.11 s |
| [`credit_scoring.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/credit_scoring.py) | Credit Scoring Case Study: the stump is the scorecard, the tree adds readable segments | `uv run --with lightgbm python examples/guides/credit_scoring.py` | not timed |
| [`cubist_comparison.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/cubist_comparison.py) | ModelTree vs Cubist (RuleQuest demo, Release 2.10) on the boston data | `uv run python examples/guides/cubist_comparison.py` | not timed |
| [`data_layer_demo.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/data_layer_demo.py) | mltreelib data & feature layer demo | `uv run python examples/guides/data_layer_demo.py                       # default: churn` | 1.30 s |
| [`data_metrics_pathway.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/data_metrics_pathway.py) | Native mixed inputs and held-out evaluation with visual diagnostics | `uv run python examples/guides/data_metrics_pathway.py` | 1.06 s |
| [`distributional_split_criteria.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/distributional_split_criteria.py) | Demonstrate the 5 new splitting criteria on standard benchmark datasets | `uv run python examples/guides/distributional_split_criteria.py` | 0.13 s |
| [`encoding_demo.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/encoding_demo.py) | mltreelib categorical-encoding demo | `uv run python examples/guides/encoding_demo.py               # default: churn` | 0.13 s |
| [`explainer_and_curves_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/explainer_and_curves_showcase.py) | Model explanation & evaluation surface showcase on real data | `uv run python examples/guides/explainer_and_curves_showcase.py` | 2.05 s |
| [`gritbot_anomaly_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/gritbot_anomaly_showcase.py) | GritBot contextual anomaly showcase on Bank_Customer_Churn dataset | `uv run python examples/guides/gritbot_anomaly_showcase.py` | 0.63 s |
| [`hierarchical_leaf_retrain.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hierarchical_leaf_retrain.py) | Hierarchical Macro-Tree to Micro-Leaf Retraining & Entity Clustering | `uv run python examples/guides/hierarchical_leaf_retrain.py` | 0.12 s |
| [`honesty_weights.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/honesty_weights.py) | Honest tree estimation and sample weights in ModelTree | `uv run python examples/guides/honesty_weights.py` | 0.11 s |
| [`hpo_global_defaults.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hpo_global_defaults.py) | Global HPO Bake-Off — Find optimal global default hyperparameters for ModelTree | `uv run python examples/guides/hpo_global_defaults.py` | 0.24 s |
| [`hpo_optuna.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hpo_optuna.py) | Hyperparameter search over the FULL ModelTree parameter surface with Optuna | `uv run --with optuna python examples/guides/hpo_optuna.py [n_trials]` | not timed |
| [`hpo_optuna_classification.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hpo_optuna_classification.py) | Full-Surface Hyperparameter Optimization for Binary & Multiclass Classification | `uv run --with optuna python examples/guides/hpo_optuna_classification.py` | not timed |
| [`hpo_optuna_defaults.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hpo_optuna_defaults.py) | Comprehensive HPO Campaign to evaluate and establish empirical global defaults for ModelTree | `uv run python examples/guides/hpo_optuna_defaults.py` | 1.39 s |
| [`hpo_shapes.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hpo_shapes.py) | HPO by data shape — one parameter at a time, raw data, real TabArena | `uv run python examples/guides/hpo_shapes.py` | not timed |
| [`inspection.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/inspection.py) | Inspection: metrics reports and every structural view of a fitted tree | `uv run --with pyarrow python examples/guides/inspection.py` | 1.52 s |
| [`knn_leaf_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/knn_leaf_showcase.py) | Non-parametric KNN and Double-Weighted KNN (DW-KNN) leaf models showcase | `uv run python examples/guides/knn_leaf_showcase.py` | 0.31 s |
| [`knob_tour.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/knob_tour.py) | Key-knob tour — every growth knob with real, deterministic output | `uv run python examples/guides/knob_tour.py` | not timed |
| [`leaf_family.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/leaf_family.py) | Comprehensive Tour of Distributional Leaf Families in mltreelib | `uv run python examples/guides/leaf_family.py` | not timed |
| [`leaf_outputs.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/leaf_outputs.py) | Leaf outputs: read the fitted model of every leaf and see where it misses, on any dataset | `uv run --with pyarrow --with numpy --with lightgbm --with catboost python examples/guides/leaf_outputs.py` | not timed |
| [`manual_regression_forest.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/manual_regression_forest.py) | Compare one ModelTree with manual bootstrap averaging | `uv run python examples/guides/manual_regression_forest.py --rows 1000 5000 10000` | not timed |
| [`metrics_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/metrics_showcase.py) | Every Metrics surface and every plot, in one runnable showcase | `uv run python examples/guides/metrics_showcase.py` | 3.21 s |
| [`missing_routing.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/missing_routing.py) | Missing data routing, learned split directions, and surrogate splits | `uv run python examples/guides/missing_routing.py` | 0.12 s |
| [`model_building.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/model_building.py) | Model building & predictions: every parameter and nuance the tree handles | `uv run --with pyarrow python examples/guides/model_building.py` | 3.03 s |
| [`modeling_pathways.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/modeling_pathways.py) | Reproducible, synthetic examples for the practical modeling guides | `uv run python examples/guides/modeling_pathways.py` | 1.47 s |
| [`optimize_generic.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/optimize_generic.py) | Tune ModelTree hyperparameters on real data with the generic optimizer | `uv run python examples/guides/optimize_generic.py` | 0.67 s |
| [`pca_rotations_educational.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/pca_rotations_educational.py) | Educational Deep-Dive: Factor Rotations in Principal Component Analysis | `uv run python examples/guides/pca_rotations_educational.py` | 0.51 s |
| [`practical_stump_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/practical_stump_showcase.py) | Explainable Decision Stumps & Frozen-Topology Retraining on Real Data | `uv run python examples/guides/practical_stump_showcase.py` | 0.52 s |
| [`predictive_maintenance.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/predictive_maintenance.py) | Predictive Maintenance Case Study: Zero-Imputation Decision Trees on Scania Truck Telemetry | `uv run python examples/guides/predictive_maintenance.py` | 161.90 s |
| [`real_data_workflow.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_data_workflow.py) | Real-data model and review example using TabArena Bank Customer Churn | `uv run python examples/guides/real_data_workflow.py` | 1.46 s |
| [`real_survival_uplift.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_survival_uplift.py) | Evaluate survival and uplift on real datasets with held-out observations | `uv run python examples/guides/real_survival_uplift.py` | 1.62 s |
| [`real_tree_studies.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_tree_studies.py) | Reproduce the held-out case studies in the practical guides and blog | `uv run python examples/guides/real_tree_studies.py wine credit aps diamonds concrete housing` | 6.53 s |
| [`real_unsupervised_workflow.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_unsupervised_workflow.py) | Benchmark unsupervised facades on fixed TabArena-v0.1 partitions | `uv run python examples/guides/real_unsupervised_workflow.py` | 0.90 s |
| [`regression_real_and_synthetic.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/regression_real_and_synthetic.py) | Compare regression configurations on synthetic dirty data, then fit real data | `uv run python examples/guides/regression_real_and_synthetic.py` | 1.31 s |
| [`retail_snapshot.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/retail_snapshot.py) | Shared snapshot pipeline for the Online Retail II churn examples | `uv run python examples/guides/retail_snapshot.py` | 0.10 s |
| [`review_queue_triage.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/review_queue_triage.py) | Review-queue anomaly triage at fixed reviewer capacity on seismic-bumps | `uv run python examples/guides/review_queue_triage.py` | 1.18 s |
| [`rules_summary_knn_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/rules_summary_knn_showcase.py) | Showcase of C5.0 Rule Extraction, R/statsmodels Leaf Summaries, and Cubist k-NN Adjustment | `uv run python examples/guides/rules_summary_knn_showcase.py` | 0.11 s |
| [`solvers_overview.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/solvers_overview.py) | Unified Solver Architecture Example in mltreelib | `uv run python examples/guides/solvers_overview.py` | 0.11 s |
| [`stump_distributional_leaves.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/stump_distributional_leaves.py) | Showcase of Distributional & Survival Leaves in mltreelib | `uv run python examples/guides/stump_distributional_leaves.py` | 1.61 s |
| [`survival_causal_survival_honest.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_causal_survival_honest.py) | Honest survival partitioning with adaptive and honest sample splitting | `uv run python examples/guides/survival_causal_survival_honest.py` | 0.46 s |
| [`survival_competing_risks_pbc.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_competing_risks_pbc.py) | Survival and Competing Risks Modeling: Aalen-Johansen CIF & Gray's Test | `uv run python examples/guides/survival_competing_risks_pbc.py` | 1.37 s |
| [`survival_flchain_mortality.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_flchain_mortality.py) | FLCHAIN Mortality Follow-up: Clinical Survival Modeling with Native Missing Values | `uv run python examples/guides/survival_flchain_mortality.py` | 1.40 s |
| [`survival_uplift_evaluation.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_uplift_evaluation.py) | Held-out synthetic survival and randomized uplift evaluations | `uv run python examples/guides/survival_uplift_evaluation.py` | 0.83 s |
| [`timeseries_forecasting.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/timeseries_forecasting.py) | End-to-end time series feature engineering and forecasting with ModelTree | `uv run python examples/guides/timeseries_forecasting.py` | 0.11 s |
| [`two_controls_and_0d_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/two_controls_and_0d_showcase.py) | Two-control architecture, 0D leaf formulations, dual monotonicity, weights, and interaction constraints | `uv run python examples/guides/two_controls_and_0d_showcase.py` | 0.11 s |
| [`two_stage_full_data.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/two_stage_full_data.py) | Two stages on two tables: a churn classification tree on customers, then survival leaves on all their purchases | `uv run --with openpyxl --with matplotlib python examples/guides/two_stage_full_data.py` | not timed |
| [`two_stage_survival.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/two_stage_survival.py) | Customer segments, then a churn curve per segment: unsupervised or supervised segmentation? | `uv run --with openpyxl --with matplotlib python examples/guides/two_stage_survival.py` | not timed |
| [`unified_task_facades.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/unified_task_facades.py) | Unified Task Facades Showcase: AnomalyModel, ClusterModel, RuleModel, ComponentModel | `uv run python examples/guides/unified_task_facades.py` | 0.11 s |
| [`visualization.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/visualization.py) | Visualization for real work: graphviz tree diagrams + diagnostic plots | `uv run --with pygraphviz python examples/guides/visualization.py` | 1.67 s |
| [`quickstart.py`](https://github.com/jkapila/mltreelib/blob/main/examples/quickstart.py) | mltreelib Quickstart: Fit a ModelTree on real benchmark data in seconds | `uv run python examples/quickstart.py` | 1.62 s |

## Runnable documentation

| Page | Time |
| :--- | ---: |
| [blog/clinical-triage-rules-with-missing-labs.md](blog/clinical-triage-rules-with-missing-labs.md) | 7.29 s |
| [blog/review-queue-instead-of-a-score.md](blog/review-queue-instead-of-a-score.md) | 0.56 s |
| [blog/uplift-modeling-with-causal-trees.md](blog/uplift-modeling-with-causal-trees.md) | 0.88 s |
| [blog/why-credit-scoring-needs-glass-box-trees.md](blog/why-credit-scoring-needs-glass-box-trees.md) | 3.86 s |
| [blog/zero-imputation-predictive-maintenance.md](blog/zero-imputation-predictive-maintenance.md) | 10.44 s |
| [concepts/anomaly-trees.md](concepts/anomaly-trees.md) | not timed |
| [concepts/clustering-trees.md](concepts/clustering-trees.md) | 0.75 s |
| [concepts/components-and-rotations.md](concepts/components-and-rotations.md) | 0.25 s |
| [concepts/constraints-and-honesty.md](concepts/constraints-and-honesty.md) | 0.53 s |
| [concepts/core-tree-architecture.md](concepts/core-tree-architecture.md) | 0.53 s |
| [concepts/data-matrix-and-routing.md](concepts/data-matrix-and-routing.md) | 0.24 s |
| [concepts/distributional-leaves.md](concepts/distributional-leaves.md) | 0.68 s |
| [concepts/missing-data-routing.md](concepts/missing-data-routing.md) | 6.93 s |
| [concepts/piecewise-linear-and-cubist.md](concepts/piecewise-linear-and-cubist.md) | 0.52 s |
| [concepts/solvers-and-optimizers.md](concepts/solvers-and-optimizers.md) | 0.97 s |
| [concepts/statistical-and-metric-splitting.md](concepts/statistical-and-metric-splitting.md) | 0.25 s |
| [concepts/survival-trees.md](concepts/survival-trees.md) | 3.48 s |
| [concepts/timeseries-forecasting.md](concepts/timeseries-forecasting.md) | 0.22 s |
| [concepts/tree-architecture-and-knobs.md](concepts/tree-architecture-and-knobs.md) | 0.51 s |
| [guides/advanced-modeling.md](guides/advanced-modeling.md) | 0.11 s |
| [guides/anomaly.md](guides/anomaly.md) | 4.25 s |
| [guides/classification.md](guides/classification.md) | 1.83 s |
| [guides/clustering.md](guides/clustering.md) | 1.07 s |
| [guides/data.md](guides/data.md) | 34.90 s |
| [guides/evaluation.md](guides/evaluation.md) | 0.24 s |
| [guides/metrics-plots.md](guides/metrics-plots.md) | 0.63 s |
| [guides/model-inspection-and-rules.md](guides/model-inspection-and-rules.md) | 0.25 s |
| [guides/regression.md](guides/regression.md) | 0.99 s |
| [guides/serving-contract.md](guides/serving-contract.md) | 0.12 s |
| [guides/survival.md](guides/survival.md) | 0.95 s |
| [guides/uplift.md](guides/uplift.md) | 1.09 s |
| [guides/visualization.md](guides/visualization.md) | 0.65 s |
| [quickstart.md](quickstart.md) | 0.53 s |
| [reference/model.md](reference/model.md) | not timed |
