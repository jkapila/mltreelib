---
title: Examples
description: Runnable example scripts for mltreelib, one per topic.
date: "2026-11-25"
updated: "2026-11-29"
version: "0.4.20"
---

# Examples

Short, runnable scripts. Each one finishes quickly and prints what to look for. For explanation, use the [Guides](guides/index.md) (do a task) or the [Concepts](concepts/core-tree-architecture.md) (how it works).

Run any script from the repository root:

```bash
uv run python examples/quickstart.py
```

| Script | What it shows | Run |
| :--- | :--- | :--- |
| [`anomaly_comparison.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/anomaly_comparison.py) | Comprehensive Comparison of Anomaly & Outlier Detection in mltreelib | `uv run python examples/guides/anomaly_comparison.py` |
| [`anomaly_shuttle_evaluation.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/anomaly_shuttle_evaluation.py) | UCI Statlog Shuttle anomaly proxy, using the provided train/test split | `uv run python examples/guides/anomaly_shuttle_evaluation.py` |
| [`anomaly_suite_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/anomaly_suite_showcase.py) | Comprehensive Showcase of mltreelib Base Anomaly Trees on Real Benchmark Data | `uv run python examples/guides/anomaly_suite_showcase.py` |
| [`anomaly_workflow.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/anomaly_workflow.py) | Synthetic anomaly review workflow through AnomalyTree | `uv run python examples/guides/anomaly_workflow.py` |
| [`causal_uplift.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/causal_uplift.py) | Causal Uplift Modeling Case Study: Honest Causal Trees vs Adaptive Trees and T-Learners | `uv run python examples/guides/causal_uplift.py` |
| [`churn_demo.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/churn_demo.py) | End-to-end churn walkthrough on the bundled Bank Customer Churn dataset | `uv run python examples/guides/churn_demo.py` |
| [`churn_risk_timing.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/churn_risk_timing.py) | Customer churn prediction on Online Retail II: risk tree, then a survival curve per leaf, with honesty variants | `uv run --with openpyxl --with matplotlib python examples/guides/churn_risk_timing.py` |
| [`clinical_triage_missing_labs.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/clinical_triage_missing_labs.py) | Clinical triage rules with native missing-value routing on Diabetes130US | `uv run python examples/guides/clinical_triage_missing_labs.py` |
| [`clustering_comparison.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/clustering_comparison.py) | Comprehensive Comparison of Tree-Based Clustering Methods in mltreelib | `uv run python examples/guides/clustering_comparison.py` |
| [`clustering_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/clustering_showcase.py) | Comprehensive Showcase of mltreelib Tree-Based Clustering & TrieKNN | `uv run python examples/guides/clustering_showcase.py` |
| [`clustering_workflow.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/clustering_workflow.py) | A reproducible clustering workflow using the unified ClusterTree API | `uv run python examples/guides/clustering_workflow.py` |
| [`components_and_rotations.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/components_and_rotations.py) | Component Analysis, R-Aligned Factor Rotations, and Matrix Factorization Showcase | `uv run python examples/guides/components_and_rotations.py` |
| [`credit_scoring.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/credit_scoring.py) | Credit Scoring Case Study: Glass-Box Decision Trees under Asymmetric Misclassification Costs | `uv run --with lightgbm --with scikit-learn --with scipy python examples/guides/credit_scoring.py` |
| [`cubist_comparison.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/cubist_comparison.py) | ModelTree vs Cubist (RuleQuest demo, Release 2.10) on the boston data | `uv run python examples/guides/cubist_comparison.py` |
| [`data_layer_demo.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/data_layer_demo.py) | mltreelib data & feature layer demo | `uv run python examples/guides/data_layer_demo.py                       # default: churn` |
| [`data_metrics_pathway.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/data_metrics_pathway.py) | Native mixed inputs and held-out evaluation with visual diagnostics | `uv run python examples/guides/data_metrics_pathway.py` |
| [`distributional_split_criteria.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/distributional_split_criteria.py) | Demonstrate the 5 new splitting criteria on standard benchmark datasets | `uv run python examples/guides/distributional_split_criteria.py` |
| [`encoding_demo.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/encoding_demo.py) | mltreelib categorical-encoding demo | `uv run python examples/guides/encoding_demo.py               # default: churn` |
| [`explainer_and_curves_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/explainer_and_curves_showcase.py) | Model explanation & evaluation surface showcase on real data | `uv run python examples/guides/explainer_and_curves_showcase.py` |
| [`gritbot_anomaly_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/gritbot_anomaly_showcase.py) | GritBot contextual anomaly showcase on Bank_Customer_Churn dataset | `uv run python examples/guides/gritbot_anomaly_showcase.py` |
| [`hierarchical_leaf_retrain.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hierarchical_leaf_retrain.py) | Hierarchical Macro-Tree to Micro-Leaf Retraining & Entity Clustering | `uv run python examples/guides/hierarchical_leaf_retrain.py` |
| [`honesty_weights.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/honesty_weights.py) | Honest tree estimation and sample weights in ModelTree | `uv run python examples/guides/honesty_weights.py` |
| [`hpo_global_defaults.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hpo_global_defaults.py) | Global HPO Bake-Off — Find optimal global default hyperparameters for ModelTree | `uv run python examples/guides/hpo_global_defaults.py` |
| [`hpo_optuna.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hpo_optuna.py) | Hyperparameter search over the FULL ModelTree parameter surface with Optuna | `uv run --with optuna python examples/guides/hpo_optuna.py [n_trials]` |
| [`hpo_optuna_classification.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hpo_optuna_classification.py) | Full-Surface Hyperparameter Optimization for Binary & Multiclass Classification | `uv run --with optuna python examples/guides/hpo_optuna_classification.py` |
| [`hpo_optuna_defaults.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hpo_optuna_defaults.py) | Comprehensive HPO Campaign to evaluate and establish empirical global defaults for ModelTree | `uv run python examples/guides/hpo_optuna_defaults.py` |
| [`hpo_shapes.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/hpo_shapes.py) | HPO by data shape — one parameter at a time, raw data, real TabArena | `uv run python examples/guides/hpo_shapes.py` |
| [`inspection.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/inspection.py) | Inspection: metrics reports and every structural view of a fitted tree | `uv run --with pyarrow python examples/guides/inspection.py` |
| [`knn_leaf_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/knn_leaf_showcase.py) | Non-parametric KNN and Double-Weighted KNN (DW-KNN) leaf models showcase | `uv run python examples/guides/knn_leaf_showcase.py` |
| [`knob_tour.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/knob_tour.py) | Key-knob tour — every growth knob with real, deterministic output | `uv run python examples/guides/knob_tour.py` |
| [`leaf_family.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/leaf_family.py) | Comprehensive Tour of Distributional Leaf Families in mltreelib | `uv run python examples/guides/leaf_family.py` |
| [`metrics_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/metrics_showcase.py) | Every Metrics surface and every plot, in one runnable showcase | `uv run python examples/guides/metrics_showcase.py` |
| [`missing_routing.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/missing_routing.py) | Missing data routing, learned split directions, and surrogate splits | `uv run python examples/guides/missing_routing.py` |
| [`model_building.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/model_building.py) | Model building & predictions: every parameter and nuance the tree handles | `uv run --with pyarrow python examples/guides/model_building.py` |
| [`modeling_pathways.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/modeling_pathways.py) | Reproducible, synthetic examples for the practical modeling guides | `uv run python examples/guides/modeling_pathways.py` |
| [`optimize_generic.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/optimize_generic.py) | Tune ModelTree hyperparameters on real data with the generic optimizer | `uv run python examples/guides/optimize_generic.py` |
| [`pca_rotations_educational.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/pca_rotations_educational.py) | Educational Deep-Dive: Factor Rotations in Principal Component Analysis | `uv run python examples/guides/pca_rotations_educational.py` |
| [`plot_sklearn_comparisons.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/plot_sklearn_comparisons.py) | Generate scikit-learn style benchmark comparison figures using matplotlib | `uv run --with catboost --with lightgbm --with scikit-learn python examples/guides/plot_sklearn_comparisons.py` |
| [`practical_stump_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/practical_stump_showcase.py) | Explainable Decision Stumps & Frozen-Topology Retraining on Real Data | `uv run python examples/guides/practical_stump_showcase.py` |
| [`predictive_maintenance.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/predictive_maintenance.py) | Predictive Maintenance Case Study: Zero-Imputation Decision Trees on Scania Truck Telemetry | `uv run python examples/guides/predictive_maintenance.py` |
| [`real_data_workflow.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_data_workflow.py) | Real-data model and review example using TabArena Bank Customer Churn | `uv run python examples/guides/real_data_workflow.py` |
| [`real_survival_uplift.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_survival_uplift.py) | Evaluate survival and uplift on real datasets with held-out observations | `uv run python examples/guides/real_survival_uplift.py` |
| [`real_tree_studies.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_tree_studies.py) | Reproduce the held-out case studies in the practical guides and blog | `uv run python examples/guides/real_tree_studies.py` |
| [`real_unsupervised_workflow.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_unsupervised_workflow.py) | Benchmark unsupervised facades on fixed TabArena-v0.1 partitions | `uv run python examples/guides/real_unsupervised_workflow.py` |
| [`regression_real_and_synthetic.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/regression_real_and_synthetic.py) | Compare regression configurations on synthetic dirty data, then fit real data | `uv run python examples/guides/regression_real_and_synthetic.py` |
| [`review_queue_triage.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/review_queue_triage.py) | Review-queue anomaly triage at fixed reviewer capacity on seismic-bumps | `uv run python examples/guides/review_queue_triage.py` |
| [`rules_summary_knn_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/rules_summary_knn_showcase.py) | Showcase of C5.0 Rule Extraction, R/statsmodels Leaf Summaries, and Cubist k-NN Adjustment | `uv run python examples/guides/rules_summary_knn_showcase.py` |
| [`solvers_overview.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/solvers_overview.py) | Unified Solver Architecture Example in mltreelib | `uv run python examples/guides/solvers_overview.py` |
| [`stump_distributional_leaves.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/stump_distributional_leaves.py) | Showcase of Distributional & Survival Leaves in mltreelib | `uv run python examples/guides/stump_distributional_leaves.py` |
| [`survival_causal_survival_honest.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_causal_survival_honest.py) | Honest survival partitioning with adaptive and honest sample splitting | `uv run python examples/guides/survival_causal_survival_honest.py` |
| [`survival_competing_risks_pbc.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_competing_risks_pbc.py) | Survival and Competing Risks Modeling: Aalen-Johansen CIF & Gray's Test | `uv run python examples/guides/survival_competing_risks_pbc.py` |
| [`survival_flchain_mortality.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_flchain_mortality.py) | FLCHAIN Mortality Follow-up: Clinical Survival Modeling with Native Missing Values | `uv run python examples/guides/survival_flchain_mortality.py` |
| [`survival_uplift_evaluation.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_uplift_evaluation.py) | Held-out synthetic survival and randomized uplift evaluations | `uv run python examples/guides/survival_uplift_evaluation.py` |
| [`timeseries_forecasting.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/timeseries_forecasting.py) | End-to-end time series feature engineering and forecasting with ModelTree | `uv run python examples/guides/timeseries_forecasting.py` |
| [`two_controls_and_0d_showcase.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/two_controls_and_0d_showcase.py) | Two-control architecture, 0D leaf formulations, dual monotonicity, weights, and interaction constraints | `uv run python examples/guides/two_controls_and_0d_showcase.py` |
| [`two_stage_survival.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/two_stage_survival.py) | Customer segmentation on Online Retail II: unsupervised RFM clusters vs a spend tree, with a churn curve per segment | `uv run --with openpyxl --with matplotlib python examples/guides/two_stage_survival.py` |
| [`unified_task_facades.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/unified_task_facades.py) | Unified Task Facades Showcase: AnomalyModel, ClusterModel, RuleModel, ComponentModel | `uv run python examples/guides/unified_task_facades.py` |
| [`visualization.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/visualization.py) | Visualization for real work: graphviz tree diagrams + diagnostic plots | `uv run --with pygraphviz python examples/guides/visualization.py` |
| [`quickstart.py`](https://github.com/jkapila/mltreelib/blob/main/examples/quickstart.py) | mltreelib Quickstart: Fit a ModelTree on real benchmark data in seconds | `uv run python examples/quickstart.py` |
