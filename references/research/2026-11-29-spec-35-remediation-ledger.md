# Spec 35 Remediation Ledger — 2026-11-29

Baseline commit: `9d15225b` (`feat(spec-35): family summaries, causal linear leaf, string labels, and skill refresh`).
Historical baseline audit: [2026-11-29-spec-35-implementation-audit.md](2026-11-29-spec-35-implementation-audit.md).

## Spec Findings (F1–F14)

### F1 — Required inference is absent, while ridge inference is overstated
- **Status:** checked
- **Required behavior:** Suppress unsupported penalized, constrained, bounded, shrunk, and singular inference; implement valid Fisher-information covariance for all promised unpenalized parametric GLM families (`binomial`, `probit`, `poisson`, `gamma`, `tweedie`, `tobit`, `negbin`, `beta`); compare numerical results against independent calculations; do not withhold inference solely due to iterative fitting.
- **Reproduction and observed failure:** Unpenalized `binomial`/`probit`/`poisson`/`gamma`/`tweedie`/`tobit`/`negbin`/`beta` linear leaves printed `"estimates only"`, while `ModelTree(leaf="linear", l2=0.5)` printed OLS standard errors, t-statistics, and p-values; `compute_regression_summary` added `1e-6` diagonal jitter instead of rejecting singular designs.
- **Root cause and responsible layer:** `crates/mltreelib-core/src/node_stats.rs` (`fit_linear` computed OLS summary unconditionally; `compute_regression_summary` perturbed diagonals; `fit_glm_design` returned `summary: None`), `crates/mltreelib-core/src/solver/mod.rs` (`Lbfgs`, `NegativeBinomial`, `Beta` returned `summary: None`), and `crates/mltreelib-core/src/model_tree.rs` (`leaf_summary` did not gate on `l2`, `group_l2`, `shrinkage`, or `non_negative`).
- **Correction and commit hash:** Gated `fit_linear` summary on `l1==0 && l2==0 && !constrained && !with_indicators`; replaced `1e-6` jitter with Cholesky rank check returning `None` on singular designs; implemented `compute_glm_summary` using family-appropriate Fisher weights, dispersion ($\hat{\phi}=1$ for Binomial/Probit/Poisson/NB/Tobit, Pearson $\chi^2/\text{df}$ for Gamma/Tweedie, $1/(1+\phi)$ for Beta), and $z$/$t$ p-values; wired it into `fit_glm_design`, `Lbfgs`, `NegativeBinomial`, and `Beta`; gated `leaf_summary()` on `l1`, `l2`, `group_l2`, `shrinkage`, `monotone`, `non_negative`, and `Irls|Lbfgs` with specific unavailability reasons. Commit `cc3a564` (`cc3a564a2d842d0f66eeda76bff739299b3b3ab1`). Pre-Task-8 tightening: switched Gaussian OLS `compute_regression_summary` p-values to `GlmSummary::p_value_t(..., df_residuals)`, and updated `glm_extra.rs` (`NegativeBinomial`/`Beta`) to try unpenalized Cholesky first when `l2 == 0.0` and suppress `compute_glm_summary` when ridge stabilization fallback is triggered.
- **Tests, numerical evidence, and documentation checked:** Rust `inference_matches_fisher_for_unpenalized_glms_and_suppresses_penalized_singular` (2x2 Binomial Fisher SEs verified to `< 1e-9`, all 8 GLM families, `l2`/`l1`/`monotone`/`non_negative`/singular suppression); Python `test_glm_inference_and_penalized_suppression` in `tests/test_leaf_summaries_conformance.py`; updated `l2=0.0` in `rules_and_neighbors.rs`, `test_rules_and_neighbors.py`, `test_blog_examples.py`; full `cargo test --locked`, `pytest tests/ -q`, `run_snippets.py --check`, and `ruff check python/mltreelib/`.
- **Independent review result:** Reviewed by `research` subagent; findings (`shrinkage > 0` suppression, `with_indicators` unavailability wording, `tobit`/penalized-GLM Python tests) resolved and re-verified.
- **Remaining limitations:** None for parametric OLS/GLM inference gating; when `NegativeBinomial`/`Beta` falls back to ridge stabilization on collinear leaves, `summary` is suppressed.

### F2 — Several family summaries still omit what the leaf learned
- **Status:** checked
- **Required behavior:** Complete faithful family summaries for constant/robust, parametric linear/GLM, quantile (Powell sandwich), Huber (scale/delta/loss), MARS (basis, knots, interactions, RSS/GCV, post-selection inference limit), k-NN (global config + query neighbor IDs/distances/targets/weights/aggregation), Softmax (class ordering, parameterization, per-class terms), heteroscedastic (location/scale terms/links without unchecked coverage claims), survival (at-risk, events, estimable median, Greenwood 95% CI with assumptions), causal (effect function, arm support, honest vs adaptive behavior, Neyman `tau_se`), and standalone GAM (`summary(col_names=...)` without implied ModelTree wiring).
- **Reproduction and observed failure:** `leaf_summary()` omitted Huber scale/diagnostics, Quantile pinball loss and Powell sandwich SEs, MARS interaction/RSS/GCV and `mars_cols` feature mapping, k-NN query neighbor reconstruction (`explain_knn_row`), Softmax class ordering/parameterization, survival at-risk/events/Greenwood 95% CI, causal arm/estimation-sample/Neyman SE details, and GAM `summary()`; Python defaulted `leaf_solver` to `Lbfgs` for Quantile/Huber/Expectile/NB/Beta; `LeafFamily::Softmax` intercepted `LeafKind::Knn` in `fit_leaf_model`.
- **Root cause and responsible layer:** `crates/mltreelib-core/src/node_stats.rs` (`QuantileFitSummary`, `HuberFitSummary`, `SurvivalStats`, `CausalStats`, NB deviance `nb_alpha`), `crates/mltreelib-core/src/solver/mod.rs`, `crates/mltreelib-core/src/leaf.rs` (Greenwood SE, Neyman `tau_se`, `LeafKind::Knn` before Softmax), `crates/mltreelib-core/src/knn.rs` (`explain_query`, Softmax `predict` consistency), `crates/mltreelib-core/src/gam.rs` (`GamRegressor::summary`), `crates/mltreelib-core/src/model_tree.rs` (`leaf_summary`, `explain_knn_row`), and `crates/mltreelib-py/src/lib.rs` (`coerce_single_query_row`, `explain_knn`, `GamRegressor.summary`, `leaf_solver` defaults).
- **Correction and commit hash:** Implemented `QuantileFitSummary` (Powell kernel sandwich SEs), `HuberFitSummary`, survival `at_risk`/`events_at_time`/`survival_se` (Greenwood with `NaN`/`unavailable` when `nj == dj`)/`median_reached`, causal `tau_se` and `n_est` reporting, `LeafKnnModel::explain_query` + `ModelTree::explain_knn_row` + Python `explain_knn` / `leaf_summary(query=...)`, `GamRegressor::summary`, `mars_cols` feature index mapping, `na_coef` printing, NB `nb_alpha` deviance, constant leaf `mad`/`iqr`/range, and `LeafSolver::Irls` default for Quantile/Huber/Expectile/NB/Beta. Commit `b551159` (`b5511595`).
- **Tests, numerical evidence, and documentation checked:** Rust `faithful_family_summaries_cover_all_leaf_types_and_gam` (`93 passed` in `model_tree`, all `mltreelib-core` test binaries passed); Python `test_faithful_family_summaries_and_knn_query_gam_python` + 21 conformance tests in `tests/test_leaf_summaries_conformance.py` (`840 passed, 4 skipped` in `pytest tests/ -q`); `ruff check python/mltreelib/` passed; refreshed `docs/guides/regression.md`, `docs/guides/survival.md` (`run_snippets.py --check` passed on both), and `docs/reference/api/model-tree.md` (`gen_api_doc.py`).
- **Independent review result:** Reviewed by `research` subagent (`pro` model); 5 P1 findings (MARS `mars_cols`, k-NN Softmax predict/explain + Python `id_col`/multi-row, Causal `n_est`/honesty/`na_coef`, family/link/NB deviance/`na_coef` consistency, constant leaf stats/`Expectile`/fallback) and 5 P2 formatting/GAM/Greenwood findings resolved and re-verified.
- **Remaining limitations:** `solve_quantile_lbfgs` does not forward non-convergence to `compute_quantile_summary`; `apply_leaf_control` omits `expectile_tau`/`non_negative`/`nb_alpha`/`beta_phi`; Softmax summary omits per-class sample counts; `Lbfgs` solver branch in `solver/mod.rs` discards convergence flag before `compute_glm_summary`.

### F3 — ModelTree.report() labels root variance as final fitted loss
- **Status:** checked
- **Required behavior:** Report actual fitted objective loss (or explicitly unavailable `None`), remove unsupported hardcoded `converged=True`, check objective direction, and expand effective controller config.
- **Reproduction and observed failure:** `x=[[float(i)] for i in range(50)]`, `y=[2*r[0]+3 for r in x]`, `ModelTree(leaf="linear", l2=0, max_depth=0, min_rows=5, prune="none")` produced prediction RSS `0.0` while `report().to_dict()["objective"]["final_value"]` was `41650.0` and `diagnostics["converged"]` was `True`.
- **Root cause and responsible layer:** `crates/mltreelib-core/src/model_tree.rs` (`ModelTree::report` read `self.nodes[self.root].stats.sse` and hardcoded `converged: Some(true)` and `OptimizationDirection::Minimize` with a 9-key config subset).
- **Correction and commit hash:** Added `ModelTree::fitted_training_loss()` computing actual loss on `training_memory` using `self.params.tau` for `Quantile`, `self.params.nb_alpha` for `NegativeBinomial`, and clamped `Binomial` probabilities, returning `None` for causal/survival/softmax/heteroscedastic/Huber/odds/log-odds/unparameterized-NB/multi-output/non-finite cases; updated `retrain_weighted_named` to refresh `training_memory`; set `converged` from reachable leaf solver failures (`None` when not tracked, `Some(false)` on failure); set `Maximize` for causal/survival split criteria when scalar loss is `None`; expanded `controller.config` effective controls conditionally. Commit `41e7490` (`41e7490a63ff098060f2b6e08e9ae14d4b9b74b7`).
- **Tests, numerical evidence, and documentation checked:** Rust `report_reflects_fitted_loss_convergence_and_controls` (passed); Python `test_model_tree_report_fitted_loss_and_controls` (passed); full `cargo test --locked` (all Rust test binaries passed) and `pytest tests/ -q` (`829 passed, 4 skipped`); `scripts/docs/run_snippets.py` updated `docs/guides/classification.md` and `--check` passed; `ruff check python/mltreelib/` passed.
- **Independent review result:** Reviewed by `research` subagent; initial P1 findings (`LeafFamily::Quantile` hardcoded `0.5`, `NegativeBinomial` hardcoded `alpha=0.1`, `Huber` scale mismatch, `Odds`/`LogOdds` scale mismatch, stale `training_memory` in `retrain`, missing `tau`/`minprob` in `controller.config`) were all resolved and re-verified.
- **Remaining limitations:** `TrainingMemory` does not store sample weights `w`, so `fitted_training_loss` reports unweighted training loss/deviance; `converged` tracks hard leaf solver failures rather than iterative solver iteration-limit flags.

### F4 — String-label fitting leaves inconsistent fitted metadata
- **Status:** checked
- **Required behavior:** Reset inferred fitted metadata between fits, preserve explicit constructor settings, and support default binary string classification probability path.
- **Reproduction and observed failure:** Fitting `ModelTree(max_depth=0, min_rows=5, prune="none")` on `["a", "b"] * 45` then `["a", "b", "c"] * 30` produced `classes_ == ['a', 'b', 'c']` with 2-column probabilities; fresh default binary string-label fit kept `Gaussian` family and raised `ValueError` on `predict(kind="proba")`.
- **Root cause and responsible layer:** `crates/mltreelib-py/src/lib.rs` (`PyModelTree::fit` mutated `self.params` and `self.vocabs` in place, leaving `n_classes` and `leaf_family` from previous fits, and only set `gain=Gini` without `leaf_family=Binomial` for binary string labels).
- **Correction and commit hash:** Cloned `self.params` into local `fit_params` and reset `fit_vocabs` / `fit_dropped_indices` / `fit_dropped_names` per `fit()`, committing to `self` only on success; defaulted binary string classification (`labels.len() == 2 && LeafFamily::Gaussian`) to `LeafFamily::Binomial` + `GainFn::Gini`; updated `config()`, `retrain()`, and post-fit `coerce_rows` calls to read `t.params` without mutating constructor `self.params`. Commit `abf9b06` (`abf9b066f8d74545c0c4e14a7ca03f8da974dce4`).
- **Tests, numerical evidence, and documentation checked:** `tests/test_sanity_basics.py::test_string_class_labels_and_survival_policy` (`70 passed, 1 skipped` in `test_sanity_basics.py`; `835 passed` in full `pytest` prior to 1-line test key fix; `cargo test --locked` all passed; `run_snippets.py --check` passed; `ruff check python/mltreelib/` passed).
- **Independent review result:** Reviewed by `research` subagent; findings (`retrain` reading `b.params` and overwriting `b.params = t.params`, exception-safety of `dropped_indices`, `config()` reading constructor `self.params`, and missing explicit-constructor/binary-persistence tests) resolved and re-verified.
- **Remaining limitations:** `from_fitted_tree` initializes `self.params` from `tree.params.clone()`, so refitting a loaded model inherits the loaded model's fitted `params`; `dropped_indices`/`dropped_names` are not persisted in core `ModelTree`.

### F5 — Multiclass string probability metrics compare indices with names
- **Status:** checked
- **Required behavior:** Compare encoded targets with column indices in `_one_vs_rest` while displaying class names; complete label-aware plotting support.
- **Reproduction and observed failure:** `MetricsReport("classification", y_true=["a", "b", "c"] * 4, y_pred=["a", "b", "c"] * 4, proba=[[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]] * 4)` reported `n_positive=0`, `auc=None`, `average_precision=None`, and `brier=0.2716667` for every class; direct binary plot functions failed on string `y_true`.
- **Root cause and responsible layer:** `python/mltreelib/metrics_report.py` (`_one_vs_rest` compared integer-encoded `yt` against string display names `classes` via `t == cls`), and `python/mltreelib/plots.py` (ranking/calibration/lift plots passed raw string `y_true` to `Metrics()`).
- **Correction and commit hash:** Passed `label_names` to `_one_vs_rest` and compared `yt` against `k` when `label_names is not None` while keeping `cls` as display name; added `_encode_binary_labels(y_true, pos_label=None)` with `numbers.Real` NaN handling and wired it into `plot_roc`, `plot_pr`, `plot_cumulative_gain`, `plot_lift`, `plot_ks`, `plot_decile`, `plot_calibration`, `plot_response`, and `plot_double_lift`. Commit `ad653f3` (`ad653f38bcd9d74cdff6d79b7a5afcfcc490becb`).
- **Tests, numerical evidence, and documentation checked:** `tests/test_metrics_report.py::test_classification_multiclass_string_labels_one_vs_rest` (`n_positive=4`, `auc=1.0`, `average_precision=1.0`, `brier=0.005` per class, plus missing `y_true` and binary 1D `proba`); `tests/test_explainer.py` (all 9 label-aware plot functions, `pos_label` flipping, missing string labels, and error cases); full `pytest tests/ -q` and `ruff check python/mltreelib/` passed.
- **Independent review result:** Reviewed by `research` subagent; findings (`_encode_binary_labels` returning `y_true` instead of `vals`, `np.float32('nan')` handling, `plot_double_lift` support, and `pos_label`/missing/error tests) resolved and re-verified.
- **Remaining limitations:** Pre-existing Rust `classification_report` sizes `per_class` to `max(label)+1` for non-0-based numeric labels; `plot_pr` prevalence baseline filters missing `y_true` without filtering missing `scores`.

### F6 — Save/load preserves scores but loses the new public behavior
- **Status:** checked
- **Required behavior:** Persist or reconstruct schema, feature names, profiles, queues, and diagnostics across file and JSON round trips; verify parity of predictions, report dicts, summaries, names, and invalid-input errors; include `context` anomaly in engine matrix.
- **Reproduction and observed failure:** `ClusterModel._snapshot_state()` only persisted `{"labels": self.labels_}` (losing `_n_features`, `_feature_names`, `_cluster_profiles`, `_cluster_metrics`, `_cluster_warnings`, `_col_kinds`); `AnomalyModel._snapshot_state()` only persisted `threshold`/`strict`/`n_features` (losing `_feature_names`, `_top_cases`, `_n_train`, `_n_flagged`). Reloaded models accepted wrong-width queries and lost profiles/queues/flagged rates.
- **Root cause and responsible layer:** `python/mltreelib/cluster.py` (`_snapshot_state` / `_restore_snapshot_state`), `python/mltreelib/anomaly.py` (`_snapshot_state` / `_restore_snapshot_state`).
- **Correction and commit hash:** Persisted and validated `n_features`, `feature_names`, `col_kinds`, `cluster_profiles` (required keys), `cluster_metrics`, `cluster_warnings` in `ClusterModel` (also allowing `-1` noise labels in `_restore_snapshot_state`), and `feature_names`, `n_train`, `n_flagged` (`n_flagged <= n_train`), `top_cases` (required keys), and `state` dict/key guards in `AnomalyModel`, preserving backward compatibility with legacy v1 snapshots. Commit `df31ff4` (`df31ff4`).
- **Tests, numerical evidence, and documentation checked:** `tests/test_leaf_summaries_conformance.py::test_unsupervised_save_load_preserves_schema_profiles_queues_and_errors` (all 4 `ClusterModel` engines + all 8 `AnomalyModel` engines including `context`, `pca`, `nmf` across `save`/`load` and `to_json`/`from_json`, wrong-width `ValueError`, corrupted state rejection, legacy v1 compatibility); full `pytest tests/ -q` (`844 passed, 4 skipped`) and `ruff check python/mltreelib/` passed.
- **Independent review result:** Reviewed by `research` subagent (`pro` model, `1666259d`); 0 P1 findings; P2 guards (`state` dict/key check, `n_flagged <= n_train`, `len(col_kinds) == n_features`, required profile/case keys, legacy v1 tests) resolved and re-verified.
- **Remaining limitations:** `pca`/`nmf` snapshot loading envelope check before dispatch is scoped to Task 12 (F12).

### F7 — Cluster profiles count valid categorical values as missing
- **Status:** checked
- **Required behavior:** Separate missing detection from numeric conversion; represent categorical values with category counts and mode/prototype; ensure complete categorical values have zero missing rate.
- **Reproduction and observed failure:** Fitting `ClusterModel(kind="pct", ...)` on `[["a", 1.0], ["a", 1.2], ["b", 10.0], ["b", 10.2]] * 10` produced `missing_rate: [1.0, 0.0]`, `prototype: [None, ...]`, and `cat=NA` in `summary()`.
- **Root cause and responsible layer:** `python/mltreelib/cluster.py` (`_compute_profiles` tried `float(v)` on every cell and incremented `n_miss` on `TypeError`/`ValueError`).
- **Correction and commit hash:** Added `_is_missing_cell()` separating missingness (`None`, non-finite `numbers.Real`, `NAType`/`NaTType`) from numeric conversion; classified columns as `"categorical"` or `"numeric"` from `dtypes` or column values; computed deterministic mode (`(-count, key)`), `category_counts`, and `feature_kinds` for categorical columns; updated `summary()` to render categorical modes, counts, and `[miss=X%]` indicators. Commit `542b634` (`542b63458e27cf8596d892c81623b0f54a580dd9`).
- **Tests, numerical evidence, and documentation checked:** `tests/test_leaf_summaries_conformance.py::test_cluster_and_anomaly_reports_and_summaries` (mixed types, `dtypes=None` auto-detection, actual `None`/`NaN` missingness, lexicographic tie-breaking, all-missing cluster, numeric-coded categoricals); full `pytest tests/ -q`, `ruff check python/mltreelib/`, and `run_snippets.py --check`.
- **Independent review result:** Reviewed by `research` subagent; findings (explicit numeric `dtypes` guard, `np.bool_` handling, partial missingness visibility in `summary()`, tie-break/all-missing/auto-detection tests) resolved and re-verified.
- **Remaining limitations:** `summary()` still displays up to the first 4 features inline and `_cluster_profiles` is not yet embedded in `ModelReport` (addressed in Task 9 / F9 and Task 10 / F6).

### F8 — Causal linear leaves bypass configured design controls
- **Status:** checked
- **Required behavior:** Reuse `prepare_leaf_design` and `solve_leaf_problem` for both treatment arms; honor `leaf_cols`, `leaf_na_policy`, constraints, weights, and explicit penalties; remove the undocumented `0.01` `l2` floor; test known treatment effects, feature units, selected columns, missing policies, weights, and honest estimation.
- **Reproduction and observed failure:** Root-only `ModelTree(gain="causal", leaf="linear", leaf_cols="path_used", l2=0.0, max_depth=0)` produced feature-dependent CATE `[-4.99977, -3.99982, ...]`, and scaling `x` by `1e-5` under `l2=0.0` shrunk CATE to `~1e-5` due to `control.l2.max(1e-2)`.
- **Root cause and responsible layer:** `crates/mltreelib-core/src/leaf.rs` (`fit_leaf_model` causal linear block built `Gram` manually over all `active` columns, imputed arm means regardless of `leaf_na_policy`, passed empty monotone constraints, and enforced `reg = control.l2.max(1e-2)`) and `crates/mltreelib-core/src/node_stats.rs` (`predict_uplift_row` did not fall back to `c.tau` on `None` under `DropFallback`).
- **Correction and commit hash:** Replaced custom causal `Gram` builder with `fit_causal_arm` calling `prepare_leaf_design` + `solve_leaf_problem` for each arm (with empty-arm guard returning `None`); combined arm models over `union_cols` with exact `na_coef` for `ImputeLocal`/`Indicator`; updated `predict_uplift_row` to fall back to `c.tau` on `None` when `na_coef` and `feature_means` are empty. Commit `6a5af85` (`6a5af85b983fc1ac996f79876214055e1dd9862c`).
- **Tests, numerical evidence, and documentation checked:** Rust `causal_linear_honors_design_controls_scale_and_honesty` in `crates/mltreelib-core/tests/model_tree.rs` (exact `tau(x)=2x+1`, `1e-5` scale invariance, `PathUsed` at depth 0 and depth 1, `l2`/`l1` shrinkage, `DropFallback`/`ImputeLocal`/`Indicator` + empty-arm fallback, sample weights with poisoned `x<0` rows, honest estimation); Python `test_causal_linear_honors_controls_units_and_na_policy` in `tests/test_causal_tree.py`; full `cargo test --locked`, `pytest tests/ -q`, `run_snippets.py --check`, and `ruff check python/mltreelib/`.
- **Independent review result:** Reviewed by `research` subagent; findings (empty-arm `Indicator` guard, poisoned-row weights test, `ImputeLocal` value assertion, `Indicator` test, `PathUsed` depth-1 column exclusion test) resolved and re-verified.
- **Remaining limitations:** `leaf_monotone` and `non_negative` constrain each outcome arm independently rather than the difference $\beta_t - \beta_c$ directly; pre-existing insufficient-support honesty fallback uses structure rows when estimation rows are below `min_rows`.

### F9 — Structured reports omit required profiles and queues
- **Status:** checked
- **Required behavior:** Put cluster profiles and anomaly review queues into the shared `ModelReport` representation; render text, Markdown, dict, and JSON from those facts; include validity/stability and PCA/NMF anomaly behavior; avoid a second report implementation.
- **Reproduction and observed failure:** `ClusterModel.report` and `AnomalyModel.report` omitted `cluster_profiles` and `anomaly_queue` in `to_dict()`/`to_json()`/`to_markdown()`; `ClusterModel.summary()` truncated at 4 features and omitted validity/stability; `AnomalyModel.summary()` omitted per-case `threshold`; `AnomalyModel(kind="pca"|"nmf").report` returned `ComponentModel.report` without anomaly threshold/queue.
- **Root cause and responsible layer:** `crates/mltreelib-core/src/report.rs` (`ModelReport` lacked `cluster_profiles` and `anomaly_queue` fields/renderers), `crates/mltreelib-core/src/metrics.rs` (missing cluster validity/stability metrics), `python/mltreelib/report.py`, `python/mltreelib/cluster.py`, and `python/mltreelib/anomaly.py`.
- **Correction and commit hash:** Added `ClusterProfileRow` (`ProfileValue`) and `AnomalyQueueSection` (`AnomalyQueueCase`) to `mltreelib_core::report::ModelReport` with text/Markdown/JSON rendering (all features + `[miss=...]`, per-case `threshold`, Markdown escaping); implemented `adjusted_rand_index` and `cluster_silhouette` (missing-aware Gower distance with overflow/ragged guards) in Rust + PyO3; wired `silhouette` and 3-subsample `stability_ari` (with `metric=self.metric` and unavailability warnings) into `ClusterModel`; unified `ClusterModel.summary()` and `AnomalyModel.summary()` on `self.report.to_text(full=full)`; updated `AnomalyModel.report` for `pca`/`nmf` (forwarding component convergence/warnings/complexity) and `context`. Commit `5b61776` (`5b617765`).
- **Tests, numerical evidence, and documentation checked:** Rust `cluster_validity_ari_silhouette_and_report_tables` in `crates/mltreelib-core/tests/metrics.rs` (exact Gower silhouette `1.0`, ARI `n<=1`, ragged/overflow/constant-cat guards, JSON/Markdown/text parity; all `mltreelib-core` tests passed); Python `test_structured_reports_include_profiles_queues_validity_and_pca_nmf` in `tests/test_leaf_summaries_conformance.py` (`pct`, `hdbscan` with `manhattan`, `cltree`, `urf`, `eif`/`det`/`hst`/`rct`/`active`/`pca`/`nmf`; `841 passed, 4 skipped` in `pytest tests/ -q`); `ruff check python/mltreelib/` passed.
- **Independent review result:** Reviewed by `research` subagent (`pro` model, `87e600fd`); P1 (`metric=self.metric` in subsample refit) and P2s (ARI `n<2`, silhouette overflow/ragged/constant-cat guards, PCA/NMF diagnostics forwarding, `missing_policy`, Markdown escaping, `allow_nan=False`, `_core.pyi` stubs, expanded Rust/Python tests) resolved and re-verified.
- **Remaining limitations:** Persistence of `_cluster_profiles`/`_top_cases`/`_n_flagged` across `save`/`load` is deferred to Task 10 (F6).

### F10 — Anomaly diagnostics and driver wording overstate their evidence
- **Status:** checked
- **Required behavior:** Share effective cutoff and comparator with prediction; label marginal z-scores as standardized deviations (not model attribution); state unsupported categorical or engine explanations explicitly; test zero contamination, tied scores, and categorical data.
- **Reproduction and observed failure:** `AnomalyModel(kind="eif", contamination=0.0, max_depth=4, min_rows=5)` on 40 rows flagged 15 rows in `predict()` using fallback cutoff `0.5`, while `report` reported `n_flagged=0`, `flagged_rate=0.0`, `threshold=0.0`, and `summary()` labeled marginal z-scores as `Leading Features`.
- **Root cause and responsible layer:** `python/mltreelib/anomaly.py` (`_compute_top_cases` and `report` checked `self._threshold is not None` instead of sharing `predict()`'s `0.5` fallback and comparator; `summary()` labeled marginal z-scores as `Leading Features`).
- **Correction and commit hash:** Added `_effective_threshold()` shared by `predict()`, `_compute_top_cases()`, and `report`; excluded `context` from tabular `threshold`/`n_flagged` metrics; relabeled queue column as `Standardized Deviations (|z|)` with explicit note that values are marginal numeric `|z|` deviations (not engine attribution) or unavailable for categorical-only/context inputs; updated `docs/guides/anomaly.md`. Commit `d25d299` (`d25d299fdaf0b7a75f5c729ad5044d000c5ab619`).
- **Tests, numerical evidence, and documentation checked:** `tests/test_leaf_summaries_conformance.py` (`contamination=0.0` with `threshold=0.5` and `n_flagged == sum(predict)`, tied scores with `flagged_ties == 2` and `score(x) > threshold`, categorical-only and `context` engine limits); `docs/guides/anomaly.md` snippet regenerated; full `pytest tests/ -q`, `ruff check python/mltreelib/`, and `run_snippets.py --check`.
- **Independent review result:** Reviewed by `research` subagent; findings (per-row `explanation_note`, `np.bool_` / `OverflowError` guards, strict tie-break and `context` assertions) resolved and re-verified.
- **Remaining limitations:** `pca`/`nmf` `AnomalyModel.report` still delegates to `ComponentModel.report` (addressed in Task 9 / F9); `_top_cases` is not yet embedded in `ModelReport` (Tasks 9–10).

### F11 — survival_threshold returns invalid or infeasible selections
- **Status:** pending
- **Required behavior:** Share argument validation; reject invalid horizons, event codes, and infeasible `min_flagged`; define threshold-selection objective precisely; reuse/extend Rust survival primitives.
- **Reproduction and observed failure:** Pending.
- **Root cause and responsible layer:** `python/mltreelib/metrics_report.py`, `crates/mltreelib-core/`
- **Correction and commit hash:** Pending.
- **Tests, numerical evidence, and documentation checked:** Pending.
- **Independent review result:** Pending.
- **Remaining limitations:** Pending.

### F12 — PCA/NMF snapshot loading bypasses envelope version checks
- **Status:** pending
- **Required behavior:** Apply common envelope/version checks before engine dispatch; include context anomaly in engine matrix.
- **Reproduction and observed failure:** Pending.
- **Root cause and responsible layer:** `python/mltreelib/anomaly.py`
- **Correction and commit hash:** Pending.
- **Tests, numerical evidence, and documentation checked:** Pending.
- **Independent review result:** Pending.
- **Remaining limitations:** Pending.

### F13 — The clinical comparison learns its imputer from test data
- **Status:** checked
- **Required behavior:** Split once, learn baseline medians/modes only from training rows, apply to test rows, use dataset loader API, rerun comparison and figures, and audit clinical field claims.
- **Reproduction and observed failure:** Earlier `examples/guides/clinical_triage_missing_labs.py` computed medians/modes on the full `df` before splitting and used a repo-relative parquet path.
- **Root cause and responsible layer:** `examples/guides/clinical_triage_missing_labs.py` (pre-split imputation and path handling) and `docs/blog/clinical-triage-rules-with-missing-labs.md`.
- **Correction and commit hash:** Already remediated in maintainer's working tree: `examples/guides/clinical_triage_missing_labs.py` now loads via `dataset_path("Diabetes130US")`, splits once via `ds_raw.split(test_size=0.25, stratify=True, seed=42)`, learns medians/modes on `train_raw` only in `imputed_baseline(train_raw, test_raw)` (without mutating `train_raw`/`test_raw`), and regenerates `docs/assets/guides/blog-clinical-triage.svg` and `docs/assets/guides/blog-clinical-missingness.svg`. Held uncommitted in working tree per maintainer instruction ("working on blog post separately / do not commit documentation part").
- **Tests, numerical evidence, and documentation checked:** Executed `uv run --offline python examples/guides/clinical_triage_missing_labs.py` (`Diabetes130US` 71,518 rows, 48 cols, 137,663 missing cells; train=53,638, test=17,880, test_events=1,573; Native AUC=0.6278, PR-AUC=0.1366, Brier=0.0783, LogLoss=0.2873 vs Imputed AUC=0.6284, PR-AUC=0.1367, Brier=0.0783, LogLoss=0.2871; top missing fields `weight` 96.01%, `medical_specialty` 48.21%, `payer_code` 43.41%, `race` 2.72%, `diag_3` 1.71%, `diag_2` 0.41%); `uv run --offline pytest tests/test_blog_real_data.py -q` (`3 passed`) and `ruff check` passed.
- **Independent review result:** Verified directly by execution and unit tests; no separate subagent edit needed since blog/example files are maintainer-owned in working tree.
- **Remaining limitations:** Blog post and example/asset changes remain uncommitted in the working tree per maintainer instruction.

### F14 — Documentation completion exceeds what the gates exercise
- **Status:** pending
- **Required behavior:** Enrich five agreed older posts, connect new examples/claims to generated output, implement `scripts/docs/stamp_dates.py` and CI check, finish date/version metadata, and update spec status/issue tables.
- **Reproduction and observed failure:** Pending.
- **Root cause and responsible layer:** `docs/blog/`, `scripts/docs/`, `specs/`
- **Correction and commit hash:** Pending.
- **Tests, numerical evidence, and documentation checked:** Pending.
- **Independent review result:** Pending.
- **Remaining limitations:** Pending.

## Standards Findings (T1–T4)

### T1 — Rust owns algorithms; new core capability needs Rust tests
- **Status:** pending
- **Required behavior:** Add Rust core tests in `crates/mltreelib-core/tests/` alongside public Python tests for new/fixed core capabilities.

### T2 — Python is a thin shell
- **Status:** pending
- **Required behavior:** Reuse existing core survival primitives or extend Rust layer for KM/Greenwood policy calculations and threshold optimization.

### T3 — Definition of done rules 4–6: generated output, real data, gates
- **Status:** pending
- **Required behavior:** Use loaders and generated `<!-- run -->` output; rerun clinical comparison and pass all doc gates.

### T4 — Testing Decisions and contributing/testing.md
- **Status:** pending
- **Required behavior:** Assert numerical fields, controls, loaded errors, input preservation, and deterministic reports.
