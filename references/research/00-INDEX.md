# Master Research Index & Architecture Taxonomy

**Updated**: 2026-11-22
**Curators**: Jitin Kapila & Antigravity  
**Repository**: `mltreelib` (`crates/mltreelib-core`, `crates/mltreelib-py`, `python/mltreelib`)  
**Mission**: Advance tree and ensemble methods beyond flat tabular heuristics by unlocking **categorical, grouped, hierarchical, longitudinal, and structural signal**.

---

## 1. Thematic Research Map (24 Foundation Documents)

```
                                  MLTREELIB RESEARCH REPOSITORY
                                                │
   ┌────────────────────┬───────────────────────┼───────────────────────┬────────────────────┐
   ▼                    ▼                       ▼                       ▼                    ▼
[Pillar 1: Core      [Pillar 2: Split       [Pillar 3: Longitudinal, [Pillar 4: Sequence, [Pillar 5: Cross-
 Engine & Mechanics]  Families & Distr.]     Panel & Time Series]     Tries & Retrieval]   Paradigm & Unsupervised]
 • Tabular vs FM      • Split Survey         • Wide Panel Trees       • Context Trees      • Cross-Paradigm AI Map
 • Linear Scan Opt    • Distributional/Surv. • VAR / VECM Feasibility • Suffix Tries/TDM   • TDA, Copulas & Anomalies
 • Earth/MARS Port    • NGBoost Deep Dive    • Tensor / Bilinear MAR  • Dynamic Decay Rec  • Tree-Based Clustering
 • C5.0/Cubist Parity • Preselect Catalog    • Jitin Methods Map      • TrieKNN Structure  • GritBot Source Analysis
```

### Pillar 1: Core Tree Mechanics, Replications & Performance
1. [tree-vs-foundation-tabular.md](file:///mnt/d/Programs/mltreelib/references/research/tree-vs-foundation-tabular.md): Core thesis: Tabular Foundation Models (TFMs) vs modern tree ensembles on hierarchical/grouped data.
2. [jkapila-methods-map.md](file:///mnt/d/Programs/mltreelib/references/research/jkapila-methods-map.md): Architectural roadmap connecting DAR, TrieKNN, CrossTab Sparsity, pygemodels, and tree builders.
3. [dataset-component-design.md](file:///mnt/d/Programs/mltreelib/references/research/dataset-component-design.md): Synthetic benchmark generator with adjustable categorical, grouped, and hierarchical signal.
4. [ours-vs-c5-cubist.md](file:///mnt/d/Programs/mltreelib/references/research/ours-vs-c5-cubist.md): Structural comparison against RuleQuest C5.0 and Cubist classics.
5. [mars-port-plan.md](file:///mnt/d/Programs/mltreelib/references/research/mars-port-plan.md): Porting Multivariate Adaptive Regression Splines (Earth) into Rust.
6. [2026-10-31-incremental-linear-scan-speedup.md](file:///mnt/d/Programs/mltreelib/references/research/2026-10-31-incremental-linear-scan-speedup.md): Numerical streaming formulation achieving $O(N)$ split scans.
7. [2026-10-31-simplification-audit.md](file:///mnt/d/Programs/mltreelib/references/research/2026-10-31-simplification-audit.md): Codebase health and structural pruning analysis.
8. [2026-11-01-top5-and-earth-architectural-analysis.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-01-top5-and-earth-architectural-analysis.md): Architectural benchmark of Earth, EBM, C5.0, Cubist, and GritBot.
9. [knob-gap-review.md](file:///mnt/d/Programs/mltreelib/references/research/knob-gap-review.md): Parameter mapping and feature parity across C5.0, Cubist, and XGBoost/LightGBM.
10. [2026-11-01-gold-standard-hierarchical-macro-micro-routing.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-01-gold-standard-hierarchical-macro-micro-routing.md): **Gold Standard Architecture**: Two-tier macro-tree segmentation with decoupled micro-leaf retrain and primary-key entity routing.
11. [2026-11-17-ranger-and-grf-forest-mechanisms.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-17-ranger-and-grf-forest-mechanisms.md): **Ranger and GRF Mechanics**: Probability Estimation Trees, zero-copy pointer partitioning, Fisher target-ordered splits, Adaptive Kernel Weights, Honest Partitioning, and Gradient-Based Splitting.
12. [2026-11-17-modern-glm-solvers-and-optimization-landscape.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-17-modern-glm-solvers-and-optimization-landscape.md): **Modern GLM Solvers & Optimization Landscape**: Beyond naive IRLS to L-BFGS, Coordinate Descent, and FastGLM for high-dimensional leaf model fitting.
13. [2026-11-17-multiclass-split-optimization-methods.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-17-multiclass-split-optimization-methods.md): **Multiclass Tree Split Optimization**: From Naive $O(N^2)$ to Streaming Histograms, Binned Gradients, and Softmax Quantization.
14. [2026-11-18-knn-variants-and-leaf-dwknn-spec.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-18-knn-variants-and-leaf-dwknn-spec.md): **KNN Taxonomy and Leaf-Node DW-KNN Specification**: Double-Weighted KNN (Distance Consistency + Neighbor Validity, arXiv:2512.08956), non-parametric tree leaves, Gower metrics, and `mltreelib-core` engine design.

### Pillar 2: Distributional, Survival & Specialized Split Families
10. [split-criteria-survey.md](file:///mnt/d/Programs/mltreelib/references/research/split-criteria-survey.md): Comprehensive survey of tree splitting criteria (Gini, Entropy, MSE, Poisson, Gamma).
11. [2026-11-01-distributional-and-survival-split-criteria.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-01-distributional-and-survival-split-criteria.md): Mathematical derivations for Survival (Log-Rank & Martingale), Multiclass Softmax, Tweedie, and NGBoost Heteroscedastic leaves.
12. [ngboost-deep-dive.md](file:///mnt/d/Programs/mltreelib/references/research/ngboost-deep-dive.md): Probabilistic prediction via natural gradient tree boosting over multi-parameter distributions.
13. [categorical-encoding-research.md](file:///mnt/d/Programs/mltreelib/references/research/categorical-encoding-research.md): Cardinality thresholds, target encoding, and partition algorithms for categorical features.
14. [preselection-and-expert-thesis.md](file:///mnt/d/Programs/mltreelib/references/research/preselection-and-expert-thesis.md): Pre-selection and mixture-of-experts routing in trees.
15. [preselect-preprocessing-catalog.md](file:///mnt/d/Programs/mltreelib/references/research/preselect-preprocessing-catalog.md): Catalog of feature filter heuristics and ranking metrics.

### Pillar 3: Longitudinal, Panel, and Multi-Horizon Time Series
16. [2026-11-01-longitudinal-wide-format-trees-and-time-series.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-01-longitudinal-wide-format-trees-and-time-series.md): Wide vs Long format trade-offs in retail forecasting (M5), multi-output vector splits, and zero-copy Rust buffers.
17. [2026-11-01-var-vecm-panel-trees-feasibility.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-01-var-vecm-panel-trees-feasibility.md): Vector Autoregressive (VAR), Vector Error Correction (VECM), and Panel Fixed Effects / Arellano-Bond GMM trees with effort estimation.
18. [2026-11-01-niche-tensor-matrix-functional-panel-trees.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-01-niche-tensor-matrix-functional-panel-trees.md): Multi-way Tensor Decision Trees (TT), Bilinear Matrix Autoregression (MAR), Dynamic Factor Trees, and Rough Path Signatures.

### Pillar 4: Sequence Suffix Trees, Tries & Deep Retrieval
19. [2026-11-01-context-trees-and-suffix-trie-siblings.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-01-context-trees-and-suffix-trie-siblings.md): Comprehensive survey of Context Tree Weighting (CTW), BCT, PCT, Suffix Tries, and connection to TrieKNN.
20. [tree-decay-sequential-rec-survey.md](file:///mnt/d/Programs/mltreelib/references/research/tree-decay-sequential-rec-survey.md): Dynamic temporal decay, Alibaba TDM / TDR deep hierarchical retrieval, and cognitive forgetting curves.
21. [model-tree-survey.md](file:///mnt/d/Programs/mltreelib/references/research/model-tree-survey.md): Survey of M5/M5P, Cubist, and linear model trees.

### Pillar 5: Cross-Paradigm Frontiers (RL, CI, Logic, Copulas, TDA & Clustering)
22. [2026-11-01-advanced-tree-frontiers-tda-copulas-anomalies.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-01-advanced-tree-frontiers-tda-copulas-anomalies.md): Contextual anomaly detection (**GritBot**), Density Estimation Trees (**DET**), Vine Copulas (R-Vines), TDA Persistent Homology, and Tree-Wasserstein optimal transport.
23. [2026-11-01-cross-paradigm-ai-trees-survey.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-01-cross-paradigm-ai-trees-survey.md): Trees across Reinforcement Learning (FQI, RLT, VIPER), Causal Inference (Honest IV-Forests), Symbolic Logic (TILDE), Operations Research (MIP Learn-to-Branch), and Probabilistic Circuits (Generative Forests GeFs).
24. [2026-11-01-tree-based-clustering-frontiers.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-01-tree-based-clustering-frontiers.md): Unsupervised Random Forest Proximities, Predictive Clustering Trees (PCT), Jitin's Evidence Tree Clustering (Polychoric Odds), and Random Projection Trees.
25. [2026-11-21-anomaly-detection-implementation-landscape.md](references/research/2026-11-21-anomaly-detection-implementation-landscape.md): Implementation landscape for ECOD/COPOD, LODA, Matrix Profile, explainability, streaming, grouped, hierarchical, and time-series anomaly detection.
26. [2026-11-21-clustering-implementation-landscape.md](references/research/2026-11-21-clustering-implementation-landscape.md): Explainable k-means trees, Gower k-medoids/k-prototypes, convex clustering, spectral proximity clustering, evidence accumulation, and optimal multi-way clustering.
27. [2026-11-21-optimization-solvers-implementation-landscape.md](references/research/2026-11-21-optimization-solvers-implementation-landscape.md): FISTA, bounded exact trees, convex-clustering solvers, PSO, island models, DE/CMA/ES variants, NSGA-II/III, MOEA/D, and optional MIP/SAT backends.
28. [2026-11-21-general-solver-api-roadmap.md](references/research/2026-11-21-general-solver-api-roadmap.md): Public bounded optimization module design, selected algorithms, Rust/Python interfaces, adapters, use cases, and delivery sequence.
29. [2026-11-21-association-rule-mining-landscape.md](references/research/2026-11-21-association-rule-mining-landscape.md): FP-growth, Eclat, closed itemsets, tabular and neurosymbolic ARM, associative classifiers, sequential patterns, and separate rules-module architecture.
30. [2026-11-21-discriminant-analysis-leaf-landscape.md](references/research/2026-11-21-discriminant-analysis-leaf-landscape.md): LDA, QDA, RDA, sparse and robust discriminant analysis, Community Bayes, EFDA, and leaf implementation ladder.
31. [2026-11-21-naive-bayes-bayesian-leaf-landscape.md](references/research/2026-11-21-naive-bayes-bayesian-leaf-landscape.md): Categorical, Gaussian and mixed NB leaves; NB-tree; AODE, TAN, KDB, generalized and neural Bayesian classifiers.
32. [2026-11-21-core-ml-leaf-family-gap-analysis.md](references/research/2026-11-21-core-ml-leaf-family-gap-analysis.md): Remaining core ML leaf gaps including ordinal regression, GAMs, mixtures, prototypes, kernels, Gaussian processes, and structured leaves.
33. [2026-11-21-component-analysis-and-unified-model-reports.md](references/research/2026-11-21-component-analysis-and-unified-model-reports.md): Consolidated PCA, SVD, whitening, FastICA, NMF, anomaly/clustering adapters, SVM difficulty, and common objective/learner/controller/diagnostics reports.
34. [2026-11-21-generic-global-and-constrained-solvers.md](references/research/2026-11-21-generic-global-and-constrained-solvers.md): Bounded simulated annealing, basin hopping, and COBYLA as the one nonlinear constraint solver, with dependency order, seam requirements, reuse decision against the `basin` and `cobyla` crates, and verification rules.
35. [2026-11-21-regression-algorithm-landscape.md](references/research/2026-11-21-regression-algorithm-landscape.md): Regression algorithms beyond OLS, ridge, lasso, and elastic net, covering quantile and expectile regression, multivariate Huber with scale, NNLS, group and sparse-group lasso, GAM, negative binomial and beta GLMs, plus out-of-scope decisions and a seven-phase build sequence. Addendum: the shipped spec adds a group-metadata phase and a binned-split-evaluation phase.
36. [2026-11-22-forest-methods-landscape.md](references/research/2026-11-22-forest-methods-landscape.md): **Forest Methods Landscape**: Breiman RF, ExtraTrees, ranger defaults, GRF honest forests, local linear forests, Cubist committees and the two distinct smoothing algorithms, Friedman GBDT, forest API surfaces across scikit-learn/ranger/tidymodels/MLJ/grf/EconML/CausalML, benchmark evidence, and the Cubist-versus-GRF-versus-RF differentiation.
37. [2026-11-22-ensemble-families-and-api-architecture.md](references/research/2026-11-22-ensemble-families-and-api-architecture.md): **Ensemble Families and API Architecture**: bagging mechanics and the stability condition, the bagging-to-boosting boundary with iterated bagging and double bagging, random-subspace and rotation forests, stability selection, voting and stacking, cross-validation machinery, the Bayesian bootstrap, `caret` and `baguette` semantics, sklearn ensemble APIs, and the three-family public surface precedent.
38. [2026-11-22-boosting-methods-landscape.md](references/research/2026-11-22-boosting-methods-landscape.md): **Boosting Methods Landscape**: Friedman's functional gradient descent, DART with the paper's drop and rescale mechanics, LightGBM's gbdt/dart/rf modes and GOSS, CatBoost ordered boosting and oblivious trees, XGBoost's gblinear and monotone-constraint enforcement, EBM and GA²M as an interpretability comparator, ChimeraBoost as a repository rather than a paper, and implementation feasibility on the library's existing tree engine.
39. [2026-11-22-bayesian-tree-ensembles-landscape.md](references/research/2026-11-22-bayesian-tree-ensembles-landscape.md): **Bayesian Tree Ensembles**: BART's model, priors, Metropolis-Hastings sampler, and package defaults, XBART's grow-from-root proposal and its non-posterior status, Bayesian CART, monotone BART, variable selection under Bayesian priors, GP and treed-GP hybrids, causal and survival BART, and why BART is neither bagging nor boosting.

### Pillar 6: Ecosystem, Positioning, Audits & Search Intent
40. [2026-11-12-mltreelib-relevance-and-ecosystem.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-12-mltreelib-relevance-and-ecosystem.md): Competitive landscape vs LightGBM, CatBoost, Scikit-learn, and TabNet.
41. [2026-11-12-microprediction-positioning-patterns.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-12-microprediction-positioning-patterns.md): Streaming prediction patterns and micro-forecasting integrations.
42. [2026-11-12-modularity-coverage-audit.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-12-modularity-coverage-audit.md): Codebase modularity, dependency boundaries, and test coverage audit.
43. [2026-11-16-seo-keyword-volume-and-search-intent.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-16-seo-keyword-volume-and-search-intent.md): Live Google US search volumes via `treg` (Serpstat) and high-intent keyword mapping for mltreelib.
44. [2026-11-16-tree-use-cases-prediction-explanation-intervention.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-16-tree-use-cases-prediction-explanation-intervention.md): Use-case keyword volumes across Prediction (risk/fraud/churn), Explanation (glass-box/rules/auditing), and Intervention (uplift/CATE/policy learning).
45. [2026-11-16-global-regional-search-volumes-and-commercial-pockets.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-16-global-regional-search-volumes-and-commercial-pockets.md): Regional search volume and commercial intent analysis across India, UK, EU, UAE, and US.
46. [2026-11-16-competitor-landscape-and-bowling-pin-strategy.md](file:///mnt/d/Programs/mltreelib/references/research/2026-11-16-competitor-landscape-and-bowling-pin-strategy.md): Competitor vulnerabilities (Scikit-Learn, LightGBM, XGBoost, CatBoost) and the staged Bowling Pin Wedge Strategy.

---

## 2. Top 10 High-Impact Implementations for `mltreelib`

These 10 concrete implementations operationalize >85% of the theoretical advances surveyed:

```
                               TOP 10 IMPLEMENTATION ROADMAP
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │                                 CORE SUPERVISED ENGINES                                │
 │  [1. Model Tree (Cubist/AR)]  [2. Direct Multi-Output MIMO]  [3. Distributional/Tweedie]│
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │                               LONGITUDINAL & PANEL SUITE                               │
 │  [4. Panel Fixed Effects Tree]      [5. Bilinear Matrix AR & Path Signatures]          │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │                           UNSUPERVISED & DATA AUDITING SUITE                           │
 │  [6. GritBot Contextual Auditor]    [7. Unsupervised RF & Predictive Clustering (PCT)] │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │                         PROBABILISTIC, CAUSAL & STRUCTURED TRIES                       │
 │  [8. Generative Circuits (GeFs)]   [9. Honest Causal Forests]   [10. TrieKNN Index]    │
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

---

### Implementation 1: Parametric Model Tree Engine (Cubist + Local AR/Trend Leaves)
* **What**: Extends `crates/mltreelib-core/src/model_tree.rs` to fit Ridge-regularized parametric models inside leaves.
* **Why**: Solves the fundamental failure of flat trees on $I(1)$ non-stationary time series; extrapolates trends smoothly.
* **Math**: Leaf solves $\hat{\boldsymbol{\beta}}_L = (\mathbf{X}_L^T \mathbf{X}_L + \lambda \mathbf{I})^{-1} \mathbf{X}_L^T \mathbf{y}_L$ using existing `faer::llt` Cholesky.

---

### Implementation 2: Direct Multi-Output / MIMO Tree Engine (Vector Leaves)
* **What**: Multi-target tree predicting an $H$-dimensional trajectory vector $\hat{\mathbf{y}} \in \mathbb{R}^H$ at each leaf.
* **Why**: Native multi-horizon forecasting (e.g. 28-day M5) without compounding recursive error or 28 separate models.
* **Math**: Split criterion minimizes the trace of covariance matrix: $\Delta I = \sum_{h=1}^H \text{VarReduction}(y_{\cdot, h})$ via SIMD dot products.

---

### Implementation 3: Panel Fixed-Effects Tree Engine (`PanelTree`)
* **What**: Ingests wide contiguous buffers ($N \times T$) and fits tree models with within-group demeaning.
* **Why**: Eliminates the 60-million-row memory explosion of melted long formats; controls for unobserved entity heterogeneity $\alpha_i$ without incidental parameter overfitting.
* **Math**: $\tilde{y}_{it} = y_{it} - \bar{y}_i$, $\tilde{\mathbf{x}}_{it} = \mathbf{x}_{it} - \bar{\mathbf{x}}_i$. Recovers entity intercept as $\hat{\alpha}_i = \bar{y}_i - \bar{\mathbf{x}}_i^T \hat{\boldsymbol{\beta}}$.

---

### Implementation 4: GritBot Contextual Anomaly & Data Quality Auditor
* **What**: Pure Rust replication of Quinlan's GritBot engine (`references/sources/extracted/GritBot`).
* **Why**: Standard Isolation Forests only find global outliers; GritBot finds contextual errors (`attribute anomalous given condition subgroup`), outputting human-readable forensic rules.
* **Math**: Builds rule subsets; standardizes continuous values: $\frac{|x_{ij} - \mu_{j,\text{sub}}|}{\sigma_{j,\text{sub}}} > \kappa$.

---

### Implementation 5: Unsupervised Random Forest Proximity & Predictive Clustering (PCT)
* **What**: Unsupervised clustering via the Synthetic Null trick (Breiman) and Predictive Clustering Trees (Blockeel).
* **Why**: Solves K-Means' lack of interpretability and failure on mixed types. Every cluster is defined by an exact logical rule with a scale-invariant proximity matrix.
* **Math**: Permute features independently to generate synthetic Class 0; cluster on dissimilarity $\mathbf{D} = \sqrt{1 - \mathbf{P}}$.

---

### Implementation 6: Generative Random Forests as Probabilistic Circuits (GeFs)
* **What**: Maps tree leaves to univariate density estimators, converting decision trees into tractable Sum-Product Networks.
* **Why**: Grants decision trees exact analytical marginalization $P(X_1 \mid X_5)$ in linear time and native missing-value inference without imputation.

---

### Implementation 7: Distributional & Survival Split Engine (Tweedie + Martingale)
* **What**: Expands `criteria.rs` beyond MSE/Gini to Tweedie ($1 < p < 2$) for zero-inflated demand, and Martingale residuals for right-censored survival curves.
* **Why**: Captures intermittent zero-spike retail sales and time-to-event attrition in linear $O(N)$ streaming time.

---

### Implementation 8: Rough Path Signatures Engine (`timefeat::signatures`)
* **What**: Computes truncated iterated path integrals ($S_M(X)$) of continuous multi-channel streams in pure Rust (~250 LOC).
* **Why**: Exposes non-linear cross-channel interaction momentum (e.g. price elasticity $\int y_t d\text{price}_t$) directly to tree split scans with complete invariance to sampling frequency.

---

### Implementation 9: Honest Causal Forests (GRF / CATE Estimation)
* **What**: Generalized Random Forests with sample-splitting honesty (Athey & Wager).
* **Why**: Unbiased non-parametric estimation of Heterogeneous Treatment Effects ($\hat{\tau}(x)$) with valid asymptotic Gaussian confidence intervals.

---

### Implementation 10: Structured Categorical Suffix & Prefix Tries (TrieKNN / CTW)
* **What**: Ingests categorical hierarchies and temporal symbol histories as prefix/suffix tries with leaf-local regression.
* **Why**: Realizes Jitin's TrieKNN and Willems' Context Tree Weighting, unlocking deep hierarchical signal without one-hot dimensionality blowups.

---

## 3. Engineering Sizing & Feasibility Overview

| # | Implementation Name | Target Module | Est. Pure Rust LOC | Timeline | Crate Dependencies |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Parametric Model Tree (Cubist/AR)** | `model_tree.rs`, `leaf.rs` | ~450 LOC | 2 weeks | `faer` (already present) |
| **2** | **Direct Multi-Output MIMO Tree** | `split.rs`, `node_stats.rs` | ~350 LOC | 1–2 weeks | Pure Rust / SIMD |
| **3** | **Panel Fixed-Effects Tree** | `econometrics/panel.rs` | ~500 LOC | 2 weeks | `faer` (already present) |
| **4** | **GritBot Contextual Auditor** | `audit/gritbot.rs` | ~400 LOC | 2 weeks | Pure Rust |
| **5** | **Unsupervised RF & PCT Clustering** | `cluster/mod.rs` | ~450 LOC | 1–2 weeks | Pure Rust |
| **6** | **Generative Forests (Circuits)** | `prob/circuit.rs` | ~500 LOC | 2 weeks | Pure Rust |
| **7** | **Distributional Tweedie/Survival** | `criteria.rs`, `family.rs` | ~300 LOC | 1 week | `statrs` (already present) |
| **8** | **Path Signatures Engine** | `timefeat.rs` | ~250 LOC | 1 week | Pure Rust |
| **9** | **Honest Causal Forests** | `causal/forest.rs` | ~600 LOC | 2–3 weeks | Pure Rust |
| **10** | **TrieKNN / Suffix Context Trie** | `trie/mod.rs` | ~350 LOC | 1–2 weeks | Pure Rust |

- `2026-11-26-business-topic-coverage-map.md`: broad business topics (segmentation, RFM, CLTV, reorder points, factor analysis, warranty, RCT design, conjoint, recommendations, ranking, routing) mapped to what the package can serve today, with verdicts.
- `2026-12-02-industry-pain-keyword-consolidation.md`: merges the measured keyword volumes (2026-11-16) with the business coverage map and current blog posts into a frozen list of 10 industry-pain topics for Spec 37; notes that no post mentions explainable AI.
- `2026-12-02-blog-and-guides-audit.md`: validation of all 15 guides (runs, output, API, claims; verdicts and file:line fixes) and SEO audit of the 7 blog posts; flags that default l2=0.5 hides linear-leaf inference.
- `2026-12-02-long-tail-keyword-volumes.csv`: measured US/India volumes for 57 business-intent phrases (Serpstat, 2026-12-02).
- `2026-12-02-rule-learners-for-part-f.md`: OneR (Holte 1993) and the rule-learner family (PART, RIPPER, CORELS, SIRUS, RuleFit), explainability metrics, and the build order adopted in Spec 36 Part F.
- `2026-12-02-leaf-model-audit.md`: penalties, solvers, internal scaling and missing-value policies per leaf family; root cause of #59; issues #60 and #61.
- `2026-12-02-penalized-glm-solver-conventions.md`: how statsmodels, glmnet and R fit penalized GLMs (objective scaling, standardization, solvers, inference, convergence) and the target family × penalty matrix for mltreelib.
- `2026-12-03-part-g-conformance-baseline.md`: v0.4.21 linear-leaf conformance matrix vs statsmodels (family × penalty × solver), penalty-scaling answer, silent-ignore/differ causes, per-leaf solver timing and a proposed `solver="auto"` rule (Spec 36 G6/G3).
- `2026-12-04-part-g-test-crash.md`: SIGSEGV in the focused Part G test binary traced to a corrupted executable (126,976 zero bytes in `.text`); fixed by relinking, all four tests pass.
