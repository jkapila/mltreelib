# Nonlinear model summaries: bounded literature review

Date: 2026-11-29  
Scope: faithful summaries for nonlinear predictive models, with emphasis on model structure rather than a single global importance score.

## Executive recommendation

Use four layers in every nonlinear summary:

1. **Model structure.** Print the representation the fitted model actually uses: split rules and leaf support for trees, basis terms and knots for MARS, shape functions and interactions for GAM/EBM, and neighbour identities and distances for k-nearest neighbours. For probabilistic, survival, or heteroscedastic models, include the actual link, distribution, curve, or scale terms.
2. **Function behaviour.** Add model-generated curves or tables over observed support. For opaque models, add conditional ALE-like effects only as a later, method-specific diagnostic. RHALE's derivative/bin formulation is not a drop-in algorithm for discontinuous trees or kNN. Such diagnostics need a defined finite-difference or perturbation rule, per-method support checks, per-bin sample counts, and local-effect spread. Do not present PDP as a faithful default when features are correlated.
3. **Case explanation.** For one row, show the prediction, the contributing terms or neighbours, and a residual/reconstruction check. SHAP can be an optional post-hoc attribution layer, but it is not the model itself.
4. **Evidence quality.** Report support, missingness, fit quality, stability across resamples, and explanation fidelity. Mark extrapolation, sparse bins, correlated features, and any approximation explicitly.

This is a design inference from the sources and from Spec 35, not a claim that one explainer is universally correct.

## Evidence from primary sources

### Shape functions and heterogeneous effects

Gkolemis et al., *RHALE: Robust and Heterogeneity-aware Accumulated Local Effects* (2023), [arXiv:2309.11193](https://arxiv.org/abs/2309.11193), defines ALE as an accumulated conditional local effect. The paper explains that PDP averages predictions over the marginal distribution and can create unrealistic feature combinations under correlation. ALE instead averages local changes within observed feature bins. The paper identifies two important omissions in ordinary ALE: it reports only the average effect, and fixed user-selected bins can create bias or variance. RHALE adds the standard deviation of local effects, bin-level standard deviations, local-effect distributions, and variable-size bins.

Design inference: a nonlinear summary needs both a central curve and heterogeneity/support fields. A curve that averages opposing effects can falsely look flat. At minimum, store each bin's lower and upper support, row count, mean local effect, spread, and a flag for sparse support. Do not emit confidence bands without an explicit bootstrap or inferential method. Any interval must state its method and target.

### Additive models expose their own faithful structure

Nori et al., *InterpretML: A Unified Framework for Machine Learning Interpretability* (2019), [arXiv:1909.09223](https://arxiv.org/abs/1909.09223), describes Explainable Boosting Machines as interpretable additive models. The faithful object is the learned main-effect shape for each feature plus selected pairwise interaction shapes. The paper's model views show that a feature's contribution varies over its values, while interactions need a two-dimensional surface rather than a ranked feature score.

Design inference: for GAM, GA2M, or EBM summaries, show the intercept, link and response scale, then one table per main effect and one table or contour grid per interaction. Include centering conventions, knot/bin locations, observed range, counts, and a held-out loss. A single importance number can rank terms, but it cannot replace the shape or interaction surface. NODE-GAM (Chun-Hao Chang, Rich Caruana, and Anna Goldenberg, 2022), [arXiv:2106.01613](https://arxiv.org/abs/2106.01613), provides useful optional context: neural additive models expose main and pairwise shape graphs, while the authors warn that these associations are not causal.

### Local attribution is an explanation model, not the fitted function

Lundberg and Lee, *A Unified Approach to Interpreting Model Predictions* (2017), [arXiv:1705.07874](https://arxiv.org/abs/1705.07874), defines SHAP as an additive explanation model. It gives local accuracy, missingness, and consistency properties for the attribution model. The paper also states that SHAP values use conditional expectations and that independence or linearity approximations can be used for computation. The choice of conditional distribution therefore changes the meaning of the attribution when predictors depend on each other.

Design inference: a `summary()` method must label SHAP as `posthoc_attribution`, record the background or conditional-data policy, and show the reconstruction error `prediction - (base + sum(attributions))`. It must not turn SHAP values into causal effects. For a fitted GAM or MARS leaf, the native terms are more faithful than SHAP and should appear first.

### Fidelity and stability require explicit checks

Dasgupta, Frost, and Moshkovitz, *Framework for Evaluating Faithfulness of Local Explanations* (2022), [arXiv:2202.00734](https://arxiv.org/abs/2202.00734), defines consistency and sufficiency measures for checking whether similar explanations correspond to similar predictions and whether an explanation is enough to preserve a prediction. The paper shows that estimates depend on the target data distribution and that sample complexity grows with the size or uniqueness of the explanation space. It also gives an unverifiable case when explanations are all unique.

Design inference: a summary should report the evaluation population, perturbation or neighbourhood rule, sample count, and whether the fidelity estimate is estimable. A fixed `confidence=.95` is not empirical uncertainty. If a local explanation has no comparable neighbours, report `fidelity: unavailable` rather than fabricate an interval.

## Family-specific summary contract

This table includes general model families, not a claim that every row is an
existing mltreelib capability. Kernel/RBF and neural summaries are reference
ideas. ModelForest is planned. Interaction tables apply only when the fitted
model actually contains interaction terms.

| Family | Faithful primary content | Useful secondary diagnostics | Main limitation to print |
|---|---|---|---|
| Tree / forest | Path or rule, split thresholds, missing route, leaf prediction, leaf support; forest vote/mean distribution | out-of-bag or held-out loss, path frequency, leaf stability, optional conditional effect curves | global importance hides interactions and correlated-feature substitution; vote spread is not a confidence or predictive interval |
| GAM / GA2M / EBM | intercept, link, each main shape, pairwise surfaces, centering, bins/knots | term contribution range, support per segment, held-out loss, bootstrap shape stability | shape is distribution-conditional association, not causal; sparse tails are weakly supported |
| MARS | basis term, hinge direction, knot, coefficient, active-variable interactions, pruning criterion | RSS/GCV, term selection stability, term support | basis terms can be numerous and unstable near knots |
| kNN | row-level neighbours, ids, distances, targets/labels, weights, prediction aggregation | effective neighbour count, distance scale, local target spread, leave-one-out error | no compact global equation; sparse regions have high variance |
| Kernel / RBF | centres, widths or kernel parameters, weights, output link | local density, distance-to-support, cross-validated loss, sensitivity to bandwidth | extrapolation and bandwidth choices can dominate |
| Softmax / probabilistic | logits or probability terms, class map, baseline, calibration | per-class support, confusion/calibration, log loss, uncertainty decomposition if valid | probabilities are conditional predictions, not causal risks |
| Survival | baseline/leaf survival or cumulative-hazard curve, event count, at-risk table, median if estimable | horizon-specific interval, censoring/support counts, calibration | curve uncertainty needs valid censoring assumptions |
| Heteroscedastic | mean function and scale/variance function, link and parameters | residual-vs-predicted spread, interval coverage, held-out likelihood | interval claims require a stated variance model |
| Neural black box (optional) | architecture/training metadata plus prediction output | conditional effects, SHAP with policy, fidelity and stability checks | post-hoc summaries can be non-unique and off-manifold |

Illustrative layouts only. Placeholders are not measured output:

```text
MAIN EFFECT: <feature>           scale: <link or response>
range       n    mean_effect   local_sd   support_flag
<bin>     <n>      <effect>     <spread>   <supported/sparse>
```

```text
GAM PREDICTION: row=<row-id>
term                 link-scale contribution   evidence
base                 <base>                    centered intercept
age shape            <value>                   observed bin, n=<count>
income shape         <value>                   observed bin, n=<count>
age × income         <value>                   interaction surface
linear predictor     <eta>                     base + all fitted terms
reconstruction       <residual>                model eta - sum(terms)
response             <prediction>              inverse_link(eta)
```

## Minimal mltreelib plan

**Now:** extend the existing family summaries to preserve native structure, support, and fit quality. MARS already has basis/coefficient and RSS/GCV fields, so add explicit term metadata and support. Add kNN neighbour tables on request. Keep survival curve tables. For trees and forests, include path/rule structure and support before adding global importance. Add a shared diagnostics block with `n_train`, missing counts, observed ranges, held-out metric when supplied, and stability status. Treat forest vote spread as descriptive only, never as a confidence or predictive interval. Use only Rust core and existing standard-library/data structures.

**Next:** add a small, dependency-free conditional-effect table primitive for model predictions. It should support observed bins, local effect mean, local-effect heterogeneity spread, row count, and sparse-bin flags. The spread is not sampling uncertainty. Add resampling stability only when the caller supplies a seed and budget. Keep PDP as an explicitly labelled optional diagnostic.

**Now for standalone GAM:** add additive shape tables to the existing Rust GAM surface. Include interaction tables only when fitted interactions exist; this recommendation does not add GA2M capability. **Later for ModelTree integration:** expose those tables through the public model-tree summary when the leaf wiring exists. Add optional SHAP or other black-box explainers only as post-hoc reports with background-policy and reconstruction fields. For linked models, check reconstruction on the additive link scale before applying the inverse link. Do not add generic p-values, causal language, or a fixed confidence level without a supported estimator.

## Source and tool limits

Primary content was read with alphaXiv `discover_papers` and targeted `answer_pdf_queries` for arXiv papers 2309.11193, 1909.09223, 1705.07874, 2202.00734, and 2106.01613. Papers With Code `search_papers` was used only for discovery and metadata. It returned InterpretML, SHAP, and faithfulness records, but its catalog metadata does not prove paper claims. No paid API call, implementation, or benchmark was used. The RHALE standard deviation is local-effect heterogeneity, not sampling uncertainty. ALE and GAM shapes describe associations under a data distribution, not causal effects. The review did not independently inspect the original journal article for MARS, so MARS recommendations are structural design inferences aligned with the fitted basis representation, not literature quotations.
