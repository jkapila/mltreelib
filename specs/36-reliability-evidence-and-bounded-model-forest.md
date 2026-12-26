# Spec 36: Reliability, Evaluation Evidence, and Bounded ModelForest

Status: Proposed

## Scope boundary

This specification is the finite closure package after Spec 35. It transfers
only the remaining reliability, evidence, documentation, and bounded forest
work from Specs 20, 27, 28, 33, 34, and 35. The source specifications remain
the technical contracts. Spec 36 owns the delivery order and traceability.
Part E adds model-surface and summary decisions recorded by the maintainer on
2026-12-01. It is new scope,
not a transfer from an older spec, and it closes the carried-over summary
requirements of Spec 35 Parts C and D.

This specification does not claim that version `0.4.20` shipped. It does not
authorize a version bump, release, publication, or implementation by itself.

## Problem Statement

The package has working public model, report, Dataset, component, survival, and
regression surfaces. Existing source and test evidence is strong but uneven.
Some controls are parsed but not forwarded. Some reports discard convergence
or weighted-loss information. API reference allowlists and annotations omit
exported symbols. The roadmap still mixes historical limitations with current
work.

Spec 35 is therefore not fully implemented. Its delivered summaries, reports,
Dataset input boundary, causal leaf, persistence, and survival work remain
valid. The remaining closure work needs one bounded package rather than a new
roadmap branch.

The next measured product opportunity is a reusable ModelForest. It must reuse
ModelTree members and existing missing, categorical, report, and persistence
contracts. It must first clear the binned regression split prerequisite from
Spec 27. It must produce evidence, not an accuracy promise.

## Solution

Deliver the work IDs below in dependency order. Each work ID has one acceptance
seam, one evidence record, and one finite exit condition. Use existing datasets
first. Add a dataset only for a named missing regime, with public licence,
pinned acquisition and checksum, documented schema and roles, and preserved
missing values. Add no runtime dependency and never add scikit-learn.

## User Stories

1. As a ModelTree user, I want every accepted GrowthControl and LeafControl
   option to reach the Rust fit path or fail clearly before fitting, so that
   configuration errors are detected before model training.
2. As a report user, I want solver convergence, fallback, and weighted-loss
   semantics to be explicit, so that I can interpret fitted coefficients safely.
3. As a quantile or robust-regression user, I want non-convergence and minimum
   support in the report contract, so that failed fits are not mistaken for success.
4. As a weighted-fit user, I want fitted loss and deviance to use documented
   weights, so that evaluation matches the requested objective.
5. As a classification user, I want numeric labels mapped to observed classes,
   so that non-zero-based labels do not create empty classes.
6. As a plotting user, I want missing truth and score rows masked together,
   so that prevalence and curves use the same observations.
7. As a component user, I want unsupported snapshot versions rejected early,
   so that native state is never read under an unknown schema.
8. As an API reader, I want every exported metric, model, report, and estimator
   on generated reference pages, so that public symbols are discoverable.
9. As an API reader, I want report and summary docstrings to state parameters,
   returns, and needed citations, so that calls and statistics are unambiguous.
10. As a maintainer, I want issue and ledger status to distinguish shipped,
    partial, historical, and transferred work, so that planning reflects reality.
11. As a defaults user, I want Spec 33 pruning and defaults checked on held-out
    data, so that documented choices have reproducible evidence.
12. As a survival user, I want reproducible survival and competing-risk results
    with censoring and uncertainty reported, so that conclusions include failure cases.
13. As an uplift user, I want reproducible treatment-role and time/group splits,
    so that evidence is not inflated by leakage or accuracy promises.
14. As a benchmark reader, I want failed and incomplete runs beside aggregate
    results, so that missing evidence is visible.
15. As a Spec 20 maintainer, I want native snapshot coverage and the component
    envelope gap tested publicly, so that persistence support has a clear boundary.
16. As a Spec 27 maintainer, I want each regression phase mapped to source and
    Rust/Python evidence, so that unfinished phases remain visible.
17. As a forest user, I want deterministic member seeds persisted, so that a fit
    can be reproduced from its recorded configuration.
18. As a forest user, I want bootstrap multiplicity and OOB membership preserved,
    so that OOB diagnostics match the actual sample draws.
19. As a forest user, I want OOB predictions to exclude their current row and
    flag never-OOB rows as missing, so that leakage is not hidden.
20. As a forest user, I want reusable ModelTree members with standalone rules,
    summaries, and reports, so that forest members remain explainable.
21. As a forest user, I want regression-first bagging and random-forest modes,
    so that the measured ensemble gap is addressed before wider families.
22. As a forest user, I want persistence to round-trip seeds, indices,
    configuration, and predictions, so that saved forests behave like fitted ones.
23. As a maintainer, I want one multi-core fit at a time and deterministic
    worker-count results, so that resource use and reproducibility remain controlled.
24. As a benchmark reader, I want matched tuning and compute budgets against the
    single tree, so that comparisons do not imply an unsupported gain.
25. As a release maintainer, I want closure evidence separated from compatibility
    and version decisions, so that planning cannot be mistaken for a release.

## Implementation Decisions

1. **Proposed work order.** Complete reliability and API closure before forest
   benchmarking. Land the binned split prerequisite before forest fitting.
2. **Public seams first.** Use existing model, report, Dataset, snapshot, and
   Rust-core test seams. Do not create parallel report or persistence formats.
3. **Status semantics.** Record `implemented`, `partial`, `pending`, and
   `historical resolved` separately. A transferred requirement is not complete.
4. **Controls.** Preserve the two-control architecture. Every supported option
   must have one owner, one forwarding path, and one public test.
5. **Convergence.** Reports must distinguish converged, iteration-limited,
   fallback, and hard-failure states. A coefficient alone is not a status.
6. **Weights.** Preserve the fit interface's weight semantics through training
   memory, fitted loss, report output, and persistence.
7. **ModelForest scope.** Proposed initial scope is deterministic regression
   bagging and random forest over reusable ModelTree members. Committee support
   remains a later gated phase unless its prerequisite evidence is complete.
8. **Sampling.** Store member seeds and full bootstrap multiplicities. Derive
   OOB membership from those stored counts. Never infer OOB rows from a set.
9. **Parallelism.** Parallel member fits must be reproducible and must not run
   concurrently with another multi-core job.
10. **Evidence.** Match tuning budgets, use time or group splits where needed,
    preserve missingness, report failures and uncertainty, and make no accuracy
    guarantee.
11. **Compatibility.** Prefer additive, compatible changes. Treat any public
    signature, snapshot, or default change as a separate decision under release
    policy. No version change is part of this specification.

## Testing Decisions

- Add focused Rust tests for forwarding, convergence states, weighted loss,
  class allocation, missing-score masks, snapshot version rejection, member
  seeds, multiplicity, OOB membership, aggregation, and persistence parity.
- Add Python tests through public ModelTree, report, Dataset, component, and
  ModelForest interfaces. Do not test private vector layout.
- Check API generation structurally against the export allowlist and `.pyi`
  declarations. Check docstrings and citation placement.
- Run benchmark commands only after the deterministic smoke seam passes. Record
  output schema, fit failures, incomplete runs, intervals, and compute budget.
- Compare same-platform numeric output to the project target of about twelve
  significant digits. Require exact seeds, membership, and schemas where those
  are discrete contract fields. Serialize multi-core jobs.
- Passive specification edits have no meaningful RED/GREEN test. Structural
  readback and scoped `git diff --check` are the applicable checks.

## Part E: Model Surface and Summary Contract

Status: Proposed (maintainer decision, 2026-12-01). Depends on Spec 25 (one
shared report model, stable and experimental namespaces) and Spec 33 (one
defaults source). Work IDs S36-10 to S36-12 in the gate table below.

### E1. ModelStump (S36-10)

1. `ModelStump` is a public estimator that is exactly a depth-0 `ModelTree`:
   same code path, same leaf catalogue, same fit, predict and summary.
2. It gives users the non-tree leaf methods (GLMs, AFT, quantile, Bayesian
   linear and the rest of the catalogue) directly, without `leaf_control`
   plumbing.
3. Principle: every leaf is a standalone model, and every standalone model can
   be a leaf. Adding a leaf kind gives both a `ModelStump` option and a tree or
   forest leaf option, with no second implementation.

Acceptance: a parity test that `ModelStump(leaf=x, ...)` predictions and
summary equal `ModelTree(max_depth=0, leaf=x, ...)` for every leaf kind. Its
defaults come from the single defaults source (Spec 33), not a local copy.

Status (2026-12-24): implemented as a Python class holding a
`ModelTree(max_depth=0)` (`python/mltreelib/stump.py`), so there is one
implementation and the defaults are ModelTree's own. Growth options, taken from
the existing growth-option list, raise a `ValueError`. `tests/test_model_stump.py`
reads the leaf kinds and families from the library's own validation, so a new
kind without a case fails. `shapley` and `break_down` are withheld until they
handle row-dependent leaves.

### E2. One object per family, method as a value (S36-11)

1. Each family is one public object. No class per algorithm (the scikit-learn
   style) and no wrapper around another library (the PyCaret style).
2. `ClusterModel(method=...)` and `AnomalyModel(method=...)` accept non-tree
   methods as string values. Priority order: clustering `kmeans`, `gmm`,
   `hdbscan`; anomaly `iforest`, `lof`.
3. Every method returns the same result object shape: labels (clustering) or
   scores (anomaly), plus the same summary contract as E3.
4. New methods are native Rust. They add no runtime dependency and no
   scikit-learn.

Acceptance: every method passes the same result-shape conformance test. A
seeded fit is reproducible to about 12 significant digits on one platform. An
unknown method value raises a clear error; it is never silently ignored.

### E3. Summary contract (hard rule, S36-12)

1. Every public object (`ModelStump`, `ModelTree`, `ClusterModel`,
   `AnomalyModel`, survival, causal, and any later family) provides
   `summary()` as statsmodels-quality text: estimates, uncertainty and fit
   statistics where the mathematics supports them, and a stated reason where
   it does not.
2. The same content is also available as a table or frame, and as a dict for
   machine and agent readers. Dict keys are stable for a given family.
3. No family is marked stable (Spec 25 Decision 7) without its summary.
4. This part closes the carried-over requirements of Spec 35 Part C (no leaf
   family without a summary; cluster and anomaly summaries) and Part D (causal
   effect with interval). The Spec 35 conformance test applies to every public
   object, `ModelStump` included.

Acceptance: a conformance test iterates every public object and checks that the
text, table and dict are all present, contain no stub text, and carry the same
numbers as the report, to about 12 significant digits.

### E4. Non-goals

- No per-algorithm classes.
- No wrapping of external ML libraries.
- No scikit-learn base layer or replica of its estimator conventions; tools
  such as Optuna work with plain `fit` and `predict`.

### E5. Decisions recorded (2026-12-01)

- E2 is deferred/gated: each new method is a new native algorithm, so it does
  not block closing this specification. It moves to its own specification.
- Audit (verified): text summaries already exist for `ModelTree` (including
  survival and the causal interval), `ClusterModel` and `AnomalyModel`.
  Remaining E3 work is text for `ComponentModel` and `RuleModel`, a dict for
  `Dataset`, the table form on every object (built from the report dict) and
  widening the existing conformance test to every public object.
- mltreelib stays one package. Benchmark datasets are already outside the
  wheel and metrics live in the Rust core. The stable and experimental
  namespace split follows 0.5.0; a package split is reconsidered only if a
  piece gains users of its own.
- Inputs stay library-agnostic: pandas, polars and arrow are consumed directly
  without becoming dependencies.
- Naming rule (2026-12-16). Model + structure names say how a model is built:
  `ModelTree`, `ModelStump`, `ModelForest`, `ModelBoost`, `ModelMeta` (meta-
  estimators: stacking, voting and other ensembles). Task + Model names say what
  it does: `AnomalyModel`, `ClusterModel`, `ComponentModel`, `RuleModel`,
  `BayesModel` (built on trees, but Bayesian modelling is treated as the task).
  Released names do not change. The planned name `ModelBayes` became
  `BayesModel`.

## Part F: Rule Extraction for Any Model

Status: Partly landed (Unreleased on `feat/rule-ladder`): ZeroR, OneR, rule
metrics (F3; stability still open), `explain_rules` with fidelity (F2) and
`rule_ladder`. Open: PART (deferred; `kind="c50"` stays), F1 `rules()` on
ensembles and `simplify="stability"`, saving ZeroR/OneR. Work ID S36-13. Rule
extraction becomes a capability every model has, instead of a separate
`RuleModel` estimator. It sits in this specification, not a new one, to
avoid adding to the backlog of open specifications.

### F1. Rules from tree-based models

1. Every tree-based model (`ModelTree`, and the `ModelForest` slice once it
   lands) exposes `rules()`. For a single tree this is today's path rules.
   For an ensemble it collects candidate rules from the paths of every tree
   and selects a small set.
2. Simplification is an option, not the definition:
   `simplify="pessimistic"` (Quinlan's pessimistic-error condition dropping,
   which today's `RuleModel` uses), `"stability"` (keep rules that recur
   across trees; suits forests) or `"none"`.

### F2. Rules for any model (surrogate)

1. One function, for example `explain_rules(model, X)`, fits a rule list to
   any fitted model's own predictions, including models that are not trees.
2. It reuses the F1 machinery on a tree grown to the model's predictions. It
   adds no runtime dependency and no scikit-learn.

### F3. Rule metrics

Every rule set reports, per rule and overall: coverage, precision (or mean
outcome for regression) and **fidelity**, the share of rows where the rules
agree with the model they explain. Fidelity answers "can I trust these rules
for this model?" with a number. Rule sets also report rule length, number of
rules and, for resampled or forest rules, stability (Jaccard overlap of the
rule set across resamples). Every rule report shows the ZeroR floor (majority
class or mean) for comparison.

### F4. Direct rule learners: `RuleModel` keeps a job

Research note (2026-12-02): `references/research/2026-12-02-rule-learners-for-part-f.md`.
Tree-path rules never overlap and always cover every row, but they can be
long. Direct rule learners optimise coverage and give short, ordered rule
lists. Both are useful, so the split of roles is:

- `.rules()` on any tree model: an explanation of that model (F1).
- `explain_rules(model, X)`: an explanation of any model (F2).
- `RuleModel(kind=...)`: one object for learners whose output *is* a rule
  list. This follows the one-object-per-family rule (Part E2).

Build order, smallest first:

1. **ZeroR**: the floor in every rule report (F3).
2. **OneR** (Holte 1993): the best single-feature rule set. Numeric features
   are cut into buckets with a minimum class count (6 by default), and
   adjacent buckets that predict the same class are merged. Missing values
   form their own bucket and are never imputed. A mean-per-bucket regression
   variant is an extension and is labelled as such. Used as a baseline and as
   a one-feature explainer.
3. **PART** (Frank & Witten 1998): an ordered rule list built from partial
   trees. It reuses the existing tree code, so it gives the most value for its
   size. It replaces today's `kind="c50"` path.
4. **Later, after the forest slice:** SIRUS-style stable rules from forests,
   and RuleFit only if a lasso solver already exists.

**Rule ladder (shared explainability report, maintainer decision 2026-12-02).**
Rule learners and tree depth are steps on one ladder of rule complexity:
ZeroR (depth 0, one rule), OneR (in effect a depth-1 tree with a multi-way
split on its single best feature, k rules), trees of depth 2, 3 and more (up
to 2^d path rules) and PART (an ordered list). One report fits each step on
the same data. It shows accuracy (or cost), fidelity, number of rules and
mean rule length per step, so a user sees how much each extra rule buys and
where adding rules stops paying. Acceptance: on a fixed dataset the ladder is
reproducible under a seed, ZeroR is the first row, and each step's rule count
matches its rule set.

Deferred, with reasons: CORELS, Bayesian Rule Lists and SLIPPER cost the most
to build and their gains are narrow. RIPPER and CN2 stay candidates if PART
falls short.

`kind="c50"` keeps working until PART reproduces its use cases; then it
becomes an alias with a one-release warning.

Acceptance:
- On a single tree, `rules(simplify="none")` reproduces today's path rules,
  and every rule's cover equals the `apply()` leaf size.
- `simplify="pessimistic"` matches today's `RuleModel` output on its existing
  examples.
- Fidelity equals an independent recomputation.
- Missing values route in rules exactly as the model routes them.
- OneR matches a hand computation on a small table (bucket boundaries, the
  chosen feature, and missing values as their own bucket), and its accuracy is
  never below ZeroR on training data.

## Part G: One Linear Leaf Solver Contract

Status: Implemented (2026-12-04, v0.4.22). Work ID S36-14. Research:
`references/research/2026-12-02-leaf-model-audit.md` and
`references/research/2026-12-02-penalized-glm-solver-conventions.md`.
Final conformance run (`benchmarks/results/part-g-conformance-v0.4.21-partg.md`): AGREE=128, CLOSE=16, DIFFER=1, RAISES=135, SILENT-IGNORE=0.
The one remaining DIFFER cell (gaussian + group + CCD) reaches a lower objective than the FISTA reference; it is recorded, not a bug.

**Problem (verified):** linear leaves behave differently by solver.
- Lasso for GLM families works only under IRLS; the default L-BFGS raises.
- `group_l2` works only under CCD and is silently ignored elsewhere.
- L1 scaling differs between Gaussian IRLS and CCD.
- L-BFGS returned unconverged fits silently (#59).

A user cannot trust that the same model and penalty give the same answer.

### G1. One objective

Every linear-type leaf minimises `loss + l1·Σ|b_j| + (l2/2)·Σ b_j²`, plus
`group_l2·Σ_g √|g|·‖b_g‖₂` when groups are given (**sum form, kept as today**;
maintainer decision 2026-12-03: "keep L1, L2 in the sum form; a per-observation
penalty can be a different knob, don't confuse people"). Measured: this equals
statsmodels/glmnet with `alpha = l/n` to 1e-6 (2026-12-03 baseline). The docs
state that mapping; a separate per-observation knob may be added later:
- `loss` is RSS/2 for Gaussian and −log-likelihood for the other families (weighted sums, not means);
- coefficients are on standardized columns (default `standardize=True`), back-transformed to original units;
- the intercept is never penalized; `penalty_factor` (per coefficient, 0 = unpenalized) is optional.

To use a glmnet or statsmodels `alpha`, pass `l = alpha · n` (n = leaf weight sum).

### G2. One core

A penalized IRLS outer loop with a coordinate-descent inner loop (glmnet
algorithm) fits every supported family and penalty. Families in scope:
- standard: Gaussian, binomial (logit), Poisson, multinomial/softmax;
- semi-standard: probit, Gamma, Tweedie, negative binomial (shape unpenalized).

Quantile (lasso) and Huber keep their own solvers but use the same objective
scaling.

### G3. Other solvers optimise the same objective

- L-BFGS and Newton are allowed for smooth objectives (unpenalized and ridge) and must agree with the core.
- Penalties they cannot handle (L1, elastic net, group) raise a clear error naming the supported solver. They are never silently ignored.
- Evolutionary solvers (CMA-ES, SHADE, …) stay available for non-convex custom objectives only.
- **Default `solver="auto"` picks the fastest correct solver** (maintainer, 2026-12-02: speed matters for benchmarks). Rule decided 2026-12-03 from the measured baseline (`references/research/2026-12-03-part-g-conformance-baseline.md`), where IRLS was fastest even for L1/elastic net and coordinate descent was never fastest outside group penalties:
  - IRLS for every family and penalty by default (unpenalized, ridge, lasso, elastic net);
  - L-BFGS when `p ≥ 20` and `n ≥ 200` and there is no L1/group term (maintainer: agreement at about 1e-6 is fine as long as it is repeatable, i.e. deterministic for a seed);
  - coordinate descent only for group penalties;
  - stochastic solvers (CMA-ES, SHADE, NES, GA) are never auto-selected.

  Because every solver optimises the same objective and G6 checks agreement, the choice changes speed, not answers. Profile before choosing the thresholds: per-leaf fit time on representative leaf sizes (n 15–5,000, p 2–50) for each solver. Keep a timing benchmark in `check_benchmarks` so the default never regresses.

### G4. Convergence is data

Every fit records `converged`, iteration count and final objective gap, in the
summary, the report dict and the training log. A failed fit raises or falls
back to a constant leaf with the reason shown; it is never silent.

### G5. Inference policy

- Unpenalized fits: full SE, t/z and p.
- Ridge: SEs from the ridge covariance, labelled as shrunk estimates (as in #48).
- Lasso and elastic net: no naive p-values. An optional `refit=True` refits unpenalized on the active set (statsmodels-style), with a printed caveat.
- Fits with missing-value indicator terms follow the same rules (closes B-24).

### G6. Conformance matrix (the proof)

An offline script, run via `uv run --with statsmodels` and never a
dependency, fits every family × penalty × solver cell on fixed seeded data
and compares against statsmodels (`GLM.fit`, `GLM.fit_regularized`) and
published glmnet values:
- coefficients within about 1e-6 and objective within about 1e-8;
- unsupported cells must raise the documented error.

The matrix and its results are published in the docs, so users can see
exactly what is supported. A CI test runs a fast subset against stored
reference values.

Acceptance: G6 passes for every supported cell; no solver ignores a
penalty; the docs show the support matrix.

## Out of Scope

- Release `0.4.20`, version bumps, tags, publishing, or GitHub issue changes.
- Full Boost, Meta, Bayes, GRF, survival forest, causal forest, forecasting
  forest, conformal intervals, or the wider Phase 5 bagging family.
- New leaf families, panel work parked in Spec 17, or interactive/reels tools.
- New runtime dependencies or any scikit-learn dependency.
- A claim that a forest improves accuracy before the matched benchmark exists.
- Rewriting the original specifications or erasing deferred requirements.

## Further Notes

### Work package and gates

| ID | Provenance | Status | Acceptance seam | Dependency / exclusion |
|---|---|---|---|---|
| S36-01 | Spec 35 F2/F3/F4/F5/F8/F12 | Proposed | Control-forwarding, convergence, weighted-loss, class-mask, and component-envelope tests | Existing Rust/Python seams; do not carry stale F7/F9/F10 limitations |
| S36-02 | Spec 35 T3 and API-doc audit | Proposed | Generated pages, exports, `.pyi`, docstrings, citations, status table reconcile | Docs-only; issue 23 is typing/status reconciliation, not missing Dataset runtime support |
| S36-03 | Spec 33 pruning/default contract | Proposed | Held-out defaults and pruning protocol with reproducible report | No new model family or Elo protocol |
| S36-04 | Spec 34 results contract | Proposed | Survival, competing-risk, and uplift evidence pages with uncertainty and failure rows | Existing datasets first; licensed additions only |
| S36-05 | Spec 20 native snapshot scope | Proposed | Public round-trips and explicit unsupported-engine inventory | Component format version is the confirmed follow-up |
| S36-06 | Spec 27 phases 0/1 and delivered regression phases | Proposed | Coverage matrix, binned parity, and remaining phase gates | Panel work remains outside Spec36 under the existing Spec17 intent; ownership mismatch is recorded below |
| S36-07 | Spec 28 Phase 0 | Implemented (2026-12-24) | Deterministic ensemble skeleton, sampler, aggregation, OOB, report, facade | Requires Spec 27 Phase 1 |
| S36-08 | Spec 28 Phase 1 | Implemented (2026-12-24) | Bagging/RF for regression and classification, per-split features, exact OOB, missing/categorical reuse | No committee or wider family yet; the matched-budget benchmark is not run |
| S36-09 | Spec 28 Phase 2 | Deferred/gated | Committee only after explicit maintainer selection and matched member-relabel tests | Not required to close S36-01..08 |
| S36-10 | Part E1 (2026-12-01) | Implemented (2026-12-24) | `ModelStump` versus `ModelTree(max_depth=0)` parity per leaf kind, predictions and summary | Needs the shared leaf catalogue and Spec 33 defaults |
| S36-11 | Part E2 (2026-12-01) | Deferred/gated | Method values on `ClusterModel` and `AnomalyModel`; shared result shape; unknown method raises | Native Rust only; no new dependency |
| S36-12 | Part E3 (2026-12-01) | Proposed | Summary conformance over every public object: text, table and dict agree | Gates any "stable" family status |
| S36-14 | Part G (2026-12-02) | Implemented (2026-12-04, v0.4.22) | One penalized IRLS + CD core for all linear leaf families; glmnet scaling; other solvers agree or raise; convergence reported; conformance matrix vs statsmodels | Maintainer-critical; builds on #59 (standardize) |
| S36-13 | Part F (2026-12-02) | Deferred/gated | `rules()` on tree models and ensembles, `explain_rules` surrogate, coverage/precision/fidelity, `RuleModel` migration | Ensemble rules need S36-08; not required to close S36-01..08 |

### Spec 20 coverage matrix

| Requirement / phase | Current status | Source and test evidence | Runtime-proof caveat |
|---|---|---|---|
| Typed, dict, and flat two-control ingestion, precedence, and errors | Implemented, with forwarding follow-up | `python/mltreelib/_controls.py:112-181`; `tests/test_spec27_binned_splits.py:7-23` | Existing tests cover routing, not every accepted leaf field or all duplicate/unknown-key paths |
| Leaf/solver separation and compatibility validation | Partial | Rust solver seam in `crates/mltreelib-core/src/solver/`; `crates/mltreelib-core/tests/solver.rs:63-233` | F2 convergence status and all incompatible-pair errors need public assertions |
| Unsupervised Dataset input | Implemented | `python/mltreelib/_model_inputs.py:17-29`; `python/mltreelib/cluster.py:194`; `python/mltreelib/anomaly.py:198` | Earlier Spec35 caveat is stale typing/status text |
| Facade modules and API pages | Implemented, docs partial | `python/mltreelib/cluster.py:38-86`; `python/mltreelib/anomaly.py:40-84`; `tests/test_leaf_summaries_conformance.py:320-370` | Generated API allowlists and docstrings need closure |
| Canonical `predict(..., kind=...)` and legacy aliases | Implemented, conformance partial | `python/mltreelib/cluster.py:587`; `python/mltreelib/anomaly.py:487`; `tests/test_sanity_basics.py:320-364` | Full kind/alias table still needs an explicit public matrix |
| Versioned JSON text/bytes/files and pickle | Implemented for snapshot engines | `python/mltreelib/_unsupervised_snapshot.py:39-145`; `tests/test_leaf_summaries_conformance.py:330-370`; `tests/test_sanity_basics.py:434-463` | Same-platform numeric parity was observed historically, not rerun here |
| Snapshot engine inventory | Static support lists cover Cluster `pct,cltree,hdbscan,urf` and Anomaly `eif,det,hst,rct,active,context,sequence,pca,nmf` | `python/mltreelib/cluster.py:85-86`; `python/mltreelib/anomaly.py:83-84`; `tests/test_leaf_summaries_conformance.py:320-370` | Lists include aliases; unsupported behavior outside these lists remains an explicit error boundary, not a blanket unresolved claim |
| Agent skill, recipes, and conformance | Implemented, evidence reconciliation pending | Spec20 Decision 6; repository skill files and historical checks | Static presence is not a fresh runtime proof |
| Component snapshot envelope | Partial | `python/mltreelib/components.py:307-330`; `tests/test_components.py:66-75` | `format_version` rejection needs a focused test |

### Spec 27 coverage matrix

| Phase / requirement | Current status | Source and test evidence | Runtime-proof caveat |
|---|---|---|---|
| Phase 0 group metadata | Partial | `crates/mltreelib-core/tests/regression.rs:89-196`; `tests/test_spec27_phase6_11.py:59-116` | Full design-view and panel acceptance remains pending |
| Phase 1 binned regression scan | Implemented, gate evidence needed | `crates/mltreelib-core/tests/regression.rs:229-323`; `tests/test_spec27_binned_splits.py:26-75` | No fresh full-suite run belongs to this doc task |
| Phase 2 quantile | Partial | `tests/test_spec27_quantile.py:7-84`; `crates/mltreelib-core/tests/model_tree.rs:4009-4020` | L-BFGS convergence is not surfaced in the report |
| Phase 3 Huber | Partial | `tests/test_spec27_huber.py:7-127`; `tests/test_leaf_summaries_conformance.py:568-572` | Robust scale and failure status need closure evidence |
| Phase 4 expectile / Phase 5 NNLS | Partial | `tests/test_spec27_phases_4_5_7.py:6-116` | Control forwarding for `expectile_tau` and non-negative flags is incomplete |
| Phase 6 group lasso | Partial | `crates/mltreelib-core/tests/regression.rs:165-196`; `tests/test_spec27_phase6_11.py:59-116` | Group fit/report coverage is narrower than the spec |
| Phase 7 NB/Beta | Partial | `tests/test_spec27_phases_4_5_7.py:118-154`; `tests/test_leaf_summaries_conformance.py:475-478` | `nb_alpha` and `beta_phi` forwarding remains to be checked |
| Phase 8 panel entity grouping | Pending | `specs/27-regression-model-expansion.md:568-577` | Panel work is parked under Spec17 intent and stays outside Spec36 |
| Phase 9 panel fixed-effects leaf | Pending | `specs/27-regression-model-expansion.md:578-588` | Panel work is parked under Spec17 intent and stays outside Spec36 |
| Phase 10 hierarchical partial pooling | Pending | `specs/27-regression-model-expansion.md:589-598` | Panel ownership differs between roadmap intent and Spec27 history; no transfer is made |
| Phase 11 conditional GAM | Partially implemented | `tests/test_spec27_phase6_11.py:1-56`; `tests/test_leaf_summaries_conformance.py:645-649` | Smoke tests do not close the full phase contract |

### Transfer and stale-record rules

- Spec 35 is administratively superseded for remaining closure scope by this
  specification. Delivered A/B work and F1-F14 evidence remain retained. F7,
  F9, and F10 limitations are historical where later F6/F9/F12 fixes resolved
  them. Issue 23's runtime Dataset caveat is false; only its annotations and
  status text need reconciliation.
- Spec 20 remains implemented for the statically listed and tested engines.
  Unsupported kinds fail through `_check_snapshot_engine`; the matrix records
  the current lists rather than repeating the old blanket caveat. Spec 27 remains proposed. Specs 28, 33, and
  34 remain proposed or partly landed. This transfer does not mark them done.
- Spec 28 Phase 0 is the shared skeleton, Phase 1 is bagging and random forest,
  and Phase 2 is Cubist Committee. S36-07 and S36-08 therefore map to those
  exact headings. Committee is S36-09 and remains deferred/gated. The initial
  slice must not include full Boost, Meta, Bayes, later coverage, or a speculative
  Spec36 architecture.
- Spec27 still contains panel phases 8-10, while project roadmap intent parks
  panel work in Spec17. Spec36 records that ownership mismatch and transfers no
  panel work. GAM Phase 11 is separately marked partial.
- Historical checks `856 Python / 4 skipped / 377 Rust / full snippet + site`
  are recorded evidence, not fresh per-contract validation.

### Exit criteria

Spec 36 can close only when S36-01 through S36-08 implement their accepted
behavior, their focused tests pass, the required docs and examples agree with
actual output, no unresolved blocker remains, and explicit scope decisions are
recorded. Merely specifying tests or updating status rows cannot close a work
ID. S36-09 is explicitly deferred/gated and is not required for closure. Closure
does not imply release readiness. A release decision still requires the
repository release policy, compatibility review, version synchronization, and
explicit maintainer approval. Part E work IDs S36-10 and S36-12 must also pass
before closure. S36-11 and S36-13 are deferred/gated and are not required for closure.
