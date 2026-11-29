# Developer learning surface audit

Date: 2026-11-29. Scope: current guides, concepts, examples, onboarding, and the
seven refreshed business posts. Audience: developers and AI engineers, including
people who use coding agents to integrate the package.

## Verdict

The documentation has a useful runnable foundation. Its largest remaining
weakness is **meaning preservation**: code can execute while its surrounding
explanation teaches the wrong experiment, prediction, or level of certainty.
Adding more plots alone will not fix that.

Correct the examples that teach leakage, unsupported treatment effects, and
lossy rule export first. Then deepen the existing task paths through controlled
comparisons and deliberate failure cases. ModelForest remains the strongest
next model capability; it need not wait for every editorial improvement.

This audit changes no product code or teaching pages. It adds this report and
the accompanying [page inventory](2026-11-29-learning-surface-inventory.csv).

## Evidence and limits

- Starting HEAD: `abf9b066f8d74545c0c4e14a7ca03f8da974dce4` on
  `spec-35/family-summaries-skill-and-reliability`, with uncommitted blog edits
  and another session's ongoing Spec 35 repairs.
- All 15 guides were read. All 16 concept pages were surveyed, with source
  tracing for high-risk claims. The seven refreshed posts were assessed against
  their current narrative, evidence, and reproduction boundaries.
- All 58 Python examples were parsed by AST. Representative integration,
  tuning, forecasting, plotting, and persistence paths received deeper review.
  This is not execution of all 58 scripts.
- Focused probes checked Dataset indexing, rule scalar fidelity, current
  serving behavior, categorical explanations, and fitted isotonic calibration.
- Current navigation and benchmark metadata checks passed. They do not check
  the statistical meaning of an example.
- The earlier blog-edit run passed 836 Python tests, four skips, the full
  snippet check, and the site build. Those are prior-run evidence, not a fresh
  validation of every changing implementation in this audit.
- The code graph is stale and incomplete. Its zero impact result was not
  accepted as proof that scripts or skills have no dependents.

Primary standards:
[documentation rules](../../contributing/examples-and-docs.md),
[definition of done](../../contributing/definition-of-done.md),
[testing](../../contributing/testing.md), and
[AGENTS.md](../../AGENTS.md).

The earlier [practical documentation audit](2026-11-18-practical-documentation-audit.md)
is historical context. Its old defect statements were checked against current
behavior rather than repeated as current facts.

## Quantitative inventory

| Surface | Pages | Python fences | Opted into snippet execution | Mermaid diagrams | Figure embeds |
|---|---:|---:|---:|---:|---:|
| Guides, including index/setup | 15 | 38 | 34 | 8 | 36 |
| Concepts, including index | 16 | 61 | 43 | 15 | 24 |
| Blog, including index | 8 | 12 | 12 | 17 | 13 |

Across the snippet checker's complete discovery scope, **124 Python fences on
41 pages** exist; **92 are opted in**, and 32 are outside execution coverage.
The proportions measure marker coverage, not correctness, mathematical validity,
or coverage of standalone scripts. Some unmarked blocks are intentional sketches.
The inventory CSV records page-level counts and includes output text in word counts.

The 58 examples contain 11,036 lines. Static observations:

| Observation | Count | Interpretation |
|---|---:|---|
| Matplotlib imports | 27 scripts | Figure generation needs an explicit environment/output contract |
| pandas imports | 22 scripts | Base package installation does not supply every example's requirements |
| NumPy imports | 15 scripts | Separate package runtime requirements from example requirements |
| pyarrow imports | 7 scripts | Data acquisition/cache requirements belong beside commands |
| Optuna imports | 3 scripts | Optional dependencies must survive gallery generation |
| sklearn imports | 2 scripts, eight import statements | Contradicts the repository's hard dependency rule |
| Repo-relative `datasets/` strings | 20 scripts | A portability risk requiring individual review, not proof that all 20 fail |
| Registered loader API use | 12 scripts | The rest include both legitimate synthetic checks and local-file workflows |
| No main guard | 12 scripts | Importing a script can execute work; do not import them as harmless helpers |
| Artifact-writing calls | 28 scripts | Use declared output paths and check actual scripts in isolated subprocesses |
| argparse options | 4 scripts | Most examples rely on implicit fixed settings |

The gallery recognizes explicit `uv run` command lines in 19 of 58 docstrings.
The fallback command can be correct, but it loses required extras in a verified
case below. These counts are descriptive, not a proposed quota for CLI options.

## Findings: correctness and trust

P1 means correct before teaching or promoting the affected claim. P2 means an
important usability, interpretation, or verification gap. Locations refer to the
audit snapshot and can move during the concurrent remediation.

### D01 — P1: The forecasting comparison uses its test outcome as a feature

Source: `docs/concepts/timeseries-forecasting.md:115–140` and
`crates/mltreelib-core/src/timefeat.rs:230–235`.

The page decomposes the complete sales series and puts `decomp["detrended"]` into
the test feature matrix. That value contains the current outcome minus a centered
trend, including future observations. Printing an “out-of-time RMSE” does not
make the feature available at forecast time. The existing leakage caveat does
not validate the plotted comparison.

**Fix:** separate retrospective decomposition from forecasting. Remove the
unavailable feature, regenerate metrics/plots, and draw a forecast-origin
availability diagram. Also label `examples/guides/timeseries_forecasting.py`
as rolling one-step scoring when actual prior outcomes supply later test lags;
it is not a fixed-origin twenty-day forecast.

### D02 — P1: Tuning examples optimize the partition called the test set

Sources: `examples/guides/hpo_optuna.py:36–37,145–165`,
`hpo_optuna_classification.py:131–150`, and `hpo_shapes.py:94–105`.

Trials repeatedly score the same held-out rows, then print “Best test RMSE” or
“Best Test Accuracy.” This is validation performance after selection, not an
untouched test estimate. Broad exception handlers return plausible sentinel
scores, so all-invalid searches can still produce a supposed winner.

**Fix:** use training/validation/final-test partitions, or an appropriate fold
design. Report selection and final evaluation separately. Record failed trials
and reasons, and fail when none succeed. Show one deliberately invalid trial
and one overfit search as teaching cases.

### D03 — P1: A causal-survival example supplies no treatment variable

Source: `docs/guides/uplift.md:347–376`.

The section defines a treatment effect on restricted mean survival time, then
fits only `(durations, events)`. Those inputs do not identify a treated/control
contrast. Honesty does not create the missing intervention.

**Fix:** describe this as honest survival partitioning and remove the treatment-
effect claim. Keep genuine causal-survival estimation explicitly research-only
until a supported treatment-aware contract and evaluation exist.

### D04 — P1: Linear-leaf rule output is not a faithful prediction equation

Sources: `docs/guides/model-inspection-and-rules.md:80–87` and
`crates/mltreelib-core/src/model_tree.rs:2539`.

The guide prints a scalar `r.prediction` after fitting linear leaves, alongside
confidence 0.95. The extraction path uses `leaf.predict(&[])` and hardcodes
confidence/errors. A focused `y=2x+3` probe yielded scalar 22, while predictions
at x=1 and x=10 were 5 and 23. The fixed confidence is not measured certainty.
The diagram also names nonexistent `tree.rules()` and `tree.predict_knn_blend()`.

**Fix:** label representative scalar output accurately and show the local
equation with two predictions in the same leaf. Do not present this scalar as
an equivalent production rule or its confidence as statistical inference.
Separate any product export correction from the documentation correction.

### D05 — P1: Constraints and honesty are upgraded into guarantees

Sources: `docs/concepts/constraints-and-honesty.md:20,102` and
`docs/concepts/statistical-and-metric-splitting.md:529`.

Honesty is described as exclusive estimation-sample fitting with valid coverage.
The implementation falls back to structure rows when estimation support is
insufficient. Arbitrary penalties, families, and model selection need additional
inference conditions. A fairness penalty is also described as guaranteeing
regulatory compliance; it guarantees neither a held-out fairness rate nor legal
compliance.

**Fix:** document the support fallback and the actual constraints optimized.
Show a failed-support example, an inference availability table, and held-out
subgroup diagnostics. Explain that split ordering plus local slope signs alone
does not establish global monotonicity for every configuration.

### D06 — P1: A migrated inspection example crashes and teaches bad preprocessing

Sources: `examples/guides/inspection.py:15–27,69` and
`examples/guides/model_building.py:18–26`.

`test` is a Dataset, but the inspection script calls `test["x"][0]`. Dataset
does not support that indexing, as a focused probe confirms. These paths also
fit encoders before splitting. Their None-only tests can stringify NaN as an
observed category named `"nan"`.

**Fix:** use `test.x[0]`, preserve native mixed inputs when supported, and fit
learned preprocessing only on training rows. Smoke-test the actual script in a
subprocess, not a reimplementation of its intended workflow.

### D07 — P1: The quickstart script, page, topology, and figures disagree

Sources: `examples/quickstart.py:29,34,56,114–115` and
`docs/quickstart.md:116–128`.

The script fits depth 3, the page reports depth 4, and the prose claims sixteen
leaves while the displayed tree contains fifteen terminal nodes. Different
experiments write the same named figures. A response-profile curve is also
described as preserving a physical response, beyond what model predictions prove.

**Fix:** choose one experiment and generate its settings, leaf count, metrics,
and figures together. Show model response, not an unverified physical law.
Keep the first working fit short before explaining the comparison.

### D08 — P1: Two actively listed scripts violate the no-sklearn rule

Sources: `examples/guides/credit_scoring.py:26–28` and
`examples/guides/plot_sklearn_comparisons.py:40–44`.

The current gallery installs and runs prohibited baseline dependencies. Labeling
the credit article's table historical is honest, but it does not repair the
actively advertised script or make it a supported reproduction command.

**Fix:** migrate available baselines to package-native methods or retire the
unsupported comparison. Regenerate affected evidence rather than substituting
new implementations under old numbers. Do not add sklearn to dependencies.

### D09 — P1: The anomaly pathway teaches incompatible methods and decisions

Sources: `docs/guides/anomaly.md:11,34,67–88,115–127` and current anomaly facade
and EIF tree sources.

- `eif` is a single Extended Isolation Tree; `isolation` is an alias, not a
  separate axis-aligned forest engine.
- `extension_level=1` selects one coordinate in current code, contradicting
  the example's “oblique cuts” explanation.
- The measured top-k queue becomes `score >= cutoff`, which can exceed k on ties.
- An arbitrary sigmoid is passed as probabilities without calibration.
- The unselected branch says automated clearance, despite substantial missed
  hazards. A low queue rank does not establish safety.

**Fix:** describe the actual engine, use the same selected indices for decisions,
and score raw rankings without implying calibrated risk. Show selected and
unselected hazards and qualify invariance/ghost-artifact claims. Regenerate
results if the extension setting changes.

## Findings: understanding and developer usability

### D10 — P2: Diagnostics are presented as causes or automatic actions

Sources: `docs/guides/metrics-plots.md:63–66`,
`docs/concepts/survival-trees.md:552`, and `docs/guides/regression.md:513–514`.

A maximum-KS threshold does not optimize an unspecified business objective.
PSI above 0.25 is not sufficient evidence for immediate retraining. Calibration
curve shapes do not identify a unique cause. A calibration-test p-value above
0.05 does not prove calibration. Leaf p-values after selecting regions with the
same outcomes need selection-aware interpretation, even when solver covariance
is mathematically correct.

**Fix:** put “what this cannot establish” beside each diagnostic. Compare
cost-selected and KS-selected cutoffs. Demonstrate input drift without outcome
degradation. Label leaf inference exploratory unless stronger conditions apply.

### D11 — P2: Historical warnings and result prose contradict current behavior

Sources: `docs/guides/serving-contract.md:111–115`,
`visualization.md:55,101,110`, `regression.md:561`, and `clustering.md:113–124`.

Current focused probes found extra columns rejected, short rows warned with
column names, mixed-type break-down working, and unseen/missing categories
agreeing in the guide's example. DOT operators are now corrected. A working
IsotonicCalibrator contradicts the claim that fitted calibration is only planned.
These probes establish their cases, not every possible model configuration.

Regression prose claims RMSE 1576/1613 matches an output reporting 1182.90/1248.40,
and says RMSE alone is printed although MAE/R² also appear. Cluster unsupported-
rule notes are called empty lists. Default two-section summaries are called
four-section summaries.

**Fix:** replace stale warnings with current executable contract checks and
explicit supported scopes. Generate or check prose-critical numbers, not only
output blocks. Link the current calibrator recipe.

### D12 — P2: Missing-value mechanisms are conflated

Sources: `docs/concepts/missing-data-routing.md:18–22,92–100` and
`docs/guides/serving-contract.md:136`.

The pages blur preservation of raw inputs, split routing, and missing predictors
inside a leaf model. Indicator coefficients are presented as a general mechanism,
but DropFallback is the default and Indicator/ImputeLocal are separate choices.
“Nothing is imputed” needs a data-helper scope, not a blanket model claim.

**Fix:** one table distinguishes missing cells, missing columns, unseen levels,
and the three leaf policies. Predict the same incomplete row under each policy
and explain the result. Keep model-internal handling distinct from data changes.

### D13 — P2: Whitening mathematics omits the covariance scaling convention

Source: `docs/concepts/components-and-rotations.md:80–90` and
`crates/mltreelib-core/src/component.rs:838–849`.

The SVD expression omits the sample-covariance factor sqrt(N−1), while the
implementation uses covariance eigenvalues with epsilon regularization. The
displayed covariance and SVD formulas are not equivalent as written.

**Fix:** state normalization and epsilon, then check transformed covariance on
a small matrix. Explain training versus held-out covariance and approximate
whitening. Do not claim an exact identity without its conditions.

### D14 — P2: Release identity and installation prerequisites are ambiguous

Sources: `docs/installation.md:5–49`, `examples/quickstart.py:11,18,56–60`,
new blog front matter, and the repository's `v0.4.16` tag.

The base package has no Python runtime dependencies, but the advertised example
needs NumPy, Parquet support, a cached/downloadable dataset, and an output path.
The stable installation path is not distinguished from a developer checkout.
Tag v0.4.16 lacks ClusterModel/AnomalyModel.summary(), while current articles
show those calls and carry version 0.4.16. This proves a source-version mismatch;
no fresh wheel installation was performed in this audit.

**Fix:** provide a dependency-free first fit and a separately labeled real-data
command with extras/cache/output requirements. Mark branch-only capabilities
unreleased until the release contains them. Add a small task/facade capability
table with version, roles, shapes, prediction kinds, and known unsupported cases.

### D15 — P2: Publication gates do not execute the documented workflows

Sources: `.github/workflows/deploy.yaml:2–5,21–25`,
`.github/workflows/test.yaml`, and `scripts/docs/run_snippets.py`.

Docs deployment checks navigation, benchmark metadata, and rendering, but not
snippet output freshness. It runs on main pushes, not as a documentation PR gate.
Tests of similar behavior do not catch the actual inspection-script crash.
All twelve blog Python fences being opted in still does not execute their
standalone evidence campaigns or validate hand-maintained prose.

**Fix:** add a bounded offline PR smoke job for actual recipes and a separate
explicit real-data/evidence job. Extend existing test/benchmark metadata rather
than building a second documentation framework. Check numerical claims where
they are promoted into prose or plots.

### D16 — P2: The example catalog hides dependencies, duration, and purpose

Sources: `scripts/docs/gen_examples_gallery.py:17,27`,
`examples/README.md:3–12`, and `examples/guides/hpo_shapes.py:3,40–71`.

The generator recognizes lines beginning `uv run`, but not `Run: uv run`.
The HPO Shapes gallery command loses `--with optuna`. The catalog promises
short examples while some defaults run twenty-seed campaigns, and HPO Shapes
allows 21 studies with ten-minute caps. Several local-file paths lack a portable
loader command. “Example library” also links to the guide index itself in both
the guide index and blog index, rather than the generated example catalog.

**Fix:** classify existing entries as quick recipes, deeper tours, evidence runs,
or artifact generators. Show exact extras, dataset acquisition, output locations,
and expected workload. Normalize Usage metadata and test the generated command.
Keep a short instructional default and make long campaigns explicit.

### D17 — P2: Blog evidence is clearer but not uniformly publication-ready

Sources: current seven posts; especially
`why-credit-scoring-needs-glass-box-trees.md:230–277` and
`zero-imputation-predictive-maintenance.md:167–192`.

The refreshed articles now distinguish observed data, assumptions, surrogate
outcomes, and historical comparisons. Clinical preprocessing, held-out anomaly
queues, and real-sales replenishment have fresh measured evidence. The remaining
older twenty-seed tables/figures lack a uniform archived result record. The
maintenance p=0.061 calculation is explicitly not reproduced by its source
script. Credit's historical baseline still violates the dependency rule.

**Fix:** extend the existing evidence manifest with study settings, source/data
hash, result artifact, figure producer, version, and reproduction command. Rerun
or withhold unsupported performance claims. This is a publication boundary,
not a reason to discard the current useful explanations.

## Guide-by-guide learning depth

Depth is an editorial assessment: 1 = mostly a recipe, 2 = explains choices and
outputs, 3 = demonstrates tradeoffs and failure behavior. It is not a correctness
certificate or a weighted implementation-completion percentage.

| Guide | Depth | Keep | Highest-value addition |
|---|---:|---|---|
| Data | 3 | Training-only binning, splits, schema failure | Carry the fitted schema into a deliberately changed new batch |
| Regression | 2 | Baseline, mean/linear comparison, residuals | One leaf deeply explained; split discontinuity and selection-aware inference |
| Classification | 2 | Validation cutoff and confusion counts | Cost/capacity sensitivity and a deliberately bad threshold |
| Clustering | 2 | Training scaling, original-unit profiles, refit comparison | Scale-sensitivity counterexample and simple partition baseline |
| Anomaly | 1 | Held-out review budget | Correct engine/queue semantics and missed-case table |
| Survival | 2 | Global KM and IPCW comparison | Late-horizon support failure and competing-risk estimand distinction |
| Uplift | 2 | Randomized policy evaluation and honest negative result | Paired policy difference, treatment support, and corrected survival section |
| Advanced modeling | 2 | Latent Tobit prediction, mutation and constraints | Censored/latent error comparison and a failed constraint check |
| Evaluation | 2 | Ranking/calibration/policy separation | Metric-difference uncertainty and validation reuse during selection |
| Metrics/plots | 1 | Diagnostic catalog | A chart can support this conclusion, but not that one |
| Inspection/rules | 1 | Structural inspection and neighbor adjustment | Faithful local equations, representative values, and explanation fidelity |
| Serving contract | 2 | Schema checklist, round trips, retained-data warning | Current errors, class ordering, mixed-type/loaded parity |
| Visualization | 2 | Chart-to-question mapping | Actual uncertainty overlays and a misleading-chart counterexample |
| Real-data setup | 1 | Source list | Supported loaders, offline/cache/integrity failure example |
| Guide index | 2 | Task pathways and document types | Correct example link and support/loss-based family selection |

Concepts need the same discipline. Priority for correction is forecasting,
constraints/honesty, fairness/splitting, missing policies, and components math.
The architectural, Cubist, solver, and survival pages already supply useful
mechanistic depth. Deepen them through bounded counterexamples rather than
another unqualified superiority claim.

## What developer- and AI-engineer-friendly means here

It means that a person or coding agent can choose and use the model without
inventing missing context. It does not require an LLM integration or another
agent framework.

Use one repeatable progression inside each existing task guide:

1. **Decision and contract:** what is predicted, its units/horizon, available
   features, input roles/shapes, and the prediction kind returned.
2. **Minimal working run:** exact environment, a supported loader, a baseline,
   the fit, and a small readable result.
3. **One controlled change:** change leaf type, cutoff, cost, or model setting
   while keeping the data and evaluation boundary fixed.
4. **One deliberate failure:** leak a future feature, change a column, lose
   treatment overlap, evaluate beyond censoring support, or encounter tied scores.
   Explain the actual error or diagnostic and the appropriate correction.
5. **Interpret and hand off:** explain support, uncertainty, unavailable
   inference, version/schema, persistence, and what the example does not prove.

The key nuances deserve concrete illustrations:

| Topic | Demonstration that teaches the distinction |
|---|---|
| Missing data | Same incomplete row under split routing and different leaf policies |
| Categories | Missing cell versus unseen level versus missing/reordered column |
| Regression | Two nearby rows crossing a split; a local slope is not a causal effect |
| Classification | Same scores, different costs/capacity, different decisions |
| Calibration | Good ranking with bad probabilities; calibration fit on separate data |
| Survival | At-risk/censor support collapsing at late horizons |
| Uplift | High response but low incremental effect; ranking versus net policy value |
| Clustering | Stable IDs do not imply stable partitions or useful business groups |
| Anomaly | Ties at a fixed budget; statistically unusual does not mean harmful |
| Forecasting | Rolling one-step origin versus a fixed-origin multi-step forecast |
| Explanations | Inspect a route, evaluate its local equation, then check explanation fidelity |
| Optimization | No valid trial versus a genuinely poor model; report failures explicitly |

For coding agents, extend the existing skill and recipe references after the
contracts stabilize. Give each recipe exact imports, roles, shapes, supported
options, outputs, failure conditions, and a minimum version. Reuse the structured
JSON/config/hash pattern in `real_unsupervised_workflow.py`. Avoid duplicating the
whole guide or teaching agents to silently guess around unavailable methods.

## Visuals, plots, and reels: create now or wait?

The five older articles were enriched, and two newer articles now have comparable
depth. That work is distinct from producing a reel package.

Do not wait for unrelated feature work. Create stable educational storyboards
and conceptual visuals now. Freeze the relevant claim and experiment before
rendering performance-led charts or reels. A correctly reproducible frozen
experiment can support an asset now; unfinished related inference/reporting
must not be implied by its narration.

| Topic | Ready for an educational asset | Hold until checked |
|---|---|---|
| Credit | Score versus review policy; training-only WOE; validation boundary | Historical competitor claims and unsupported benchmark reproduction |
| Maintenance | Missing routing and 50:1 error-cost arithmetic | Strong native-versus-imputed superiority or the unarchived significance claim |
| Churn | A churn flag is not an event history; cohort/leaf separation | Claims about longitudinal retention timing from surrogate tenure |
| Uplift | Response versus incremental effect; ranking versus policy | New causal-linear/inference claims while relevant repairs remain open |
| Inventory | Frozen real-sales replay with costs/caps clearly assumed | Optimality, latent-demand recovery, or deployed profit claims |
| Clinical | Measured missingness and training-only baseline | Clinical effectiveness, admission-time validity, or patient-independent claims |
| Review queue | Held-out top-k arithmetic and ranking reversal | Model attribution, safety clearance, or complete loaded-report behavior |

A useful pilot reel teaches one decision, one visual comparison, one observed
result, and one limitation, then points to the runnable article. Its caption
should identify dataset, code/package version, assumptions, and split. Do not
compress caveats out of the reel while retaining the headline number.

No reels or videos were generated in this audit. Producing the entire pack
before the claim review would multiply rework.

## Ordered work packages, one task and commit at a time

1. **Repair the trust defects:** D01–D09. Group edits only when they correct the
   same experiment or contract. Each gets a focused failing reproduction,
   corrected source, regenerated evidence, and an actual example smoke run.
2. **Make onboarding consistent:** one core-only first fit, one real-data
   quickstart, precise prerequisites, stable/development version labels, correct
   gallery commands and navigation. Do not start a new parallel documentation set.
3. **Deepen the seven task guides individually:** add a controlled comparison,
   deliberate failure, and output interpretation. Start with anomaly and the
   regression/classification path, then survival/uplift and clustering/data.
4. **Check the learning surface in CI:** a fast offline smoke subset, actual
   script execution, output/claim checks, and a separate explicit evidence job.
   Keep long twenty-seed campaigns out of normal tutorial defaults.
5. **Produce the approved visual/reel assets:** conceptual assets can proceed
   alongside steps 1–4. Freeze numerical claims and their source artifacts first.

These are finite delivery packages, not permission to rewrite every page at once.
An editorial improvement is complete when the existing page, example, output,
figure, and stated limits agree.

## ModelForest: the next model capability

ModelForest is a strong next capability because bagging addresses the measured
under-ensembling gap on regression. The priority is already recorded in
[Spec 28](../../specs/28-model-forest-bagging-family.md) and the
[roadmap](../../specs/README.md). This audit is not a new performance benchmark.

Do **not** block ModelForest on finishing every blog, reel, or cosmetic guide
change. Gate it on the shared contracts it inherits: deterministic members,
input/missing/category semantics, trustworthy summaries, persistence, and
validation discipline. Finish the relevant Spec 35 repairs rather than layering
more members over unclear behavior.

The first slice should be bagging and the planned Cubist-style committee, with
exact out-of-bag accounting, reproducible member seeds, save/load parity, and a
small real-data comparison under matched budgets. Row-level out-of-bag estimates
do not substitute for grouped or time-ordered evaluation. Check the implemented
histogram prerequisite; do not infer its absence from stale Spec 27 headers.

The forest guide can become the model teaching example: one tree, add members,
measure variance/accuracy and fit cost, inspect out-of-bag support, then show a
case where bagging does not solve bias or leakage. ModelBoost and ModelMeta do
not belong in that first slice.

## Remaining limits and session record

No fresh environment, PyPI wheel, all-script runtime campaign, external-paper
reproduction, benchmark rerun, video render, or model implementation occurred.
Findings identify verified source/control-flow defects and focused runtime
cases. Pedagogical opportunities are recommendations, not newly detected bugs.

The task-observer home log remains outside writable roots. No new observer IDs
were logged. The user's cheaper-model correction was saved as a durable lesson:
use explicitly selected GPT-5.6 Luna for future scoped subagents, with the primary
agent coordinating/reviewing and escalation only when justified. The current
audit's already-dispatched agents were not reconfigured mid-task.
