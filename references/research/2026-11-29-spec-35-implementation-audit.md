# Spec 35 implementation audit — 2026-11-29

## Verdict

**Spec 35 is partially implemented and is not ready for completion sign-off.**
The branch adds useful public surfaces, but several outputs are wrong. Statistical
inference, categorical profiles, class metrics, persistence, and causal controls
need correction. Passing tests do not establish the promised completeness.

This is an audit, not an implementation change. No product code was changed.

## Scope and evidence

- Branch: `spec-35/family-summaries-skill-and-reliability`.
- HEAD: `a075654342ac8b6cdc3bed063dcf81e7d77b5685`.
- Main merge base: `e9e3925a591ad152ece5e0062df3bbb311088587`.
- Implementation comparison: `git diff HEAD`, plus the nine untracked files.
  This exactly matches the supplied 35-modified / 9-new inventory. Earlier
  committed planning documents provide context, not implementation evidence.
- Tracked diff: **1,812 insertions and 244 deletions** across 35 files.
- Nine new files: two tests, two scripts, two posts, and three SVG assets.
- Primary contract: [Spec 35](../../specs/35-simple-object-interfaces-and-family-summaries.md),
  especially Implementation Decisions, Testing Decisions, and the 13 numbered
  next-PR work items. Supporting contract:
  [handoff](2026-11-26-session-handoff.md),
  [definition of done](../../contributing/definition-of-done.md),
  [testing](../../contributing/testing.md), and
  [API conventions](../../contributing/api-conventions.md).
- Evidence combines source inspection, single-thread public-API reproductions,
  and fresh checks below. The installed extension timestamp is newer than the
  reviewed Rust files. It was not rebuilt during this audit.
- The code graph is incomplete and belongs to another branch/commit. Its risk
  score and apparent test gaps were not used as proof.

Expected use: local batch fitting and scoring through the published Python API,
including categorical and missing inputs, refitting, and model save/load.
No production-load or cross-platform numerical claims are made.

## Fresh quantitative checks

| Check | Result |
|---|---|
| `cargo test --locked` | **371 passed, 0 failed** across 39 test-result blocks, including empty blocks |
| `uv run --no-sync pytest tests/ -q` | **828 passed, 4 skipped**, 8 warnings, 23.88 seconds |
| `scripts/docs/run_snippets.py --check` | Passed, exit 0 |
| `ruff check python/mltreelib/` | Passed |
| `scripts/docs/check_nav.py` | Passed, exit 0 |
| `scripts/docs/check_benchmarks.py` | Passed: 35 entries, 2 published |
| `zensical build` | Passed: no issues, 3.14 seconds |
| New uplift plot smoke checks | Both returned Matplotlib Axes |
| `git diff --check` | Reports existing submitted whitespace in generated SVG paths and regression output; left unchanged |

Raw command output is in `/tmp/spec35-{cargo,pytest,snippets,docs-build}.log` for
this session. These temporary logs are not durable audit artifacts. The API
generator was not run because it rewrites tracked files. Its existing pytest
checks passed within the full suite.

### What the tests actually cover

The new leaf conformance file fits **21 configurations** representing **18
distinct `(leaf, family)` pairs**. Spec 35 cites **47 working combinations**.
The ratio is **38.3% of that historical inventory**, not a measured percentage
of all currently accepted configurations. Reconcile an authoritative inventory
before declaring exhaustive coverage.

The test checks nonempty text, two banned phrases, and report headings. It does
not check coefficient uncertainty, Huber scale, survival support, or numerical
agreement. Non-Gaussian GLM rows all use `l2=0.5`, bypassing the unpenalized
inference requirement. **No Rust test file changed.**

| Submitted test behavior | Cluster | Anomaly | Component |
|---|---:|---:|---:|
| Canonical engines | 4 | 8 | 6 |
| Dataset and width test | 1/4 | 1/8 | 1/6 |
| Missing-input smoke or refusal | 4/4 | 7/8 | 6/6 |
| Prediction/transform save-load comparison | 4/4 | 7/8 | 6/6 |
| New summary heading test | 4/4 | 5/8 | Outside issue 25 |

These are engine-path counts, not semantic coverage percentages. Context anomaly
is absent from the submitted persistence matrix. A separate audit probe found
that its score round trip works, but its summary has no ranked cases. RuleModel
testing covers C50. Persistence assertions compare five predictions, not schema,
reports, explanations, or error behavior.

## Completion against the agreed work order

The unit below is one numbered next-PR work item in Spec 35. Each item receives
one unweighted status. This prevents lines of code from substituting for behavior.

| Item | Agreed scope | Audit status | Remaining acceptance work |
|---|---|---|---|
| 1 / #24 | Family summaries, tree report, conformance | Partial | Correct inference and objective; fill required tables; exhaustive behavior tests |
| 2 / #25 | Cluster/anomaly reports and summaries | Partial | Structured tables, categorical profiles, validity/stability, queue parity and persistence |
| 3 / #26 | Causal linear leaves | Partial | Honor leaf controls and explicit penalties; add Rust and known-truth tests |
| 4 / #23 | Dataset on three unsupervised facades | Partial | Shared extraction exists; loaded cluster schema guard fails; engine-wide boundary proof is thin |
| 5 / #39 | Skill refresh and tests | Substantially complete | Dead links and aliases addressed; eight recipe blocks execute |
| 6 / #36 | Leftovers and unknown keywords | Partial | Named protected column and catch-all removals exist; exhaustive facade audit not established |
| 7 | Missing-value audit of every engine | Partial | Smoke/refusal coverage exists; semantic preservation and all-missing cases remain unproved |
| 8 | Status housekeeping, lint decision, online loaders | Open | Status headers remain stale; online loader check not run; wider lint decision remains |
| 9 / #40 | String labels, probabilities, persistence, metrics/plots | Partial | Refit metadata, binary proba, multiclass metrics, direct plot label support |
| 10 / #41 | Survival policy table and threshold helper | Partial | Table exists; helper permits invalid/infeasible choices; independent numerical tests absent |
| 11 / #42 | Four-facade save/load | Partial | Scores round-trip widely; schema/report state and version validation do not |
| 12 / #43 | Enrich five posts and add two | Partial | Two posts exist; five enrichments remain; clinical comparison needs correction |
| 13 / #44 | Dates/version, stamping, CI, JSON-LD | Partial | Renderer and JSON-LD exist; stamping script, CI, and broad metadata population remain |

**Count: 1 substantially complete, 11 partial, 1 open.** These are conservative
audit statuses. They are not a weighted completion score or a statement that
only one feature works.

## Spec findings

P1 means fix before sign-off because a result, fitted behavior, or audit record
is incorrect. P2 means a required behavior or reliability guarantee remains
incomplete. Findings below separate reproduced errors from source-based gaps.

### F1 — P1: Required inference is absent, while ridge inference is overstated

Sources: `crates/mltreelib-core/src/model_tree.rs:2787` and `:2810`.

Unpenalized binomial/probit fits still return estimates-only prose. No covariance
implementation for the promised GLM families appears in this change. Calling an
iterative fit a reason to withhold all inference does not satisfy the spec.

Conversely, the inference guard omits `l2`. A Gaussian linear leaf with `l2=0.5`
prints ordinary regression standard errors, t statistics, and p-values. Spec 35
requires a valid mathematical basis or an explicit estimates-only table.

**Fix:** return family-appropriate covariance from supported unpenalized solvers.
Suppress unsupported penalized inference. Compare coefficients and covariance
with an independent calculation, including singular and penalized cases.

### F2 — P2: Several family summaries still omit what the leaf learned

Source: `crates/mltreelib-core/src/model_tree.rs:2644–2833`.

| Family | Missing promised content |
|---|---|
| Huber | Robust scale, including the linear case |
| Quantile | Standard error and uncertainty-method label |
| Kaplan-Meier survival | Confidence intervals, at-risk counts, per-time events |
| Causal | Effect interval |
| Heteroscedastic | Actual location and scale coefficient values |
| Linear softmax | Actual coefficients per class |
| k-NN | Required row-specific neighbor table is not provided by the new summary path |

Existing row-level neighbor APIs need explicit integration or documentation
before classifying the entire k-NN capability as absent. Generic constant
summaries are still prose rather than the uniform summary tables requested.

**Fix:** check required fields and numerical contents per family. Do not use
absence of two old stub strings as the acceptance test.

### F3 — P1: ModelTree.report() labels root variance as final fitted loss

Source: `crates/mltreelib-core/src/model_tree.rs:2871` and `:2900`.

For `x=0..49`, `y=2*x+3`, one unpenalized linear leaf has prediction RSS **0.0**.
The report's final objective is **41,650.0**, taken from root target SSE.
The report also hardcodes `converged=True` and minimization for every family.

**Fix:** report the actual objective and observed solver status. Leave fields
absent when the engine does not supply them. Expand effective controls so that
the report can reproduce the fit rather than listing only a subset.

### F4 — P1: String-label fitting leaves inconsistent fitted metadata

Source: `crates/mltreelib-py/src/lib.rs:4825` and `:4833`.

Fit the same default model first on two string classes, then on three.
`classes_` contains three labels, but probability rows contain **two columns**.
The inferred class count survives refit. Separately, a fresh default binary
string-label model keeps Gaussian family, so `predict(kind="proba")` raises.

**Fix:** distinguish constructor choices from inferred fitted state. Reset the
latter on each fit. Establish one consistent binary classification path and
test binary-to-multiclass and classification-to-numeric refits.

### F5 — P1: Multiclass string probability metrics compare indices with names

Source: `python/mltreelib/metrics_report.py:943–955`.

The preparation step encodes targets to integers but passes string names into
`_one_vs_rest`. It then evaluates `t == cls`, which is false for every row.
Perfect predictions for `['a','b','c']*4`, with 0.9 on the correct probability
column, report **zero positives and undefined AUC/AP for every class**.
Reported per-class Brier is **0.2716667**, versus the correct **0.005**.

**Fix:** compare encoded targets with column indices and use names for display.
Test positive counts and independently computed AUC/AP/Brier. The existing
string test checks display labels only. Also complete the promised label-aware
plot path: existing direct plot functions still expect numeric targets.

### F6 — P1: Save/load preserves scores but loses the new public behavior

Sources: `python/mltreelib/cluster.py:304–319` and
`python/mltreelib/anomaly.py:328–353`.

Cluster state omits `_n_features`, names, profiles, and metrics. After saving a
two-feature PCT, the original rejects a three-feature query. The loaded model
accepts it. A loaded PCT can report six clusters while its summary says no
non-noise clusters were discovered.

Anomaly state omits names, top cases, training count, and flagged count. A loaded
EIF loses its review queue and reports flagged rate zero while scores stay equal.

**Fix:** persist or reconstruct schema and summary state. Check parity of
predictions, report dicts, summaries, names, and invalid-input errors. Add context
anomaly to the submitted engine matrix.

### F7 — P1: Cluster profiles count valid categorical values as missing

Source: `python/mltreelib/cluster.py:252–263`.

Complete `"a"/"b"` categorical values fail `float(value)` and increment the missing
count. A mixed categorical/numeric PCT reports categorical missing rate **1.0**,
prototype `None`, and `category=NA` despite complete data.

**Fix:** distinguish missing detection from numeric conversion. Report category
counts and mode for categorical features. Test mixed types with real missingness.

### F8 — P1: Causal linear leaves bypass configured design controls

Source: `crates/mltreelib-core/src/leaf.rs:987–1061`.

The new fitter uses all active columns instead of the shared design preparation.
A root-only tree with `leaf_cols="path_used"` still produces feature-dependent
CATE, despite having no path features. The path also substitutes arm means
regardless of `leaf_na_policy` and passes empty monotone constraints.

It silently sets ridge to `max(l2, 0.01)`. On noiseless `tau(x)=x` data, explicit
`l2=0` predicts approximately `[-5,+5]`. Multiplying the feature by `1e-5` while
keeping identical outcomes changes equivalent-query predictions to
**[-0.50009,-0.49989]**. The report still says `l2=0`.

**Fix:** use the existing design and control ownership for both treatment arms.
Honor explicit regularization. Use documented numerical fallback behavior when
a fit is singular. Add scale, missing-policy, selected-column, and constraint
tests at the Rust layer.

Honesty nuance: the new fitter receives honest estimation rows when sufficient.
Changing only structure-sample outcomes leaves CATE unchanged in that case.
The pre-existing insufficient-support fallback uses structure rows. Do not claim
unconditional honesty. The submitted causal conformance test does not enable it.

### F9 — P2: Structured reports omit required profiles and queues

Sources: `python/mltreelib/cluster.py:454–494`,
`python/mltreelib/anomaly.py:557–592`, and `python/mltreelib/report.py:69`.

The tables are private Python caches appended to summary text. Report dict/JSON
contains neither profile nor queue tables. Cluster validity and stability are
absent. Cluster text hides missing rates and all features after the first four.
Anomaly text omits the per-case threshold. PCA/NMF anomaly `.report` returns the
component report, without anomaly threshold and flagged diagnostics.

**Fix:** put these tables in the shared report representation, then render text,
Markdown, dict, and JSON from that representation. Compute required diagnostics,
or state why an engine cannot supply them. Avoid a second report implementation.

### F10 — P2: Anomaly diagnostics and driver wording overstate their evidence

Source: `python/mltreelib/anomaly.py:283–313` and `:573–592`.

With EIF, `contamination=0`, and 40 rows `[i,i%3]`, `predict` flags **14** rows using
its fallback cutoff. The report says **zero flagged**, rate zero, and threshold
zero. The queue counts flags only when an explicit threshold exists.

Leading features are the largest absolute marginal z-scores. They are not engine
contributions and do not establish why an isolation or density score is high.
Categorical-only inputs can have no listed drivers. The new review-queue post
presents this as per-case driver attribution.

**Fix:** share the effective cutoff and comparator with prediction. Label current
features as standardized deviations. Supply engine evidence or explicitly state
the explanation limitation. Test zero contamination, ties, and categorical data.

### F11 — P2: survival_threshold returns invalid or infeasible selections

Source: `python/mltreelib/metrics_report.py:1449–1481`.

With two rows and default `min_flagged=5`, no candidate is eligible, but the helper
returns the minimum score anyway. It also accepts `horizon=-1`, unlike the report,
and does not apply the report's binary event validation.

**Fix:** share survival argument validation and raise when no candidate is
eligible. Specify the selection objective and treatment of censoring. Add a
hand-checkable KM/Greenwood/cost case and boundary tests. The existing test checks
table names and cost keys, not numerical correctness. The Python implementation
also needs reconciliation with the Rust-source-of-truth rule below.

### F12 — P2: PCA/NMF snapshot loading bypasses envelope version checks

Source: `python/mltreelib/anomaly.py:387–395`.

Changing a saved PCA anomaly snapshot to `format_version=999` still loads it.
The special component branch returns before shared envelope checks.

**Fix:** check the common envelope before dispatching to the engine. Test unknown
versions and malformed configuration/state on the same public load surface.

### F13 — P1: The clinical comparison learns its imputer from test data

Source: `examples/guides/clinical_triage_missing_labs.py:38–52`.

The comment says training median, but medians and modes come from the full `df`.
Only afterward does the code split the imputed dataset. This leaks test feature
distribution into the comparison. It does not prove the displayed numbers are
fabricated, but it makes the comparison unsuitable for the claimed held-out test.

**Fix:** split once, learn baseline fill values on training rows only, and apply
those values to test rows. Rerun results and figures. Keep explicit imputation
inside this comparison, not a data helper. Replace the post's repo-relative
parquet path with the loader API. Audit the stated clinical fields against the
actual TabArena subset before repeating source-dataset claims.

### F14 — P2: Documentation completion exceeds what the gates exercise

Sources: both new `docs/blog/*.md` posts, `overrides/main.html:26–40`, and
Spec 35 work items 12–13.

Neither new post contains an executable `<!-- run -->` marker. Their metric
tables do not have generated output blocks. The snippet gate therefore skips
their Python examples. `test_blog_examples.py` does not execute these new scripts.
The build proves rendering, not experimental correctness.

The five older enrichments remain undone. `scripts/docs/stamp_dates.py` is absent,
no date/version CI check was added, and the renderer alone does not populate main
page metadata. Spec status and issue tables still call implemented surfaces open.

**Fix:** finish the agreed edits and automation. Tie quantitative claims to
regenerated output. Check the stamping operation in read-only CI mode. Update the
spec register to reflect partial completion and remaining acceptance conditions.

**Spec finding count: 14 — eight P1 and six P2.** Several findings contain related
symptoms with one responsible fix. This count is not a claim of exhaustive bug
coverage.

## Standards assessment

These findings are a separate review axis. They overlap the spec findings and
must not be added to 14 as extra independent defects.

| ID | Documented standard | Observed breach | Required correction |
|---|---|---|---|
| T1 | AGENTS.md: Rust owns algorithms; new core capability needs Rust tests | New causal fitting, reporting, and inference behavior has no changed Rust test file | Add behavior tests in core, plus public Python coverage |
| T2 | AGENTS.md: Python is a thin shell | New KM/Greenwood policy calculations and threshold optimization live in Python | Reuse existing core survival primitives or extend the responsible Rust layer |
| T3 | Definition of done rules 4–6: generated output, real data, gates | New posts bypass snippet execution; clinical post uses an untracked repo-relative data path | Use loaders and generated output; correct and rerun the comparison |
| T4 | Testing Decisions and contributing/testing.md: hand-checkable behavior, missingness, determinism | Headings/banned phrases and five prediction comparisons cannot check promised statistics or persistence parity | Assert numerical fields, controls, loaded errors, input preservation, and deterministic reports |

**Standards finding count: four.** T1 and T2 carry the largest architectural and
verification risks. This review does not treat stylistic preferences as defects.

Useful design choices remain: the shared extraction helper, shared report type,
retained numeric target path, explicit PCA/NMF missing-input refusals, and the
absence of a new runtime dependency. Keep those choices while correcting behavior.
The main architectural weakness is duplicate ownership: report facts live partly
in Rust, partly in facade caches, and partly in custom summary strings. Persistence
does not know all these facts. Consolidating report data fixes more than formatting.

## Minimal public-API reproductions

Run with `RAYON_NUM_THREADS=1 uv run --no-sync python <file.py>`.

```python
from mltreelib import MetricsReport, ModelTree, survival_threshold

# F5: all classes have four positives, but current OVR reports zero.
r = MetricsReport(
    "classification",
    y_true=["a", "b", "c"] * 4,
    y_pred=["a", "b", "c"] * 4,
    proba=[[.9, .05, .05], [.05, .9, .05], [.05, .05, .9]] * 4,
)
print(r.tables["one_vs_rest"])

# F3: perfect linear fit, wrong reported final objective.
x = [[float(i)] for i in range(50)]
y = [2 * row[0] + 3 for row in x]
m = ModelTree(leaf="linear", l2=0, max_depth=0, min_rows=5, prune="none")
m.fit(x, y)
print(sum((a-b)**2 for a, b in zip(y, m.predict(x))))
print(m.report().to_dict()["objective"]["final_value"])

# F4: class count survives refit.
x = [[float(i % 10)] for i in range(90)]
m = ModelTree(max_depth=0, min_rows=5, prune="none")
m.fit(x, ["a", "b"] * 45)
m.fit(x, ["a", "b", "c"] * 30)
print(m.classes_, m.predict(x[:2], kind="proba"))

# F11: no threshold can flag at least five of two rows.
print(survival_threshold([1., 2.], [0., 0.], [.1, .2]))
```

## Fix order and sign-off conditions

1. **Correct misleading results first:** F1, F3, F4, F5, F7, F8, and F10.
   Add failing numerical or control-behavior tests before each fix.
2. **Restore handoff reliability:** F6 and F12. Check all public behavior after
   JSON and file round trips, not only five training-row predictions.
3. **Finish explainability:** F2 and F9. One shared structured report must carry
   the required learned terms, support, uncertainty, profiles, and queues.
4. **Finish survival selection:** F11 and T2. Check independent numerical values
   and invalid/infeasible inputs in the responsible layer.
5. **Repair experimental evidence and finish docs:** F13 and F14. Regenerate
   claims and figures, enrich five posts, implement stamping/CI, update statuses.
6. **Close the proof gap:** enumerate accepted combinations; cover every engine;
   add core tests; rerun the full suites and docs gates after the final edits.

Keep the handoff's Tier B work separate: Spec 34 cross-dataset comparisons,
scale-free cp/Elo, and the CatBoostEncoder prior decision do not explain the core
Spec 35 gaps. The five post enrichments and date automation are **inside** the
agreed next-PR scope, even though the supplied summary places them outside edits.

## Limits and observer record

- No fixes, commits, release changes, or issue updates were made.
- No online loader run, optional dependency expansion, cross-platform check,
  release benchmark, or full clinical/seismic script rerun occurred.
- No claim of exhaustive security review or measured runtime performance.
- Existing sufficient-support honesty behavior passed a focused probe. The
  fallback caveat predates this change and is not counted as a new regression.
- Observer scan read all 15 log headers. Its checkpoint writes failed because
  `/home/jkapila/.claude` is outside writable roots. No observer IDs were logged.
  Findings are retained here. No skill changes were made.

**Final assessment:** the implementation is a useful partial delivery. Correct
reported facts and persistence first, then complete the missing statistical and
structured summary contract before marking Spec 35 done.
