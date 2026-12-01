# Content remediation ledger

Date: 2026-11-29.
Source: [developer learning audit](2026-11-29-developer-learning-surface-audit.md).
Sequence: [reliability plan and research index](2026-11-29-reliability-sequence-and-research-index.md).

This ledger covers independent content repairs. The existing Spec 35 ledger
continues to own algorithms, family summaries, shared report structure,
persistence, survival policy selection, and its release gates.

## Commit record

The first content batch and seven refreshed business posts landed in commit
`cd0ed4f` on 2026-11-30. The historical "not committed" statements below describe
the earlier review snapshot, not the current Git state.

## Quickstart, forecasting, and inspection repairs — 2026-11-30

- **D01:** removed retrospective detrended outcomes from forecast features.
  Corrected the benchmark rolling mean to exclude the current outcome.
  Regenerated the figure and snippet output. The snippet now reports RMSE
  15.13 for mean leaves and 8.85 for linear leaves. Both workflows describe
  rolling one-step scoring, not a fixed-origin multi-step forecast.
- **D07:** aligned quickstart code, page, metrics, tree text, and SVG at depth
  three with eight linear leaves. Documented loader/plot prerequisites and cache
  behavior. Removed the unconditional NumPy import and physical-law claims.
- **D06:** inspection and model-building scripts use the registered Dataset
  loader and native mixed inputs. Removed preprocessing fitted before splitting
  and corrected `test.x[0]`. The mixed-input tour explicitly omits numeric-only
  winnowing. An offline subprocess test executes both actual scripts with
  categorical values, None, and NaN.
- **D04 documentation:** corrected API names and Mermaid direction. Explained
  representative rule scalars and showed a local linear equation with actual
  row predictions. This does not change the product's rule-export representation
  or establish inferential validity for rule confidence.
- Refreshed generated clustering/anomaly report snapshots after the full
  snippet check detected output drift from the separate Spec 35 report changes.
  This is not the broader anomaly-workflow repair in D09.

Checks: **843 passed, 4 skipped** in the full Python suite. Three focused
example checks passed, including a behavioral forecast-leakage test. Scoped
Ruff, navigation, benchmark metadata, and the site build passed. The full snippet
sweep found only the two stale report snapshots above. After regeneration,
their scoped checks and checks of all three repaired pages passed.

No Rust/package implementation changed. New capability, tuning repairs, a
dependency-free onboarding path, and the remaining content audit stay separate.
Observer IDs: none logged because the configured home log is read-only.

## First parallel batch

| Task | Owner/model | Owned files | Status |
|---|---|---|---|
| D03: survival-only fit is not causal RMST estimation | content_survival_truth / GPT-5.6 Luna | `docs/guides/uplift.md`, `examples/guides/survival_causal_survival_honest.py` | Implemented, reviewed, checked; not committed |
| D11: replace stale serving/visualization contracts | content_serving_truth / GPT-5.6 Luna | `docs/guides/serving-contract.md`, `docs/guides/visualization.md` | Serving/visualization subset implemented, reviewed, checked; not committed |

Workers have disjoint ownership, fresh contexts, and explicit cheaper-model
selection. They do not change Rust/Python package code or run shared builds.
The primary agent reviewed and integrated the results. A separate GPT-5.6 Luna
reviewer checked both changes. D11's other findings, including contradictory
regression results and cluster-report descriptions, remain outside this batch.

## Completed batch evidence

- D03 now describes survival-only prognostic fitting. The script generates
  prognostic subgroups, passes no treatment input, and prints median survival
  predictions without claiming CATE or an RMST effect. Its invalid `f64`
  annotation and inaccurate noise/censoring comments were corrected.
- D11 now describes current width policies, scoped categorical/break-down
  behavior, corrected DOT operators, and the working fitted-calibration example.
  Raw missing preservation is distinguished from model-internal policies.
- Independent review found two remaining overstatements: exclusive structure-row
  use and unconditional extra-column rejection. Both were corrected. The
  reviewer accepted the final passages, including the excluded-ID/group-column
  exception and estimation-support fallback.
- Actual survival example run passed with `RAYON_NUM_THREADS=1`. The fixed demo
  returned adaptive/honest median estimates of 47.16/40.87 and 64.13/66.95 for its
  two queries. These are predictions, not an accuracy or causal-effect claim.
- Scoped three-page snippet checks and the complete snippet check passed.
- Site build passed with no issues. Navigation and benchmark checks passed
  (35 benchmark entries, two published).
- Changed-script Ruff and scoped whitespace checks passed.
- Full Python suite passed: **839 passed, 4 skipped**, 9 warnings, 32.66 seconds.
  No Rust code changed in this content batch, so no Rust build was started.
- The example gallery and sitemap/LLM artifacts were regenerated. Some generated
  files also contain preceding uncommitted blog work; do not stage them blindly
  as if all changes belong to these two tasks.

Checks are current-batch evidence, not acceptance of every concurrent Spec 35
change. No commits or pushes were made. Commit handoff must preserve the other
session's work and keep the two content tasks separately reviewable.

## Acceptance conditions

### D03

- Explain the prediction returned by the actual survival-only API.
- Remove treatment-effect claims from code that supplies no treatment input.
- State honesty support/fallback limitations without inventing inference.
- Keep the guide and actual example script consistent.
- Run the script and check any changed executable documentation.

### D11

- Replace historical bug notices with current, scoped behavior.
- Check width warnings/errors, categorical prediction/explanation, and DOT labels.
- Link the working fitted-calibration example rather than calling it unavailable.
- Preserve schema, artifact-data, persistence, and model-policy caveats.
- Do not generalize a tiny probe to every model or input configuration.

## Work deliberately left with the existing remediation owner

- F2/F9 native family summaries and structured cluster/anomaly reports.
- F6/F12 persistence parity and snapshot version checks.
- F11 survival policy mathematics and validation.
- Acceptance of existing F13 clinical edits and remaining F14 date/CI work.

## Subsequent content tasks

After this batch, prioritize D01 forecasting leakage and D02 tuning/test
separation. They need result regeneration, not wording changes alone. Then fix
the inspection migration, quickstart consistency, and anomaly workflow semantics.
Coordinate numerical-output regeneration with the implementation owner.

The missing safeguards are an actual-example smoke matrix, stable/development
version labels, explicit environment/data/output requirements, and archived
evidence for promoted performance claims. Track these as bounded tasks rather
than adding a new documentation framework.

Conceptual storyboards can proceed from checked claims. Performance-led reels,
screenshots of evolving summary fields, and advanced explainers remain outside
this first batch.
