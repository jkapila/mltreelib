# Reliability sequence and research index

Date: 2026-11-29.

## Saved material

All seven files below were checked as present and nonempty on this date.
The six new audit/research files are currently untracked in Git. The existing
remediation ledger has uncommitted changes. Disk persistence is confirmed;
commit, remote backup, and publication are not claimed.

| Material | File |
|---|---|
| Original Spec 35 implementation audit | [Implementation audit](2026-11-29-spec-35-implementation-audit.md) |
| Finding-by-finding remediation state | [Remediation ledger](2026-11-29-spec-35-remediation-ledger.md) |
| First-party technical business writing research | [Editorial research](2026-11-29-technical-business-blog-patterns.md) |
| Seven-post enrichment, measured reruns, and earlier next-work recommendation | [Blog handoff](2026-11-29-blog-enrichment-and-next-work.md) |
| Current guide/concept/example/blog audit | [Developer learning audit](2026-11-29-developer-learning-surface-audit.md) |
| Counts for 39 documentation pages | [Inventory CSV](2026-11-29-learning-surface-inventory.csv) |
| Nonlinear model summaries, five-paper review | [Summary research](2026-11-29-nonlinear-model-summary-research.md) |

Independent content execution is tracked in the
[content remediation ledger](2026-11-29-content-remediation-ledger.md).

Diagram interaction research is recorded in
[Mermaid expansion and zoom](2026-11-29-mermaid-zoom-and-expansion-research.md).
It is research-only; no site interaction changes were made.

This index and the sequence below are new planning artifacts. They do not mark
the implementation or documentation findings complete.

## Agent assignment

- **Default worker:** GPT-5.6 Luna, explicitly selected, with `fork_turns=none`
  and a self-contained task brief. Use it for scoped content edits, example
  repairs, evidence collection, and bounded checks.
- **Independent reviewer:** another scoped Luna worker when a review is needed.
  It checks the requirement and actual diff, not just the implementation report.
- **Primary agent:** coordinates ownership, resolves scope and semantic questions,
  and checks integrated evidence. Do not clone the primary model into routine
  subagents.
- **Escalation:** use a more capable model only for a specific unresolved
  mathematical/architectural question, repeated failed checks, or comparable risk.
  Do not escalate the entire content campaign automatically.

Each brief names owned files, prohibited files, acceptance conditions, required
checks, and the dependency on any in-progress core correction. Workers do not
commit unrelated edits or revert another session's work. One owner runs builds
and multicore validation at a time.

## Current starting point

The ledger at this check marks F1, F3, F4, F5, F7, F8, and F10 checked.
It marks F2, F6, F9, F11, F12, F13, and F14 pending.
These are reported ledger states, not a fresh independent acceptance review.
Read their remaining limitations before treating a checked item as a guarantee.

Some pending work already exists as local edits. In particular, the blog task
corrected the clinical training-only imputation comparison and expanded seven
posts. Reconcile the current diff before repeating F13 or the article portion
of F14. Metadata stamping and CI remain distinct work.

## Recommended sequence

### 1. Preserve evidence and reconcile ownership

Review and commit the research artifacts separately from code fixes. Keep the
historical audits intact. Check the current ledger and worktree before assigning
another task. Do not start a competing summary implementation while the existing
Spec 35 remediation owner is working on the same contract.

### 2. Finish relevant Spec 35 reliability and native summaries

Continue the existing remediation stream. The minimum summary contract must
describe the actual fitted function and support, with valid uncertainty or a
specific reason it is unavailable. Finish the missing family fields and shared
structured report tables in F2/F9. Check that F6/F12 persistence carries that
state and rejects unsupported snapshot versions. Complete F11 validation and
numerical evidence. Accept or correct F13's existing edits rather than duplicating
them, and finish the remaining F14 automation.

Summary data and persistence must agree before documentation promises stable
fields or renders final screenshots. Unsupported p-values, fixed confidence
labels, and representative rule values presented as full predictions are trust
defects, not presentation polish.

This stage does not include a universal explainer, new nonlinear model families,
ALE infrastructure, or SHAP integration. Use the nonlinear-summary research to
finish native representations first.

### 3. Run independent content truth repairs in parallel

A Luna content worker can immediately correct documentation claims that do not
depend on pending APIs: remove a causal-survival claim without a treatment input,
explain validation versus test selection, qualify fairness/honesty guarantees,
and repair navigation or environment instructions. Assign one small coherent
task at a time.

Example changes that alter results need their own controlled rerun. Remove
forecast target leakage, correct tuning partitions, repair Dataset indexing,
and unify the quickstart experiment before promoting their metrics. Coordinate
builds and output regeneration with the core owner. Do not freeze documentation
against intermediate summary behavior.

### 4. Deepen guides against the stable contracts

Update each existing task guide separately: contract and units, baseline, one
controlled comparison, one deliberate failure, output interpretation, then
persistence/handoff. Explain what an output cannot establish. Keep the actual
example script and the page consistent.

Extend the existing skill recipes with exact shapes, roles, prediction kinds,
supported options, minimum version, and failure behavior. Avoid a second parallel
documentation system. A cheap agent can perform this work after the owning core
task supplies its checked interface and examples.

### 5. Regenerate evidence and accept the release baseline

Run the relevant real-data experiments and regenerate tables, figures, and
snippets from one identified code revision. Finish actual example smoke checks,
the documentation PR gate, and the required Rust/Python/docs checks after the
final edits. Commit one completed task at a time with review and evidence.

Create conceptual visuals and reel storyboards earlier when their claims are
stable. Render performance-led reels only from accepted, reproducible evidence.
Do not wait for unrelated feature work, and do not strip limitations from the
short-form version. A complete reel campaign is not a release prerequisite.

### 6. Deliver a small ModelForest slice

ModelForest is the next model capability. It can proceed once the shared
reliability contracts it inherits are checked. It need not wait for every guide
or reel to be polished.

Start with the agreed bagging/committee slice, deterministic member seeds,
correct out-of-bag accounting, persistence and report parity, and a small
matched-budget real-data comparison. Evaluate grouped/time data with appropriate
splits; row-level out-of-bag estimates do not solve dependence or leakage.
Documentation polish can continue in separate files during this stage.

Broader conditional-effect explainers, SHAP, ModelBoost, and ModelMeta remain
separately scoped work. Do not turn a native-summary repair into a second large
feature campaign before the existing contract is reliable.

## First content task to assign

Use a Luna worker for D03 in the developer learning audit: correct the
causal-survival section in `docs/guides/uplift.md` to describe the demonstrated
survival-only contract. Read the paired example before changing its label.
Do not invent a treatment-aware API or change model mathematics. Check source
claims, links, and any changed executable output, obtain a scoped review, then
commit only this task's files under the normal repository workflow.

This is an assignment recommendation, not a claim that the worker was started
or that this correction was implemented in this planning turn.
