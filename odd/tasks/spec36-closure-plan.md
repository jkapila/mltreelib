# Spec 36 consolidation and coverage audit
Branch: spec-35/family-summaries-skill-and-reliability. Delivery: ask-on-risk, local documentation only.
Checks: source-backed coverage matrices, cross-reference/readback checks, scoped whitespace checks. Forecast: about 400-600 authored documentation lines.

## Specs
S1. "Let's create a spectator 6 with the leftover of spect 35 add spec 34 spec 33 the works and a bounded spec 28 work that is the measure of the job and then let's validate spec 20 to see if everything is rightly covered or not and what is left is back 27 to be precise so basically we are closing with the updated version and then moving the rest of the stuff to spec 36 with a closed thing which gives a lot of boost to the package"
S2. "make use of to-spec skill for writing specs"
S3. "specs shdoul go in in `specs` folder only"
S4. "yes. We can add more datasets if needed."
Interpretation: create Spec 36 as the bounded next-work package. Reconcile Spec 35 delivered scope and transferred leftovers. Check Spec 20 and Spec 27 coverage against current source. Include remaining Spec 33/34 work and a bounded Spec 28 slice without claiming future work is implemented.
Boundary: specification and audit changes only. No package implementation, version bump, release tag, push, or publication is authorized by this document.
Confirmed acceptance seams: existing public model/report interfaces and benchmark commands, backed by Rust core tests. Use existing datasets first. Additional datasets need a named evidence gap, licence/schema checks and reproducible acquisition. No dataset downloads in this documentation task.

## Tasks
- T1 [S1,S3] delegated, checked: Spec 20/27 coverage matrices are in Spec 36, with source/test references and runtime evidence limits.
- T2 [S1-S4] delegated, checked: Spec 36 has eight required work packages, deferred/gated committee work, acceptance seams and exclusions.
- T3 [S1,S3] delegated, checked: source specs/index cross-reference Spec 36; Spec 35 remaining scope is superseded, not marked implemented.
- T4 [S1-S4] inline, complete: parent readback/source spot check and structural checks passed. Specification work committed in db588e1; native assessment medium, review_due=false (under_budget).

## Log
L1. Original user request: "Let's create a spectator 6 with the leftover of spect 35 add spec 34 spec 33 the works and a bounded spec 28 work that is the measure of the job and then let's validate spec 20 to see if everything is rightly covered or not and what is left is back 27 to be precise so basically we are closing with the updated version and then moving the rest of the stuff to spec 36 with a closed thing which gives a lot of boost to the package"
L2. Existing user-owned changes: .gitignore, two clinical SVGs, .atl/, .engram/. Preserve them. HEAD e5abeb5. Prior F14/viewer native review candidates were declined separately; global mode remains unchanged.
L3. Writer route: user explicitly requested subagents for these tasks. One writer owns the coherent specification/audit delivery and its preparatory reading. No implementation or multi-writer work is needed.
L4. Known correction: ClusterModel/AnomalyModel accept Dataset through _extract_unsupervised_x. Sequence annotations and stale status text are not proof of missing runtime support. Do not repeat that false blocker.
L5. User: "make use of to-spec skill for writing specs". Loaded project .agents/skills/to-spec/SKILL.md. Its publishing step is overridden by the user's local-only instruction.
L6. User: "specs shdoul go in in `specs` folder only". Actual Spec 36 and coverage matrices stay under specs/. No external issue or standalone research artifact is created.
L7. User confirmed existing public-interface/benchmark acceptance seams: "yes. We can add more datasets if needed."
L8. Writer api_gap_check used to-spec and the confirmed seams. Parent correction batch added explicit story benefits, implemented-behavior exit criteria, full Spec 20 coverage, actual snapshot engine lists, precise Spec 28 phase mapping, Spec 17/27 panel ownership caveat, and the established floating-point reproducibility contract.
L9. Checks: scoped whitespace passed; all required spec sections are ordered, 25 stories contain actor/want/benefit, Implementation Decisions contain no paths/code, and 39 local Markdown links resolve. No code, dataset, version, build, or runtime changes. No meaningful RED/GREEN applies to passive specifications.
L10. Risk: none. Requested specification/status reconciliation changes no consumed public API, credentials, persistence formats, concurrency behavior, dependencies, or delivery configuration. Runtime coverage is not claimed freshly verified. The package release remains a separate decision.
L11. Commit db588e1 records all specification work. Hooks passed (Ruff, ty, Clippy with one pre-existing clone warning). Native assessment: medium/executable_change for the existing operational spec, review_due=false/under_budget; no review started and no approval claimed. No runtime suites were rerun for this documentation-only change. User-owned edits remain untouched. No version bump or publishing occurred.
