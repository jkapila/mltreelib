# F14: blog evidence and date automation
Branch: spec-35/family-summaries-skill-and-reliability. Delivery: ask-on-risk, local work units only.
Runner: uv run pytest; standard-library CLI checks; documentation gates. Forecast: about 350 authored lines.

## Specs
S1. "Let's start working on these along with these changes. Meanwhile, I'm fixing the docs side of it, you can start with the blogs and everything. Use subagent as in when needed:"
S2. "Remaining: F14 (Task 14) — blog enrichment, scripts/docs/stamp_dates.py"
Scope: reconcile the seven already-enriched posts, add reproducible date/version stamping and its CI check, and record evidence. Preserve concurrent guide and clinical SVG edits.
Assumption: preserve explicit publication dates. Backfill missing dates from first Git history, not wall time. Ignore metadata-only history for updated dates.
Checks: isolated CLI regression tests, non-mutating metadata check, blog snippet checks, Python suite, navigation, benchmark metadata, site build.

## Tasks
- T1 [S1-S2] inline, checked: enrichment already committed in cd0ed4f. Read-only explorer f14_map confirmed existing evidence.
- T2 [S2] inline, checked: stamper and 14-page metadata, eight CLI tests GREEN after five missing-script RED failures. No writer trigger applies. Commit pending.
- T3 [S1-S2] inline, checking: CI and contributor instructions implemented. Independent verifier found no blocker. Final suite: 853 passed, 4 skipped. Commit and native review assessment pending.

## Log
L1. User request: "Let's start working on these along with these changes. Meanwhile, I'm fixing the docs side of it, you can start with the blogs and everything. Use subagent as in when needed:\n\n Remaining: F14 (Task 14) — blog enrichment, scripts/docs/stamp_dates.py"
L2. Initial dirty files: .gitignore, docs/assets/guides/blog-clinical-missingness.svg, docs/assets/guides/blog-clinical-triage.svg, untracked .atl/. Preserve all.
L3. Seven-post enrichment and real-data evidence exist in cd0ed4f. Date rendering and JSON-LD exist in overrides/main.html. Only three articles contain dates/version. General docs prose remains maintainer-owned.
L4. Checks: 851 Python passed, 4 skipped; 377 Rust passed; full snippets, nav, benchmarks and Zensical passed. f14_verify independently probed UTC dates, metadata-only history, renames, version refresh and rejected inputs. Six focused tests passed before two additional probes were added. No remote CI execution.
L5. Risk: item 5 (test and deploy workflow changes). No existing package API or algorithm changed. Only date/version metadata changed in blog/main pages. Existing prose and concurrent SVG edits stay intact.
L6. Final local proof: eight focused tests passed; Python 853 passed, 4 skipped, 9 warnings. Scoped Ruff and whitespace checks passed. Rust/snippet/site results remain valid because later changes only added tests and recorded evidence. No prior CLI shares code with the new stamper, so differential compatibility testing does not apply. Long-check wrapper initially used reserved zsh variable status; pytest itself passed, and a corrected wrapper recorded subsequent commands. Observer: none logged, configured home log is read-only.
