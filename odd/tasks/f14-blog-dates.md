# F14: blog evidence and date automation
Branch: spec-35/family-summaries-skill-and-reliability. Delivery: ask-on-risk, local work units only.
Runner: uv run pytest; standard-library CLI checks; documentation gates. Forecast: about 350 authored lines.

## Specs
S1. "Let's start working on these along with these changes. Meanwhile, I'm fixing the docs side of it, you can start with the blogs and everything. Use subagent as in when needed:"
S2. "Remaining: F14 (Task 14) — blog enrichment, scripts/docs/stamp_dates.py"
S3. "Also add the zooming thing on the mermaid diagram if that is possible. Check that we did that research, I think, the last time. See if we can add that to this one also. Then we'll look at the API surface completeness so that the whole of thing is complete Use subagent to do all these tasks"
Scope: reconcile the seven already-enriched posts, add reproducible date/version stamping and its CI check, and record evidence. Preserve concurrent guide and clinical SVG edits.
Assumption: preserve explicit publication dates. Backfill missing dates from first Git history, not wall time. Ignore metadata-only history for updated dates.
Checks: isolated CLI regression tests, non-mutating metadata check, blog snippet checks, Python suite, navigation, benchmark metadata, site build.

## Tasks
- T1 [S1-S2] inline, checked: enrichment already committed in cd0ed4f. Read-only explorer f14_map confirmed existing evidence.
- T2 [S2] inline, checked: stamper and 14-page metadata, eight CLI tests GREEN after five missing-script RED failures. No writer trigger applies. Commit `6b2bfe9`.
- T3 [S1-S2] inline, complete locally: CI and contributor instructions implemented. Independent verifier found no blocker. Final suite: 853 passed, 4 skipped. Commit `6b2bfe9`; native review consent declined for this candidate, with no approval record.
- T4 [S3] delegated, complete locally: implemented the saved Mermaid expansion recommendation using a scoped worker, as explicitly requested. API completeness follows later and is not authorized implementation in this task. Final suite: 856 passed, 4 skipped; commit `227782e`; native review consent declined for this candidate only, with no approval record and future reviews enabled.

## Log
L1. User request: "Let's start working on these along with these changes. Meanwhile, I'm fixing the docs side of it, you can start with the blogs and everything. Use subagent as in when needed:\n\n Remaining: F14 (Task 14) — blog enrichment, scripts/docs/stamp_dates.py"
L2. Initial dirty files: .gitignore, docs/assets/guides/blog-clinical-missingness.svg, docs/assets/guides/blog-clinical-triage.svg, untracked .atl/. Preserve all.
L3. Seven-post enrichment and real-data evidence exist in cd0ed4f. Date rendering and JSON-LD exist in overrides/main.html. Only three articles contain dates/version. General docs prose remains maintainer-owned.
L4. Checks: 851 Python passed, 4 skipped; 377 Rust passed; full snippets, nav, benchmarks and Zensical passed. f14_verify independently probed UTC dates, metadata-only history, renames, version refresh and rejected inputs. Six focused tests passed before two additional probes were added. No remote CI execution.
L5. Risk: item 5 (test and deploy workflow changes). No existing package API or algorithm changed. Only date/version metadata changed in blog/main pages. Existing prose and concurrent SVG edits stay intact.
L6. Final local proof: eight focused tests passed; Python 853 passed, 4 skipped, 9 warnings. Scoped Ruff and whitespace checks passed. Rust/snippet/site results remain valid because later changes only added tests and recorded evidence. No prior CLI shares code with the new stamper, so differential compatibility testing does not apply. Long-check wrapper initially used reserved zsh variable status; pytest itself passed, and a corrected wrapper recorded subsequent commands. Observer: none logged, configured home log is read-only.
L7. T2/T3 implementation committed as 6b2bfe9. Hooks passed with one pre-existing Clippy clone warning. Native review assessment initially unavailable because of undeclared unrelated untracked configuration and sandbox storage restrictions. Resolving canonical preflight without treating this as approval. Preserve .engram/ runtime-generated config too.
L8. User request: "Also add the zooming thing on the mermaid diagram if that is possible. Check that we did that research, I think, the last time. See if we can add that to this one also. Then we'll look at the API surface completeness so that the whole of thing is complete Use subagent to do all these tasks"
L9. Saved research: references/research/2026-11-29-mermaid-zoom-and-expansion-research.md. Existing image lightbox does not target inline Mermaid SVG. Implement an accessible native-dialog viewer without changing Mermaid security settings or adding runtime dependencies. Keep compact inline diagrams and existing image zoom.
L10. F14 implementation commit `6b2bfe9` records the stamper, 14-page metadata, CI check, and local proof. Native review is still pending; do not claim review approval. T4 Mermaid zoom work remains in progress.
L11. T4 final local proof: Python suite 856 passed, 4 skipped, 9 warnings; Zensical build passed; Node syntax check, scoped Ruff, scoped diff check, and `stamp_dates.py --check` passed (14 pages, 0 stale). Browser zoom checks ran with the configured Chromium. Risk item 4 remains delayed rendering and instant-navigation ordering; native review is pending.
L12. F14 native consent was declined for commit `6b2bfe9` (`declined_this_candidate`); no approval or review record exists, and future reviews remain enabled. Independent final zoom recheck passed 12 rendered-geometry and restoration assertions. All checks ran before the pending zoom commit; risk item 4 remains delayed rendering and instant-navigation ordering.
L13. Zoom unit commit `227782e` contains the accessible viewer and tests. Hooks passed with the known pre-existing `lib.rs` clone warning. Native review is pending for the separate high-risk item 4 candidate (`review_due=high_risk`). No physical-device or real-touch validation was performed.
L14. Zoom native consent was declined for commit `227782e` (`declined_this_candidate`, target `sha256:4bd2851d01bfb33b3816b07bb693c5d684825f93a84731fb2c3916b7f33fd1f3`). Together with F14 commit `6b2bfe9`, both candidate reviews were declined; no native approval records exist, global review mode remains default-on, and API completeness work has not started.
