# Blog enrichment and the next work sequence

Date: 2026-11-29, Asia/Kolkata.

## Request and scope

The maintainer requested deeper business articles, stronger visualization, and
real-data examples. The same request asked what to tackle after Spec 35 repairs.
Seven existing posts were revised in place. Their URLs remain stable.

Editorial research is recorded separately in
[technical business blog patterns](2026-11-29-technical-business-blog-patterns.md).
It compares six retrieved first-party Stripe, Uber, Netflix, and AWS articles.
Its recommendations concern observed presentation patterns, not measured reader
engagement or marketing conversion.

## What changed

| Article | Before words | After words | Diagrams | Plotted figures | Main substantive change |
|---|---:|---:|---:|---:|---|
| Clinical missingness | 726 | 1,751 | 2 | 2 | Training-only baseline, measured missingness, discharge-time boundary, limited clinical claims |
| Review queue | 622 | 1,857 | 3 | 1 | Held-out evaluation, precision/recall arithmetic, capacity tradeoffs, deviations distinguished from attribution |
| Inventory | 2,198 | 2,074 | 2 | 3 | Real UCI sales replace simulation; chronological replay and explicit economic assumptions |
| Customer churn | 1,623 | 2,099 | 3 | 1 | Business-centered title; tenure is explicitly a surrogate duration, not verified follow-up |
| Causal uplift | 1,571 | 2,156 | 3 | 2 | Response versus effect, honesty, ranking versus policy value, inconclusive results preserved |
| Credit review | 2,338 | 2,801 | 2 | 2 | Split before fitting, training-only WOE/IV, obsolete rule dump removed, historical study separated |
| Predictive maintenance | 1,800 | 2,278 | 2 | 2 | Error-cost economics, alert workflow, weak significance qualified, local fleet validation |

Word counts use whitespace splitting, including code and generated output. They
are not a measure of article quality. The set contains 17 mechanism/evaluation
diagrams and 13 plotted figures. Existing historical figures are labeled where
their fit settings differ from current snippets.

Each article now explains the business decision, evaluation boundary, method,
result interpretation, and the next useful operational test. The blog index,
homepage descriptions, churn navigation label, and example gallery agree with
the revised scope. Misleading claims about automatic compliance, eliminating
censoring bias, and identifying causal drivers were removed or narrowed.

## Real data and actual reruns

### Clinical readmission

- Data: registered Diabetes130US benchmark, 71,518 encounters, 6,293 positives,
  137,663 missing cells.
- Same stratified split for both pipelines: 53,638 training and 17,880 test rows,
  with 1,573 test positives.
- `imputed_baseline` learns medians/modes from training columns only. It modifies
  explicit baseline copies, not data-helper behavior or original inputs.
- Corrected rerun: native AUC 0.6278, average precision 0.1366, Brier 0.0783,
  log loss 0.2873. Baseline: 0.6284, 0.1367, 0.0783, 0.2871.
- Six-field missingness chart added. Similar rounded scores do not establish
  statistical equivalence, calibration, or clinical usefulness.
- Script: `examples/guides/clinical_triage_missing_labs.py`.

### Held-out review queues

- Data: registered seismic-bumps benchmark, 2,584 shifts, 170 hazards.
- Split: 1,938 training and 646 test shifts, including 42 test hazards.
- EIF is one Extended Isolation Tree, not a forest. Its first 100 reviews find
  16 hazards: precision 16%, recall 38.10%, lift 2.46 relative to random expectation.
- DET finds six, and RCT finds seven hazards at the same 100-case budget.
- At 300 cases RCT finds 32 hazards versus 22 for EIF. The article explains this
  ranking reversal rather than declaring a universal winner.
- Training-case summaries are explicitly distinguished from the held-out queue.
- Script: `examples/guides/review_queue_triage.py`.

### Real-sales replenishment

- Official UCI Online Retail archive, CC BY 4.0, SHA-256 pinned in the script.
- Positive UK merchandise sales are an explicit cohort. Recorded sales are not
  presented as unconstrained demand. No transaction data is committed.
- Twelve SKUs and median prices selected from 345 training days ending
  2011-11-10. Evaluation covers 28 later complete days, with 37,472 recorded units.
- Costs, space weights, caps, continuous quantities, and daily inventory reset
  are explicitly assumed. Calendar features are available before ordering.
- Assumed penalty: mean/scale £10,378.96, fractile/scale £10,446.02,
  approximate dual/repair £10,003.00. Price-weighted fill: 40.18%, 40.24%, 42.81%.
- Both caps pass daily feasibility assertions. No global-optimum or deployed
  profit claim is made. The result table and three charts were regenerated.
- Script: `scripts/prescriptive_replenishment.py`; optional workbook reader:
  `uv run --with openpyxl python scripts/prescriptive_replenishment.py --update-docs`.
  No package runtime dependency was added.

Credit, maintenance, uplift, and churn retain their real source datasets. Their
earlier multi-seed comparator studies were not rerun. Current runnable credit
output now uses a real held-out split. The churn source remains a snapshot
dataset; prose no longer claims genuine longitudinal survival validation.

## Checks and independent review

- Full Python suite: **836 passed, 4 skipped**, 8 warnings.
- Seven new focused checks passed: training-only imputation, unchanged inputs,
  unlearnable fill values, review metric arithmetic, training-only retail
  selection/prices, feasibility repair, discontinuous quantiles, and checksum
  refusal. Some checks cover more than one listed behavior.
- Ruff passed for the three changed scripts and two new test files.
- Navigation and benchmark checks passed: 35 benchmark entries, two published.
- Site build passed with no issues. A nonexistent forecasting link found in
  the first build was corrected before the clean build.
- Changed executable blog snippets were regenerated. The complete
  `scripts/docs/run_snippets.py --check` passed with exit 0.
- Example gallery and sitemap/LLM artifacts were regenerated.
- Three measured chart composites were rasterized and visually inspected.
  Inventory and new article Mermaid blocks appear in built HTML. Client-side
  Mermaid rendering was not checked in a browser.
- Independent review corrected the EIF name, narrowed an excessive leakage
  claim, and changed a chart label from calibration to probability error.
  Independent inventory review found no concrete calculation or split defect.

The first broad suite run caught two configuration-reporting failures while
another session repaired PyO3 refit state. The later focused rerun and full suite
passed against the updated extension. No core files were edited by this blog task.

## Recommended next sequence after Spec 35 closes

1. **Finish evidence for the existing surface: Spec 34 comparisons.** Publish
   reproducible survival/competing-risks and randomized-uplift comparisons across
   several registered datasets. Use task-appropriate temporal/grouped splits,
   repeated evaluation, uncertainty, completion rates, and clear failure modes.
   Compare one tree, a no-tree baseline, linear leaves, and existing comparable
   methods under matched budgets. Do not introduce a new ensemble just to fill
   this table. This checks whether the repaired behavior generalizes beyond the
   demonstrations that motivated it.
2. **Complete the pruning/default and arena work: Item 10 / Spec 33.** Use a
   held-out protocol for scale-free cp decisions. Upgrade peer comparisons and
   uncertainty before changing defaults. Keep tuning datasets separate from
   evaluation datasets. Do not read a fixed-depth article comparison as proof
   that a new package-wide default is better.
3. **Ship a small Spec 28 slice: ModelForest.** Start with bagging and the
   Cubist-style committee, with exact out-of-bag accounting, deterministic seeds,
   persistence, summaries, and a measured comparison. The roadmap identifies
   under-ensembled regression as a large opportunity. Check actual prerequisite
   code first: histogram regression splitting already appears in the existing
   regression showcase, despite stale Spec 27 status text.
4. **Use the new evidence to choose further capability.** Consider ModelBoost
   and ModelMeta after the forest establishes the member/fold/report contracts.
   Keep drift, calibration/fairness reports, and model cards as separately scoped
   work rather than adding them to the same delivery.

Sources for sequencing:
[roadmap](../../specs/README.md),
[Spec 34](../../specs/34-survival-and-uplift-real-data-suite.md),
[Spec 33](../../specs/33-api-consistency-defaults-and-docs-contract.md),
[Spec 28](../../specs/28-model-forest-bagging-family.md), and the
[handoff](2026-11-26-session-handoff.md).

This is a recommendation, not an implementation or a change to the roadmap.
The remediation ledger still controls Spec 35 acceptance. In particular, this
task does not close statistical inference, shared structured reports, persistence,
metadata stamping/CI, or every remaining audit finding.

## Handoff boundaries

- F13's clinical preprocessing defect is corrected in these edits with a focused
  test. Review the current diff before redoing that remediation task.
- F14's seven-article enrichment portion is covered. Date stamping/CI and other
  Spec 35 requirements remain separate.
- No commits, pushes, releases, core changes, or skill edits were made here.
- Old unreferenced synthetic Pareto assets remain; no measured real-data claim
  refers to them. Archived comparator code needs a package-native migration
  before its prohibited baseline dependencies can be reproduced under repo rules.
- Observer IDs: none logged because the configured home log is read-only in this
  sandbox. The review corrections and workaround evidence are retained here.
