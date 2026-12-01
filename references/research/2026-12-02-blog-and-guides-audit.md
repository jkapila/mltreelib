# Blog SEO and user-guide validation audit

**Date:** 2026-12-02. **Build:** mltreelib v0.4.20 (main @ 6e85fd8).
**Method:**
- Blog: read-only SEO audit against the frozen topics in `2026-12-02-industry-pain-keyword-consolidation.md`.
- Guides: every code block was run against the current build. Printed output was compared with what the page shows, API names and defaults were checked against the code, and the statistical claims were reviewed.
- Spot checks re-verified in the main session: the EIF `extension_level`, the absence of Hosmer-Lemeshow, and the regression inference text.

**Headline:** every `<!-- run -->` block passes and every printed output is current. **The errors are in prose, tables and API claims, which `run_snippets.py --check` cannot see.** Only 20 of 33 Python fences in guides part 1 are opted in to the gate.

## Product finding (not just docs)

**The default `l2=0.5` turns linear leaves into ridge fits, so `summary()` prints "Inference unavailable" and no standard errors or p-values.** The statsmodels-style table appears only with `l2=0`. The summary contract is a headline promise (Spec 36 Part E3), and with defaults users never see it. Decide on this together with the defaults tuning in `mltreelib-bench`. One option is to report inference whenever `l2=0`; another is to make the trade-off explicit in the summary itself.

## Guides

| Guide | Verdict | Main findings (file:line, problem, fix) |
|---|---|---|
| regression | **Major** | L446-447: describes Std. Error / t / p-values / df 1305, but the default output has estimates only (ridge). Pass `l2=0` or rewrite. Section 4 quotes depth-2 RMSE (1,576 / 1,613) where the section 3 table is depth 4 (1,182.90 / 1,248.40). Nominal categoricals get one numeric slope in linear leaves; say so. |
| survival | **Major** | L194-215: the competing-risks snippet omits `risk_scores={cause: scores}`, so the cause-specific C-index silently returns 0.5. The snippet is not runnable (undefined names). L186: unsourced "overestimates by 20-50%". L139: log-rank `gain` 342113400.4 is unexplained. |
| metrics-plots | **Major** | L120-122 advertise Hosmer-Lemeshow (does not exist in the code), Decile Brier, MedAE and pinball (unverified). L241: "Brier Reliability Score" is wrong; Brier is a total proper score. L160 and L163 over-assert rules of thumb (S-curve meaning; PSI > 0.25 means "immediate retraining"). The snippet imports matplotlib despite the L113 claim. |
| anomaly | **Major** | L34/L115: EIF normals are Gaussian on `extension_level` coordinates, not uniform; contours are rotation-invariant only at full extension. L68: `extension_level=1` gives axis-aligned cuts, contradicting the "oblique" comment at L67. L116: `"isolation"` is an alias of EIF, not an axis-aligned engine. L86: `sigmoid(score)` is not a probability. L117: `det` is piecewise-constant, not exact density. L44: Shuttle benchmark promised but absent. |
| model-inspection-and-rules | **Major** | L17: the DOT export has only n/dev/yval, with no leaf equations; categorical splits print integer codes. Rule `cover` (63/92/244/201) differs from `apply()` leaf sizes (62/93/243/202) because thresholds are rounded. The first block writes `.dot` into the current directory. L19/L142: rules are plain path rules, not Quinlan/Cubist; the `neighbors` knob is unstated. The stump section measures nothing. |
| classification | Minor | String-label demo collapses to one leaf under default `prune=Cp` (`n_leaves: 1` with `n_nodes: 5`); the objective text says deviance while the gain is gini. Use `prune="none"`. |
| uplift | Minor | Correct and honest. Add that the deciles are non-monotone (weak ranking). Numbering restarts at L253-376; the honest *survival* partitioning section (L347-381) belongs in survival.md. |
| clustering | Minor | L133: `n_clusters` is ignored by PCT (URF only). L112-113: `rules()` is not empty for hdbscan/urf. L181: wrong concept link. L149/L158: silhouette and ARI are in-sample; say so. |
| evaluation | Minor | Mostly pointers to images; ends with a "what remains" TODO inside a reference page. |
| serving-contract | Minor | Diagram shows a linear leaf, but the example uses a mean leaf. Section 5 has no check. The reproducibility block is off-topic. Note that every saved ModelTree stores training rows. |
| visualization | Minor | Catalogue omits `plot_qini`, `plot_uplift_deciles`; "section 1" references don't match the headings. |
| real-data | Minor | Shuttle row points to anomaly.md, which has no Shuttle content. |
| index | Minor | L56 self-link; should be `../examples.md`. |
| advanced-modeling | **Trustworthy** | L57 cites an unshown monotone check. |
| data | **Trustworthy** | L462's "what remains" product gap (unseen category vs missing routing) belongs in an issue. |

**Process fix:** opt every Python block in the guides into `<!-- run -->` (with synthetic data where real data is heavy), and add a check that numbers quoted in prose come from run output. Otherwise prose will keep drifting from the code.

## Blog (7 posts)

- No post uses "explainable", "interpretable", "XAI" or "interpretable machine learning".
- All 50 H2s are statements. No primary keyword appears in any description or first 100 words. Six of seven descriptions exceed 160 characters.

| Post | Primary keyword | In H1? | Priority |
|---|---|---|---|
| clinical-triage-rules-with-missing-labs | clinical decision support (1,900) | No (0 in body) | High |
| prescriptive-inventory-replenishment | demand forecasting machine learning (170) | No | High |
| why-credit-scoring-needs-glass-box-trees | credit scoring model (320) | Variant | High |
| segregate-first-two-stage-survival-trees | churn prediction (320) | Variant | Medium |
| zero-imputation-predictive-maintenance | predictive maintenance machine learning (210) | Variant | Medium |
| review-queue-instead-of-a-score | fraud detection ML (590): **mismatch, post uses mining-safety data** | No | Medium (retarget to anomaly review queue) |
| uplift-modeling-with-causal-trees | uplift modeling (480) | Yes (question H1) | Low |

Proposed question-style H1s:
- Credit: "How Do You Build a Credit Scoring Model a Lender Can Audit?"
- Inventory: "How Can Demand Forecasting Set Reorder Quantities Under Shared Limits?"
- Clinical: "Can Clinical Decision Support Work With Missing Lab Values?"
- Churn: "How Does Churn Prediction Separate Readable Segments from Survival Curves?"
- Maintenance: "How Do You Run Predictive Maintenance Without Imputing Missing Telemetry?"
- Review queue: "How Do You Build an Anomaly Detection Review Queue at a Fixed Budget?"

Each post should rephrase its H2s as questions, answer each in the first one or two sentences beneath it, and add one sentence naming explainable AI where the model's rules or summary are shown. Keep the limits honest (association, not cause).
