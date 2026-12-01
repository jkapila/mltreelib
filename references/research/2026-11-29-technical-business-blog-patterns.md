# Technical business case studies: narrative and visualization patterns

Date and retrieval date: **2026-11-29**.

## Purpose and method

The maintainer requested deeper business posts with stronger visual explanation.
This note compares six first-party articles with the seven existing mltreelib
posts. The articles were located through web search and their actual pages were
opened. Relevant body sections, tables, and figure captions were inspected.
No paid search calls were made. This is an editorial comparison, not a study of
traffic, reader retention, leads, or conversion rates.

The repository's [documentation rules](../../contributing/examples-and-docs.md)
remain authoritative: runnable snippets, generated output, figures produced by
named scripts, loader-based data access, and prose consistent with real results.

## What the primary articles demonstrate

| First-party source | Observed construction | Useful application |
|---|---|---|
| Stripe, [Radar Technical Guide](https://stripe.com/guides/primer-on-machine-learning-for-fraud-protection) | Introduces the fraud problem, defines metrics using small counts, then explains precision-recall curves and policy thresholds. Separate sections discuss score distributions and safe deployment. | Explain the model score, business cutoff, and reviewer capacity as different decisions. Add arithmetic readers can check. |
| Stripe, [The ML flywheel: How we continually improve our models to reduce card testing](https://stripe.com/blog/the-ml-flywheel-how-we-continually-improve-our-models-to-reduce-card-testing), 2024-12-12 | Opens with an adversarial business problem. Explains threshold decisions at several levels, label generation, retraining, and redeployment. Distinguishes suspicious activity from legitimate activity that resembles it. | Follow the decision beyond scoring into review outcomes, new labels, monitoring, and model updates. |
| Uber, [Using Causal Inference to Improve the Uber User Experience](https://www.uber.com/us/en/blog/causal-inference-at-uber/), 2019-06-19 | Uses customer and product questions to introduce methods. Flowcharts distinguish experimental and observational approaches. Causal graphs explain a plausible confounding error before its remedy. | Give uplift readers a method-selection picture and a concrete reason that response propensity differs from incremental effect. |
| Uber, [DeepETA: How Uber Predicts Arrival Times Using Deep Learning](https://www.uber.com/us/en/blog/deepeta-how-uber-predicts-arrival-times/), 2022-02-10 | States the incumbent system and operational constraints before explaining the replacement. Describes a hybrid residual model with an architecture diagram and links to its paper. Modeling choices answer stated latency, accuracy, and generality requirements. | State the baseline and constraints before presenting the favored method. Explain why each design choice belongs in this business problem. |
| Netflix, [Experimentation is a major focus of Data Science across Netflix](https://netflixtechblog.com/experimentation-is-a-major-focus-of-data-science-across-netflix-f67923f8e985), 2022-01-11 | Organizes methods by business areas. The advertising example connects experiment errors, budget consequences, and expected-loss decisions. It explains uncertainty and research questions rather than treating a significant result as automatic permission to launch. | Keep uncertainty next to the business recommendation. Preserve negative or inconclusive findings and identify the next useful experiment. |
| AWS and Light & Wonder, [How Light & Wonder built a predictive maintenance solution for gaming machines on AWS](https://aws.amazon.com/blogs/machine-learning/how-light-wonder-built-a-predictive-maintenance-solution-for-gaming-machines-on-aws/), 2023-06-22 | Defines a six-hour failure window, shows sample event/metadata tables, and states modeling challenges. Evaluates against a baseline using a chronological split. Reports recall at fixed precision and illustrates repeated experiments with boxplots. | Show what is known at prediction time, when the label becomes observable, and which metric matches the maintenance team's constraint. |

These are observed editorial choices. Their presence does not prove that they
increase sales or reader engagement. The recommendations below are an editorial
inference from their fit to mltreelib's audience and evidence requirements.

## Recommended article shape

1. **Open with the decision.** Name the actor, action, constraint, and consequence
   of an error. State the narrow result early, with its limitation.
2. **Define the experiment.** Show the data source, unit of analysis, outcome,
   information available at prediction time, and split design. Distinguish
   illustrative assumptions from observed quantities.
3. **Explain the mechanism.** Use one compact diagram and one worked case. Explain
   why the proposed method differs from the baseline for this decision.
4. **Show measured evidence.** Pair a results table with a plot that reveals an
   actual tradeoff or uncertainty. Explain what changes the reader's decision.
5. **Describe operational use and failure.** Explain the handoff, limits, monitoring,
   and next experiment. End with a concrete question the reader can test.

Do not target a fixed word count. Add enough detail to connect these steps.
Longer code blocks do not substitute for explanations. Keep advanced mathematics
available for technical readers without requiring it to understand the decision.

## Visualization rules

- Give each visual a question: which process is used, where information leaks,
  what capacity buys, or how uncertain the result is.
- Label a conceptual diagram as explanatory. Label plotted measurements with
  dataset, split, sample count, and uncertainty definition where relevant.
- Put an interpretation immediately after every figure. State the conclusion
  it supports and the conclusion it cannot support.
- Keep axes, units, denominators, and baselines explicit. Do not use an attractive
  chart to hide a weak comparison.
- Separate ranking from decisions. AUC measures ordering across thresholds.
  Precision at a fixed budget or expected cost at a selected cutoff addresses
  a particular operating decision.
- Show uncertainty when repeated estimates exist. Define whether intervals are
  standard deviations, standard errors, confidence intervals, or prediction
  intervals. Do not invent intervals for an unreplicated result.
- Follow the existing teal/orange palette and render accessible SVGs or Mermaid.
  Do not copy source illustrations or their visual branding.

## Specific treatment for the seven posts

| Existing post | Narrative addition | Useful visual or table |
|---|---|---|
| Credit scoring | Separate underwriting policy from score quality. Explain scorecards, native missingness, cost assumptions, and why inspectable rules alone do not establish regulatory compliance. Resolve conflicting full-fit versus held-out examples before comparing numbers. | A train/validation/test decision diagram; validation cost versus cutoff with queue size; a scorecard/rule comparison table. |
| Predictive maintenance | Explain how an alert becomes a work order, the cost of missed failures and unnecessary inspections, and what snapshot classification cannot establish about warning lead time. Keep the existing inconclusive comparison visible. | An alert-to-inspection workflow; the measured cost/recall tradeoff; a prediction-time versus failure-time diagram labeled conceptual. |
| Customer churn and survival | Define censoring using a customer's observation window. Explain when cohort discovery is useful and what is lost when time and covariates are simplified. Avoid implying real longitudinal validation when times are constructed. | A small observation-window diagram; survival curves with support/at-risk information when available; an explicit observed-versus-constructed data table. |
| Causal uplift | Define the intervention and outcome, show why high response differs from high treatment effect, explain honesty, and preserve the negative policy result. Separate ranking improvement from net business value. | A response-versus-effect mechanism diagram; Qini and policy-value plots with the evaluation baseline and uncertainty stated. |
| Inventory replenishment | Walk through the shortage/holding objective before the dual derivation. Separate monetary assumptions, simulated demand, forecasts, allocation, and realized outcomes. Do not disguise synthetic evidence as field validation. | A loss-versus-order picture; competing SKUs sharing constraints; feasibility/service/cost tradeoff with measured results and clear units. |
| Clinical missing labs | Describe the retrospective outcome, when features become available, and how missingness can carry information without proving clinical meaning. Explain leakage-free baseline construction and why similar discrimination can still have operational implications. | A split-before-imputation diagram; observed missingness profile; paired result differences after the corrected run. Retain the clinical-validation limit. |
| Review queue | Explain precision, recall, lift, and review capacity using one budget example. Distinguish an unusual row from a harmful event and a standardized feature deviation from model attribution. Explain the current in-sample evaluation limit. | A top-k selection diagram; precision/recall against budget and random baseline; a review handoff table with case ID, score, cutoff, evidence, and reviewer outcome. |

The inventory article's real-data migration needs an actual supported dataset
and experiment. An editorial rewrite alone cannot satisfy it. The accompanying
change now uses UCI Online Retail with training-only selection, a chronological
replay, and explicit cost assumptions. Clinical results likewise require the
baseline leakage correction before regeneration.

## How these posts are used

The inspected pages serve several visible functions: business readers can assess
the decision, practitioners can inspect the method, and engineering readers can
follow deeper references. Some sources finish with product or hiring links.
For mltreelib, the corresponding path is a business case leading to a practical
guide, the runnable script, and the API or mechanism reference. This is a proposed
navigation use, not evidence of measured marketing performance.

Prefer two or four relevant internal links distributed through the article.
Keep external citations attached to the exact claim they support. Product
capabilities must come from repository source and checked output, not these
external examples.

## Checks and limits

All six source pages were retrieved. Body sections and available captions were
read through the web tool. Images were not independently inspected pixel by
pixel. No source performance claims were reproduced. No engagement or conversion
analytics were available. The source comparison itself changes no product code.
The accompanying inventory work separately ran the real-sales replay and updated
its script, post, focused tests, and three measured figures.
