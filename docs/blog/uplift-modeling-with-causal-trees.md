---
title: "Uplift Modeling: Which Customers Does the Email Actually Help?"
description: "Uplift modeling on the Hillstrom randomized email trial: honest causal trees, held-out Qini ranking, budget-specific targeting and the limits of twenty splits."
keywords:
  - causal trees
  - uplift modeling
  - Qini curve
  - treatment effect heterogeneity
  - honest causal trees
  - Hillstrom email benchmark
  - CATE estimation
date: "2026-11-16"
updated: "2026-12-24"
version: "0.4.22"
---

# Uplift Modeling: Which Customers Does the Email Actually Help?

An email recipient visits the store. Marketing records a response. The awkward question is whether the customer would have visited without the message.

That difference matters even when sending email is cheap. Attention, discounts, unsubscribe risk, and the team's capacity all have a cost. A response model can rank enthusiastic customers beautifully while telling us little about the value of contacting them.

This uplift modeling case study compares causal trees (interpretable machine learning for heterogeneous treatment effects) and a two-model baseline on the Hillstrom randomized email trial. The honest tree ranks well in the recorded twenty-split comparison, but the business conclusion depends on the budget. Its average Qini score exceeds the alternatives, while the two-model baseline records higher uplift in the top fifth. Honesty does not deliver a clear win over the adaptive tree. Those limits are the useful part of the result.

## What quantity does a campaign need?

For customer features $x$, the conditional average treatment effect is

$$
\tau(x)=\mathbb E[Y(1)-Y(0)\mid X=x].
$$

$Y(1)$ is the outcome under treatment and $Y(0)$ is the outcome without it. The word *average* does work here: we never observe both outcomes for the same person in this trial. Randomization lets us compare groups, not label an individual customer as definitely persuadable.

The familiar four archetypes describe possible binary potential outcomes:

| Archetype | Without email | With email | Increment |
| :--- | :---: | :---: | :---: |
| Persuadable | 0 | 1 | +1 |
| Sure thing | 1 | 1 | 0 |
| Non-responder | 0 | 0 | 0 |
| Harmed by contact | 1 | 0 | −1 |

These are explanatory categories, not observed customer labels. A positive estimated leaf effect can contain customers from several categories. Calling everyone in that leaf “persuadable” overstates what the data reveal.

```mermaid
flowchart LR
    A["Customer features before the campaign"] --> B["Response question: who visits?"]
    A --> C["Uplift question: whose visit probability changes?"]
    B --> D["High response can include customers who visit anyway"]
    C --> E["Compare randomized treatment and control outcomes"]
    E --> F["Estimate average incremental response by segment"]
    F --> G["Choose a contact rule using value and cost"]
```

If each incremental outcome is worth $v$ and contact costs $c$, a simple expected-value rule contacts customers when $v\widehat\tau(x)>c$. That expression is an assumption about economics, not a result of the benchmark. Visits are not necessarily purchases, and purchases are not necessarily margin.

## Why separate split selection from effect estimation?

A causal tree searches for boundaries where treated and control outcomes differ. Using the same observations to search many boundaries and estimate the winning leaf effects can exaggerate those effects. The algorithm selected boundaries partly because their sampled differences looked large.

Honest estimation separates those jobs. One training subset selects the tree structure. A disjoint estimation subset supplies the terminal-leaf treatment and control averages. The leaf estimate for a mean causal leaf is

$$
\widehat\tau_k=
\frac{\sum_{i\in k,\,W_i=1}Y_i}{n_{k1}}
-
\frac{\sum_{i\in k,\,W_i=0}Y_i}{n_{k0}}.
$$

This design follows the reasoning in [Athey and Imbens (2016)](https://www.pnas.org/doi/10.1073/pnas.1510489113). It reduces the reuse of outcome noise between split selection and estimation. It also leaves fewer observations for each job, so finite-sample prediction can improve or worsen.

```mermaid
flowchart TD
    A["Randomized trial records"] --> B["Training partition"]
    A --> C["Validation partition: choose contact rule"]
    A --> D["Test partition: final evaluation"]
    B --> E["Structure sample"]
    B --> F["Estimation sample"]
    E --> G["Choose feature boundaries"]
    G --> H["Freeze the tree"]
    F --> I["Estimate treated minus control within leaves"]
    H --> I
    I --> C
    C --> D
```

Honesty is not a general certificate of unbiased inference. Adequate leaf support, treatment overlap, identification assumptions, and the conditions behind an interval still matter. Repeatedly inspecting test results and changing the model also leaks information, even if each fitted tree uses an honest internal split.

## What does the Hillstrom experiment measure?

The analysis keeps the Women's E-Mail and No E-Mail arms of the original 64,000-customer Hillstrom trial. That leaves 42,693 records: 21,387 treated customers and 21,306 controls. The outcome is a site visit within two weeks. The overall recorded visit-rate difference is +4.52 percentage points, approximately 15.1% versus 10.6%.

Seven predictors describe customer history: recency, historical spend, prior mens and womens purchases, newcomer status, zip-code category, and shopping channel. These variables precede the campaign. The comparison excludes the Men's E-Mail arm, so its conclusions concern this specific message versus no message.

The following block loads the trial, defines the treatment and outcome roles, and fits a depth-two honest tree. `min_rows=250` limits small leaves, while `prune="none"` keeps the requested tree structure available for inspection. These fixed choices illustrate a small segmentation, not a claim of optimal tuning.

??? example "Code: load the trial and fit the honest tree"

    <!-- run -->
    ```python
    import pandas as pd
    from mltreelib import MetricsReport, ModelTree, dataset_path
    from mltreelib.data import Dataset

    # Load Hillstrom dataset (downloaded on first use) and filter for Women's E-Mail vs Control
    df = pd.read_csv(dataset_path("hillstrom_email"))
    df = df[df["segment"].isin(["Womens E-Mail", "No E-Mail"])].reset_index(drop=True)
    df["treat"] = (df["segment"] == "Womens E-Mail").astype(int)

    features = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]
    ds = Dataset(
        {k: df[k].tolist() for k in [*features, "treat", "visit"]},
        outcome="visit",
        treatment="treat",
        features=features,
    )

    # Seeded 60% train, 20% validation, 20% test split (seed 42)
    train, _, test = ds.split(val_size=0.2, test_size=0.2, seed=42)

    # Fit honest causal tree with max_depth=2
    tree = ModelTree(
        gain="causal",
        leaf="mean",
        max_depth=2,
        min_rows=250,
        prune="none",
        honesty=True,
        seed=42,
    )
    tree.fit(train)
    ```

The validation partition is deliberately unused in this fitting block. It becomes useful when choosing a targeting threshold or budget. Selecting that rule on test outcomes would make the later evaluation optimistic.

The supporting [causal uplift script](https://github.com/jkapila/mltreelib/blob/main/examples/guides/causal_uplift.py) supplies the existing figures and repeated-split table. Its explicit integer split sizes differ slightly from this page's fraction-based split. The page's displayed single-seed output uses 8,539 test customers; the benchmark script allocates 8,540. Do not join their rows as though they were one identical run.

## Which segments should you inspect before contacting anyone?

Print the root split to see which baseline feature separates the fitted effect groups:

??? example "Code: print the root split"

    <!-- run -->
    ```python
    print(f"Root split: {tree.root_split()['col']} <= {tree.root_split()['threshold']:.2f}; leaves: {tree.n_leaves()}")
    ```

<!-- output -->
```text
Root split: womens <= 0.00; leaves: 4
```

Here the first boundary uses prior womens purchases. That is plausible for a Women's E-Mail campaign, but plausibility is not independent confirmation. The held-out estimates determine whether the selected groups generalize.

![Existing fitted honest causal tree](../assets/causal_uplift_tree.svg)

Next, score the held-out records and inspect both the ranking metrics and the repeated leaf predictions:

??? example "Code: score the held-out records"

    <!-- run -->
    ```python
    from collections import Counter

    preds = tree.predict(test, kind="uplift")
    rep = MetricsReport("uplift", y_true=test.y, treatment=test.treatment, tau_pred=preds)
    print(f"Honest Tree Qini: {rep['qini_coef']:.2f} | AUUC: {rep['auuc']:.2f} | Top quintile uplift: {rep['top_quintile_uplift']:.2%}")
    for value, n in sorted(Counter(round(v, 4) for v in preds).items()):
        print(f"Predicted uplift {value:+.2%} for {n} test customers")
    ```

<!-- output -->
```text
Honest Tree Qini: 44.48 | AUUC: 283.12 | Top quintile uplift: 8.58%
Predicted uplift -0.54% for 198 test customers
Predicted uplift +1.48% for 3745 test customers
Predicted uplift +6.40% for 1156 test customers
Predicted uplift +7.69% for 3440 test customers
```

The four repeated predictions come from four leaves, not thousands of distinct effect estimates. The model assigns +7.69 percentage points to 3,440 customers, +6.40 to 1,156, +1.48 to 3,745, and −0.54 to 198. These are fitted predictions. They do not mean those exact increments were independently observed in each test subgroup.

The printed top-quintile uplift, 8.58%, is an empirical treated-minus-control comparison among the highest-ranked test records. It is a different quantity from the +7.69% prediction. Sampling variation and subgroup composition can make the observed rate exceed the predicted rate without creating a contradiction.

Ties also matter. A four-leaf tree can assign the same score to more customers than the contact budget permits. The order within that group contains no additional learned ranking information. A production policy needs a reproducible tie rule, and evaluation needs to disclose its effect on the selected customers.

![Existing Qini curve and empirical decile uplift figure](../assets/causal_uplift_qini_curve.png)

The left panel shows cumulative incremental visit gains as more customers enter the ranked list. The right panel shows empirical treated-minus-control visit rates by ranked decile; it is not a graph of predicted effects. The figure comes from the separate script, not this page's runnable blocks, so its exact values need not equal the block output.

## Does the result depend on the contact budget?

The supporting script compares an honest tree, an adaptive tree, and a T-learner. The T-learner fits separate outcome models in treated and control records and subtracts their predictions. That simple approach can spend model capacity on baseline response patterns, but it remains a useful competitor.

The table retains the recorded results. Each ± reports the standard deviation across twenty shuffled partitions of the same experiment. These are not confidence intervals or twenty new randomized trials.

| Method | Qini score | AUUC | Top-fifth uplift | Top-tenth uplift |
| :--- | :---: | :---: | :---: | :---: |
| Constant-score reference | 0.00 ± 0.00 | 183.67 ± 32.51 | 3.96% ± 1.71% | 4.17% ± 2.06% |
| T-learner | 26.79 ± 9.74 | 237.87 ± 33.18 | **7.47% ± 1.58%** | **7.55% ± 2.67%** |
| Adaptive causal tree | 33.60 ± 10.02 | 251.06 ± 34.22 | 7.12% ± 1.58% | 5.93% ± 2.15% |
| Honest causal tree | **34.51 ± 10.55** | **253.06 ± 35.94** | 6.92% ± 1.72% | 6.59% ± 1.98% |

Qini summarizes ranking gains relative to a no-ranking reference. AUUC summarizes area under an uplift curve. Their numerical scales depend on the implementation, sample size, and outcome; a Qini score of 34.51 is not a 34.51% conversion improvement.

The constant-score row deserves a qualification. The script explicitly inserts zero for its Qini score. It obtains its other metrics from equal predicted scores, whose tie order supplies an arbitrary ranking. That is a reference for no learned targeting, not a separately tested treat-all profit policy.

The honest tree exceeds the T-learner on Qini in 15 of twenty splits. Yet the T-learner has higher mean top-fifth and top-tenth uplift. A team able to contact only one fifth of customers cannot choose the honest tree solely because its whole-curve ranking score is larger. The operational cut matters.

Against the adaptive tree, the honest tree's mean Qini advantage is only 0.91, with wins in 12 of twenty splits. The supplied script does not calculate a paired significance test, and reused customers make split-level comparisons dependent. These results support no strong claim that honesty improves finite-sample ranking here. Its methodological purpose and its empirical ranking performance are separate questions.

## How do you turn a ranking into a tested policy?

A ranking says who enters a queue first. A policy states who receives treatment. Moving between them requires a budget or value threshold, a tie rule, and an outcome worth buying.

```mermaid
flowchart LR
    A["Fit uplift model on training data"] --> B["Rank validation customers"]
    B --> C["Choose budget or value threshold"]
    C --> D["Freeze policy and tie rule"]
    D --> E["Evaluate on untouched randomized test data"]
    E --> F["Compare selected policy with everyone and no one"]
    F --> G["Pilot with a continuing randomized holdout"]
```

For an email campaign, compare the selected policy with contacting everyone and contacting nobody under the same economic assumptions. Report the selected share, incremental outcome estimate, uncertainty, and costs. `MetricsReport("uplift", ...)` supports a policy table, but the table still needs defensible value inputs and evaluation data.

Do not translate the reported visit uplift directly into revenue. The experiment measures a short observation window and one response event. Purchase margin, discount use, future visits, unsubscribe behavior, and contact fatigue can change the best decision. If those outcomes matter, measure them in the pilot rather than inventing a multiplier.

## What assumptions can the tree not repair?

Randomization supports treatment comparisons in this trial, subject to its execution and outcome recording. In observational campaign logs, contacted customers often differ systematically from controls. Treatment weighting or adjustment requires overlap and a defensible no-unmeasured-confounding assumption; adding weights alone does not establish causality.

The stable unit treatment value assumption also matters. One customer's email can affect a household member, a referral recipient, or inventory available to controls. Such interference changes what a treatment contrast means. Different versions of an offer can create the same problem if they share one treatment flag.

An honest tree remains a useful candidate here: readable segments, explicit effect estimates, and competitive recorded ranking. The next campaign decision is narrower. Choose the contact budget on validation data, measure the frozen policy against randomized alternatives, and keep enough untreated customers to learn whether the email still helps.
