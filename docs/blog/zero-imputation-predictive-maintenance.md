---
title: "Zero-Imputation Predictive Maintenance: Native Missing-Value Decision Trees on 76,000 Scania Trucks"
description: "Predictive maintenance machine learning without imputation: native missing-value decision trees on 76,000 Scania trucks, error costs and workshop capacity."
keywords:
  - predictive maintenance decision tree
  - native missing value routing
  - Scania APS failure
  - zero imputation machine learning
  - industrial cost matrix
  - surrogate splits
  - telemetry missingness
date: "2026-11-16"
updated: "2026-12-24"
version: "0.4.23"
---

# How Do You Run Predictive Maintenance Without Imputing Missing Telemetry? 76,000 Scania Trucks

A truck arrives with an incomplete sensor record. The dispatcher still needs an answer: send it for inspection, or keep it on the road?

Dropping incomplete records can leave an unrepresentative fleet. Median imputation keeps the records but adds fitted values that must travel with the model. Imputation fitted only on training data is not itself leakage; using validation or test values to fit it is.

For predictive maintenance machine learning, `mltreelib.ModelTree` offers another route, an interpretable decision tree that can learn which branch a missing sensor value follows. The recorded Scania study reports a large improvement over a constant-risk baseline under the **50:1 challenge error-cost ratio**. Its advantage over a median-imputed tree is much smaller and uncertain. The useful engineering result is that missing values can reach the model without a separate table of feature medians.

The source script for the recorded benchmark lives at [`examples/guides/predictive_maintenance.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/predictive_maintenance.py):

```bash
uv run python examples/guides/predictive_maintenance.py
```

---

## What are the asymmetric economics of heavy vehicle breakdowns?

A missed air pressure system failure can interrupt a route and require roadside work. An unnecessary depot visit consumes inspection capacity. The challenge expresses that imbalance as error costs; a fleet operator must supply local costs before using it as an operating policy.

```mermaid
flowchart LR
    A["Score truck telemetry"] --> B{"Send for inspection?"}
    B -- "Yes" --> C{"Actual APS failure?"}
    B -- "No" --> D{"Actual APS failure?"}
    C -- "No" --> E["False check: 10 loss units"]
    C -- "Yes" --> F["Failure captured: zero challenge error cost"]
    D -- "Yes" --> G["Missed failure: 500 loss units"]
    D -- "No" --> H["Correct pass: zero challenge error cost"]
```

Following the [Industrial Challenge (IDA 2016)](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks), the official loss matrix penalizes errors asymmetrically:
- **Cost of False Positive ($C_{\text{FP}} = 10$)**: An unnecessary workshop check.
- **Cost of False Negative ($C_{\text{FN}} = 500$)**: An APS failure that the policy misses.
- **Total Industrial Fleet Cost**:

$$\text{Cost} = 10 \cdot \text{FP} + 500 \cdot \text{FN}$$

One missed failure therefore offsets the error cost of **50 unnecessary checks**. That explains why a low inspection cutoff can make sense even when most trucks are healthy. It does not mean every flagged truck needs repair, or that an inspection prevents every failure.

The challenge weights are relative loss units, not a measured invoice for towing or technician time. The historical charts and table label them with dollar signs; read those as benchmark units. A real depot must also cost successful inspections, parts, downtime and the consequences of intervention. The formula above charges only mistakes.

The theoretical optimal Bayes cutoff satisfies:

$$\tau^* = \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}} = \frac{10}{500 + 10} = \frac{10}{510} \approx 0.0196$$

This cutoff assumes calibrated probabilities and the stated error costs. A default 0.50 cutoff answers a different question. Validation can select a practical cutoff, but it cannot create workshop capacity or prove a reduction in real breakdowns.

---

## Is telemetry missingness noise or diagnostic signal?

We evaluate on the full 76,000 heavy Scania truck records from [APSFailure (OpenML 46908)](https://www.openml.org/d/46908):
- **Fleet Size**: 76,000 trucks (1,375 confirmed APS failures, 1.81% fleet prevalence).
- **Sensor Dimension**: 170 anonymized operational sensor attributes (`aa_000` to `ee_009`).
- **Missing Telemetry**: **1,078,695 missing cells** (8.35% of all telemetry data).

Missing telemetry can reflect a failed sensor, a collection policy or a communication fault. The anonymized APS data does not establish which mechanism caused each missing value. Learned routing can use an association with failure without proving that sensor silence caused it.

The runnable example below fits on a seeded training subset. It demonstrates missing-value routes. The archived study figures and results later on use their source script's NumPy partitions, so their exact split counts are not predictions from this snippet.

??? example "Code: load the data and fit the tree"

    <!-- run -->
    ```python
    import pandas as pd
    from mltreelib import ModelTree, dataset_path
    from mltreelib.data import Dataset

    df = pd.read_parquet(dataset_path("APSFailure"))
    target = "AirPressureSystemFailure"
    cols = df.to_dict("list")
    cols[target] = [1 if v == "pos" else 0 for v in cols[target]]
    # Raw telemetry: NaN stays NaN; the tree routes missing values itself
    ds = Dataset(cols, target=target, name="APSFailure")

    # Seeded split: 50,000 train, 13,000 validation, 13,000 test trucks (seed 42)
    train, _, _ = ds.split(val_size=13000, test_size=13000, seed=42)

    # Train native missing-routing tree in pure Rust
    tree = ModelTree(
        leaf="mean",
        leaf_family="binomial",
        gain="deviance",
        max_depth=4,
        min_rows=100,
        prune="none",
    )
    tree.fit(train)
    ```

At a candidate split on feature $j$, `mltreelib` compares two missing-value directions:
1. Non-missing samples split by threshold $x_{ij} \le \theta$, with all missing records routed to the left branch (`missing_left = true`).
2. Non-missing samples split by threshold $x_{ij} \le \theta$, with all missing records routed to the right branch (`missing_left = false`).

The core selects the partition that maximizes binomial deviance reduction. Missing values flow automatically without any imputation pre-processing.

---

## Which native split routes did the tree discover?

Fitting `ModelTree` with `max_depth=4` on 50,000 training trucks uncovers clear split conditions and learned missing-value routes:

??? example "Code: print splits and missing routes"

    <!-- run -->
    ```python
    for s in tree.splits():
        routed = "Left" if s["missing_left"] else "Right"
        print(f"Split: {s['col']} <= {s['threshold']:,.2f} | Missing routed: {routed} (Gain = {s['gain']:.2f})")
    ```

<!-- output -->
```text
Split: bc_000 <= 1,228.00 | Missing routed: Left (Gain = 10.33)
Split: az_000 <= 8,106.00 | Missing routed: Left (Gain = 31.55)
Split: cn_002 <= 23,118.00 | Missing routed: Right (Gain = 44.68)
Split: bh_000 <= 146,656.00 | Missing routed: Right (Gain = 61.29)
Split: ag_002 <= 22,446.00 | Missing routed: Left (Gain = 178.85)
Split: cc_000 <= 7,133,298.00 | Missing routed: Left (Gain = 478.95)
Split: ee_005 <= 3,337,490.00 | Missing routed: Left (Gain = 72.63)
Split: ay_005 <= 923,732.00 | Missing routed: Left (Gain = 109.05)
Split: aq_000 <= 3,612,606.00 | Missing routed: Right (Gain = 276.57)
Split: ee_005 <= 3,428,806.00 | Missing routed: Left (Gain = 44.63)
Split: ag_001 <= 4,406.00 | Missing routed: Left (Gain = 501.41)
Split: ck_000 <= 2,699,134.08 | Missing routed: Left (Gain = 4210.94)
```

![Archived native missing-routing decision tree illustration](../assets/predictive_maintenance_tree.svg)

This tree figure comes from the earlier standalone study. Read the runnable split table above for the current fit; its exact thresholds need not match the archived diagram.

Notice that the learned missing direction differs between splits. On `cn_002`, `bh_000` and `aq_000`, missing telemetry is routed to the **right branch**. On `ag_002` it is routed left. The direction is learned from the training trucks, not set by hand.

---

## What do single-seed diagnostics (seed 42) show?

The following recorded diagnostics use the standalone script's held-out partition (50,000 train, 13,000 validation, 13,000 test records; seed 42). The snippet above uses a different split implementation and does not reproduce these numbers.



The validation optimizer chooses **$\tau^* = 0.024$** (slightly above the theoretical cutoff $\tau^* \approx 0.0196$):
- **Total Fleet Cost**: **$12,330** on 13,000 test trucks.
- **Missed Breakdowns (FN @ $500)**: **14 missed failures** out of 238 total distress cases (**94.1% recall**).
- **Workshop Inspections (FP @ $10)**: **533 false workshop checks** across 12,762 healthy trucks (4.2% false alert rate).
- **Inspection Load**: Routes **5.8% of the fleet** (757 trucks) to proactive workshop inspection.
- **Discrimination**: AUROC reaches **0.9840**, Average Precision reaches **0.6624**, and Brier score is **0.0088**.

![Scania Industrial Cost Curve and Telemetry Slices](../assets/predictive_maintenance_cost_curve.png)

Panel A plots challenge cost and inspection volume across the recorded validation thresholds. Read the curves together: a low error cost can still produce an unmanageable queue. The figure's threshold grid does not reach 0.50, so it does not support a numeric comparison with that cutoff.

Panel B compares complete and incomplete telemetry groups in the recorded test set. Complete records show 16.31% observed failure against 12.02% predicted risk, with only 141 trucks. Records with missing readings show 1.67% against 1.60%, with 12,859 trucks. Those group averages expose different populations; they do not establish calibration within either group. The smaller complete-record group especially needs uncertainty and repeated checks.

---

## What does a 20-seed benchmark show?

The recorded study compares 20 seeded partitions of 50,000 training, 13,000 validation, and 13,000 test records. Because these partitions reuse trucks, they measure sensitivity to splitting, not 20 independent fleet deployments.

We benchmark three architectures:
1. **Blind Inspection Baseline (Constant Prior)**: Predicts fleet prevalence rate without sensor inputs. Incurs unmitigated highway breakdowns or inspects the entire fleet blindly.
2. **Median Imputation Decision Tree (Depth 4)**: Computes training column medians and imputes all missing values in train and test splits before fitting.
3. **Native Missing Routing ModelTree (Depth 4)**: Zero imputation. Telemetry arrays with `None`/`NaN` are consumed directly by the Rust tree core.

### Recorded benchmark results across 20 seeds ($N_{\text{test}} = 13,000$ trucks):

The ± values are standard deviations across seeds, not confidence intervals. These are retained study results, not a fresh run of the multi-seed benchmark.

| Architecture | Scania Total Cost ($) | Missed Failures (FN) | False Checks (FP) | AUROC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Blind Inspection Baseline** | $119,275 ± $6,149 | 238.6 ± 12.3 | 0.0 ± 0.0 | 0.5000 ± 0.0000 | 0.0180 ± 0.0009 |
| **Median Imputation Tree** | $13,516 ± $1,400 | 12.5 ± 4.4 | 726.6 ± 187.2 | 0.9760 ± 0.0049 | 0.0095 ± 0.0005 |
| **Native Missing Routing (Zero Impute)** | **$13,042 ± $1,209** | **11.9 ± 3.6** | **706.7 ± 140.7** | **0.9773 ± 0.0053** | **0.0095 ± 0.0005** |

### Benchmark Takeaways & Paired Significance:
- **Massive Cost Reduction over Baseline**: Native Missing Routing slashes fleet maintenance costs from $119,275 to $13,042—an **89.1% cost reduction** across all 20 seeds compared to the unmanaged fleet baseline.
- **Directional Advantage over Median Imputation**: Native routing achieves a lower average expected cost ($13,042 vs $13,516, saving an average of $474 per 13,000 trucks) and slightly higher AUROC (0.9773 vs 0.9760). Across the 20 seeds, native routing achieved lower cost in **12 seeds, tied in 3 seeds, and had higher cost in 5 seeds**. A paired difference test yields $t = 1.99$ ($p = 0.061$), which does not establish a difference at $\alpha = 0.05$.
- **Smaller Preprocessing Contract**: Native routing removes the fitted median table from the scoring pipeline. Schema checks, units, sensor monitoring and model-version control still remain. The benchmark does not establish equal fleet safety or zero production overhead.


The recorded paired comparison gives **p = 0.061**. At a predeclared 0.05 threshold, that does not establish a lower expected error cost than median imputation. It also does not establish equivalence. The current source script prints seed-level costs but does not reproduce this paired test, so treat the p-value as a recorded analysis pending an archived seed table and rerun.

For a depot manager, the practical next question is whether avoiding a median pipeline is valuable when the observed cost difference is uncertain. Test both policies under the same queue limit and record missed failures separately. A cheaper average is useful only if the operation can sustain it.

```mermaid
flowchart LR
    A["Training records"] --> B["Fit native and median-based candidates"]
    B --> C["Validation: error cost plus workshop capacity"]
    C --> D["Freeze model, preprocessing and cutoff"]
    D --> E["Untouched test records"]
    E --> F["Compare missed failures and unnecessary checks"]
    F --> G["Check missingness groups and later vehicle cohorts"]
```

Both candidates need the same evaluation boundary. Fit medians on training records only. Select the cutoff without test labels, then inspect whether the apparent advantage survives a later time period or a different fleet.

### Applying the lesson in Germany or the UAE

A German fleet operator and a UAE fleet operator can use the same evaluation design without sharing the same cutoff. Workshop access, vehicle mix, ambient conditions, labor costs and downtime exposure can differ. Those are inputs to a local study, not reasons to transfer the Scania loss weights unchanged.

Start with each operator's maintenance history and inspection capacity. Keep the sensor schema and units stable, use later service periods for evaluation, and compare failure capture at the queue size the depot can handle. This case study provides neither country-specific performance nor current market-size evidence.

---

## What are the operational and telemetry limits?

Deploying automated predictive maintenance systems in live fleet operations requires accounting for several production boundaries:

1. **Sensor Calibration Drift Across Vehicle Series**:
   Different vehicle series or sensor replacements can change measurement baselines. The anonymized data does not establish those differences for this cohort. Check the local sensor specification and later service records before transferring thresholds.
2. **Missing-at-Random (MAR) vs Missing-Not-at-Random (MNAR)**:
   While native split routing leverages missingness effectively, catastrophic bus failures that drop all 170 channels simultaneously yield uninformative records. Telemetry health monitors must differentiate between isolated sensor faults and complete telemetry blackout.
3. **Depot Mechanic Throughput Constraints**:
   Triage thresholds that route 5.8% of the fleet to the workshop assume that service depots possess enough bays and certified technicians to process incoming inspections. If depot capacity is limited to 5% of the fleet, a constrained ranking policy (taking top $K$ highest-risk trucks) must supersede unconstrained thresholding.

---

## Reproduce the Full Pipeline

Run the standalone executable script from the repository root:

```bash
uv run python examples/guides/predictive_maintenance.py
```

The script requires the downloaded APS dataset and plotting dependencies. It logs single-seed routing rules and diagnostics, runs the multi-seed comparison, and writes figures to `docs/assets/`. Rerun it before claiming exact reproduction on a later package version. The paired significance calculation discussed above remains outside this script.
