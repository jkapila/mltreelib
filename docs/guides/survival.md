# Survival trees in Python: FLCHAIN mortality follow-up

!!! note "What has been checked"
    Kaplan-Meier leaves agree with R's `survfit` to 1e-15. The split rules and metrics have not been checked against a reference.

Use baseline measurements to estimate survival at one, three and five years. The event is death. If follow-up ends first, the row is right-censored.

## 1. Get the data and define the evaluation

The `survival` package's [FLCHAIN cohort](https://cran.r-project.org/web/packages/survival/survival.pdf) contains 7,874 people and right-censored follow-up. `futime` is follow-up in days and `death=1` records a death. We use age, sex, kappa, lambda and creatinine as predictors. We exclude `chapter`, which describes cause of death and is unavailable at prediction time. Creatinine is missing for 943 of the 5,500 training records and 407 of the 2,374 test records; values enter the tree without imputation.

The snippet below gets the file with `dataset_path("flchain_rdatasets")`. It downloads the [FLCHAIN CSV from Rdatasets](https://vincentarelbundock.github.io/Rdatasets/csv/survival/flchain.csv) on first use, caches it under `~/.cache/mltreelib/datasets/` (or `MLTREELIB_DATA_DIR`) and checks SHA-256 `a96bcc58addb4c127e5012c5974aec8c7daf66123ddb104f309a78f158daa563`. Run the shared [real-data evaluation script](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_survival_uplift.py).

```bash
uv run python examples/guides/real_survival_uplift.py survival
```

**Next:** fit survival trees on the training rows defined in step 1, keeping each follow-up time paired with its death flag.

## 2. Fit leaf survival curves

`futime` is the time to death or last observation. Keep the event flag next to it. For example, someone censored at day 600 survived beyond day 365, but their status at day 1,095 is unknown. Do not replace the censored outcome with an event at day 600.

```mermaid
flowchart TD
    subgraph TimeToEvent["Right-Censored Follow-up Mechanics (T_i, delta_i)"]
        direction LR
        Patient["Patient Baseline\n(Age, Biomarkers)"] --> FollowUp["Follow-up Period\n[0, T_i]"]
        FollowUp --> Event{"Did Event Occur Before\nEnd of Study / Dropout?"}
        Event -- "Yes (Event Observed)" --> Dead["delta_i = 1\nExact Event Time T_i"]
        Event -- "No (Right-Censored)" --> Censored["delta_i = 0\nT_i is Lower Bound (T* > T_i)"]
    end
    Dead & Censored --> LogRank["Log-Rank / Martingale Split Criterion\nmax Q_LR(s)"]
    LogRank --> KM["Terminal Leaf Estimators\nKaplan-Meier S(t) & Nelson-Aalen H(t)"]

    classDef dataBox fill:#1e293b,stroke:#475569,stroke-width:2px,color:#ffffff;
    classDef gateBox fill:#b45309,stroke:#d97706,stroke-width:2px,color:#ffffff;
    classDef deadBox fill:#881337,stroke:#9f1239,stroke-width:2px,color:#ffffff;
    classDef censBox fill:#1e3a5f,stroke:#2b4c7e,stroke-width:2px,color:#ffffff;
    classDef splitBox fill:#0369a1,stroke:#0284c7,stroke-width:2px,color:#ffffff;
    classDef leafBox fill:#065f46,stroke:#059669,stroke-width:2px,color:#ffffff;

    class Patient,FollowUp dataBox;
    class Event gateBox;
    class Dead deadBox;
    class Censored censBox;
    class LogRank splitBox;
    class KM leafBox;
```

Run this Python block from the repository root. The evaluation helpers are defined in the block.

<!-- run -->
```python
from bisect import bisect_left, bisect_right
from collections import Counter

import pandas as pd
from mltreelib import MetricsReport, ModelTree, dataset_path
from mltreelib.data import Dataset

def censor_km(times, events):
    """Censoring survival G(t), estimated from training observations."""
    counts = Counter(times)
    censored = Counter(t for t, event in zip(times, events) if not event)
    at_risk, steps, probs, g = len(times), [], [], 1.0
    for t in sorted(counts):
        g *= 1 - censored[t] / at_risk
        steps.append(t); probs.append(g); at_risk -= counts[t]
    def g_at(t, left=False):
        i = (bisect_left if left else bisect_right)(steps, t) - 1
        return 1.0 if i < 0 else probs[i]
    return g_at

def brier(times, events, predictions, horizon, censor):
    """IPCW Brier score at one horizon."""
    g_h = censor(horizon)
    total = 0.0
    for t, e, pred in zip(times, events, predictions):
        if t <= horizon and e:
            total += pred ** 2 / censor(t, left=True)
        elif t > horizon:
            total += (1 - pred) ** 2 / g_h
    return total / len(times)

df = pd.read_csv(dataset_path("flchain_rdatasets"))
features = ["age", "sex", "kappa", "lambda", "creatinine"]
ds = Dataset(
    {k: df[k].tolist() for k in [*features, "futime", "death"]},
    time="futime",
    event="death",
    features=features,
    name="flchain",
)

# Seeded split: 5,500 rows train, the remaining rows test
train, test = ds.split(test_size=ds.n_rows - 5500, seed=2026)
t_train, e_train = train.time, train.event
t_test, e_test = test.time, test.event
grid = [365.0, 1095.0, 1825.0]
censor = censor_km(t_train, e_train)
print(f"Test rows {test.n_rows}: deaths {sum(e_test)}, censored {len(e_test) - sum(e_test)}")
for horizon in grid:
    print(f"Horizon {horizon:.0f}: test at risk {sum(t > horizon for t in t_test)}, censoring survival {censor(horizon):.4f}")
miss_train = train.missing()["per_column"]["creatinine"]["n_missing"]
miss_test = test.missing()["per_column"]["creatinine"]["n_missing"]
print(f"Creatinine missing: {miss_train} training rows, {miss_test} test rows")

for depth in (0, 2):
    tree = ModelTree(leaf_family="survival", max_depth=depth,
                     min_rows=100, prune="none")
    tree.fit(train)
    curves = tree.predict(test, kind="survival", times=grid)
    risk = tree.predict(test, kind="risk")
    rep = MetricsReport(
        "survival", durations=t_test, events=e_test, risk=risk,
        surv_curves=curves, times=grid,
    )
    print("depth", depth, "first survival curve", curves[0], "harrell_c", round(rep["harrell_c"], 4))
    for j, horizon in enumerate(grid):
        print(horizon, brier(t_test, e_test, [curve[j] for curve in curves],
                             horizon, censor))
    print(tree.splits()[:1])
```

<!-- output -->
```text
Test rows 2374: deaths 636, censored 1738
Horizon 365: test at risk 2288, censoring survival 0.9920
Horizon 1095: test at risk 2179, censoring survival 0.9813
Horizon 1825: test at risk 2064, censoring survival 0.9713
Creatinine missing: 943 training rows, 407 test rows
depth 0 first survival curve [0.964214236229244, 0.9186622130736849, 0.8760250322642885] harrell_c 0.5
365.0 0.029162166996877254
1095.0 0.06471126332180974
1825.0 0.10007346001380353
[]
depth 2 first survival curve [0.7161803713527852, 0.44129424875964646, 0.29187356453050306] harrell_c 0.6298
365.0 0.027422331820290472
1095.0 0.05658412808997147
1825.0 0.08055176917287096
[{'col': 'kappa', 'threshold': 1.82, 'missing_left': True, 'gain': 342113400.42157936}]
```

The depth-zero tree estimates one Kaplan–Meier curve for everyone. The deeper tree assigns a separate curve to each leaf.

The split `gain` of 342113400.42 is not a log-rank statistic. This block does not set `gain`, so `ModelTree(leaf_family="survival")` uses its default, `gain="sse"`, a sum-of-squared-errors reduction on the time scale (days squared here), which is why the number is huge and only comparable between splits of the same tree. For a rank-based criterion pass `gain="logrank"` (a standardized statistic, so values are on a much smaller scale). Other survival criteria are listed in [Survival trees](../concepts/survival-trees.md). Inspect early and late horizons separately because each has a different set of known outcomes.

**Next:** compare the tree with the global baseline at one, three and five years, using the held-out Brier scores printed in step 2.

## 3. Interpret the held-out results

Survival trees reject `gain="deviance"`. Use the default gain or `gain="logrank"`.
Read horizon scores from `report.tables["brier_at_horizons"]`; each row has `"time"` and `"brier"` keys.
The bracket lookup, such as `report["harrell_c"]`, returns scalars only.

| Horizon, days | Test at risk | Censoring survival, training estimate | Tree IPCW Brier | Global baseline |
|---:|---:|---:|---:|---:|
| 365 | 2,288 | 0.9920 | 0.0274 | 0.0292 |
| 1,095 | 2,179 | 0.9813 | 0.0566 | 0.0647 |
| 1,825 | 2,064 | 0.9713 | 0.0806 | 0.1001 |

![FLCHAIN held-out Brier scores and example leaf survival curves](../assets/guides/real-survival.svg)

The right panel shows two held-out feature rows routed through the training tree. They were selected by their predicted five-year survival, without using their outcomes. These are leaf estimates. The left panel measures error across all 2,374 test rows, which include 636 recorded deaths and 1,738 censored observations over the available follow-up.

The example uses a seeded random split and estimates the marginal censoring distribution from training data only. A marginal censoring model assumes censoring is independent of the outcome in the relevant population. This observational cohort and one split do not establish clinical usefulness. Check conditional censoring, calibration, discrimination and uncertainty with the intended deployment population before interpreting the comparison.

**Next:** repeat the Brier comparison on synthetic data where the true survival probability is known, because real individual survival probabilities are not observed.

## 4. Controlled check with synthetic truth

The [survival and uplift evaluation script](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_uplift_evaluation.py) simulates 5,000 people. It fits 3,000 and evaluates 2,000 independent records, including 1,391 observed events and 609 censored observations. A global survival model provides the baseline.

```bash
uv run python examples/guides/survival_uplift_evaluation.py
```

| Horizon | Tree IPCW Brier | Global baseline IPCW Brier |
|---:|---:|---:|
| 10 | 0.2417 | 0.2509 |
| 20 | 0.2000 | 0.2102 |
| 30 | 0.1226 | 0.1316 |

![Held-out censoring-aware Brier scores](../assets/guides/survival-evaluation.svg)

The Brier score compares predicted survival probabilities with event outcomes at a fixed horizon. Inverse probability of censoring weights (IPCW) account for records censored before that horizon. Lower is better. This simulation uses the **known** censoring distribution. Real data requires a justified censoring model estimated without using the test outcomes for model selection, adequate follow-up, and positive censoring survival at each evaluated horizon. Conditional censoring requires appropriate conditional weights; a single global curve can be wrong.

The script also compares predictions with the known synthetic survival probability. Real individual survival probabilities are not observed. Check discrimination and horizon-specific calibration on real held-out data, with uncertainty and risk-set sizes. This example implements the evaluation calculation locally; it does not claim an IPCW metric API exists in the package. See [Graf et al. (1999)](https://doi.org/10.1002/(SICI)1097-0258(19990915/30)18:17/18%3C2529::AID-SIM274%3E3.0.CO;2-5).

**Next:** the last step extends the single-event setup to several causes, because follow-up data often has more than one way for the event to occur and the single-event comparison above does not describe that.

## 5. Competing risks and multi-cause endpoints

When subjects can experience mutually exclusive event causes (e.g. disease relapse vs treatment-related mortality), treating competing events as ordinary censoring violates the independent censoring assumption and biases the cumulative incidence estimate, typically upward when one minus the Kaplan-Meier estimate is used. The size of the bias depends on the data.

`mltreelib` implements native competing risks trees:
- **Split Criterion**: Gray's subdistribution log-rank test (`gain="gray", target_cause=j`) maintaining subjects who experienced competing events in the risk set.
- **Leaf Estimators**: Aalen-Johansen multi-state estimator guaranteeing the probability simplex identity: $\sum_{c=1}^J \hat{F}_c(t) + \hat{S}(t) = 1.0$.
- **Unified Prediction API**: `tree.predict(X, kind="cif", times=times, cause=1)` and `tree.predict(X, kind="risk")`.
- **Validation**: `MetricsReport("competing_risks", ...)` computing cause-specific Harrell's C, Uno's IPCW C-index, and time-dependent Brier scores.

The block below simulates two competing causes on synthetic data. Pass `risk_scores={cause: scores}` for every cause in `cif_curves`; the report raises `ValueError` when they are missing. Here the score is each row's predicted cumulative incidence at the last horizon.

<!-- run -->
```python
import random
from mltreelib import MetricsReport, ModelTree

rng = random.Random(7)
X = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(600)]
dur, ev = [], []
for a, b in X:
    t1 = rng.expovariate(0.10 * (2.5 if a > 0 else 0.5))  # cause 1 depends on f0
    t2 = rng.expovariate(0.05 * (2.5 if b > 0 else 0.5))  # cause 2 depends on f1
    c = rng.uniform(2.0, 25.0)
    t = min(t1, t2, c)
    dur.append(t)
    ev.append(0 if t == c else (1 if t == t1 else 2))  # 0 = censored
X_train, X_test = X[:400], X[400:]
d_train, d_test = dur[:400], dur[400:]
e_train, e_test = ev[:400], ev[400:]

tree = ModelTree(max_depth=3, min_rows=25, gain="gray", target_cause=1)
tree.fit(X_train, (d_train, e_train))

times = [2.0, 5.0, 10.0, 20.0]
cif1 = tree.predict(X_test, kind="cif", times=times, cause=1)
cif2 = tree.predict(X_test, kind="cif", times=times, cause=2)
rep = MetricsReport(
    "competing_risks",
    durations=d_test,
    events=e_test,
    cif_curves={1: cif1, 2: cif2},
    risk_scores={1: [c[-1] for c in cif1], 2: [c[-1] for c in cif2]},
    times=times,
)
print(rep)
```

<!-- output -->
```text
Metrics report: competing_risks
===============================

Inputs
------
  causes  2

Rows per argument (n_missing = None/NaN):
  argument     n  n_missing
  durations  200          0
  events     200          0
  times        4          0

Overview
--------
  n                   200
  causes                2
  cause_1_c_index  0.6606
  cause_1_uno_c    0.6621
  cause_1_ibs      0.2032
  cause_2_c_index  0.5489
  cause_2_uno_c    0.5475
  cause_2_ibs      0.1836

Cause-specific discrimination & IBS:
  cause  events  c_index  uno_c_index     ibs
      1     105   0.6606       0.6621  0.2032
      2      69   0.5489       0.5475  0.1836

Cause-specific Brier at horizons:
  cause  time   brier
      1     2  0.1967
      1     5  0.2035
      1    10  0.2015
      1    20  0.2076
      2     2  0.1074
      2     5  0.1656
      2    10   0.194
      2    20  0.2052
```

The tree is grown for cause 1 only (`target_cause=1`), so the cause 2 curves come from the same leaves and are not tuned for cause 2.

**Two-stage workflow.** To get readable segments first and a survival curve per segment second, see the [two-stage survival script](https://github.com/jkapila/mltreelib/blob/main/examples/guides/two_stage_survival.py) (segments from `ClusterModel(kind="pct")` or a shallow `ModelTree`, then `ModelTree(leaf_family="survival", gain="logrank")` per segment). To fit each leaf's curve on all event rows of its customers, see [two stages with the full purchase data](../blog/churn-prediction-who-leaves-and-when.md#two-stages-with-the-full-purchase-data).

## Honest Survival Partitioning (Research Track)

> [!WARNING]
> **Research Work Under Consideration**
> Honest survival partitioning is experimental research. Use it to study partition and estimation behavior, not to claim a causal effect.

With right-censored survival data $(T_i, E_i)$, this example fits a prognostic tree. It partitions covariates using a survival gain and reports each leaf's estimated median survival time. No treatment or intervention is supplied to `fit`, so this call does not identify a treated-versus-control contrast, a CATE, or an RMST treatment effect.

### Honest Sample Splitting
Following the sample-splitting idea in Wager & Athey (2018) and Cui et al. (2023), `ModelTree(honesty=True, honesty_fraction=0.5)` partitions data into:
- **Structure Set $S^{\text{tr}}$**: Selects partition boundaries with the survival split criterion. It also supplies leaf estimates when estimation support is insufficient.
- **Estimation Set $S^{\text{est}}$**: Independent holdout used to fit leaf survival curves and estimate median survival when support is sufficient.

This decoupling can reduce reuse of outcomes during partition selection. It does not create a treatment contrast or guarantee unbiasedness. If an estimation leaf lacks support, the implementation can fall back to structure rows. Treat that behavior as a limitation when interpreting results.

```python
from mltreelib import ModelTree

# Honest survival partitioning
tree = ModelTree(
    max_depth=3,
    min_rows=15,
    gain="pseudo_value",     # or "rmst"
    honesty=True,
    honesty_fraction=0.5,
    seed=42,
)

tree.fit(X, (durations, events))
```

Under `honesty_fraction`, `leaves()['n']` counts the structure rows (the rows that grew the tree); each leaf's mean, standard deviation and coefficients come from the estimation rows.

Executable research script:
- [`examples/guides/survival_causal_survival_honest.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/survival_causal_survival_honest.py)

## Subject IDs and grouped observations

When a clinical dataset carries a subject identifier or clinic group (`id_col` or `group_col`), pass it to `fit` so the tree never splits on an identifier (`train_ids=False`, `train_groups=False` by default). You can still pass the full table to `leaf_samples(x, id_col=...)` to list which subjects fall into each leaf, or set `train_ids=True` / `train_groups=True` only when you intend the model to split on them.

<!-- run -->
```python
from mltreelib import ModelTree

rows = [
    ["p1", 62.0, 1.2], ["p2", 55.0, 0.8], ["p3", 71.0, 2.1], ["p4", 49.0, 0.7],
    ["p5", 66.0, 1.6], ["p6", 58.0, 1.0], ["p7", 74.0, 2.4], ["p8", 52.0, 0.9],
]
durations = [120.0, 310.0, 80.0, 400.0, 150.0, 290.0, 60.0, 350.0]
events = [1, 0, 1, 0, 1, 0, 1, 0]

tree = ModelTree(gain="logrank", max_depth=2, min_rows=3)
tree.fit(rows, (durations, events), id_col="patient_id", col_names=["patient_id", "age", "biomarker"])
print("Split columns:", [s["col"] for s in tree.splits()])
print("Leaf samples:", tree.leaf_samples(rows, id_col="patient_id", col_names=["patient_id", "age", "biomarker"]))
```

<!-- output -->
```text
Split columns: ['age']
Leaf samples: {0: ['p2', 'p4', 'p6', 'p8'], 1: ['p1', 'p3', 'p5', 'p7']}
```

## Inspecting leaf survival curves (`summary()` and `report()`)

Call `tree.leaf_summary(id)` or `tree.summary()` to inspect each terminal node's Kaplan-Meier survival curve (`Time`, `AtRisk`, `Events`, `Survival`, `95% CI (Greenwood)`, `CumHazard`) and median survival time, and `tree.report()` for the four-section model audit.

<!-- run -->
```python
import random
from mltreelib import ModelTree

rng = random.Random(42)
x = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(60)]
dur = [max(1.0, 10.0 + 3.0 * r[0] + rng.uniform(0.0, 5.0)) for r in x]
ev = [1.0 if i % 3 != 0 else 0.0 for i in range(60)]

tree = ModelTree(family="survival", max_depth=1, min_rows=15, prune="none")
tree.fit(x, (dur, ev), col_names=["f0", "f1", "f2"])
print(tree.leaf_summary(0))
```

<!-- output -->
```text
======================================================================
Leaf Node 0 (Leaf ID 0) [n=24]
----------------------------------------------------------------------
Survival leaf model (n=24, events=16, median_time=10.8875)

      Time   AtRisk   Events   Survival  95% CI (Greenwood)  CumHazard
    6.8826     23.0      1.0     0.9565    [0.8732, 1.0000]     0.0435
    8.5740     22.0      1.0     0.9130    [0.7979, 1.0000]     0.0889
    8.6525     21.0      1.0     0.8696    [0.7319, 1.0000]     0.1366
    9.2670     19.0      1.0     0.8238    [0.6669, 0.9807]     0.1892
    9.5721     17.0      1.0     0.7753    [0.6013, 0.9494]     0.2480
    9.7115     15.0      1.0     0.7237    [0.5340, 0.9133]     0.3147
    9.8301     14.0      1.0     0.6720    [0.4706, 0.8733]     0.3861
   10.1917     13.0      1.0     0.6203    [0.4104, 0.8301]     0.4630
   10.8707     12.0      1.0     0.5686    [0.3532, 0.7840]     0.5464
   10.8743     11.0      1.0     0.5169    [0.2985, 0.7353]     0.6373
   10.8875     10.0      1.0     0.4652    [0.2464, 0.6840]     0.7373
   11.6097      8.0      1.0     0.4071    [0.1879, 0.6262]     0.8623
   11.7944      7.0      1.0     0.3489    [0.1335, 0.5643]     1.0051
   11.9423      6.0      1.0     0.2908    [0.0833, 0.4982]     1.1718
   13.2378      2.0      1.0     0.1454    [0.0000, 0.3720]     1.6718
   13.6175      1.0      1.0     0.0000         unavailable     2.6718

Assumptions: non-informative censoring, independent observations, Greenwood asymptotic 95% CI.
======================================================================
Solver: converged=unavailable iterations=unavailable final_objective_gap=unavailable stop_reason=NotApplicable(Auto)
```

## Next steps and references

[Survival trees](../concepts/survival-trees.md) · [Kaplan and Meier (1958)](https://doi.org/10.1080/01621459.1958.10501452) · [Aalen (1978)](https://doi.org/10.1214/aos/1176344247) · [Gray (1988)](https://doi.org/10.1214/aos/1176350951)
