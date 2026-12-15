# Anomaly detection in Python: operational triage review queues

Use a fixed review budget to surface unusual operating states without synthetic imputation. The goal is a prioritized list of suspicious records an analyst can inspect within operational constraints.

```mermaid
flowchart LR
    A["Raw Telemetry Stream\n(Sensors, Intermittent Dropouts)"] --> B["AnomalyModel(kind='eif')\n(Oblique Random Cuts)"]
    B --> C["Continuous Anomaly Scores\ns(x) in [0, 1]"]
    C --> D{"Operational Review Budget\n(e.g., Top 5% of Volume)"}
    D -- "Above Threshold" --> E["High-Priority Review Queue\n(Analyst Inspection)"]
    D -- "Below Threshold" --> F["Automated Clearance\n(Normal Operations)"]

    classDef dataBox fill:#1e293b,stroke:#475569,stroke-width:2px,color:#ffffff;
    classDef engineBox fill:#4338ca,stroke:#6366f1,stroke-width:2px,color:#ffffff;
    classDef scoreBox fill:#0369a1,stroke:#0284c7,stroke-width:2px,color:#ffffff;
    classDef gateBox fill:#b45309,stroke:#d97706,stroke-width:2px,color:#ffffff;
    classDef alertBox fill:#881337,stroke:#9f1239,stroke-width:2px,color:#ffffff;
    classDef passBox fill:#065f46,stroke:#059669,stroke-width:2px,color:#ffffff;

    class A dataBox;
    class B engineBox;
    class C scoreBox;
    class D gateBox;
    class E alertBox;
    class F passBox;
```

---

## 1. Domain Context & The Ghost Anomaly Problem

Standard Isolation Forests construct trees by sampling orthogonal, axis-aligned cuts. On correlated or multi-modal feature distributions, axis-aligned splits produce artificial rectangular bands of low average path length, creating false-positive "ghost" anomalies in empty spaces between normal clusters.

`AnomalyModel(kind="eif")` implements **Extended Isolation Forest (EIF)**, standardizing each continuous column by its training mean and standard deviation before sampling random oblique hyperplanes whose normal vectors have Gaussian components on `extension_level` randomly chosen coordinates (using the observed active subspace when some coordinates are missing). At the default (full extension, all continuous coordinates) the normal direction is uniform on the standardized sphere, so scoring contours are invariant to feature units and avoid axis-aligned artifacts. With a smaller `extension_level` the cuts use fewer coordinates and the contours are not rotation-invariant; `extension_level=1` is the axis-aligned standard isolation forest.

![Extended Isolation Forest vs Axis-Aligned Isolation Forest Density Contours](../assets/unsupervised_clusters_anomalies.png)

**Next:** fit `AnomalyModel(kind="eif")` on the normal training rows and score held-out telemetry, which applies the oblique-cut model described above.

---

## 2. Fit the Reference Model and Score New Rows

The example below uses `Dataset.load("APSFailure")`. A Shuttle variant is described at the end of this page.

This snippet loads the first 10,000 rows of `APSFailure` into a `Dataset`, splits them in row order into 7,000 training and 3,000 test rows, fits an `AnomalyModel` (`kind="eif"`, `max_depth=10`) on the normal training rows, and evaluates the top 5% review budget and ROC-AUC with `MetricsReport`.

<!-- run -->
```python
from mltreelib import AnomalyModel, MetricsReport
from mltreelib.data import Dataset

# 1. Load industrial sensor telemetry (first 10,000 rows in file order)
features = ["aa_000", "ab_000", "ac_000", "ad_000", "ae_000", "af_000"]
ds_full = Dataset.load(
    "APSFailure", target="AirPressureSystemFailure", features=features
)
n_sample = 10000
ds, _ = ds_full.split(test_size=ds_full.n_rows - n_sample, time=True)
train, test = ds.split(test_size=3000, time=True)

y_train = [1 if v in ("pos", "1", 1) else 0 for v in train.y]
y_test = [1 if v in ("pos", "1", 1) else 0 for v in test.y]
X_train = [x for x, label in zip(train.x, y_train) if label == 0]  # Fit reference on normal operating states
X_test = test.x

# 2. Fit Extended Isolation Forest (oblique cuts, depth=10)
tree = AnomalyModel(kind="eif", max_depth=10, seed=42)
tree.fit(X_train, col_names=features)

# 3. Score held-out telemetry
scores = tree.predict(X_test, kind="score")

# 4. Allocate fixed 5% operational review budget
budget = round(0.05 * len(scores))
order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))

hits = sum(y_test[i] for i in order[:budget])
total_anomalies = sum(y_test)
print(f"Review Budget Size : {budget} records (Top 5%)")
print(f"Precision at Budget: {hits / budget:.4f}")
print(f"Recall at Budget   : {hits / max(1, total_anomalies):.4f}")

cutoff = scores[order[budget - 1]]
y_pred = [1 if s >= cutoff else 0 for s in scores]
# EIF scores lie in [0, 1] and rank rows; they are not calibrated probabilities
rep = MetricsReport("classification", y_true=y_test, y_pred=y_pred, proba=scores)
print(f"ROC-AUC            : {rep['auc']:.4f}")
```

<!-- output -->
```text
Review Budget Size : 150 records (Top 5%)
Precision at Budget: 0.2333
Recall at Budget   : 0.5738
ROC-AUC            : 0.9373
```

**Reading the default result:** with per-column training standardization and observed-subspace projection, the default full extension reaches precision 0.2333, recall 0.5738 and ROC-AUC 0.9373 on these six sparse, differently scaled count columns. The same code with `extension_level=1` (axis-aligned cuts) gives precision 0.2133, recall 0.5246 and ROC-AUC 0.8354. Compare both on your own data, since high missingness or axis-aligned clusters can still shift which extension level works best.

**What to read in the output:** precision and recall at the top-5% review budget measure how many true failures land in the 150 highest-scoring rows, and `ROC-AUC` summarizes ranking across all 3,000 test rows.

`kind="binary"` returns labels from the fitted threshold, and `kind="score"` returns the same scores as `score_samples()`. The extended isolation tree and its aliases also expose `kind="path_length"`.

For NMF, `AnomalyModel(kind="nmf", solver="mu")` selects multiplicative updates. `None` uses ComponentModel's default, currently `"hals"`; `"als"` is also available. Other anomaly kinds reject a non-None `solver`.

For PCA and NMF, roundoff-sized training residuals are treated as tied.
The cutoff stays within observed training scores, so larger residuals remain detectable. Raw scores stay unchanged.

For a fitted EIF, `tree.save("anomalies.json")` stores the model and fitted threshold. Use `AnomalyModel.load("anomalies.json")` to restore scoring and labels. The [API reference](../reference/api/anomaly.md) lists the JSON and byte methods.

**Next:** the engine table lists the other `kind` values, to check whether a different engine suits your data better than the EIF used above.

---

## 3. Understand the Anomaly Engine Family

`AnomalyModel` provides a unified interface across multiple tree-based anomaly engines:

| Engine (`kind`) | Core Mechanism | Best Used For |
|---|---|---|
| **`"eif"`** | Oblique random hyperplanes with Gaussian normals on `extension_level` coordinates | Multi-modal, correlated continuous telemetry without ghost artifacts |
| **`"isolation"`** | Alias of `"eif"` (same engine). For axis-aligned cuts set `extension_level=1` | Same as `"eif"` |
| **`"det"`** | Density Estimation Trees (piecewise constant density) | Piecewise-constant density estimate; scores are step functions of the leaf, not an exact density |
| **`"hst"`** | Streaming Half-Space Trees with mass-based scoring | Online, real-time sliding window data streams |
| **`"rct"`** | Robust Random Cut Trees (co-displacement scoring) | Dynamic time-series streams with concept drift |
| **`"active"`** | Active learning tree with expert feedback loops | Human-in-the-loop analyst triage queues |

> [!NOTE]
> `AnomalyModel` defaults to `max_depth=10` and `min_rows=20` (unlike `ModelTree`, which defaults to `max_depth=6` and `min_rows=15`).

## Shuttle benchmark (optional, needs a manual download)

The UCI Statlog Shuttle data is not bundled. Place `shuttle.trn` and `shuttle.tst` in `datasets/external/shuttle/`, then run [`examples/guides/anomaly_shuttle_evaluation.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/anomaly_shuttle_evaluation.py) with `uv run python`. It fits an EIF on class-1 training rows and treats the other classes as an anomaly proxy, printing precision and recall at 1%, 5% and 10% review budgets. This page does not show its output. It needs matplotlib for the figure.

## Reviewing top cases (`summary()` and `report`)

Call `model.summary()` to print the four-section `ModelReport` together with the **Top-Cases Review Queue** (rank, row index, score, empirical percentile, and marginal standardized feature deviations `|z|`).

<!-- run -->
```python
import random
from mltreelib import AnomalyModel

rng = random.Random(42)
x = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(60)]
model = AnomalyModel(kind="eif", max_depth=6, min_rows=20, contamination=0.1, seed=42)
model.fit(x, col_names=["f0", "f1", "f2"])
print(model.summary())
```

<!-- output -->
```text
==============================================================================
Model Report: Anomaly Detection Model
==============================================================================
1. OBJECTIVE
------------------------------------------------------------------------------
  Target Goal:       Unsupervised Anomaly & Novelty Scoring
  Form:              score(x) > threshold (calibrated)
  Direction:         minimize
  Method:            Anomaly Model (EIF)
  Structure:         contamination=0.1000

2. DIAGNOSTICS
------------------------------------------------------------------------------
  Converged:         Yes
  Stop Reason:       Tree construction & threshold calibration completed
  Quality Metrics:
    - flagged_rate        : 0.050000
    - n_flagged           : 3.000000
    - threshold           : 0.685511

Top-Cases Review Queue:
  Rank    Row      Score  Threshold     Pct  Standardized Deviations (|z|)
     1     21     0.7534     0.6855  100.0%  f2(|z|=1.67), f1(|z|=1.08)
     2     36     0.7534     0.6855  100.0%  f0(|z|=2.80), f1(|z|=0.80)
     3     54     0.7534     0.6855  100.0%  f1(|z|=2.48), f0(|z|=0.19)
     4     31     0.6855     0.6855   95.0%  f0(|z|=1.27), f1(|z|=1.02)
     5     41     0.6855     0.6855   95.0%  f0(|z|=1.49), f1(|z|=1.00)
     6     45     0.6855     0.6855   95.0%  f1(|z|=1.76), f0(|z|=0.53)
     7     48     0.6855     0.6855   95.0%  f2(|z|=1.80), f0(|z|=0.82)
     8     26     0.6238     0.6855   88.3%  f2(|z|=0.94), f1(|z|=0.84)
     9     27     0.6238     0.6855   88.3%  f1(|z|=2.17), f2(|z|=1.30)
    10     33     0.6238     0.6855   88.3%  f1(|z|=1.83), f0(|z|=0.54)
  Note: Standardized deviations rank marginal |x - mean| / std across numeric features, not engine attribution.

==============================================================================
```

---

## Next Steps

- For unsupervised clustering with rule extraction, study **[Unsupervised Trees](../concepts/clustering-trees.md)**.
- For missing sensor routing under telemetry dropouts, review **[Native Missing Data](../concepts/missing-data-routing.md)**.
- See the full **[Anomaly API Reference](../reference/api/anomaly.md)**.
