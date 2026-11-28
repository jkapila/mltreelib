---
title: "A Review Queue Instead of a Score: Fraud and Anomaly Triage at Fixed Capacity"
description: "Evaluating Extended Isolation Forest, Density Estimation Trees, and Random Cut Trees as a fixed-budget review queue on 2,584 seismic-bumps events."
date: "2026-11-28"
updated: "2026-11-28"
version: "0.4.16"
keywords:
  - anomaly detection
  - fraud detection
  - review queue
  - precision at k
  - seismic-bumps
---

# A Review Queue Instead of a Score: Fraud and Anomaly Triage at Fixed Capacity

Most fraud, safety, and operations teams cannot investigate every event a model flags. They have a fixed daily or per-shift reviewer budget — say 50 or 100 cases — and need two things:
1. High **Precision@k** (how many true incidents sit in the top $k$ slots the team can actually inspect).
2. **Per-case driver attribution** so an analyst knows *why* row 2,401 landed at Rank 1 before opening the raw telemetry.

`AnomalyModel.summary()` solves both directly by pairing a concise `ModelReport` (`Objective` + `Diagnostics`) with a **Top-Cases Review Queue** listing each flagged case's rank, row index, score, empirical percentile, and leading standardized feature drivers.

The complete reproducible benchmark script lives at [`examples/guides/review_queue_triage.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/review_queue_triage.py):

```bash
uv run python examples/guides/review_queue_triage.py
```

---

## 1. Queue-First Triage Architecture

```mermaid
flowchart LR
    A["Telemetry / Transaction Stream\n(Unlabeled Numeric Features)"] --> B["AnomalyModel.fit(ds)\n(EIF / DET / RCT)"]
    B --> C["Continuous Score\ns(x) & Contamination Cutoff"]
    C --> D["Top-k Review Queue\n(Fixed Analyst Capacity)"]
    D --> E["Case Summary\nRank, Score, Percentile, Leading Features"]
```

---

## 2. How the Data Is Built (`seismic-bumps`)

We evaluate on the **2,584** underground coal-mine shift records in `seismic-bumps`:
- **Base rate:** **170** high-energy hazardous seismic bumps (**6.58%** prevalence) vs 2,414 normal shifts.
- **Features:** Numeric geophysical telemetry (`genergy`, `gpuls`, `gdenergy`, `gdpuls`, `nbumps`, `nbumps2`–`nbumps5`, `energy`, `maxenergy`).
- **Evaluation:** Unsupervised fit (`AnomalyModel` never sees the `HighEnergySeismicBump` label), scored on all rows and evaluated at reviewer budgets $k \in \{25, 50, 100, 150, 200, 300\}$.

```python
import pandas as pd
from mltreelib import AnomalyModel, dataset_path
from mltreelib.data import Dataset

df = pd.read_parquet(dataset_path("seismic-bumps"))
num_cols = [c for c in df.columns if c != "HighEnergySeismicBump" and pd.api.types.is_numeric_dtype(df[c])]
ds = Dataset({c: df[c].astype(float).tolist() for c in num_cols}, name="seismic_bumps")

detector = AnomalyModel(kind="eif", max_depth=8, min_rows=20, contamination=0.07, seed=42)
detector.fit(ds)
print(detector.summary())
```

---

## 3. Outcomes Across Engines and Reviewer Budgets

| Engine (`kind`) | Precision@25 | Precision@50 | Precision@100 | Lift@100 vs Random | Recall@200 |
|---|---:|---:|---:|---:|---:|
| **Extended Isolation Forest (`eif`)** | 8.00% | 10.00% | **17.00%** | **2.58x** | **21.76%** |
| Random Cut Tree (`rct`) | 8.00% | 10.00% | 8.00% | 1.22x | 7.06% |
| Density Estimation Tree (`det`) | 0.00% | 0.00% | 6.00% | 0.91x | 5.88% |
| Random Baseline | 6.58% | 6.58% | 6.58% | 1.00x | 7.74% |

![seismic-bumps review queue precision and recall vs reviewer budget](../assets/guides/blog-review-queue.svg)

At a 100-case review budget, `eif` surfaces **2.58x** as many hazardous bumps as random triage (`17.00%` vs `6.58%`), and `detector.summary()` surfaces `genergy`, `gpuls`, `maxenergy`, and `nbumps4` as the leading drivers for the top 10 cases.

---

## 4. Operational Consequences and Limits

1. **Evaluate at your real budget:** Comparing `Precision@k` at the exact number of cases your team can review prevents choosing a model that looks good on global ROC-AUC but buries true positives below rank 200.
2. **Explainable queue handoff:** Passing `Dataset` preserves column names so `detector.summary()` prints real feature names (`genergy, gpuls`) instead of `x0, x1`.
3. **Persistence for production:** `detector.save("anomaly.json")` and `AnomalyModel.load("anomaly.json")` preserve the calibrated contamination threshold across all engines.
4. **Unsupervised assumptions:** Unsupervised anomaly detectors rank statistical rarity, not causal harm. Always validate Precision@k on labeled historical incidents before sizing alert capacity.

---

## Next Steps

- See the [Anomaly Detection Guide](../guides/anomaly.md) for engine selection (`eif`, `det`, `hst`, `rct`, `active`, `pca`, `nmf`).
- Review [Unsupervised Trees](../concepts/anomaly-trees.md) for oblique hyperplane vs density-tree mechanics.
