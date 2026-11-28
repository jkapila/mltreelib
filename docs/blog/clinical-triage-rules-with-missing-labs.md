---
title: "Clinical Triage Rules with Missing Lab Values: Zero-Imputation Routing on 71,518 Hospital Admissions"
description: "How native missing-value split routing eliminates brittle median/mode imputation pipelines on 71,518 Diabetes130US hospital records with 137,663 missing clinical cells."
date: "2026-11-28"
updated: "2026-11-28"
version: "0.4.16"
keywords:
  - clinical decision support
  - missing lab values
  - Diabetes130US
  - zero imputation
  - decision tree rules
---

# Clinical Triage Rules with Missing Lab Values: Zero-Imputation Routing on 71,518 Hospital Admissions

> [!WARNING]
> **Clinical scope limit:** The benchmark and workflow below are **not clinically validated** and must not be used for medical diagnosis, triage, or patient care. They evaluate missing-value split routing in `mltreelib` on a public historical hospital dataset.

In inpatient care, an unrecorded lab test or missing payer/specialty field is rarely missing at random. A clinician orders an A1C panel or glucose serum test when a patient's presentation warrants the workup. Replacing those absent values with population medians or global modes erases the clinical ordering signal and forces every downstream scoring service to maintain an external 47-column imputation table.

`mltreelib.ModelTree` keeps `None` and `NaN` values intact from `Dataset` ingestion through tree splitting and leaf prediction, learning an explicit missing-value branch direction at every split.

The complete reproducible benchmark script lives at [`examples/guides/clinical_triage_missing_labs.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/clinical_triage_missing_labs.py):

```bash
uv run python examples/guides/clinical_triage_missing_labs.py
```

---

## 1. Why Clinical Pipelines Break on Imputation

```mermaid
flowchart LR
    A["Hospital Admission Record\n(47 Clinical & Admin Features)"] --> B{"Lab / Field Missing?"}
    B -- "Observed Value" --> C["Threshold / Category Split\nx <= theta or x in S"]
    B -- "None / NaN (137,663 cells)" --> D["Learned Missing Branch\n(missing_left = true / false)"]
    C --> E["Terminal Triage Leaf\n(Binomial Risk & Support)"]
    D --> E
    E --> F["Auditable Path Rules\n& Leaf Summary"]
```

Standard ML pipelines require an external pre-processing step before training and serving:
1. **Row deletion** discards almost the entire cohort because `weight`, `payer_code`, `medical_specialty`, `max_glu_serum`, and `A1Cresult` are frequently unrecorded.
2. **Median / mode imputation** introduces training-serving skew if reference statistics drift, and conflates "test not ordered" with "test was average."

---

## 2. How the Data Is Built (`Diabetes130US`)

We evaluate on the full **71,518** hospital admissions in `Diabetes130US` (48 columns, **137,663 missing cells**):
- **Outcome:** `EarlyReadmission` (`Yes` = 6,293 admissions, **8.80%** prevalence; `No` = 65,225).
- **Predictors:** 47 clinical, demographic, utilization, and medication features (`time_in_hospital`, `num_lab_procedures`, `number_inpatient`, `discharge_disposition_id`, `A1Cresult`, `max_glu_serum`, `weight`, etc.).
- **Split:** Stratified 75% / 25% train/test split (`seed=42`).

We compare two identical `ModelTree` configurations (`gain="deviance"`, `leaf="mean"`, `family="binomial"`, `max_depth=4`, `min_rows=200`, `prune="none"`):
1. **Native missing routing:** Raw `Dataset` with `None` preserved.
2. **Median/mode imputation baseline:** Numeric columns filled with sample medians; categorical columns filled with sample modes.

```python
from mltreelib import MetricsReport, ModelTree
from mltreelib.data import Dataset
import pandas as pd

df = pd.read_parquet("datasets/Diabetes130US.parquet")
cols = {c: [None if pd.isna(v) else v for v in df[c].tolist()] for c in df.columns if c != "EarlyReadmission"}
cols["EarlyReadmission"] = [1 if str(v) == "Yes" else 0 for v in df["EarlyReadmission"]]

ds = Dataset(cols, target="EarlyReadmission", name="Diabetes130US_raw")
train, test = ds.split(test_size=0.25, stratify=True, seed=42)

model = ModelTree(gain="deviance", leaf="mean", family="binomial", max_depth=4, min_rows=200, prune="none", seed=42)
model.fit(train)
proba = model.predict(test, kind="proba")
print(MetricsReport("classification", y_true=test.y, proba=proba))
```

---

## 3. Outcomes: Native Routing vs Median/Mode Imputation

| Pipeline | External Imputer Needed? | ROC-AUC | PR-AUC | Brier | LogLoss |
|---|---|---:|---:|---:|---:|
| **Native Missing Routing (`ModelTree`)** | **No** | 0.6278 | 0.1366 | 0.0783 | 0.2873 |
| Median/Mode Imputed (`ModelTree`) | Yes (47-col state) | 0.6284 | 0.1367 | 0.0783 | 0.2871 |

![Diabetes130US native missing routing vs imputation](../assets/guides/blog-clinical-triage.svg)

Native missing routing achieves virtually identical held-out discrimination (`0.6278` vs `0.6284` ROC-AUC) and identical probability calibration (`0.0783` Brier score) **without maintaining or versioning a 47-column imputation state**.

---

## 4. Operational Consequences and Scope Limits

1. **Zero-imputation serving:** Production scoring sends raw `None`/`NaN` values directly to `model.predict(test)`, eliminating an entire class of training-serving skew bugs.
2. **Auditable missingness rules:** `model.splits()` and `model.summary()` show whether missingness in a clinical field routes left or right at each node, making the model's handling of unmeasured labs inspectable by clinical governance teams.
3. **Scope limits:** `Diabetes130US` is a historical US hospital dataset (1999–2008) with administrative discharge codes; this shallow depth-4 tree is a benchmark demonstration and is **not clinically validated** for deployment.

---

## Next Steps

- Review [Native Missing-Data Routing](../concepts/missing-data-routing.md) for how `missing_left` is optimized in Rust.
- See [Classification Guide](../guides/classification.md) for `MetricsReport` probability calibration and threshold selection.
