"""Clinical triage rules with native missing-value routing on Diabetes130US.

Run: uv run python examples/guides/clinical_triage_missing_labs.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mltreelib import MetricsReport, ModelTree, dataset_path
from mltreelib.data import Dataset

OUT = Path("docs/assets/guides/blog-clinical-triage.svg")


def _encode_readmission(series: pd.Series) -> list[int]:
    return [1 if str(v) == "Yes" else 0 for v in series]


def main() -> None:
    df = pd.read_parquet(dataset_path("Diabetes130US"))
    target = "EarlyReadmission"
    n_nulls = int(df.isna().sum().sum())
    print(f"Diabetes130US: rows={len(df)}, cols={df.shape[1]}, missing_cells={n_nulls}")

    cols = {c: [None if pd.isna(v) else v for v in df[c].tolist()] for c in df.columns if c != target}
    cols[target] = _encode_readmission(df[target])

    ds_raw = Dataset(cols, target=target, name="Diabetes130US_raw")
    train_raw, test_raw = ds_raw.split(test_size=0.25, stratify=True, seed=42)

    # Naive imputation baseline: fill numeric columns with training median, categoricals with mode
    cols_imp = {}
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            med = float(s.median())
            cols_imp[c] = [med if pd.isna(v) else float(v) for v in s.tolist()]
        else:
            mode_val = str(s.dropna().mode().iloc[0]) if not s.dropna().empty else "MISSING"
            cols_imp[c] = [mode_val if pd.isna(v) else str(v) for v in s.tolist()]
    cols_imp[target] = cols[target]
    ds_imp = Dataset(cols_imp, target=target, name="Diabetes130US_imputed")
    train_imp, test_imp = ds_imp.split(test_size=0.25, stratify=True, seed=42)

    # Fit native missing-routing tree vs imputed tree
    m_raw = ModelTree(
        gain="deviance",
        leaf="mean",
        family="binomial",
        max_depth=4,
        min_rows=200,
        prune="none",
        seed=42,
    )
    m_raw.fit(train_raw)
    p_raw = m_raw.predict(test_raw, kind="proba")
    rep_raw = MetricsReport("classification", y_true=test_raw.y, proba=p_raw)

    m_imp = ModelTree(
        gain="deviance",
        leaf="mean",
        family="binomial",
        max_depth=4,
        min_rows=200,
        prune="none",
        seed=42,
    )
    m_imp.fit(train_imp)
    p_imp = m_imp.predict(test_imp, kind="proba")
    rep_imp = MetricsReport("classification", y_true=test_imp.y, proba=p_imp)

    print(
        f"Native missing routing -> AUC={rep_raw['auc']:.4f}, PR-AUC={rep_raw['average_precision']:.4f}, "
        f"Brier={rep_raw['brier']:.4f}, LogLoss={rep_raw['logloss']:.4f}"
    )
    print(
        f"Median/mode imputed    -> AUC={rep_imp['auc']:.4f}, PR-AUC={rep_imp['average_precision']:.4f}, "
        f"Brier={rep_imp['brier']:.4f}, LogLoss={rep_imp['logloss']:.4f}"
    )

    # Plot comparison
    metrics_names = ["ROC-AUC", "PR-AUC", "Brier", "LogLoss"]
    raw_vals = [rep_raw["auc"], rep_raw["average_precision"], rep_raw["brier"], rep_raw["logloss"]]
    imp_vals = [rep_imp["auc"], rep_imp["average_precision"], rep_imp["brier"], rep_imp["logloss"]]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x_pos = [0, 1]
    for ax, idx, title in [
        (axes[0], [0, 1], "Discrimination (Higher is Better)"),
        (axes[1], [2, 3], "Calibration & Loss (Lower is Better)"),
    ]:
        labels = [metrics_names[i] for i in idx]
        v_raw = [raw_vals[i] for i in idx]
        v_imp = [imp_vals[i] for i in idx]
        w = 0.34
        ax.bar([p - w / 2 for p in x_pos], v_raw, width=w, color="#0f766e", label="Native Missing Routing")
        ax.bar([p + w / 2 for p in x_pos], v_imp, width=w, color="#64748b", label="Median/Mode Imputed")
        ax.set_xticks(x_pos, labels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5)
        for p, vr, vi in zip(x_pos, v_raw, v_imp):
            ax.text(p - w / 2, vr + 0.005, f"{vr:.4f}", ha="center", va="bottom", fontsize=8)
            ax.text(p + w / 2, vi + 0.005, f"{vi:.4f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Diabetes130US (n=71,518; 137,663 missing cells): Native Routing vs Imputation", fontsize=11)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
