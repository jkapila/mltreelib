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
MISSING_OUT = OUT.with_name("blog-clinical-missingness.svg")


def _encode_readmission(series: pd.Series) -> list[int]:
    return [1 if str(v) == "Yes" else 0 for v in series]


def imputed_baseline(train: Dataset, test: Dataset) -> tuple[Dataset, Dataset]:
    """Fit this explicit comparison's fill values on training rows only."""
    train_cols, test_cols = train.columns, test.columns
    for name, kind in zip(train.names, train.dtypes):
        observed = pd.Series(train_cols[name]).dropna()
        if observed.empty:
            raise ValueError(f"Cannot fit baseline fill value: {name} is all missing")
        fill = float(observed.median()) if kind == "numeric" else observed.mode().iloc[0]
        for cols in (train_cols, test_cols):
            cols[name] = [fill if pd.isna(value) else value for value in cols[name]]
    return (
        Dataset(train_cols, target="EarlyReadmission", name="training_imputed"),
        Dataset(test_cols, target="EarlyReadmission", name="test_imputed"),
    )


def main() -> None:
    df = pd.read_parquet(dataset_path("Diabetes130US"))
    target = "EarlyReadmission"
    n_nulls = int(df.isna().sum().sum())
    print(f"Diabetes130US: rows={len(df)}, cols={df.shape[1]}, missing_cells={n_nulls}")

    cols = df.to_dict("list")
    cols[target] = _encode_readmission(df[target])

    ds_raw = Dataset(cols, target=target, name="Diabetes130US_raw")
    train_raw, test_raw = ds_raw.split(test_size=0.25, stratify=True, seed=42)

    train_imp, test_imp = imputed_baseline(train_raw, test_raw)
    print(f"Split: train={train_raw.n_rows}, test={test_raw.n_rows}; test_events={sum(test_raw.y)}")
    missing = df.drop(columns=[target]).isna().sum().sort_values(ascending=False).head(6)
    print("Most missing fields:")
    for name, count in missing.items():
        print(f"  {name}: {count} ({count / len(df):.2%})")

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
        (axes[1], [2, 3], "Probability Error & Loss (Lower is Better)"),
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
    fig.savefig(OUT, metadata={"Date": None})
    plt.close(fig)
    print(f"Saved {OUT}")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(list(reversed(missing.index)), list(reversed(missing.values / len(df) * 100)), color="#0f766e")
    ax.set_xlabel("Missing records (%)")
    ax.set_title("Missingness in the actual Diabetes130US benchmark subset")
    ax.set_xlim(0, 100)
    for patch in ax.patches:
        ax.text(patch.get_width() + 1, patch.get_y() + patch.get_height() / 2,
                f"{patch.get_width():.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(MISSING_OUT, metadata={"Date": None})
    plt.close(fig)
    print(f"Saved {MISSING_OUT}")


if __name__ == "__main__":
    main()
