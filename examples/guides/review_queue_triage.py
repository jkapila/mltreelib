"""Review-queue anomaly triage at fixed reviewer capacity on seismic-bumps.

Run: uv run python examples/guides/review_queue_triage.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mltreelib import AnomalyModel, dataset_path
from mltreelib.data import Dataset

OUT = Path("docs/assets/guides/blog-review-queue.svg")


def _precision_at_k(scores: list[float], labels: list[int], k: int) -> float:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    return sum(labels[i] for i in order) / k


def _recall_at_k(scores: list[float], labels: list[int], k: int) -> float:
    total_pos = sum(labels)
    if total_pos == 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    return sum(labels[i] for i in order) / total_pos


def main() -> None:
    df = pd.read_parquet(dataset_path("seismic-bumps"))
    target = "HighEnergySeismicBump"
    labels = [1 if str(v) == "Yes" else 0 for v in df[target]]
    base_rate = sum(labels) / len(labels)
    print(f"seismic-bumps: rows={len(df)}, positives={sum(labels)} ({base_rate:.2%})")

    # Keep numeric telemetry columns for cross-engine comparison
    num_cols = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]
    ds = Dataset({c: df[c].astype(float).tolist() for c in num_cols}, name="seismic_bumps")

    budgets = [25, 50, 100, 150, 200, 300]
    engines = [("eif", "Extended Isolation Forest"), ("det", "Density Estimation Tree"), ("rct", "Random Cut Tree")]
    results: dict[str, list[float]] = {}

    for kind, label in engines:
        m = AnomalyModel(kind=kind, max_depth=8, min_rows=20, contamination=0.07, seed=42)
        m.fit(ds)
        scores = m.score_samples(ds)
        precs = [_precision_at_k(scores, labels, k) for k in budgets]
        recs = [_recall_at_k(scores, labels, k) for k in budgets]
        results[label] = precs
        print(
            f"  {label:<26}: P@25={precs[0]:.2%}, P@50={precs[1]:.2%}, "
            f"P@100={precs[2]:.2%} (Lift@{100}={precs[2]/base_rate:.2f}x), R@200={recs[4]:.2%}"
        )

    # Print EIF concise summary
    eif = AnomalyModel(kind="eif", max_depth=8, min_rows=20, contamination=0.07, seed=42).fit(ds)
    print("\n" + eif.summary())

    # Plot Precision@k and Recall@k vs reviewer budget
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    palette = ["#0f766e", "#1d4ed8", "#b45309"]
    for (kind, label), color in zip(engines, palette):
        m = AnomalyModel(kind=kind, max_depth=8, min_rows=20, contamination=0.07, seed=42).fit(ds)
        scores = m.score_samples(ds)
        axes[0].plot(budgets, [_precision_at_k(scores, labels, k) * 100 for k in budgets], marker="o", lw=2, color=color, label=label)
        axes[1].plot(budgets, [_recall_at_k(scores, labels, k) * 100 for k in budgets], marker="o", lw=2, color=color, label=label)

    axes[0].axhline(base_rate * 100, color="#64748b", ls="--", lw=1.2, label=f"Random ({base_rate:.1%})")
    axes[0].set_xlabel("Reviewer Budget (Top-k Cases)")
    axes[0].set_ylabel("Precision@k (%)")
    axes[0].set_title("Precision at Fixed Reviewer Budget")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].plot(budgets, [100 * k / len(labels) for k in budgets], color="#64748b", ls="--", lw=1.2, label="Random")
    axes[1].set_xlabel("Reviewer Budget (Top-k Cases)")
    axes[1].set_ylabel("Hazard Recall@k (%)")
    axes[1].set_title("Share of All Hazardous Bumps Caught")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle("seismic-bumps (n=2,584; 6.6% hazardous bumps): Review Queue vs Reviewer Budget", fontsize=11)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
