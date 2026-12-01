"""Replay constrained replenishment on real UCI Online Retail sales.

Usage: RAYON_NUM_THREADS=1 uv run --with openpyxl python scripts/prescriptive_replenishment.py
Downloads a checksum-pinned UCI archive to the temporary cache on first use.
Prices are observed. Costs, space weights, and resource caps are assumptions.
Recorded sales do not identify unconstrained demand or a deployable stock policy.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from mltreelib import ModelTree

SOURCE = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
CUTOFF = pd.Timestamp("2011-11-11")
END = pd.Timestamp("2011-12-08")
POLICIES = ("Mean + scale", "Fractile + scale", "Dual + repair")
COLORS = ("#78909c", "#f4511e", "#00897b")


def load_sales(archive: Path) -> pd.DataFrame:
    """Check the official archive and read positive UK merchandise sales."""
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != SHA256:
            raise ValueError("UCI Online Retail download checksum mismatch")
        archive.write_bytes(payload)
    payload = archive.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("UCI Online Retail archive checksum mismatch")
    archive.with_suffix(".provenance.json").write_text(json.dumps({
        "source": SOURCE, "sha256": SHA256, "license": "CC BY 4.0",
        "citation": "Chen, D. (2015). Online Retail. UCI. doi:10.24432/C5BW33",
    }, indent=2) + "\n")
    with zipfile.ZipFile(io.BytesIO(payload)) as source:
        frame = pd.read_excel(source.open("Online Retail.xlsx"), engine="openpyxl")
    frame["StockCode"] = frame["StockCode"].astype(str)
    keep = (
        (frame["Country"] == "United Kingdom")
        & (frame["Quantity"] > 0) & (frame["UnitPrice"] > 0)
        & ~frame["InvoiceNo"].astype(str).str.upper().str.startswith("C")
        & frame["StockCode"].str.fullmatch(r"\d{5}[A-Z]?")
    )
    sales = frame.loc[keep].copy()
    sales["day"] = sales["InvoiceDate"].dt.normalize()
    return sales.loc[sales["day"] <= END]


def prepare_panel(sales: pd.DataFrame, n_skus: int = 12):
    """Choose merchandise and prices using only dates before the holdout."""
    train = sales.loc[sales["day"] < CUTOFF]
    ranking = train.groupby("StockCode")["Quantity"].sum().sort_values(
        ascending=False, kind="stable"
    )
    skus = list(ranking.head(n_skus).index)
    if len(skus) != n_skus:
        raise ValueError(f"Need {n_skus} training SKUs, found {len(skus)}")
    days = pd.date_range("2010-12-01", END, freq="D")
    selected = sales.loc[sales["StockCode"].isin(skus)]
    daily = selected.groupby(["day", "StockCode"])["Quantity"].sum().unstack()
    # An absent invoice group means zero recorded positive sales, not missing demand.
    quantities = daily.reindex(index=days, columns=skus).fillna(0).to_numpy(float)
    prices = train.groupby("StockCode")["UnitPrice"].median().reindex(skus).to_numpy(float)
    descriptions = train.groupby("StockCode")["Description"].first().reindex(skus).tolist()
    features = [[float(d.day_of_week), float(d.month), float(d.day)] for d in days]
    split = int((days < CUTOFF).sum())
    return days, skus, descriptions, quantities, prices, features, split


def feasible_orders(orders, volumes, costs, volume_cap, budget_cap):
    """Uniformly repair a continuous allocation to respect both resource caps."""
    q = np.maximum(0.0, np.asarray(orders, dtype=float))
    factors = [1.0]
    for resource, cap in ((volumes, volume_cap), (costs, budget_cap)):
        total = float(np.dot(resource, q))
        if total > 0:
            factors.append(max(0.0, cap) / total)
    return q * min(factors)


def solve_joint_dual(s_vec, h_vec, vol_vec, cost_vec, V_max, B_max, models, x_test_t):
    """Search dual prices, then repair the approximate empirical allocation.

    Leaf quantiles are approximate and discontinuous. Feasibility is checked,
    but coordinate search does not certify a global optimum.
    """
    def allocation(lam, mu):
        q = np.zeros(len(models))
        for k, model in enumerate(models):
            numerator = s_vec[k] - lam * vol_vec[k] - mu * cost_vec[k]
            if numerator > 0:
                tau = min(0.999, numerator / (s_vec[k] + h_vec[k]))
                q[k] = max(0.0, model.quantile(x_test_t, tau)[0])
        return q

    q = allocation(0, 0)
    if np.dot(vol_vec, q) <= V_max and np.dot(cost_vec, q) <= B_max:
        return q, 0.0, 0.0
    lam = mu = 0.0
    for _ in range(8):
        lo, hi = 0.0, float(np.max(s_vec / vol_vec))
        for _ in range(24):
            mid = (lo + hi) / 2
            if np.dot(vol_vec, allocation(mid, mu)) > V_max:
                lo = mid
            else:
                hi = mid
        lam = hi
        lo, hi = 0.0, float(np.max(s_vec / cost_vec))
        for _ in range(24):
            mid = (lo + hi) / 2
            if np.dot(cost_vec, allocation(lam, mid)) > B_max:
                lo = mid
            else:
                hi = mid
        mu = hi
    q = feasible_orders(allocation(lam, mu), vol_vec, cost_vec, V_max, B_max)
    return q, lam, mu


def run_replay(archive: Path, output_dir: Path, n_skus: int = 12):
    sales = load_sales(archive)
    days, skus, descriptions, actual, prices, features, split = prepare_panel(sales, n_skus)
    costs = 0.60 * prices
    shortage = prices - costs
    overage = 0.05 * prices
    volumes = 1.0 + 0.25 * (np.arange(n_skus) % 4)
    train_mean = actual[:split].mean(axis=0)
    volume_cap = 0.85 * float(np.dot(volumes, train_mean))
    budget_cap = 0.75 * float(np.dot(costs, train_mean))
    models = []
    for k in range(n_skus):
        model = ModelTree(leaf="mean", max_depth=3, min_rows=20, prune="none", seed=42)
        model.fit(features[:split], actual[:split, k].tolist(),
                  col_names=["day_of_week", "month", "day_of_month"])
        models.append(model)
    observed = actual[split:]
    forecasts = np.zeros_like(observed)
    low = np.zeros_like(observed)
    high = np.zeros_like(observed)
    allocations = {name: np.zeros_like(observed) for name in POLICIES}
    for t, row in enumerate(features[split:]):
        x = [row]
        mean = np.array([max(0, m.predict(x)[0]) for m in models])
        fractile = np.array([
            max(0, m.quantile(x, float(s / (s + h)))[0])
            for m, s, h in zip(models, shortage, overage)
        ])
        forecasts[t] = mean
        low[t] = [max(0, m.quantile(x, 0.05)[0]) for m in models]
        high[t] = [max(0, m.quantile(x, 0.95)[0]) for m in models]
        allocations[POLICIES[0]][t] = feasible_orders(mean, volumes, costs, volume_cap, budget_cap)
        allocations[POLICIES[1]][t] = feasible_orders(fractile, volumes, costs, volume_cap, budget_cap)
        allocations[POLICIES[2]][t], _, _ = solve_joint_dual(
            shortage, overage, volumes, costs, volume_cap, budget_cap, models, x
        )
    results = {}
    for name, orders in allocations.items():
        used_volume = orders @ volumes
        used_budget = orders @ costs
        assert np.all(used_volume <= volume_cap + 1e-8), name
        assert np.all(used_budget <= budget_cap + 1e-8), name
        fulfilled = np.minimum(orders, observed)
        penalty = float(np.sum(overage * np.maximum(orders-observed, 0)
                               + shortage * np.maximum(observed-orders, 0)))
        results[name] = {
            "penalty_gbp": round(penalty, 2),
            "unit_fill_pct": round(100*float(fulfilled.sum()/observed.sum()), 2),
            "value_fill_pct": round(100*float((fulfilled*prices).sum()/(observed*prices).sum()), 2),
            "max_volume_pct": round(100*float(used_volume.max()/volume_cap), 2),
            "max_budget_pct": round(100*float(used_budget.max()/budget_cap), 2),
        }
    summary = {
        "source_sha256": SHA256, "training_days": split, "holdout_days": len(observed),
        "training_end": str(days[split-1].date()), "holdout_start": str(days[split].date()),
        "holdout_end": str(days[-1].date()), "skus": skus,
        "holdout_recorded_units": int(observed.sum()),
        "daily_space_cap": round(volume_cap, 3), "daily_budget_gbp": round(budget_cap, 3),
        "results": results,
    }
    print(json.dumps(summary, indent=2))
    print("Assumed cost/space/caps; single-period recorded-sales replay; no observed profit or demand claim.")
    render_figures(output_dir, days[split:], skus, descriptions, observed, forecasts,
                   low, high, allocations, results)
    return summary


def render_figures(output_dir, dates, skus, descriptions, observed, forecasts, low, high, allocations, results):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "online-retail-replay"})
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output_dir / name, metadata={"Date": None})
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for k, ax in enumerate(axes.flat):
        ax.fill_between(dates, low[:, k], high[:, k], color=COLORS[2], alpha=.15,
                        label="Training-leaf 5–95% sales quantiles")
        ax.plot(dates, observed[:, k], color="#263238", marker=".", label="Recorded held-out sales")
        ax.plot(dates, forecasts[:, k], color=COLORS[2], ls="--", label="Mean forecast")
        ax.set_title(f"{skus[k]}: {str(descriptions[k])[:32]}", fontsize=10)
        ax.set_ylabel("Recorded units / day")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("UCI Online Retail: first four training-selected products, 28 held-out days")
    save(fig, "replenishment_prediction_intervals.svg")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    positions = np.arange(len(skus))
    for i, (name, orders) in enumerate(allocations.items()):
        ax.bar(positions+(i-1)*.25, orders.mean(axis=0), width=.25, color=COLORS[i], label=name)
    ax.set_xticks(positions, skus, rotation=45)
    ax.set_ylabel("Mean proposed units / day")
    ax.set_title("Same sales models and caps; allocation differs by decision rule")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    save(fig, "replenishment_allocation_shift.svg")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for i, metric in enumerate(("penalty_gbp", "unit_fill_pct", "value_fill_pct")):
        vals = [results[name][metric] for name in POLICIES]
        axes[i].bar(POLICIES, vals, color=COLORS)
        axes[i].tick_params(axis="x", rotation=25)
        axes[i].set_title({"penalty_gbp":"Assumption-based penalty (GBP)", "unit_fill_pct":"Recorded-unit fill (%)", "value_fill_pct":"Training-price-weighted fill (%)"}[metric])
        for j, v in enumerate(vals):
            axes[i].text(j, v, f"{v:,.2f}", ha="center", va="bottom", fontsize=9)
        axes[i].set_ylim(0, max(vals)*1.18)
        axes[i].grid(axis="y", alpha=.2)
    fig.suptitle("One chronological replay; these are not deployed business savings")
    save(fig, "replenishment_financial_comparison.svg")


def update_blog_results(summary, path):
    """Replace only the explicitly generated result block in the existing post."""
    start = "<!-- replenishment-results:start -->"
    end = "<!-- replenishment-results:end -->"
    text = path.read_text()
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError("Inventory post needs exactly one result block")
    before, remaining = text.split(start)
    _, after = remaining.split(end)
    lines = [
        (f"Training: **{summary['training_days']} days**, ending **{summary['training_end']}**. "
        f"Evaluation: **{summary['holdout_days']} days**, **{summary['holdout_start']}** to "
        f"**{summary['holdout_end']}**, with **{summary['holdout_recorded_units']:,} recorded units**."),
        "", (f"Daily assumed caps: **{summary['daily_space_cap']:,.3f} normalized space units** "
        f"and **£{summary['daily_budget_gbp']:,.3f} procurement budget**."), "",
        "| Policy | Assumed penalty (£) | Unit fill | Price-weighted fill | Peak space use | Peak budget use |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary["results"].items():
        lines.append(f"| {name} | {row['penalty_gbp']:,.2f} | {row['unit_fill_pct']:.2f}% | "
                     f"{row['value_fill_pct']:.2f}% | {row['max_volume_pct']:.2f}% | "
                     f"{row['max_budget_pct']:.2f}% |")
    lines += ["", "Training-selected stock codes: " + ", ".join(summary["skus"]) + "."]
    path.write_text(before + start + "\n" + "\n".join(lines) + "\n" + end + after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(tempfile.gettempdir()) / "online-retail.zip")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs/assets")
    parser.add_argument("--update-docs", action="store_true", help="Refresh the post's generated result table")
    args = parser.parse_args()
    summary = run_replay(args.archive, args.output_dir)
    if args.update_docs:
        update_blog_results(summary, Path(__file__).resolve().parents[1] / "docs/blog/prescriptive-inventory-replenishment.md")


if __name__ == "__main__":
    main()
