"""Credit Scoring Case Study: the stump is the scorecard, the tree adds readable segments.

Evaluates 150,000 applicants from Give Me Some Credit (OpenML 46929) under a 5:1
error cost (a missed distress costs 5, a false review costs 1). One model family,
the binomial one, is compared with and without a tree:

  * Stump scorecard: ModelTree(max_depth=0, leaf="linear"), one logistic regression
    with missing-value indicator terms (leaf_na_policy="indicator"). No imputation.
  * Trees with probability (mean) leaves, native missing-value routing, plain and
    monotone-constrained.
  * Trees with logistic leaves, one scorecard per segment.
  * LightGBM boosting as the black-box ceiling.

Everything runs over a 20-seed benchmark. scikit-learn is not used anywhere. The
logistic leaf needs conditioned inputs, so the scorecard inputs are clipped at the
training 1st/99th percentiles and standardized; missing values pass through untouched.

Usage (lightgbm is ephemeral, nothing is added to the project):
    uv run --with lightgbm python examples/guides/credit_scoring.py
"""

import os
import shutil
import subprocess
from pathlib import Path

# Ensure Matplotlib writes to /tmp to respect sandboxed environment
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mltreelib import MetricsReport, ModelTree
from mltreelib.data import Dataset, missing_profile, train_val_test_split


def load_credit_data(path: str = "datasets/GiveMeSomeCredit.parquet") -> pd.DataFrame:
    """Load Give Me Some Credit dataset."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"GiveMeSomeCredit parquet file not found at {p}")
    return pd.read_parquet(p)


def scorecard_inputs(X, train_idx):
    """Clip at training 1st/99th percentiles and standardize. NaN passes through."""
    lo = np.nanpercentile(X[train_idx], 1, axis=0)
    hi = np.nanpercentile(X[train_idx], 99, axis=0)
    Z = np.clip(X, lo, hi)
    return (Z - np.nanmean(Z[train_idx], axis=0)) / np.nanstd(Z[train_idx], axis=0)


def evaluate_cost_and_metrics(y_true, y_prob, threshold, cost_fn=5.0, cost_fp=1.0):
    """Compute asymmetric misclassification loss, queue volume, and ranking metrics."""
    y = np.asarray(y_true)
    flag = np.asarray(y_prob) >= threshold
    n = len(y)
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum(~flag & (y == 1)))
    tn = int(np.sum(~flag & (y == 0)))

    rep = MetricsReport("classification", y_true=[int(v) for v in y], proba=[float(v) for v in y_prob])
    return {
        "cost": (cost_fn * fn + cost_fp * fp) / n,
        "queue_rate": (tp + fp) / n * 100.0,
        "recall": tp / max(1, tp + fn) * 100.0,
        "fnr": fn / max(1, fn + tp) * 100.0,
        "fpr": fp / max(1, fp + tn) * 100.0,
        "brier": rep["brier"],
        "auc": rep["auc"],
        "ap": rep["average_precision"],
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def run_credit_study(n_seeds: int = 20, output_dir: str = "docs/assets"):
    """Run full credit scoring study with single-seed diagnostics and 20-seed benchmark."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("GLASS-BOX CREDIT SCORING UNDER ASYMMETRIC LOSS")
    print("=" * 80)

    df = load_credit_data()
    target = "FinancialDistressNextTwoYears"
    features = [c for c in df.columns if c != target]

    y_all = (df[target] == "Yes").astype(int).to_numpy()
    # numpy for fancy indexing; Dataset keeps NaN as missing
    X_all = np.array(Dataset(df.to_dict("list"), target=target, features=features).x, dtype=float)
    n_total = len(df)
    n_pos = sum(y_all)
    prevalence = n_pos / n_total * 100.0

    print(f"Total applicants: {n_total:,} | Distress events: {n_pos:,} ({prevalence:.2f}%)")
    mp = missing_profile(df[features])
    print("Missing values in features:")
    for col, s in mp["per_column"].items():
        if s["n_missing"] > 0:
            print(f"  - {col}: {s['n_missing']:,} missing ({s['pct_missing']:.2f}%)")

    # Domain monotonicity constraints:
    # Utilization (+1), Age (-1), 30-59 DPD (+1), DebtRatio (+1), Income (-1),
    # OpenCreditLines (0), 90 DPD (+1), RealEstate (0), 60-89 DPD (+1), Dependents (0)
    monotone_vec = [1, -1, 1, 1, -1, 0, 1, 0, 1, 0]

    # Split sizes: 100,000 train, 25,000 validation, 25,000 test (seeded shuffle)
    n_val = 25000
    n_test = 25000

    # 1. Single-Seed In-Depth Diagnosis (Seed 42)
    print("\n--- Fitting Glass-Box Decision Tree (Seed 42) ---")
    tr_idx, val_idx, te_idx = train_val_test_split(n_total, val_size=n_val, test_size=n_test, seed=42)

    X_tr0, y_tr0 = X_all[tr_idx].tolist(), y_all[tr_idx].tolist()
    X_val0, y_val0 = X_all[val_idx].tolist(), y_all[val_idx].tolist()
    X_te0, y_te0 = X_all[te_idx].tolist(), y_all[te_idx].tolist()

    tree0 = ModelTree(
        leaf="mean",
        leaf_family="binomial",
        gain="deviance",
        max_depth=3,
        min_rows=100,
        prune="none",
        monotone=monotone_vec,
    )
    tree0.fit(X_tr0, y_tr0, col_names=features)

    # Stump scorecard: a depth-0 ModelTree with a logistic leaf, missing values as indicator terms
    Z0 = scorecard_inputs(X_all, tr_idx)
    stump0 = ModelTree(max_depth=0, leaf="linear", leaf_family="binomial", leaf_na_policy="indicator")
    stump0.fit(Z0[tr_idx].tolist(), y_tr0, col_names=features)
    print("\n--- Stump scorecard (explainable AI: one logistic regression, Seed 42) ---")
    print(stump0.summary())

    rules0 = tree0.extract_rules()
    print(f"\nExtracted Glass-Box Rules ({len(rules0.rules)} terminal leaves):")
    for r in rules0.rules:
        cond_str = " AND ".join(r.conditions)
        print(f"  Leaf {r.leaf_id} (n={r.cover:6d}): IF {cond_str} -> P(Distress) = {r.prediction:.4f}")

    # Generate tree diagram if dot is available
    dot_bin = shutil.which("dot")
    if dot_bin:
        dot_str = tree0.to_dot()
        svg_path = out / "credit_scoring_tree.svg"
        png_path = out / "credit_scoring_tree.png"
        subprocess.run([dot_bin, "-Tsvg", "-o", str(svg_path)], input=dot_str, text=True, check=True)
        subprocess.run([dot_bin, "-Tpng", "-Gdpi=300", "-o", str(png_path)], input=dot_str, text=True, check=True)
        print(f"Saved tree diagram: {svg_path} & {png_path}")

    # Find optimal threshold on validation set
    p_val0 = tree0.predict_proba(X_val0)
    p_te0 = tree0.predict_proba(X_te0)

    threshold_grid = np.linspace(0.01, 0.40, 40)
    costs_grid = []
    queues_grid = []
    for c in threshold_grid:
        m_c = evaluate_cost_and_metrics(y_val0, p_val0, c)
        costs_grid.append(m_c["cost"])
        queues_grid.append(m_c["queue_rate"])

    best_idx = int(np.argmin(costs_grid))
    opt_cutoff = float(threshold_grid[best_idx])
    opt_cost = costs_grid[best_idx]
    opt_queue = queues_grid[best_idx]
    print(f"\nOptimal Validation Cutoff under 5:1 loss: {opt_cutoff:.3f} | Cost: ${opt_cost:.4f} | Queue: {opt_queue:.1f}%")

    # Evaluate on held-out test set
    diag_te = evaluate_cost_and_metrics(y_te0, p_te0, opt_cutoff)
    print(f"Held-Out Test Results (Cutoff={opt_cutoff:.3f}):")
    print(f"  - Expected Cost: ${diag_te['cost']:.4f} / applicant")
    print(f"  - Review Queue: {diag_te['queue_rate']:.1f}% ({diag_te['tp'] + diag_te['fp']:,} applicants)")
    print(f"  - Missed Distress (FN): {diag_te['fn']:,} ({diag_te['fnr']:.1f}% of distress)")
    print(f"  - False Alerts (FP): {diag_te['fp']:,} ({diag_te['fpr']:.1f}% of solvent)")
    print(f"  - AUROC: {diag_te['auc']:.4f} | Average Precision: {diag_te['ap']:.4f} | Brier: {diag_te['brier']:.4f}")

    # Generate Publication Diagnostic Visualizations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Panel A: Asymmetric Cost Curve & Queue Rate vs Threshold
    color_cost = "#991b1b"
    color_q = "#1e3a8a"

    ax1.plot(threshold_grid, costs_grid, color=color_cost, lw=2.5, label="Expected Cost ($ / applicant)")
    ax1.axvline(opt_cutoff, color="black", linestyle="--", lw=1.5, label=f"Optimal Cutoff ({opt_cutoff:.2f})")
    ax1.axvline(0.167, color="gray", linestyle=":", lw=1.2, label="Bayes Cutoff (1/6 ≈ 0.17)")
    ax1.set_xlabel("Review Cutoff Threshold (τ)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Expected Misclassification Cost ($)", fontsize=10, fontweight="bold", color=color_cost)
    ax1.tick_params(axis="y", labelcolor=color_cost)
    ax1.set_title("A: Misclassification Cost & Queue Volume vs Threshold", fontsize=11, fontweight="bold", pad=12)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax1_twin = ax1.twinx()
    ax1_twin.plot(threshold_grid, queues_grid, color=color_q, lw=2.0, linestyle="-.", label="Review Queue Volume (%)")
    ax1_twin.set_ylabel("Manual Review Queue Volume (%)", fontsize=10, fontweight="bold", color=color_q)
    ax1_twin.tick_params(axis="y", labelcolor=color_q)

    # Combine legends
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper center", fontsize=8.5, framealpha=0.9)

    # Panel B: Reliability Curve (Calibration)
    bins = np.linspace(0.0, max(p_te0) + 0.05, 9)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    observed_rates = []
    bin_weights = []
    p_te0_np = np.array(p_te0)
    y_te0_np = np.array(y_te0)

    for i in range(len(bins) - 1):
        mask = (p_te0_np >= bins[i]) & (p_te0_np < bins[i+1])
        if np.sum(mask) > 0:
            observed_rates.append(np.mean(y_te0_np[mask]))
            bin_weights.append(np.sum(mask))
        else:
            observed_rates.append(np.nan)
            bin_weights.append(0)

    ax2.plot([0, 0.65], [0, 0.65], linestyle="--", color="gray", lw=1.5, label="Perfect Calibration")
    valid = ~np.isnan(observed_rates)
    ax2.plot(np.array(bin_centers)[valid], np.array(observed_rates)[valid], marker="s", lw=2.2, color="#0f766e", label="Monotone Tree (d=3)")
    ax2.set_xlabel("Mean Predicted Probability", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Observed Event Rate", fontsize=10, fontweight="bold")
    ax2.set_title("B: Held-Out Probability Calibration Diagnostic", fontsize=11, fontweight="bold", pad=12)
    ax2.set_xlim(0.0, 0.65)
    ax2.set_ylim(0.0, 0.65)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    calib_png = out / "credit_scoring_calibration_queue.png"
    calib_svg = out / "credit_scoring_calibration_queue.svg"
    fig.savefig(calib_png, dpi=300)
    fig.savefig(calib_svg)
    plt.close(fig)
    print(f"Saved diagnostic plots: {calib_png} & {calib_svg}")

    # 2. Multi-Seed Rigorous Benchmark
    print(f"\n--- Running {n_seeds}-Seed Rigorous Benchmark ---")
    cutoff_candidates = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.167, 0.20, 0.25, 0.30, 0.40]
    tree_kw = {"leaf_family": "binomial", "gain": "deviance", "min_rows": 100, "prune": "none"}
    lin_kw = {"leaf": "linear", "leaf_family": "binomial", "gain": "deviance", "min_rows": 1000, "prune": "none",
                  "leaf_na_policy": "indicator"}
    # name -> (kind, builder); "raw" fits on the raw table (NaN routed natively), "z" on scorecard inputs
    specs = {
        "Constant Rate Baseline": None,
        "Stump Scorecard (logistic, depth 0)": ("z", lambda: ModelTree(max_depth=0, **{**lin_kw, "min_rows": 100})),
        "Tree, probability leaves (depth 4)": ("raw", lambda: ModelTree(leaf="mean", max_depth=4, **tree_kw)),
        "Monotone Tree, probability leaves (depth 4)": ("raw", lambda: ModelTree(leaf="mean", max_depth=4, monotone=monotone_vec, **tree_kw)),
        "Tree, logistic leaves (depth 2)": ("z", lambda: ModelTree(max_depth=2, **lin_kw)),
        "Tree, logistic leaves (depth 3)": ("z", lambda: ModelTree(max_depth=3, **lin_kw)),
        "LightGBM GBDT (50 Trees)": None,
    }
    keys = ("cost", "queue_rate", "recall", "brier", "auc", "ap")
    results = {name: {k: [] for k in keys} for name in specs}

    def record(name, y_val, p_val, y_te, p_te):
        best_c = min(cutoff_candidates, key=lambda c: evaluate_cost_and_metrics(y_val, p_val, c)["cost"])
        m = evaluate_cost_and_metrics(y_te, p_te, best_c)
        for k in keys:
            results[name][k].append(m[k])
        return m

    for seed in range(n_seeds):
        tr, val, te = train_val_test_split(n_total, val_size=n_val, test_size=n_test, seed=2000 + seed)
        y_tr, y_val, y_te = y_all[tr], y_all[val], y_all[te]
        Z = scorecard_inputs(X_all, tr)
        line = []

        # Constant rate: nobody is flagged at the Bayes cutoff
        m_base = evaluate_cost_and_metrics(y_te, [float(np.mean(y_tr))] * len(y_te), 0.167)
        for k in keys:
            results["Constant Rate Baseline"][k].append(m_base[k])
        results["Constant Rate Baseline"]["auc"][-1] = 0.5
        results["Constant Rate Baseline"]["ap"][-1] = float(np.mean(y_te))

        for name, spec in specs.items():
            if spec is None:
                continue
            kind, build = spec
            A = X_all if kind == "raw" else Z
            model = build()
            model.fit(A[tr].tolist(), y_tr.tolist(), col_names=features)
            m = record(name, y_val, model.predict_proba(A[val].tolist()), y_te, model.predict_proba(A[te].tolist()))
            line.append(f"{m['cost']:.4f}")

        booster = lgb.train(
            {"objective": "binary", "max_depth": 4, "num_leaves": 15, "num_threads": 1, "verbose": -1, "seed": 42},
            lgb.Dataset(X_all[tr], label=y_tr), num_boost_round=50,
        )
        m = record("LightGBM GBDT (50 Trees)", y_val, booster.predict(X_all[val]), y_te, booster.predict(X_all[te]))
        line.append(f"{m['cost']:.4f}")
        print(f"  Seed {seed+1:2d}/{n_seeds}: cost " + " ".join(line))

    print("\n" + "=" * 80)
    print(f"FINAL {n_seeds}-SEED BENCHMARK SUMMARY (N_TEST = {n_test:,})")
    print("=" * 80)
    print("| Model | Expected cost | Review queue | Recall | Brier | AUROC | Avg precision |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, met in results.items():
        mean = {k: np.mean(met[k]) for k in keys}
        sd = {k: np.std(met[k]) for k in keys}
        print(f"| {name} | ${mean['cost']:.4f} ± ${sd['cost']:.4f} | {mean['queue_rate']:.1f}% ± {sd['queue_rate']:.1f}% "
              f"| {mean['recall']:.1f}% ± {sd['recall']:.1f}% | {mean['brier']:.4f} ± {sd['brier']:.4f} "
              f"| {mean['auc']:.4f} ± {sd['auc']:.4f} | {mean['ap']:.4f} ± {sd['ap']:.4f} |")

    def paired(a, b, label):
        print(f"\nPaired comparison, {label} ({n_seeds} seeds, difference = first minus second):")
        for k, unit in (("cost", "$"), ("auc", "")):
            d = np.array(results[a][k]) - np.array(results[b][k])
            standard_error = np.std(d, ddof=1) / np.sqrt(len(d))
            per_seed = ", ".join(f"{value:+.6f}" for value in d)
            print(f"  - {k}: {unit}{np.mean(d):+.6f} ± {unit}{np.std(d):.6f} SD; "
                  f"SE={unit}{standard_error:.6f}; differences=[{per_seed}]; "
                  f"first lower on {int(np.sum(d < 0))}, tied on {int(np.sum(d == 0))}, higher on {int(np.sum(d > 0))}")

    # 3. Missing-value handling and LightGBM size, same seeds and splits as the benchmark.
    # The data already has missing values (MonthlyIncome, NumberOfDependents), so none are injected.
    # Same depth-3 tree, same scorecard inputs (NaN passes through); only the leaf differs.
    na_variants = {
        "impute_local (fit-time leaf-mean fill)": {"leaf": "linear", "leaf_na_policy": "impute_local"},
        "drop_fallback (default)": {"leaf": "linear", "leaf_na_policy": "drop_fallback"},
        "Native routing only (constant leaf)": {"leaf": "mean"},
    }
    lgb_variants = {"LightGBM, 20 trees": 20, "LightGBM, 200 trees": 200}
    mkeys = ("auc", "logloss", "brier")
    cmp_res = {name: {k: [] for k in mkeys} for name in (*na_variants, *lgb_variants)}

    def record_cmp(name, y_te, p_te):
        s = MetricsReport("classification", y_true=[int(v) for v in y_te], proba=[float(v) for v in p_te]).scalars
        for k in mkeys:
            cmp_res[name][k].append(s[k])

    for seed in range(n_seeds):
        tr, _, te = train_val_test_split(n_total, val_size=n_val, test_size=n_test, seed=2000 + seed)
        Z = scorecard_inputs(X_all, tr)
        for name, kw in na_variants.items():
            m = ModelTree(max_depth=3, leaf_family="binomial", gain="deviance", min_rows=1000, prune="none", **kw)
            m.fit(Z[tr].tolist(), y_all[tr].tolist(), col_names=features)
            record_cmp(name, y_all[te], m.predict_proba(Z[te].tolist()))
        for name, n_trees in lgb_variants.items():
            b = lgb.train({"objective": "binary", "seed": 42, "num_threads": 1, "verbose": -1},
                          lgb.Dataset(X_all[tr], label=y_all[tr]), num_boost_round=n_trees)
            record_cmp(name, y_all[te], b.predict(X_all[te]))

    print("\n" + "=" * 80)
    print(f"MISSING-VALUE HANDLING AND LIGHTGBM SIZE ({n_seeds} seeds, N_TEST = {n_test:,})")
    print("=" * 80)
    print("| Model | AUROC | Log-loss | Brier |")
    print("| :--- | :---: | :---: | :---: |")
    for name, met in cmp_res.items():
        print(f"| {name} | " + " | ".join(f"{np.mean(met[k]):.4f} ± {np.std(met[k]):.4f}" for k in mkeys) + " |")

    stump = "Stump Scorecard (logistic, depth 0)"
    paired("Monotone Tree, probability leaves (depth 4)", "Tree, probability leaves (depth 4)", "monotone vs plain tree")
    paired("Tree, probability leaves (depth 4)", stump, "probability-leaf tree vs stump")
    paired("Tree, logistic leaves (depth 2)", stump, "logistic-leaf tree (depth 2) vs stump")
    paired("Tree, logistic leaves (depth 3)", stump, "logistic-leaf tree (depth 3) vs stump")
    paired("LightGBM GBDT (50 Trees)", "Tree, logistic leaves (depth 3)", "LightGBM vs logistic-leaf tree (depth 3)")


if __name__ == "__main__":
    run_credit_study(n_seeds=20)
