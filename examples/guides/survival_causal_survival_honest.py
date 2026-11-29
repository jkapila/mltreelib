"""Honest survival partitioning with adaptive and honest sample splitting.

> [!WARNING]
> RESEARCH WORK UNDER CONSIDERATION
> Honest survival partitioning is experimental research.
> Use at your own risk.

This script compares adaptive and honest survival partitioning:
1. Target: prognostic median survival time in each terminal leaf.
2. Honest Sample Splitting (Wager & Athey 2018, Cui et al. 2023):
   - S_tr (Tree Structure set): used to find split cutpoints.
   - S_est (Leaf Estimation set): independent holdout used to fit leaf survival curves.
   This separation can reduce outcome reuse. It does not guarantee unbiasedness.
   If an estimation leaf lacks support, the implementation can fall back to
   structure rows, so estimation is not exclusive in every case.
3. Prediction scale: ``kind="response"`` returns the estimated median survival
   time for a row. No treatment variable enters ``fit``. This script does not
   estimate CATE, RMST treatment effects, or any other causal effect.
"""

from __future__ import annotations

import random

from mltreelib import ModelTree


def generate_survival_data(
    n_samples: int = 400,
    seed: int = 42,
) -> tuple[list[list[float]], list[float], list[float]]:
    """Generate synthetic survival data with two prognostic subgroups.

    Covariates:
      x0: subgroup indicator
      x1: continuous prognostic covariate
    """
    rng = random.Random(seed)
    X = []
    durations = []
    events = []
    for _ in range(n_samples):
        x0 = 1.0 if rng.random() > 0.5 else 0.0
        x1 = rng.uniform(0.0, 10.0)
        X.append([x0, x1])

        # The subgroup changes baseline survival. It is not a treatment effect.
        base_time = (20.0 if x0 == 0.0 else 45.0) + 3.0 * x1

        # Actual duration with exponential noise
        noise = rng.expovariate(1.0 / 10.0)
        actual_time = max(1.0, base_time + noise)

        # Right censoring: independent censor time sampled uniformly from 30 to 100
        censor_time = rng.uniform(30.0, 100.0)
        dur = min(actual_time, censor_time)
        ev = 1.0 if actual_time <= censor_time else 0.0

        durations.append(dur)
        events.append(ev)

    return X, durations, events


def run_honest_survival_experiment():
    print("=" * 80)
    print(" RESEARCH UNDER CONSIDERATION: Honest Survival Partitioning (Spec 19)")
    print("=" * 80)
    print("Setting: prognostic median survival time")
    print("Honest sample splitting: S_tr (50%) for structure, S_est (50%) for estimation")
    print("-" * 80)

    X, durations, events = generate_survival_data(
        n_samples=500, seed=123
    )

    # 1. Fit an Adaptive (Non-Honest) Tree using all data for both splits & leaves
    adaptive_tree = ModelTree(
        max_depth=3,
        min_rows=15,
        gain="pseudo_value",
        honesty=False,
    )
    adaptive_tree.fit(X, (durations, events))

    # 2. Fit an Honest Tree (honesty=True, honesty_fraction=0.5)
    # Splits are chosen on S_tr, leaves re-estimated on S_est
    honest_tree = ModelTree(
        max_depth=3,
        min_rows=15,
        gain="pseudo_value",
        honesty=True,
        honesty_fraction=0.5,
        seed=123,
    )
    honest_tree.fit(X, (durations, events))

    # Predict the survival leaf median. This is not an RMST or treatment-effect estimate.
    test_queries = [
        ([0.0, 5.0], "Subgroup x0=0"),
        ([1.0, 5.0], "Subgroup x0=1"),
    ]

    print("\nModel Inferences on Distinct Subgroups:")
    for x_q, desc in test_queries:
        pred_adapt = adaptive_tree.predict([x_q], kind="response")[0]
        pred_honest = honest_tree.predict([x_q], kind="response")[0]
        print(f"\n  Query: {desc}")
        print(f"    Adaptive Model Tree Response: {pred_adapt:.2f}")
        print(f"    Honest Model Tree Response:   {pred_honest:.2f}")

    print("\n" + "=" * 80)
    print("Conclusion: Honest sample splitting separates partition selection from")
    print("leaf median estimation in this demonstration. It does not establish")
    print("unbiasedness or estimate a causal effect without treatment data.")
    print("=" * 80)


if __name__ == "__main__":
    run_honest_survival_experiment()
