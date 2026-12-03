---
date: "2026-10-28"
updated: "2026-12-03"
version: "0.4.21"
---

# mltreelib

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/mltreelib-logo-dark.svg">
    <img src="assets/mltreelib-logo.svg" alt="mltreelib logo" width="320">
  </picture>
</p>

**Tree-based machine learning with a Rust core.** A data & feature layer that
treats missing data as first-class, an adjustable benchmark generator with known
ground truth, and a tree learner that handles categoricals and missing values
natively — with rpart-faithful printing, SVG diagrams, and LightGBM-style
monotone & interaction constraints.

!!! warning "Early development"
    mltreelib is at an early stage. APIs may change or break between releases.
    For any new feature, please [raise an issue first](https://github.com/jkapila/mltreelib/issues)
    so we can discuss scope before code is written.

- Rust core (`mltreelib-core`), thin Python shell (PyO3)
- Scikit-learn-shaped API — without the scikit-learn dependency
- NA **and NaN** handled end-to-end: missing in → missing out; the library never imputes and trees route missing values with surrogate splits
- 51 TabArena-v0.1 benchmark datasets on board, plus a generator whose knobs
  control how much signal lives in group and hierarchy structure

The canonical suite is documented in the [dataset manifest](benchmarks/datasets.md).
Use it to find each dataset's target, size, license, and OpenML source before
running a benchmark.

!!! tip "Optional agent skill"
    Install the repository skill separately from the Python package:
    `npx skills add jkapila/mltreelib --skill mltreelib`. See the
    [public skill source](https://github.com/jkapila/mltreelib/tree/main/skills/mltreelib).

<p align="center">
  <img src="assets/quickstart_tree_vs_flat.png" alt="ModelTree Piecewise Linear vs CART Step Function" width="96%">
</p>

```mermaid
flowchart TD
    subgraph RustCore["mltreelib-core (Rust Engine)"]
        direction LR
        Frame["Typed Frame & NA Policy"] --> SplitSearch["Greedy Split Search\n(SSE, Gini, Chow Gate, Oblique)"]
        SplitSearch --> LeafFit["Decoupled Leaf Solvers\n(Ridge OLS, Huber, Quantile, GLM)"]
    end
    subgraph PythonShell["mltreelib (Python FFI)"]
        direction LR
        ModelTree["ModelTree API"] & LeafControl["LeafControl"] & Metrics["Metrics & Diagnostic Curves"]
    end
    PythonShell <==>|"PyO3 Zero-Copy / Fast Memory"| RustCore

    classDef rustBox fill:#1e3a5f,stroke:#2b4c7e,stroke-width:2px,color:#ffffff;
    classDef pyBox fill:#0f5132,stroke:#198754,stroke-width:2px,color:#ffffff;
    classDef frameBox fill:#2c3e50,stroke:#34495e,stroke-width:2px,color:#ffffff;

    class Frame,SplitSearch,LeafFit rustBox;
    class ModelTree,LeafControl,Metrics pyBox;
```

```bash
uv sync                                          # venv + Rust extension (maturin)
uv run python examples/quickstart.py             # fit, print, visualize (34.3% RMSE reduction on Concrete)
uv run python examples/guides/real_tree_studies.py wine  # after downloading Wine Quality
```

| I want to… | go to |
|---|---|
| install it | [Installation](installation.md) |
| check the current release | [v0.4.21 release notes](https://github.com/jkapila/mltreelib/releases/tag/v0.4.21) |
| see it work in 30 seconds | [Quickstart](quickstart.md) |
| understand how a feature works | [How it works](guides/index.md) |
| choose a modeling task | [Practical modeling pathways](guides/index.md) |
| solve a real problem | [Real datasets and worked studies](guides/real-data.md) |
| change one part of a model | [Example library](guides/index.md) |
| wrangle data & encodings | [Examples — Data Processing](concepts/data-matrix-and-routing.md) |
| know every knob | [Examples — Model building & predictions](concepts/tree-architecture-and-knobs.md) |
| read the numbers | [Examples — Inspection](guides/model-inspection-and-rules.md) |
| draw the tree | [Visualization](guides/visualization.md) |
| see how it compares | [Overall Elo Arena](benchmarks/elo_overall.md) |
| read technical deep dives & blogs | [Blog & Technical Insights](blog/index.md) |
| look up every parameter | [API reference](reference/model.md) |

---

## Featured Technical Articles

Explore our in-depth architectural and commercial case studies:

1. **[Prescriptive Analytics: Predict-then-Optimize Inventory Replenishment](blog/prescriptive-inventory-replenishment.md)**
   *Supply Chain Optimization*: Predict-then-optimize multi-item replenishment using ModelTree per-leaf quantile curves and dual search optimization under warehouse capacity and working capital caps.
2. **[Customer Segmentation: Which RFM Segments Hold Up, and When Do They Churn?](blog/segregate-first-two-stage-survival-trees.md)**
   *Retention Analytics*: Unsupervised and supervised segments on real retail data, a churn curve per segment, and a stability test.
3. **[Customer Churn Prediction: Who Leaves, and When?](blog/churn-prediction-who-leaves-and-when.md)**
   *Retention Analytics*: One risk tree with a survival curve per leaf against three separate 30/60/90 day classifiers.
4. **[Decision Trees for Credit Scoring](blog/why-credit-scoring-needs-glass-box-trees.md)**
   *Credit Review*: Inspectable rules, training-only scorecard diagnostics, and validation-selected thresholds under illustrative error costs.
5. **[Uplift Modeling with Causal Trees](blog/uplift-modeling-with-causal-trees.md)**
   *Commercial Decision Evaluation*: Honest sample splitting, treatment-effect ranking, policy value, and uncertainty on randomized campaign data.
6. **[Zero-Imputation Predictive Maintenance for Industrial Sensor Feeds](blog/zero-imputation-predictive-maintenance.md)**
   *Industrie 4.0 & Sensor Telemetry*: Native missing-data routing and surrogate splitting under severe asymmetric misclassification costs ($10 vs $500).

!!! tip "Try it right now"
    `uv run python examples/quickstart.py` fits a tree, prints it in rpart
    format and writes an SVG diagram. The end-to-end walkthrough then does the same on
    10,000 real bank customers.

The research program, roadmap and contribution rules live in the repository
(`README.md`, `AGENTS.md`).
