---
date: "2026-10-28"
updated: "2026-11-29"
version: "0.4.16"
---

# Quickstart

Fit a model tree on real tabular data in seconds, inspect its transparent decision paths, and evaluate how piecewise linear leaves can reduce step-function error on one holdout split.

The complete executable script lives at [`examples/quickstart.py`](https://github.com/jkapila/mltreelib/blob/main/examples/quickstart.py):

```bash
uv sync --group dev
uv run python examples/quickstart.py
```

The real-data loader needs `pyarrow`. The first run downloads the registered
Concrete dataset into `~/.cache/mltreelib/datasets/`; later runs reuse that
cache. The dev group also provides `matplotlib` for the comparison figure.
For a minimal install, use `uv pip install -e '.[dataset,plotting]'`.

The script writes Graphviz output. To render the optional SVG, install the
docs extra and the system Graphviz `dot` command, then rerun it:

```bash
uv sync --group docs
uv run python examples/quickstart.py
```

---

## 1. How Linear Leaves Change a Tree's Predictions

Standard decision trees (CART) predict a constant mean in each leaf node. On some continuous tabular surfaces, this creates staircase predictions. A linear leaf can fit a local slope inside each terminal region, but predictions can still jump across tree splits.

`ModelTree(leaf="linear")` decouples the tree partition search from leaf estimation. The tree discovers split thresholds while terminal leaves fit regularized linear ridge regressions. The comparison below tests this behavior on one fixed holdout split.

The diagram is schematic. Its thresholds, coefficients, and leaf numbers illustrate the model shape. They are not the fitted values from this quickstart run.

```mermaid
flowchart LR
    A["Raw Feature Vector\n[Cement, Water, Age, ...]"] --> B{"Age <= 14 days?"}
    B -- "Yes (Early Hydration)" --> C{"Cement <= 350 kg/m³?"}
    B -- "No (Matured Matrix)" --> D{"Cement <= 350 kg/m³?"}
    C --> E["Leaf 8: Local Ridge Linear\ny = 0.05*Cement - 0.12*Water + ..."]
    D --> F["Leaf 13: Local Ridge Linear\ny = 0.11*Cement - 0.04*Water + ..."]
    E --> G["Continuous Prediction (MPa)"]
    F --> G

    classDef inputBox fill:#1e293b,stroke:#475569,stroke-width:2px,color:#ffffff;
    classDef splitBox fill:#b45309,stroke:#d97706,stroke-width:2px,color:#ffffff;
    classDef leafBox fill:#065f46,stroke:#059669,stroke-width:2px,color:#ffffff;
    classDef outBox fill:#1e3a5f,stroke:#2563eb,stroke-width:2px,color:#ffffff;

    class A inputBox;
    class B,C,D splitBox;
    class E,F leafBox;
    class G outBox;
```

---

## 2. Fit and Evaluate on Real Benchmark Data

We evaluate on the industrial benchmark **Concrete Compressive Strength** (Yeh 1998[^1]; 1,030 mixtures, 8 continuous ingredients).

!!! tip "Why Decouple Tree Search from Leaf Estimation?"
    Evaluating multivariate linear models at every candidate split threshold incurs massive combinatorial overhead. `ModelTree` uses fast variance or structural break heuristics to discover partition boundaries, then solves the closed-form regularized ridge system once per terminal leaf node.

??? info "Dataset Provenance: Concrete Compressive Strength"
    Collected by Prof. I-Cheng Yeh (1998) at Chung-Hua University[^1]. Features 1,030 lab mixtures quantifying how 7 cementitious ingredient ratios (cement, slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate) and curing age interact nonlinearly to determine compressive yield stress (MPa).

This example loads the concrete strength dataset into a `Dataset`, splits it into an 80% training set and a 20% holdout set in row order, and fits both trees at depth 3. The script and snippets use these same settings.

=== "ModelTree (Linear Ridge)"

    <!-- run -->
    ```python
    from mltreelib import MetricsReport, ModelTree
    from mltreelib.data import Dataset

    # 1. Load benchmark dataset (1,030 mixtures, 8 features)
    ds = Dataset.load(
        "concrete_compressive_strength", target="ConcreteCompressiveStrength"
    )

    # 80/20 split with no shuffling: first 80% of rows train, last 20% test
    train, test = ds.split(test_size=0.2, time=True)

    # Fit mltreelib ModelTree (piecewise linear ridge leaves, depth=3)
    model_tree = ModelTree(leaf="linear", max_depth=3, min_rows=20, l2=1e-3)
    model_tree.fit(train)
    pred_mt = model_tree.predict(test)

    # Measure holdout metrics
    rep = MetricsReport("regression", y_true=test.y, y_pred=pred_mt)
    print(f"ModelTree (Linear): RMSE = {rep['rmse']:.2f} MPa, R2 = {rep['r2']:.3f}, MAE = {rep['mae']:.2f} MPa")
    print(f"ModelTree (Linear) leaves: {model_tree.n_leaves()}")
    ```

    <!-- output -->
    ```text
    ModelTree (Linear): RMSE = 7.28 MPa, R2 = 0.813, MAE = 5.07 MPa
    ModelTree (Linear) leaves: 8
    ```

=== "ModelTree(leaf='mean') Baseline"

    <!-- run -->
    ```python
    from mltreelib import MetricsReport, ModelTree
    from mltreelib.data import Dataset

    ds = Dataset.load(
        "concrete_compressive_strength", target="ConcreteCompressiveStrength"
    )
    train, test = ds.split(test_size=0.2, time=True)

    # Fit piecewise-constant CART decision tree (leaf="mean", depth=3)
    cart = ModelTree(leaf="mean", max_depth=3, min_rows=20)
    cart.fit(train)
    pred_cart = cart.predict(test)

    rep = MetricsReport("regression", y_true=test.y, y_pred=pred_cart)
    print(f"ModelTree (Mean)  : RMSE = {rep['rmse']:.2f} MPa, R2 = {rep['r2']:.3f}, MAE = {rep['mae']:.2f} MPa")
    ```

    <!-- output -->
    ```text
    ModelTree (Mean)  : RMSE = 11.09 MPa, R2 = 0.566, MAE = 8.47 MPa
    ```

**What to read in the output:** on the same 824-row train and 206-row test split at depth 3, linear ridge leaves reduce test RMSE and MAE compared with constant-mean leaves.

---

## 3. Empirical Results & Performance Comparison

The two tabs above print the holdout metrics for the same 824-row train and 206-row test split. The linear tree has 8 leaves at depth 3. This keeps the first working fit compact while showing how local leaves change the predictions.

| Model | Leaf Formulation | Depth | Test RMSE (MPa) | Test $R^2$ | Test MAE (MPa) |
|---|---|:---:|:---:|:---:|:---:|
| **`ModelTree(leaf="mean")`** | Constant Mean | 3 | 11.09 | 0.566 | 8.47 |
| **`mltreelib` ModelTree (Linear)** | Regularized Linear Ridge | 3 | **7.28** | **0.813** | **5.07** |

With identical tree settings (depth 3), `ModelTree` with linear leaves achieves a **34.3% RMSE reduction** over constant-leaf CART baselines in this holdout run. This is an observed model comparison, not a claim about the physical response law.

![Quickstart ModelTree vs CART Step Function](assets/quickstart_tree_vs_flat.png)

- **Left Panel (Parity Plot)**: Predictions from `ModelTree(leaf="linear")` cluster tightly along the 1:1 diagonal, whereas constant-mean trees are constrained to horizontal bands corresponding to leaf averages.
- **Right Panel (Response Profile)**: Holding the other features at their training medians, this profile shows how the two fitted models respond as Cement changes. It does not establish a physical law.

---

## 4. Transparent Tree Structure & Inspection

`ModelTree` prints in `rpart`-compatible notation with exact node numbering, split criteria, sample support, deviance, and fitted constants. The fitted linear-leaf tree from section 2 prints as:

<!-- run -->
```python
print(model_tree)
```

<!-- output -->
```text
n= 824 

node), split, n, deviance, yval
      * denotes terminal node

 1) root 824 228333.917 35.46173  
   2) Age <= 14 263 38269.292 22.98684  
     4) Cement <= 350 190 14043.474 18.46968  
       8) Age <= 7 143 6493.479 15.44493 *
       9) Age > 7 47 2261.042 27.67263 *
     5) Cement > 350 73 10258.391 34.74381  
      10) Water <= 178 48 5059.180 39.25437 *
      11) Water > 178 25 2347.636 26.08354 *
   3) Age > 14 561 129948.081 41.31003  
     6) Cement <= 350 430 68793.496 36.74539  
      12) Cement <= 164.6 101 8521.781 26.09900 *
      13) Cement > 164.6 329 45309.403 40.01374 *
     7) Cement > 350 131 22786.202 56.29321  
      14) Water <= 181.1 76 6496.752 63.46522 *
      15) Water > 181.1 55 6978.299 46.38280 *
```

Export directly to Graphviz DOT for vector diagrams:

```python
dot_code = model_tree.to_dot()
```

![Fitted Quickstart ModelTree Topology](assets/quickstart_tree.svg)

---

## Next Steps

- Explore the **[Practical Modeling Pathways](guides/index.md)** for end-to-end classification, survival, and uplift workflows.
- Study **[Dynamic Leaf Retraining](concepts/hierarchical-retrain.md)** for fast warm-start leaf adaptation.
- Review **[Distributional Leaves](concepts/distributional-leaves.md)** for Tobit, Tweedie, and Gamma modeling.
- Inspect the **[API Reference](reference/model.md)** for all parameters and methods.

---

## References

[^1]: Yeh, I-C. (1998). "Modeling of strength of high-performance concrete using artificial neural networks." *Cement and Concrete Research*, 28(12), 1797-1808.
[^2]: Quinlan, J. R. (1992). "Learning with continuous classes." *5th Australian Joint Conference on Artificial Intelligence*, 343-348.
[^3]: Chow, G. C. (1960). "Tests of equality between sets of coefficients in two linear regressions." *Econometrica*, 28(3), 591-605.
