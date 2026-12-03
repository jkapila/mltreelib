---
title: "Model Inspection, Path Rules & Explainable Stumps"
description: "White-box auditing and model transparency in mltreelib: Graphviz DOT tree exports, IF-THEN path-rule extraction, explainable stumps with retrained leaves, and k-NN local smoothing."
keywords:
  - decision tree inspection
  - path rules
  - explainable stumps
  - tree to dot graphviz
  - k-NN leaf smoothing
---

# Model Inspection, Path Rules & Explainable Stumps

In regulated lending, healthcare, and safety-critical engineering, stakeholders often need inspectable model behavior. This guide shows how to trace decision paths, boundary conditions, and local predictions. Inspection does not by itself prove regulatory compliance or causal explanations.

`mltreelib` provides a **white-box inspection surface**:
- **Graphviz DOT Serialization**: Visualizes full tree topologies with split labels, sample counts, node deviance and leaf means. Leaf equations are not in the export; read them from `tree.leaves()`.
- **Path Rule Extraction**: Converts each root-to-leaf path into a flat IF-THEN rule (plain path rules, not Quinlan or Cubist rule models).
- **Explainable Decision Stumps**: Fits depth-1 or depth-2 trees with locally retrained leaves.
- **k-Nearest Neighbor (k-NN) Leaf Adjustments**: Adds local neighbor adjustment to tree predictions.

```mermaid
flowchart LR
    A["Fitted ModelTree Object"] --> B["Inspection & Export Surface"]

    B --> C["Graphviz DOT Export\ntree.to_dot()"]
    B --> D["Path Rule Extraction\ntree.extract_rules()"]
    B --> E["Explainable Stumps\nSingle Split + High-Capacity Leaf"]
    B --> F["Local k-NN Adjustments\ntree.predict_adjusted(X)"]

    C --> G["Auditable SVG Diagram\nNode Thresholds, n, deviance, leaf mean"]
    D --> H["Inspectable IF-THEN paths\nwith representative predictions"]
    E --> I["Inspectable split and leaf behavior"]
    F --> J["Neighbor-adjusted predictions\nfor local comparison"]

    classDef blueBox fill:#1e3a8a,stroke:#3b82f6,stroke-width:2px,color:#ffffff;
    classDef greenBox fill:#14532d,stroke:#22c55e,stroke-width:2px,color:#ffffff;
    classDef grayBox fill:#334155,stroke:#64748b,stroke-width:2px,color:#ffffff;

    class A,B grayBox;
    class C,D,E,F blueBox;
    class G,H,I,J greenBox;
```

![Auditable Graphviz Decision Tree Export](../assets/guides/real-concrete-tree.svg)

---

## 1. Graphviz DOT Export and Rule Extraction

The DOT export labels each split (`Cement <= 341.9`), and each node with `n`, the deviance `dev` (internal nodes) or the leaf mean `yval`. Categorical splits print the integer codes of the level set (`col in {0,2}`), not the level names; map codes back with your own encoding. Rendering is left to Graphviz.

<!-- run -->
```python
import numpy as np
import tempfile
from pathlib import Path
from mltreelib import ModelTree

# 1. Generate seeded synthetic concrete-like inputs for inspection
rng = np.random.default_rng(2026)
n_batches = 600

cement = rng.uniform(200.0, 500.0, n_batches)
water = rng.uniform(140.0, 220.0, n_batches)
age = rng.choice([7, 14, 28, 90], size=n_batches)

# Known linear response plus noise, not measured industrial outcomes
y = 0.08 * cement - 0.15 * water + 0.35 * age + rng.normal(0, 3.0, n_batches)

X = np.column_stack([cement, water, age])
feature_names = ["Cement", "Water", "Age"]

# 2. Fit white-box ModelTree with linear leaves
tree = ModelTree(leaf="linear", max_depth=2, min_rows=40)
tree.fit(X, y.tolist(), col_names=feature_names)

# 3. Export Graphviz DOT format for visual auditing
dot_str = tree.to_dot()
dot_path = Path(tempfile.mkdtemp()) / "concrete_tree.dot"
dot_path.write_text(dot_str)
print("Exported Graphviz DOT string (length:", len(dot_str), "chars)")

# 4. Extract IF-THEN path rules.
# Each rule carries its leaf model: ruleset.predict(X) matches tree.predict(X).
# For linear leaves, r.prediction is only the leaf's mean response; use
# leaves() to inspect the local equation.
ruleset = tree.extract_rules(X.tolist(), y.tolist(), simplify="none")
print(f"\nExtracted {len(ruleset.rules)} Global Decision Rules:")
for r in ruleset.rules:
    conditions_str = " AND ".join(r.conditions)
    print(f"  RULE #{r.id} (Cover: {r.cover} samples):")
    print(f"    IF {conditions_str}")
    print(f"    THEN Leaf #{r.leaf_id} representative prediction = {r.prediction:.2f}")

leaf = tree.leaves()[0]
equation = " + ".join(
    [f"({coef:.4f} * {name})" for name, coef in zip(leaf["cols"], leaf["coef"])]
)
print(f"\nLeaf #{leaf['id']} local linear model: {leaf['intercept']:.4f} + {equation}")
leaf_rows = [i for i, leaf_id in enumerate(tree.apply(X)) if leaf_id == leaf["id"]][:2]
print("Local predictions:", [round(v, 2) for v in tree.predict(X[leaf_rows])])
```

<!-- output -->
```text
Exported Graphviz DOT string (length: 817 chars)

Extracted 4 Global Decision Rules:
  RULE #1 (Cover: 62 samples):
    IF Cement > 369.0130 AND Age > 28.0000
    THEN Leaf #3 representative prediction = 39.23
  RULE #2 (Cover: 202 samples):
    IF Cement <= 341.9010 AND Age <= 28.0000
    THEN Leaf #0 representative prediction = 0.09
  RULE #3 (Cover: 93 samples):
    IF Cement <= 369.0130 AND Age > 28.0000
    THEN Leaf #2 representative prediction = 26.86
  RULE #4 (Cover: 243 samples):
    IF Cement > 341.9010 AND Age <= 28.0000
    THEN Leaf #1 representative prediction = 11.64

Leaf #0 local linear model: -3.4344 + (0.0869 * Cement) + (-0.1423 * Water) + (0.3407 * Age)
Local predictions: [5.2, 3.82]
```

These are plain path rules (one per leaf, conditions along the path), not Quinlan or Cubist rule models. Each rule carries its leaf model, so `ruleset.predict()` reproduces
`tree.predict()`; `r.prediction` is the leaf's mean response. For a linear leaf, the fitted
local equation lives in `tree.leaves()` as `intercept`, `cols`, and `coef`.
Pass `x` and `y` to `extract_rules` to get statistics from data: cover, and for
regression the rule's `mae` and `rmse`, for classification `errors` and a pessimistic
`confidence`. Without data, only cover is reported and the other statistics are `None`
(printed `n/a`). Use `simplify="none"` for exactly one rule per leaf; the default
`"pessimistic"` drops preconditions when data is given, so rules may overlap or lose exactness. Use `"none"` whenever the rules must match `predict` exactly. These are empirical
scores, not calibrated prediction intervals.

For survival leaves, rule text shows the Kaplan-Meier `median_time`, or `not reached` when the curve stays above 0.5.
The survival default is a cover-weighted fallback value, not a pooled Kaplan-Meier median.
These labels do not change `ruleset.predict()` or `r.prediction`.

### Production Deployment Checklist
1. **Inputs Contract**: Record exact column names, data types, and unit scales.
2. **Missing Fallbacks**: Verify whether missing values route left or right at each decision node.
3. **Leaf Support**: Confirm that no terminal leaf partition has fewer samples than the statistical degrees of freedom ($N \ge P + 1$).
4. **Boundary Verification**: Test edge cases directly on threshold boundaries ($\le$ vs $>$).

**Next:** section 2 fits a single split with retrained linear leaves on the same data, reusing `X`, `y` and the feature names from section 1.

---

## 2. Explainable Stumps with Dynamic Leaf Retraining

Can a single split (a depth-1 decision stump) deliver competitive accuracy when paired with high-capacity leaves?

The seeded example below fits a stump and a depth-2 tree on the first 400 rows and compares held-out MAE on the last 200. The linked figures show separate stump comparisons, not this fixture.

![Explainable Decision Stumps with Leaf Retraining](../assets/stump_leaf_retrain.png)

![Stump Distributional Leaves Comparison](../assets/stump_distributional_leaves.png)

<!-- run -->
```python
# Depth-1 explainable stump with OLS linear leaves
stump = ModelTree(
    leaf="linear",
    max_depth=1,      # Single split partition
    min_rows=50,
)
stump.fit(X, y.tolist(), col_names=feature_names)

split = stump.splits()[0]
print(f"Global Regime Partition: Feature '{split['col']}' at threshold {split['threshold']:.2f}")

# Held-out comparison: stump vs the depth-2 tree, same settings otherwise
yl = np.asarray(y)
cmp = {}
for name, depth in [("stump (depth 1)", 1), ("tree (depth 2)", 2)]:
    m = ModelTree(leaf="linear", max_depth=depth, min_rows=50)
    m.fit(X[:400], yl[:400].tolist(), col_names=feature_names)
    cmp[name] = float(np.mean(np.abs(np.asarray(m.predict(X[400:])) - yl[400:])))
    print(f"{name}: held-out MAE = {cmp[name]:.3f}")
```

<!-- output -->
```text
Global Regime Partition: Feature 'Age' at threshold 28.00
stump (depth 1): held-out MAE = 2.222
tree (depth 2): held-out MAE = 2.261
```

On this synthetic fixture the response is linear in the inputs, so the stump with linear leaves is as accurate as the deeper tree (the 0.04 MAE gap is within noise for one split). That is a property of the fixture, not a general result.

**Next:** section 3 goes back to the full depth-2 `tree` from section 1, not the stump, because the k-NN smoothing runs on that fitted tree.

---

## 3. k-NN Neighbor Adjustment of Predictions

When moving across split boundaries, predictions from pure decision trees can exhibit sharp discontinuities. `mltreelib` implements a Cubist-style **sample neighbor adjustment** via `tree.predict_adjusted(X, neighbors=5)` (`neighbors` is the k; default 5). Only the adjustment is Cubist-style; the rules above are not Cubist rules:

<!-- run -->
```python
# Predict with Cubist-style k-NN sample neighbor smoothing
y_smooth_pred = tree.predict_adjusted(X[:5])
print("Smoothed k-NN Neighbor Adjusted Predictions:", [round(v, 2) for v in y_smooth_pred])
```

<!-- output -->
```text
Smoothed k-NN Neighbor Adjusted Predictions: [19.74, 3.83, 10.12, 6.66, 0.11]
```

!!! tip "Related Reference Guides"
    - [Dynamic Leaf Retraining & Stumps](../concepts/hierarchical-retrain.md).
    - [Model Review Checklist](serving-contract.md) for enterprise deployment.
