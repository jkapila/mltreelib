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

The DOT export labels each split (`Cement <= 341.9`), and each node with `n`, the deviance `dev` (internal nodes) or the leaf mean `yval`. Categorical splits print level names (`col in {red,blue}`); a name with a comma, quote or bracket is quoted. Integer and boolean categories keep their own value. Rendering is left to Graphviz.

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

## 4. Rule Baselines, Surrogate Rules and the Rule Ladder

Three tools answer "how many rules does this problem need, and can I trust them?".

- `RuleModel(kind="zeror")` predicts the majority class (or the mean) with one rule. It is the floor every rule report is compared with.
- `RuleModel(kind="oner")` (Holte 1993) keeps the single best feature. Numeric values are cut into buckets whose majority class has at least `min_bucket=6` rows, adjacent buckets with the same class merge, and **missing values form their own bucket** (never imputed). The regression variant (mean per bucket, buckets of at least `max(min_bucket, n // 10)` rows) is an extension, not part of Holte's method. `"zeror"` and `"oner"` cannot be saved yet.
- `explain_rules(model, X)` grows a tree on any fitted model's own predictions and reports **fidelity**: the share of rows where the rules agree with the model (classification), or the R-squared of the rules against the model's predictions (regression). It needs only `model.predict`, so it also works for non-tree models such as `AnomalyModel`.
- `rule_ladder(X, y)` fits ZeroR, OneR, trees of depth 1 to 3 and the C5.0-style pessimistic rules on one seeded, stratified split. Scores are on the held-out rows. `fidelity` compares the rules with the tree they came from.

Data is synthetic: a known two-feature signal, 10 percent missing values in `x1`, and label noise.

<!-- run -->
```python
import numpy as np
from mltreelib import AnomalyModel, ModelTree, RuleModel, explain_rules, rule_ladder

rng = np.random.default_rng(7)
n = 600
X = rng.uniform(0, 10, size=(n, 3))
signal = (X[:, 0] > 6) | ((X[:, 1] > 7) & (X[:, 2] < 4))
y = np.where(rng.random(n) < 0.1, ~signal, signal).astype(float)
X[rng.random(n) < 0.1, 1] = np.nan  # missing values stay missing
names = ["a", "b", "c"]

one = RuleModel(kind="oner").fit(X, y, col_names=names)
print("OneR chose", names[one.chosen_feature_])
for rule in one.rules_:
    print(" ", " ".join(rule.split()))
m = one.rule_metrics(X, y)
print(f"OneR accuracy {m['accuracy']:.3f} vs ZeroR floor {m['floor']['accuracy']:.3f}")

tree = ModelTree(task="classification", max_depth=4, min_rows=20)
tree.fit(X, y.tolist(), col_names=names)
ex = explain_rules(tree, X, max_depth=2)
print(f"\nSurrogate of a depth-4 tree: {ex.n_rules} rules, fidelity {ex.fidelity:.3f} (ZeroR floor {ex.floor_fidelity:.3f})")

iso = AnomalyModel(seed=3)
iso.fit(X.tolist())
ex2 = explain_rules(iso, X, max_depth=3)
print(f"Surrogate of AnomalyModel: {ex2.n_rules} rules, fidelity {ex2.fidelity:.3f} (ZeroR floor {ex2.floor_fidelity:.3f})")

print("\nstep    rules  length  test accuracy  fidelity")
for r in rule_ladder(X, y, seed=0):
    fid = "-" if r["fidelity"] is None else f"{r['fidelity']:.3f}"
    print(f"{r['step']:<7} {r['n_rules']:>5}  {r['mean_length']:>6.2f}  {r['test']:>13.3f}  {fid:>8}")
```

<!-- output -->
```text
OneR chose a
  Rule 1 (cover: 35, errors: 3, confidence: 91.4%, mae: n/a, rmse: n/a): IF a <= 0.7326 THEN prediction = 0.0000
  Rule 2 (cover: 11, errors: 4, confidence: 63.6%, mae: n/a, rmse: n/a): IF a > 0.7326 AND a <= 0.9286 THEN prediction = 1.0000
  Rule 3 (cover: 121, errors: 17, confidence: 86.0%, mae: n/a, rmse: n/a): IF a > 0.9286 AND a <= 2.8369 THEN prediction = 0.0000
  Rule 4 (cover: 11, errors: 5, confidence: 54.5%, mae: n/a, rmse: n/a): IF a > 2.8369 AND a <= 2.9519 THEN prediction = 1.0000
  Rule 5 (cover: 156, errors: 29, confidence: 81.4%, mae: n/a, rmse: n/a): IF a > 2.9519 AND a <= 5.4696 THEN prediction = 0.0000
  Rule 6 (cover: 10, errors: 4, confidence: 60.0%, mae: n/a, rmse: n/a): IF a > 5.4696 AND a <= 5.5414 THEN prediction = 1.0000
  Rule 7 (cover: 18, errors: 0, confidence: 100.0%, mae: n/a, rmse: n/a): IF a > 5.5414 AND a <= 5.8536 THEN prediction = 0.0000
  Rule 8 (cover: 238, errors: 31, confidence: 87.0%, mae: n/a, rmse: n/a): IF a > 5.8536 THEN prediction = 1.0000
OneR accuracy 0.845 vs ZeroR floor 0.542

Surrogate of a depth-4 tree: 3 rules, fidelity 0.928 (ZeroR floor 0.542)
Surrogate of AnomalyModel: 6 rules, fidelity 0.962 (ZeroR floor 0.962)

step    rules  length  test accuracy  fidelity
zeror       1    0.00          0.539         -
oner        2    1.00          0.850         -
depth1      2    1.00          0.900     1.000
depth2      4    2.00          0.878     1.000
depth3      8    2.88          0.861     0.983
c50        10    2.60          0.883     0.950
```

Read the ladder from the top: each extra rule is worth keeping only while the held-out score still improves. Here a single split (`depth1`) scores best on held-out rows; deeper trees and `c50` add rules without improving it. OneR keeps tiny buckets (rules 2, 4 and 6 cover about 10 rows each) because Holte's `min_bucket=6` is a small default; raise it for fewer, steadier rules. The `AnomalyModel` surrogate only matches its ZeroR floor: almost every row is normal, so the 0.992 mostly reflects the majority class, not the rules. Depth steps keep one rule per leaf, so fidelity is near 1 but can fall slightly below it when a leaf's prediction is a probability cut at 0.5. Fidelity is measured on the rows the surrogate was grown on; `ex.fidelity_on(other_rows)` gives an out-of-sample figure.

!!! tip "Related Reference Guides"
    - [Dynamic Leaf Retraining & Stumps](../concepts/hierarchical-retrain.md).
    - [Model Review Checklist](serving-contract.md) for enterprise deployment.
