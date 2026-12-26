# Extend a model tree

Start with a [regression or classification pathway](index.md). Then choose the change that matches the modeling problem. These options are different decisions, not a checklist to enable together.

| Need | Technique | Read next |
|---|---|---|
| One tree is too unstable | Bagging or random forest | [Average many trees](#5-average-many-trees-modelforest) |
| Outcome is censored at a known bound | Tobit leaves | [Tobit example](../concepts/distributional-leaves.md) |
| Domain limits on direction or combinations | Monotone or interaction constraints | [Constraint example](../concepts/tree-architecture-and-knobs.md) |
| Preserve segments while updating leaf models | Leaf retraining | [Retraining examples](../concepts/hierarchical-retrain.md) |
| Control fit complexity and flexibility | Growth and leaf settings | [Growth knob tour](../concepts/tree-architecture-and-knobs.md) |
| Different outcome distributions | Distributional families | [Distributional leaves](../concepts/distributional-leaves.md) |
| Predict only from approved input columns | Feature and interaction controls | [Parameters](../reference/parameters.md) |

## 1. Censored outcomes: Tobit

!!! warning "Tobit leaves"
    Experimental: not yet fully validated against a reference implementation. Check the results before you rely on them. The fit can stop short of the best likelihood on some data.

Tobit is a model for a latent response observed only above a censoring boundary. Structural zeros, truncation and missing outcomes are different problems. Its interpretation depends on the assumed latent model and censoring mechanism.

<!-- run -->
```python
from random import Random
from mltreelib import ModelStump

rng = Random(12)
x = [[rng.uniform(-2, 2)] for _ in range(160)]
y = [max(0.0, 0.5 + 2 * row[0] + rng.gauss(0, 1)) for row in x]
model = ModelStump(leaf="linear", leaf_family="tobit", tobit_threshold=0.0)
model.fit(x[:120], y[:120], col_names=["signal"])
print("Latent predictions:", model.predict(x[120:])[:3])
```

<!-- output -->
```text
Latent predictions: [2.156346979556452, -1.7725976194873019, -1.2044196630601314]
```

`ModelStump` fits one leaf model to all rows, with no splits; it is the same model as `ModelTree(max_depth=0)` and refuses tree growth options such as `min_rows`. Use `ModelTree` with the same leaf options once segments are needed.

The response above is the fitted latent expectation, so negative values are possible even though observations are censored at zero. Evaluate the desired observed outcome separately. Correct censoring assumptions do not guarantee an unbiased result on every dataset. See [Tobin (1958)](https://doi.org/10.2307/1907382).

## 2. Constrain shape and interactions

<!-- run -->
```python
from mltreelib import ModelTree

x = [[float(i)] for i in range(40)]
y = [float(i // 10) for i in range(40)]
model = ModelTree(max_depth=2, min_rows=5, leaf="mean", monotone=[1])
model.fit(x, y, col_names=["volume"])
print("Predictions:", model.predict([[0.0], [10.0], [20.0], [30.0]]))
```

<!-- output -->
```text
Predictions: [0.5, 0.5, 2.5, 2.5]
```

A positive constraint encodes a domain requirement. Check predictions on meaningful grids and held-out data. A check on the healthcare example found two decreases with linear leaves when age increased. The same check found no decreases with mean leaves. This is a tracked behavior gap; a finite grid does not prove monotonicity elsewhere. Do not assume local coefficient signs guarantee global monotonicity. Interaction constraints restrict paths and should also be checked with `split_paths()`.

## 3. Retrain leaves with fixed partitions

<!-- run -->
```python
from mltreelib import LeafControl, ModelTree

x = [[float(i)] for i in range(40)]
y = [float(i // 10) for i in range(40)]
model = ModelTree(max_depth=1, min_rows=5, leaf="mean")
model.fit(x, y, col_names=["volume"])
before = model.splits()
model.retrain(x, [v + 1 for v in y], control=LeafControl(leaf="mean"))
print("Splits preserved:", before == model.splits())
print("Updated prediction:", model.predict([[5.0]]))
```

<!-- output -->
```text
Splits preserved: True
Updated prediction: [1.5]
```

This example mutates the model. Use appropriate independent data for evaluation and check that each leaf has sufficient new observations. Fixed partitions can become stale when the population changes. See the [hierarchical retraining guide](../concepts/hierarchical-retrain.md) for alternative feature sets and routing.

**Next:** section 4 covers tuning on validation data, the independent data that section 3 says a retrained model needs for evaluation.

## 4. Tune deliberately

Start with `max_depth` and `min_rows` to control partition size. Compare mean and linear leaves only when their assumptions and interpretation fit the outcome. Tune on a validation set and keep a final test set untouched. The [knob tour](../concepts/tree-architecture-and-knobs.md) is a parameter reference, not a recommended sequence or a substitute for evaluation.

**Next:** section 5 averages many such trees, using the same tree options that section 4 chose.

## 5. Average many trees: ModelForest

A single tree can change a lot when the training rows change. `ModelForest` fits each member on a bootstrap sample (rows drawn with replacement) and averages them. `kind="bagging"`, the default, lets every split use every column. `kind="rf"`, a random forest, draws `max_features` columns afresh at each split (`"sqrt"` by default). Bagging is the default because it was the steadier of the two here: with 50 members at depth 3, mean and linear leaves, five datasets and five 70/30 splits, it had the lower mean error in 9 of 10 comparisons. Every other option is a `ModelTree` option, so members can have linear leaves, `gain="mob"`, monotone constraints or categorical splits. Defaults are those of `ModelTree`, except that forests use `split_eval="histogram"`.

The snippet fits one tree and both kinds on concrete strength data, then compares held-out error with the out-of-bag (OOB) error: each training row is scored only by the members that never drew it.

<!-- run -->
```python
from math import sqrt
from mltreelib import ModelForest, ModelTree, load_dataset
from mltreelib.data import train_test_split, xy

table = load_dataset("concrete_compressive_strength")
data = xy(table, "ConcreteCompressiveStrength")
x, y, names = data["x"], data["y"], data["names"]
train, test = train_test_split(len(y), test_size=0.3, seed=0)
x_train, y_train = [x[i] for i in train], [y[i] for i in train]
x_test, y_test = [x[i] for i in test], [y[i] for i in test]

def rmse(predictions):
    return sqrt(sum((a - p) ** 2 for a, p in zip(y_test, predictions)) / len(y_test))

options = {"max_depth": None, "min_rows": 50}
tree = ModelTree(**options).fit(x_train, y_train, col_names=names)
print(f"one tree: held-out RMSE {rmse(tree.predict(x_test)):.3f}")
for kind in ("bagging", "rf"):
    forest = ModelForest(kind=kind, n_estimators=25, **options)
    forest.fit(x_train, y_train, col_names=names)
    print(f"{kind}: held-out RMSE {rmse(forest.predict(x_test)):.3f}, "
          f"OOB RMSE {forest.oob_score()['rmse']:.3f}")
```

<!-- output -->
```text
one tree: held-out RMSE 7.218
bagging: held-out RMSE 5.982, OOB RMSE 5.870
rf: held-out RMSE 6.323, OOB RMSE 6.081
```

Read the two forest lines against the tree. A forest is not automatically better: a random forest hides columns from each split, and with linear leaves a member can then extrapolate far outside its leaf. `predict` never clips; it issues one `LeafExtrapolationWarning` per call naming the member, row and column of the farthest case. When a forest is much worse than expected, read that warning, then try `kind="bagging"`, a larger `max_features`, or `leaf="mean"`.

`forest.members` returns the fitted `ModelTree`s, so rules and summaries work member by member. `forest.summary()` reports the aggregation rule, member sizes and OOB caveat, and `forest.save` / `ModelForest.load` round-trip the model. Forests support regression and classification. Survival and causal targets, ExtraTrees, Cubist committees, permutation importance and Shapley values are not available for forests yet.
