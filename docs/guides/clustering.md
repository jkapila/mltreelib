# Clustering in Python: profile wines by chemistry

Use a predictive clustering tree to group wines by measurements a lab can inspect. The output is a leaf ID, a rule and a profile. A lab could investigate an unexpected shift in the size of a segment across production batches.

## 1. Get the data and choose the features

Save [OpenML Wine Quality 46964](https://www.openml.org/d/46964) to `datasets/wine_quality.parquet`. The 6,497 records come from the [UCI Wine Quality collection](https://archive.ics.uci.edu/dataset/186/wine+quality). Use four numeric measurements. Keep `median_wine_quality` and `wine_color` out of fitting. Those columns can help interpret groups later.

PCT splits to reduce the variation of numeric features inside its leaves. The measurements have different units, so give them comparable scales using training means and standard deviations. Keep the original units for the report. Scaling is an explicit choice for this similarity objective.

**Next:** fit the PCT model on the scaled training wines from step 1, then assign the held-out review wines to segments.

## 2. Fit, assign and profile

Run this from the repository root. The second split supports a refit check. Assign the review records with both models before comparing them.

<!-- run -->
```python
import pandas as pd
from mltreelib import ClusterModel, dataset_path
from mltreelib.data import Dataset

df = pd.read_parquet(dataset_path("wine_quality"))
features = ["residual_sugar", "volatile_acidity", "alcohol", "chlorides"]
ds = Dataset(df[features].to_dict("list"), features=features, name="wine_quality")
# Seeded split: 2,500 train, 2,500 refit check (middle split), remaining rows review
train_ds, val_ds, review_ds = ds.split(
    val_size=2500, test_size=ds.n_rows - 5000, seed=2026
)
train_df = pd.DataFrame({f: train_ds.columns[f] for f in features})
val_df = pd.DataFrame({f: val_ds.columns[f] for f in features})
review = pd.DataFrame({f: review_ds.columns[f] for f in features})
center = train_df.mean()
scale = train_df.std()

def design(frame):
    return ((frame[features] - center) / scale).to_numpy().tolist()

tree = ClusterModel(kind="pct", max_depth=2, min_rows=150)
tree.fit(design(train_df), col_names=features)
review["segment"] = tree.predict(design(review), kind="cluster")
print(review.groupby("segment")[features].median().round(3))
print(review["segment"].value_counts().sort_index())

# Refit at depth 2 on the middle split, then compare the review assignments by pairwise Jaccard
refit = ClusterModel(kind="pct", max_depth=2, min_rows=150)
refit.fit(design(val_df), col_names=features)
first = review["segment"].tolist()
second = refit.predict(design(review), kind="cluster")
both = either = 0
for i in range(len(first)):
    for j in range(i + 1, len(first)):
        same_first, same_second = first[i] == first[j], second[i] == second[j]
        both += same_first and same_second
        either += same_first or same_second
print(f"Pairwise Jaccard after refit: {both / either:.3f}")
print(tree.rules())
```

<!-- output -->
```text
         residual_sugar  volatile_acidity  alcohol  chlorides
segment                                                      
0                   2.0              0.26     11.0      0.041
1                   2.2              0.49      9.8      0.081
2                  12.0              0.26      9.3      0.047
3                   9.2              0.29     11.0      0.038
segment
0    671
1    376
2    339
3    111
Name: count, dtype: int64
Pairwise Jaccard after refit: 0.858
[{'cluster_id': 0, 'rule': 'residual_sugar <= 0.3162 AND chlorides <= 0.1151', 'prototype': [-0.5298608388963876, -0.33901691024812336, 0.4817291756224511, -0.4334330762280131], 'size': 1134}, {'cluster_id': 1, 'rule': 'residual_sugar <= 0.3162 AND chlorides > 0.1151', 'prototype': [-0.6147134546221794, 0.9982630406935705, -0.21269204365655098, 1.0569811477673698], 'size': 613}, {'cluster_id': 2, 'rule': 'residual_sugar > 0.3162 AND alcohol <= -0.1255', 'prototype': [1.4028201489335133, -0.31369157555757365, -0.9910952377644764, -0.11698902770202284], 'size': 551}, {'cluster_id': 3, 'rule': 'residual_sugar > 0.3162 AND alcohol > -0.1255', 'prototype': [1.0135031531165115, -0.2705247999582201, 0.6445188792763954, -0.45522465779711985], 'size': 202}]
```

`labels_` stores the training assignments and `n_clusters_` gives the number of assigned clusters. The [full script](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_tree_studies.py) refits on the other 2,500 wines and draws the figure.

```bash
uv run python examples/guides/real_tree_studies.py wine
```

![Held-out wine assignments in sugar and acidity space, alongside four segment profiles](../assets/guides/real-wine-clustering.svg)

**Next:** read the segment profiles from step 2 in lab units and check whether the segments hold when the model is refit on another training sample.

## 3. Read the profiles and check stability

| Leaf | Review rows | Median residual sugar (g/L) | Median volatile acidity (g/L) | Median alcohol (%) |
|---|---:|---:|---:|---:|
| 0 | 671 | 2.0 | 0.26 | 11.0 |
| 1 | 376 | 2.2 | 0.49 | 9.8 |
| 2 | 339 | 12.0 | 0.26 | 9.3 |
| 3 | 111 | 9.2 | 0.29 | 11.0 |

The two lower-sugar groups differ on acidity. The higher-sugar groups differ on alcohol. Pairwise Jaccard agreement on the 1,497 review wines was **0.858** after refitting at depth two on the second training sample. This is one check with a shared training scale.

A scatter plot only shows two of the four input features. Use the profile panel to see how the segments differ across the full feature list. It displays each segment's median in units of the training standard deviation. For a rule review, convert a standardized threshold back to lab units using `threshold * scale + center`.

Report pairwise Jaccard agreement after refitting. It counts pairs assigned together in both fits as a fraction of pairs assigned together in either fit. It avoids matching arbitrary leaf IDs and excludes the usually large number of pairs separated by both fits. This tests the stability of one partition with fixed scaling. Before using the groups operationally, repeat with independent batches and compare against a simpler lab rule.

**Next:** compare the other engines behind `ClusterModel`, because the profiles and stability check in step 3 describe only the PCT segmentation.

## 4. Choose an engine through `ClusterModel`

The following observations are from a small numeric, two-group synthetic check. They establish the interface paths exercised, not comparative model quality.

| `kind` | Training and prediction output checked | `rules()` in that check |
|---|---|---|
| `pct` | Training labels and new-row labels | Conditions, prototypes and support |
| `cltree` | Labels can include `None` for unassigned rows | Bounding boxes and support |
| `hdbscan` | Training and new-row labels | One entry per cluster with `cluster_id`, `size` and a note that there are no axis-aligned rules |
| `urf` | Training and new-row labels | Same note-only entries as `hdbscan` |

The sample check returned 8 PCT leaves, 3 CLTree groups plus unassigned points, 2 HDBSCAN groups, and a highly imbalanced URF assignment. These results depend on the data and settings. They do not rank the engines. Check whether a segment is stable and useful before assigning an action to it.

Only URF uses `n_clusters` (default 2). PCT, CLTree, and HDBSCAN determine their own cluster count and warn if you supply it.
For PCT, control the partition with `max_depth`, `min_rows`, and `min_variance_reduction` instead.

For URF, `tree.predict(x, kind="distances")` returns one row per query and one column per training row in fit order. Each distance is the square root of one minus the fraction of trees in which the two rows share a leaf.

For a fitted PCT, `tree.save("clusters.json")` stores the model, training assignments, and rules. Use `ClusterModel.load("clusters.json")` to restore the fitted tree. The [API reference](../reference/api/cluster.md) lists the JSON and byte methods.

### Missing values, `summary()`, and `report`

`n_clusters` is used by `urf` only. `pct` ignores it: its cluster count comes from `max_depth` and `min_rows`.

`pct`, `cltree`, `hdbscan`, and `urf` all handle missing numeric cells (`None` / `NaN`) natively without coercing them to `0.0`. Call `model.summary()` to inspect the four-section `ModelReport` (`noise_rate`, `size_balance`) alongside per-cluster prototypes and spreads, and `model.rules()` for cluster descriptions.

<!-- run -->
```python
import random
from mltreelib import ClusterModel

rng = random.Random(42)
x = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(60)]
model = ClusterModel(kind="pct", max_depth=2, min_rows=15)
model.fit(x, col_names=["f0", "f1", "f2"])
print(model.summary())
```

<!-- output -->
```text
==============================================================================
Model Report: Clustering Model
==============================================================================
1. OBJECTIVE
------------------------------------------------------------------------------
  Target Goal:       Unsupervised Tree Partitioning & Density Clustering
  Form:              min sum_{c} Var(X_c)
  Direction:         minimize
  Method:            Clustering Model (PCT)
  Structure:         n_clusters=3, noise_rate=0.0000, silhouette=0.1737, size_balance=0.5172, stability_ari=0.5471

2. DIAGNOSTICS
------------------------------------------------------------------------------
  Converged:         Yes
  Stop Reason:       Clustering converged / partitioning completed
  Quality Metrics:
    - n_clusters          : 3.000000
    - noise_rate          : 0.000000
    - silhouette          : 0.173743
    - size_balance        : 0.517241
    - stability_ari       : 0.547116

Cluster Profiles:
  Cluster    Size    Share  Prototype (mean +/- std or mode, miss%)
  0            29    48.3%  f0=0.185+/-0.860 [miss=0.0%], f1=-0.688+/-0.549 [miss=0.0%], f2=-0.004+/-1.028 [miss=0.0%]
  1            15    25.0%  f0=-0.664+/-0.582 [miss=0.0%], f1=0.650+/-0.409 [miss=0.0%], f2=0.100+/-0.889 [miss=0.0%]
  2            16    26.7%  f0=0.738+/-0.589 [miss=0.0%], f1=0.727+/-0.536 [miss=0.0%], f2=0.695+/-0.828 [miss=0.0%]

==============================================================================
```

`silhouette` is computed on the training rows the model was fitted on, and `stability_ari` is the mean adjusted Rand index of three refits on random 80% subsamples of those same rows. Both are in-sample diagnostics, not held-out quality.

For density and proximity methods, check scaling, distance choice and the meaning of an unassigned or noise label. For all kinds, test the actual new-row behavior and input schema that your workflow uses.

**Next:** run a synthetic example with known generating groups, which shows how a tree can split one true group into several leaves, something the wine segments cannot show.

## 5. Run the controlled stability example

The [synthetic clustering workflow](https://github.com/jkapila/mltreelib/blob/main/examples/guides/clustering_workflow.py) lets you change the overlap between known generating groups. It uses 1,000 independent review rows and illustrates how a tree can split a single generating group into several leaves.

![Controlled clustering refit on a synthetic review set](../assets/guides/clustering-workflow.svg)

See [Blockeel et al. on predictive clustering](https://arxiv.org/abs/cs/0011030) and the [clustering trees concept page](../concepts/clustering-trees.md).
