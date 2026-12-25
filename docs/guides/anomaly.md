# Anomaly detection in Python: fill a review queue

`AnomalyModel` gives every row a score. A higher score means the row is easier to separate from the rows the model learned from. This page fits the default model on truck sensor data, ranks unseen rows and checks the queue against known failures.

It does not cover clustering or supervised classification. If you have enough labelled failures, use a [classifier](classification.md) instead.

## 1. What the method does

The default kind is `eif`, an Extended Isolation Tree. It cuts the data with random hyperplanes. A row that a few cuts separate from the rest gets a high score. Scores lie in [0, 1]. They rank rows and are not probabilities.

It is **one tree**, not a forest. An isolation forest averages many trees, and `AnomalyModel` does not currently do that. So the scores depend on the seed, and many rows can share one score.

Before the cuts, each column is standardized with its training mean and standard deviation. `extension_level` sets how many columns one cut uses. By default it uses all of them. `extension_level=1` uses one column per cut, as the standard isolation tree does.

**Next:** step 2 says which problems this fits, before any code.

## 2. When to use it

Use it when you have many normal rows, few or no labels, numeric columns, and a fixed number of rows a person can review. Missing values stay missing: the model does not impute them.

Do not use it for text or category columns. `eif`, `hst`, `rct`, `active`, `pca` and `nmf` refuse them: not currently implemented. `context` reads integer symbol ids, and text is not currently implemented there. Only `det` accepts category columns.

**Next:** step 3 fits the default model, which needs only the normal rows and column names.

## 3. A minimal example

The data is [APSFailure](https://www.openml.org/d/46908): air pressure system records from Scania trucks. All 76,000 rows are used, with six sensor columns. The label `pos` marks a failure of that system.

The block makes a seeded 70% / 30% split, then fits on the training rows labelled `neg`. The labels only choose the normal rows. The model never reads them.

??? example "Code: load the data and fit"
    <!-- run -->
    ```python
    from mltreelib import AnomalyModel, MetricsReport
    from mltreelib.data import Dataset

    features = ["aa_000", "ab_000", "ac_000", "ad_000", "ae_000", "af_000"]
    ds = Dataset.load(
        "APSFailure", target="AirPressureSystemFailure", features=features
    )
    train, test = ds.split(test_size=0.3, seed=42)
    normal = [row for row, label in zip(train.x, train.y) if label == "neg"]

    model = AnomalyModel(seed=42).fit(normal, col_names=features)
    print(model)
    print(f"rows={ds.n_rows} fit_rows={len(normal)} test_rows={test.n_rows}")
    ```

    <!-- output -->
    ```text
    AnomalyModel(kind='eif', max_depth=10, min_rows=20, contamination=0.05)
    rows=76000 fit_rows=52239 test_rows=22800
    ```

**Next:** step 4 scores the test rows and reads the result, using `model` and `test` from this block.

## 4. Read the output

The block ranks the test rows by score and reviews the top 5%. Precision is the share of reviewed rows that are failures. Recall is the share of all failures that the queue holds.

??? example "Code: score the test rows and measure a 5% queue"
    <!-- run -->
    ```python
    scores = model.predict(test.x, kind="score")
    failed = [1 if label == "pos" else 0 for label in test.y]

    budget = round(0.05 * len(scores))
    queue = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:budget]
    hits = sum(failed[i] for i in queue)

    report = MetricsReport(
        "classification", y_true=failed, y_pred=[0] * len(failed), proba=scores
    )
    print(f"failures in test : {sum(failed)}")
    print(f"queue size       : {budget}")
    print(f"precision        : {hits / budget:.4f}")
    print(f"recall           : {hits / sum(failed):.4f}")
    print(f"ROC-AUC          : {report['auc']:.4f}")
    print(f"distinct scores  : {len(set(scores))}")
    print(f"labelled 1       : {sum(model.predict(test.x))}")
    ```

    <!-- output -->
    ```text
    failures in test : 414
    queue size       : 1140
    precision        : 0.2026
    recall           : 0.5580
    ROC-AUC          : 0.8586
    distinct scores  : 17
    labelled 1       : 544
    ```

Look at `distinct scores` first. Many rows share one score, so the order inside a tie is the row order. `labelled 1` counts the rows that `predict` flags at the fitted threshold. `contamination` sets that threshold from the training scores. A tied group on the threshold is labelled 0, so the flagged share can be below `contamination`: the summary below shows a `flagged_rate` of 0.014989 for a setting of 0.05.

`summary()` describes the training rows. It lists the threshold and the ten highest-scoring rows.

??? example "Code: print the model summary"
    <!-- run -->
    ```python
    print(model.summary())
    ```

    <!-- output -->
    ```text
    ==============================================================================
    Model Report: Anomaly Detection Model
    ==============================================================================
    1. OBJECTIVE
    ------------------------------------------------------------------------------
      Target Goal:       Unsupervised Anomaly & Novelty Scoring
      Form:              score(x) > threshold (calibrated)
      Direction:         minimize
      Method:            Anomaly Model (EIF)
      Structure:         contamination=0.0500

    2. DIAGNOSTICS
    ------------------------------------------------------------------------------
      Converged:         Yes
      Stop Reason:       Tree construction & threshold calibration completed
      Quality Metrics:
        - flagged_rate        : 0.014989
        - n_flagged           : 783.000000
        - threshold           : 0.409291

    Top-Cases Review Queue:
      Rank    Row      Score  Threshold     Pct  Standardized Deviations (|z|)
         1  39809     0.9674     0.4093  100.0%  ad_000(|z|=199.11), ac_000(|z|=0.45)
         2  26549     0.9358     0.4093  100.0%  aa_000(|z|=197.68)
         3   3078     0.8471     0.4093  100.0%  ae_000(|z|=126.04), af_000(|z|=101.19)
         4  15194     0.8471     0.4093  100.0%  ae_000(|z|=126.04), af_000(|z|=101.19)
         5  16399     0.8194     0.4093  100.0%  ae_000(|z|=49.86), af_000(|z|=23.42)
         6  16489     0.8194     0.4093  100.0%  ab_000(|z|=37.75), ac_000(|z|=0.45)
         7  17714     0.8194     0.4093  100.0%  ab_000(|z|=28.12), aa_000(|z|=0.44)
         8  18951     0.8194     0.4093  100.0%  ab_000(|z|=57.57), af_000(|z|=3.74)
         9  22112     0.8194     0.4093  100.0%  ab_000(|z|=28.12), af_000(|z|=22.63)
        10  49361     0.8194     0.4093  100.0%  ae_000(|z|=72.12), af_000(|z|=57.29)
      Note: Standardized deviations rank marginal |x - mean| / std across numeric features, not engine attribution.

    ==============================================================================
    ```

`Row` is the position in the training rows that you passed to `fit`. `|z|` is how far a column is from its training mean, in standard deviations. It helps a reviewer, but it is not the model's attribution of the score.

**Next:** step 5 changes the settings that move these numbers most.

## 5. Options that matter

| Option | Default | What it changes |
|---|---|---|
| `contamination` | `0.05` | Share of training rows above the threshold. Changes `predict` labels, not scores. |
| `seed` | `42` | The random cuts. Check more than one. |
| `extension_level` | all columns | Columns per cut. `1` cuts one column at a time. |
| `max_depth` | `10` | Depth of each tree. |
| `subsample_size` | all rows | Training rows the tree is grown on. |

The block below refits with three seeds and two extension levels.

??? example "Code: compare seeds and extension levels"
    <!-- run -->
    ```python
    print(f"{'extension':>9} {'seed':>4} {'distinct':>8} {'ROC-AUC':>8}")
    for level in (None, 1):
        for seed in (1, 2, 3):
            other = AnomalyModel(seed=seed, extension_level=level)
            s = other.fit(normal, col_names=features).predict(test.x, kind="score")
            r = MetricsReport(
                "classification", y_true=failed, y_pred=[0] * len(failed), proba=s
            )
            name = "full" if level is None else str(level)
            print(f"{name:>9} {seed:>4} {len(set(s)):>8} {r['auc']:>8.4f}")
    ```

    <!-- output -->
    ```text
    extension seed distinct  ROC-AUC
         full    1       19   0.8955
         full    2       28   0.8530
         full    3       14   0.6978
            1    1       45   0.8698
            1    2       35   0.9133
            1    3       63   0.9241
    ```

Read the spread across seeds before you trust one number.

`kind` selects another engine:

| `kind` | Mechanism | Category columns |
|---|---|---|
| `"eif"` (default, alias `"isolation"`) | Random hyperplanes | not currently implemented |
| `"det"` | Density estimation tree | used: levels are groups |
| `"hst"` | Half-space trees for streams | not currently implemented |
| `"rct"` | Random cut trees, co-displacement | not currently implemented |
| `"active"` | Tree that learns from reviewer feedback | not currently implemented |
| `"context"` | Context tree over integer symbol sequences | integer ids only |
| `"pca"`, `"nmf"` | Reconstruction error of a component model | not currently implemented |

`AnomalyModel` defaults to `max_depth=10` and `min_rows=20`. `ModelTree` defaults to 6 and 15. `solver` applies to `kind="nmf"` only.

**Next:** step 6 saves the fitted model so that the scoring service uses the same threshold.

## 6. Save and load

??? example "Code: save, load and compare the scores"
    <!-- run -->
    ```python
    model.save("anomalies.json")
    restored = AnomalyModel.load("anomalies.json")
    print(restored.predict(test.x, kind="score") == scores)
    ```

    <!-- output -->
    ```text
    True
    ```

## Limits

- `eif` is one tree. Results depend on the seed, as step 5 shows.
- On columns with a few very large values, most rows can share a few scores.
- Scores rank rows. They are not probabilities, and a high score is not proof of a fault.
- The labels on this page only check the queue. Without labels, review a sample to learn the precision.
- A split by row does not test drift over time. Use a time split when your rows have dates.
- Text and category columns: see step 2.

## Shuttle benchmark (optional, needs a manual download)

The UCI Statlog Shuttle data is not bundled. Place `shuttle.trn` and `shuttle.tst` in `datasets/external/shuttle/`, then run [`examples/guides/anomaly_shuttle_evaluation.py`](https://github.com/jkapila/mltreelib/blob/main/examples/guides/anomaly_shuttle_evaluation.py) with `uv run python`. It fits an EIF on class-1 training rows and treats the other classes as an anomaly proxy. It prints precision and recall at 1%, 5% and 10% review budgets. This page does not show its output. The script needs matplotlib for its figure.

## Related

- [Clustering trees](../concepts/clustering-trees.md)
- [Missing data routing](../concepts/missing-data-routing.md)
- [Anomaly API reference](../reference/api/anomaly.md)
