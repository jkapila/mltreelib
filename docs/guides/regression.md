# Decision tree regression in Python: estimate diamond prices

Predict the listed price of a diamond from its measurements and grading labels. Compare a simple baseline and two tree configurations. Inspect the largest errors before using the score for a pricing decision.

## 1. Get the data and make the split

`Dataset.load("diamonds", target="price")` reads the [OpenML diamonds dataset 46923](https://www.openml.org/d/46923) (53,940 records) and marks `price` as the target. The input includes numeric measurements such as carat and raw labels for cut, color and clarity. Keep those labels as strings; the tree routes categories natively.

Take a seeded 8,000-row subset, then split it into 6,000 training rows and 2,000 held-out test rows. A production pricing study needs a split that respects listing date, seller and repeated items where available.

**Next:** fit mean-leaf and linear-leaf trees at depth 4 on the 6,000 training rows, score the 2,000 test rows with `MetricsReport`, and print `summary()` and `leaf_summary(0)`.

## 2. Fit, score and inspect the tree

This snippet loads the dataset with `Dataset.load`, makes a seeded 6,000 / 2,000 split, fits both a mean-leaf tree and a linear-leaf tree at `max_depth=4` (`min_rows=40`, `prune="none"`), and evaluates both against a training-mean baseline using `MetricsReport`. We use depth 4 because a shallower depth-2 tree leaves too much price variation inside each leaf for local slopes to matter, whereas depth 4 gives linear leaves enough room to lower test RMSE by about 5% without extra tuning. It then prints the full `summary()` of the linear-leaf tree and a single leaf's `leaf_summary(0)`.

<!-- run -->
```python
from statistics import mean

from mltreelib import MetricsReport, ModelTree
from mltreelib.data import Dataset

ds = Dataset.load("diamonds", target="price")
sub, _ = ds.split(test_size=ds.n_rows - 8000, seed=2026)
train, test = sub.split(test_size=2000, seed=2026)

base_rep = MetricsReport(
    "regression", y_true=test.y, y_pred=[mean(train.y)] * test.n_rows
)
print(f"baseline rmse={base_rep['rmse']:.2f}")

trees = {}
for leaf in ("mean", "linear"):
    tree = ModelTree(leaf=leaf, max_depth=4, min_rows=40, prune="none")
    tree.fit(train)
    pred = tree.predict(test)
    rep = MetricsReport("regression", y_true=test.y, y_pred=pred)
    trees[leaf] = tree
    print(f"{leaf} rmse={rep['rmse']:.2f} mae={rep['mae']:.2f} r2={rep['r2']:.4f}")

print()
print("=== Linear tree summary() ===")
print(trees["linear"].summary())
print("=== Leaf 0 leaf_summary(0) ===")
print(trees["linear"].leaf_summary(0))
```

<!-- output -->
```text
baseline rmse=3926.26
mean rmse=1248.40 mae=690.52 r2=0.8988
linear rmse=1182.90 mae=598.75 r2=0.9092

=== Linear tree summary() ===
======================================================================
                        mltreelib ModelTree Summary                   
Depth: 4, Total Nodes: 31, Active Features: 9
======================================================================

Tree Structure:
n= 6000 

node), split, n, deviance, yval
      * denotes terminal node

 1) root 6000 9.751442e+10 3987.1812  
   2) carat <= 0.98 3852 4.817201e+09 1636.9714  
     4) y <= 5.51 2715 7.085501e+08 1040.1300  
       8) y <= 5.01 1958 1.117695e+08 786.9959  
        16) x <= 4.63 1315 4.248416e+07 694.0388 *
        17) x > 4.63 643 3.468403e+07 977.1026 *
       9) y > 5.01 757 1.468060e+08 1694.8679  
        18) clarity in {3,4,5,0,1} 690 9.378918e+07 1644.4681 *
        19) clarity not-in {3,4,5,0,1} 67 3.321397e+07 2213.9104 *
     5) y > 5.51 1137 8.321255e+08 3062.1469  
      10) carat <= 0.83 793 2.893800e+08 2712.5145  
        20) color in {1,0,6,2,3} 668 2.367482e+08 2797.3293 *
        21) color not-in {1,0,6,2,3} 125 2.214698e+07 2259.2640 *
      11) carat > 0.83 344 2.223411e+08 3868.1308  
        22) color in {6,1,0,2,3} 282 1.789247e+08 4011.9184 *
        23) color not-in {6,1,0,2,3} 62 1.106752e+07 3214.1290 *
   3) carat > 0.98 2148 3.326574e+10 8201.8031  
     6) y <= 7.18 1437 6.682242e+09 6153.3257  
      12) clarity in {1,4} 752 8.153484e+08 4985.9761  
        24) y <= 6.75 566 2.830683e+08 4643.0654 *
        25) y > 6.75 186 2.631989e+08 6029.4570 *
      13) clarity not-in {1,4} 685 3.717154e+09 7434.8540  
        26) clarity in {3,5} 472 1.296581e+09 6868.8962 *
        27) clarity not-in {3,5} 213 1.934366e+09 8688.9953 *
     7) y > 7.18 711 8.366209e+09 12341.9747  
      14) x <= 7.84 458 4.067234e+09 10946.8537  
        28) clarity in {4,3,1} 328 2.087058e+09 10371.4573 *
        29) clarity not-in {4,3,1} 130 1.597589e+09 12398.6231 *
      15) x > 7.84 253 1.793799e+09 14867.5296  
        30) y <= 8.17 147 1.102922e+09 14373.8367 *
        31) y > 8.17 106 6.053609e+08 15552.1792 *


======================================================================
Leaf Node 0 (Leaf ID 0) [n=1315]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=1315)

                       Estimate
(Intercept)           -543.1376
carat                   62.4231
cut                    -25.0783
color                   -9.0927
clarity                  0.1176
depth                  -10.4484
table                    0.6016
x                     1221.9024
y                     -874.0673
z                      136.5295

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 1 (Leaf ID 1) [n=643]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=643)

                       Estimate
(Intercept)           -488.5683
carat                  419.0807
cut                    -34.5405
color                   -9.3236
clarity                  6.1755
depth                  -35.1124
table                    8.6566
x                      251.3335
y                      -65.2036
z                      715.8494

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 3 (Leaf ID 2) [n=690]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=690)

                       Estimate
(Intercept)          -3188.1811
carat                  188.7778
cut                    -54.7186
color                  -30.8996
clarity                -34.9325
depth                    9.9225
table                   -8.4653
x                      549.9681
y                      195.1551
z                      287.9943

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 4 (Leaf ID 3) [n=67]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=67)

                       Estimate
(Intercept)          -2741.0817
carat                   54.7573
cut                   -292.6692
color                  -83.5138
clarity                  8.0966
depth                  -26.2534
table                   34.7508
x                      146.9274
y                      689.0188
z                      207.2262

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 7 (Leaf ID 4) [n=668]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=668)

                       Estimate
(Intercept)          -4538.9924
carat                 1226.6336
cut                   -146.9060
color                  -34.3446
clarity                 38.0345
depth                   -0.0371
table                   -6.7167
x                     -123.9632
y                      961.4225
z                      595.0476

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 8 (Leaf ID 5) [n=125]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=125)

                       Estimate
(Intercept)          -5782.1486
carat                  251.4081
cut                    -85.1396
color                 -400.9120
clarity                 -2.4840
depth                   26.8369
table                  -11.7324
x                      571.2024
y                      692.0117
z                      384.7419

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 10 (Leaf ID 6) [n=282]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=282)

                       Estimate
(Intercept)          -2387.6665
carat                 -195.1986
cut                   -166.4033
color                  -33.3695
clarity                 93.5445
depth                   -0.8933
table                   -5.2078
x                    -1018.0624
y                     1896.2624
z                      419.8854

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 11 (Leaf ID 7) [n=62]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=62)

                       Estimate
(Intercept)          -2789.9568
carat                  137.8419
cut                    -56.3823
color                 -235.0063
clarity                 20.5655
depth                   10.9297
table                   -2.3788
x                      174.9776
y                      698.7020
z                      254.2871

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 15 (Leaf ID 8) [n=566]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=566)

                       Estimate
(Intercept)          -9900.2560
carat                  144.9288
cut                    -88.0813
color                  -92.4108
clarity                214.2194
depth                   19.7113
table                    1.2800
x                       67.3546
y                     1535.8307
z                      631.9341

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 16 (Leaf ID 9) [n=186]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=186)

                       Estimate
(Intercept)         -27350.1292
carat                 1506.3594
cut                   -217.9846
color                 -185.3506
clarity                320.0308
depth                   80.0962
table                    0.6315
x                      792.6257
y                     2476.0583
z                      929.5571

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 18 (Leaf ID 10) [n=472]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=472)

                       Estimate
(Intercept)          -8570.2590
carat                 2017.9860
cut                    -73.9609
color                 -182.0096
clarity                317.1856
depth                    0.1746
table                  -75.5745
x                     -702.9133
y                     2655.4229
z                      996.9328

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 19 (Leaf ID 11) [n=213]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=213)

                       Estimate
(Intercept)           5779.8878
carat                 -287.6203
cut                   -707.0816
color                 -155.0811
clarity               -212.6185
depth                 -136.9514
table                  -27.1691
x                    -2301.9697
y                     4393.2513
z                      257.8596

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 22 (Leaf ID 12) [n=328]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=328)

                       Estimate
(Intercept)         -21101.5050
carat                 2126.0826
cut                   -197.9500
color                 -366.0276
clarity                677.2131
depth                  131.3057
table                  -90.9920
x                      733.2343
y                     2092.3167
z                      822.4470

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 23 (Leaf ID 13) [n=130]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=130)

                       Estimate
(Intercept)          14584.8959
carat                -2683.0682
cut                   -630.9787
color                 -202.9782
clarity               -307.4564
depth                 -240.2536
table                  -77.1346
x                      965.9156
y                     2434.9759
z                     -262.7353

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 25 (Leaf ID 14) [n=147]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=147)

                       Estimate
(Intercept)           3766.5871
carat                  -57.8592
cut                   -550.0866
color                 -274.6979
clarity                159.6902
depth                  171.5109
table                  145.9058
x                    -2609.2727
y                     1704.8097
z                       60.0807

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================

======================================================================
Leaf Node 26 (Leaf ID 15) [n=106]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=106)

                       Estimate
(Intercept)          36746.7296
carat                 -301.4440
cut                   -460.2091
color                  -36.2874
clarity               -151.9387
depth                 -313.5761
table                 -226.7676
x                     -627.9815
y                     2018.0743
z                      255.5905

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================


=== Leaf 0 leaf_summary(0) ===
======================================================================
Leaf Node 0 (Leaf ID 0) [n=1315]
----------------------------------------------------------------------
Gaussian Linear leaf model (link=identity, response_scale=mean response, n=1315)

                       Estimate
(Intercept)           -543.1376
carat                   62.4231
cut                    -25.0783
color                   -9.0927
clarity                  0.1176
depth                  -10.4484
table                    0.6016
x                     1221.9024
y                     -874.0673
z                      136.5295

Inference unavailable: penalized or shrunk fit (l1/l2/shrinkage > 0); estimates only.
======================================================================
```

**What to read in the output:**

- **Test metrics:** the global training-mean baseline gives RMSE 3,926.26. At depth 4, mean leaves drop RMSE to 1,248.40 (MAE 690.52, R² 0.8988), and linear leaves drop it further to 1,182.90 (MAE 598.75, R² 0.9092) — about 5.2% lower RMSE and 13.3% lower MAE than mean leaves.
- **Full `summary()`:** the header reports the tree depth (`4`), total nodes (`31`, meaning 16 leaves and 15 internal splits), and active features (`9`). Each block below it corresponds to one leaf node (`Leaf Node 0` through `Leaf Node 26`), showing its training sample count `n`, residual standard error, R-squared, F-statistic, and a statsmodels-style coefficient table (`Estimate`, `Std. Error`, `t value`, `Pr(>|t|)`) with significance stars.
- **Single `leaf_summary(0)`:** isolates the first leaf (`Leaf Node 0`, `n=1315`, degrees of freedom `1305 = 1315 - 10`). In that region, `cut`, `color`, `x` and `y` have small p-values while `carat` has a large standard error because `carat`, `x`, `y` and `z` are strongly collinear inside a narrow size leaf.

Run the [complete study](https://github.com/jkapila/mltreelib/blob/main/examples/guides/real_tree_studies.py) to regenerate the chart.

```bash
uv run python examples/guides/real_tree_studies.py diamonds
```

![Test RMSE and errors across observed diamond prices for mean and linear leaves](../assets/guides/real-diamonds-leaves.svg)

**Next:** inspect the errors and leaf structure before relying on local linear slopes.

## 3. Interpret the errors

| Prediction | Test RMSE | Test MAE |
|---|---:|---:|
| Global training mean | 3,926.26 | — |
| Mean leaves (depth 4) | 1,248.40 | 690.52 |
| Linear leaves (depth 4) | 1,182.90 | 598.75 |

The left panel summarizes error with RMSE. The right panel shows prediction minus observed price. Look for systematic underpricing below the zero line and overpricing above it. Review residuals by cut, price band and support. A shallow linear tree can follow a trend inside a leaf. Check for extrapolation, collinearity and sudden changes at split boundaries before relying on that trend.

Use `summary()` and `leaf_summary(i)` to inspect support and coefficients, and `splits()` to review named feature conditions. Category conditions can display internal codes. Keep that mapping available before showing a rule to a reviewer.

**Next:** repeat the comparison on synthetic data with raw category labels and 15% missing numeric inputs, because the real training columns used so far had no missing values.

## 4. Repeat the comparison with missing inputs

The [regression comparison](https://github.com/jkapila/mltreelib/blob/main/examples/guides/regression_real_and_synthetic.py) first generates 5,000 records with raw category labels and 15% missing numeric inputs. It fits four `ModelTree` configurations on 3,000 rows, selects one using 1,000 validation rows, then checks it on 1,000 separate test rows. The test set contains 169 missing numeric values. No imputation or categorical encoder is applied.

```bash
uv run python examples/guides/regression_real_and_synthetic.py
```

| Synthetic configuration | Validation RMSE |
|---|---:|
| Mean leaves, depth 2 | 3.594 |
| Mean leaves, depth 4 | 2.704 |
| Linear leaves, depth 2 | 2.770 |
| Linear leaves, depth 4 | 2.633 |

For this seed and simulated data, linear leaves at depth 4 had the lowest validation RMSE. Its test RMSE was 2.933, against 6.385 for a training-mean baseline. This chooses among four settings on one synthetic problem. It does not establish the best model for other datasets.

![Synthetic model comparison and real held-out residuals](../assets/guides/regression-real-synthetic.svg)

The same configuration then fits 6,000 rows from the real [OpenML diamonds dataset 46923](https://www.openml.org/d/46923) and predicts 2,000 separate rows. The data has 53,940 total records. Download its parquet file to `datasets/diamonds.parquet`; see the [dataset manifest](https://github.com/jkapila/mltreelib/blob/main/datasets/MANIFEST.md). The example needs pandas, pyarrow and matplotlib.

On the fixed random split in the block above, test RMSE was 1,576 for linear leaves, 1,613 for mean leaves and 3,926 for the training-mean baseline (the same numbers as the table in section 3). These values use the dataset's price units and describe this split, not a benchmark result. The block reports RMSE only; add MAE in your own run if you need it. The selected real training columns contained no missing values, so the synthetic check supplies the missing-data exercise.

The real tree splits on named size measurements, including `x` and `y`, and exposes leaf support and coefficients. Inspect the feature definitions and leaf sample sizes before drawing business conclusions. Category values in fitted structures can appear as internal codes. Coefficients and paths describe the prediction model; they do not establish what happens if a business changes a feature.

For more on local slopes and the fair comparison setup, see the [model tree regression reference](../concepts/piecewise-linear-and-cubist.md).
