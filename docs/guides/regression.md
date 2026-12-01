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
Leaf Node 0 (Leaf ID 0) [n=1315] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 153.2310 on 1307.31 effective degrees of freedom
Multiple R-squared:  0.2775,  Adjusted R-squared:  0.2738
Effective df: 7.6886

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           -543.1376     425.3121      -1.28       0.2018
carat                   62.4231      44.8348       1.39       0.1641
cut                    -25.0783       5.1228      -4.90     1.103e-6 ***
color                   -9.0927       1.9813      -4.59     4.878e-6 ***
clarity                  0.1176       2.3026       0.05       0.9593
depth                  -10.4484       4.7199      -2.21       0.0270 *
table                    0.6016       2.7963       0.22       0.8297
x                     1221.9024      75.6974      16.14      < 2e-16 ***
y                     -874.0673      77.1084     -11.34      < 2e-16 ***
z                      136.5295      37.2876       3.66     2.607e-4 ***
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 1 (Leaf ID 1) [n=643] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 217.9001 on 635.03 effective degrees of freedom
Multiple R-squared:  0.1307,  Adjusted R-squared:  0.1211
Effective df: 7.9671

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           -488.5683     876.5509      -0.56       0.5775
carat                  419.0807      70.6553       5.93     4.937e-9 ***
cut                    -34.5405      10.6191      -3.25       0.0012 **
color                   -9.3236       3.8326      -2.43       0.0153 *
clarity                  6.1755       4.6389       1.33       0.1836
depth                  -35.1124       9.3025      -3.77     1.753e-4 ***
table                    8.6566       5.8030       1.49       0.1363
x                      251.3335      87.2251       2.88       0.0041 **
y                      -65.2036      98.2010      -0.66       0.5069
z                      715.8494      90.7233       7.89    1.332e-14 ***
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 3 (Leaf ID 2) [n=690] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 328.5706 on 682.36 effective degrees of freedom
Multiple R-squared:  0.2146,  Adjusted R-squared:  0.2069
Effective df: 7.6436

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -3188.1811    1112.7092      -2.87       0.0043 **
carat                  188.7778     110.5617       1.71       0.0882 .
cut                    -54.7186      14.5183      -3.77     1.781e-4 ***
color                  -30.8996       5.6703      -5.45     7.068e-8 ***
clarity                -34.9325       7.7851      -4.49     8.472e-6 ***
depth                    9.9225      10.6098       0.94       0.3500
table                   -8.4653       7.9263      -1.07       0.2859
x                      549.9681     164.6159       3.34     8.805e-4 ***
y                      195.1551     171.6715       1.14       0.2560
z                      287.9943      51.9497       5.54     4.235e-8 ***
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 4 (Leaf ID 3) [n=67] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 605.4355 on 60.13 effective degrees of freedom
Multiple R-squared:  0.3364,  Adjusted R-squared:  0.2716
Effective df: 6.8729

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -2741.0817    5821.1365      -0.47       0.6394
carat                   54.7573      83.6607       0.65       0.5153
cut                   -292.6692      92.1491      -3.18       0.0024 **
color                  -83.5138      32.9241      -2.54       0.0138 *
clarity                  8.0966      32.9685       0.25       0.8068
depth                  -26.2534      53.6434      -0.49       0.6263
table                   34.7508      49.7270       0.70       0.4874
x                      146.9274     258.3562       0.57       0.5717
y                      689.0188     259.4133       2.66       0.0101 *
z                      207.2262     131.8451       1.57       0.1213
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 7 (Leaf ID 4) [n=668] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 517.8694 on 659.75 effective degrees of freedom
Multiple R-squared:  0.2526,  Adjusted R-squared:  0.2444
Effective df: 8.2503

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -4538.9924    2329.3494      -1.95       0.0518 .
carat                 1226.6336     235.2195       5.21     2.465e-7 ***
cut                   -146.9060      22.5706      -6.51    1.501e-10 ***
color                  -34.3446       9.4770      -3.62     3.124e-4 ***
clarity                 38.0345      12.3785       3.07       0.0022 **
depth                   -0.0371      24.8062      -0.00       0.9988
table                   -6.7167      11.8537      -0.57       0.5712
x                     -123.9632     246.7398      -0.50       0.6156
y                      961.4225     257.8515       3.73     2.091e-4 ***
z                      595.0476     309.4168       1.92       0.0549 .
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 8 (Leaf ID 5) [n=125] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 294.4147 on 117.91 effective degrees of freedom
Multiple R-squared:  0.5385,  Adjusted R-squared:  0.5147
Effective df: 7.0913

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -5782.1486    2232.1917      -2.59       0.0108 *
carat                  251.4081      66.1301       3.80     2.290e-4 ***
cut                    -85.1396      26.2342      -3.25       0.0015 **
color                 -400.9120      58.0525      -6.91    2.692e-10 ***
clarity                 -2.4840      16.9562      -0.15       0.8838
depth                   26.8369      20.0302       1.34       0.1829
table                  -11.7324      13.6030      -0.86       0.3902
x                      571.2024     148.0909       3.86     1.875e-4 ***
y                      692.0117     149.8800       4.62     9.989e-6 ***
z                      384.7419      57.8528       6.65    9.612e-10 ***
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 10 (Leaf ID 6) [n=282] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 729.8969 on 274.60 effective degrees of freedom
Multiple R-squared:  0.1824,  Adjusted R-squared:  0.1633
Effective df: 7.3982

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -2387.6665    5552.9904      -0.43       0.6675
carat                 -195.1986     296.5934      -0.66       0.5110
cut                   -166.4033      40.7711      -4.08     5.874e-5 ***
color                  -33.3695      20.2033      -1.65       0.0997 .
clarity                 93.5445      26.9862       3.47     6.120e-4 ***
depth                   -0.8933      32.7930      -0.03       0.9783
table                   -5.2078      20.8860      -0.25       0.8033
x                    -1018.0624     430.8414      -2.36       0.0188 *
y                     1896.2624     445.7306       4.25     2.880e-5 ***
z                      419.8854     163.6785       2.57       0.0108 *
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 11 (Leaf ID 7) [n=62] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 393.7297 on 55.44 effective degrees of freedom
Multiple R-squared:  0.2234,  Adjusted R-squared:  0.1456
Effective df: 6.5561

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -2789.9568    5040.1223      -0.55       0.5821
carat                  137.8419      81.9241       1.68       0.0981 .
cut                    -56.3823      53.1906      -1.06       0.2937
color                 -235.0063     110.3064      -2.13       0.0376 *
clarity                 20.5655      39.3744       0.52       0.6035
depth                   10.9297      38.7428       0.28       0.7789
table                   -2.3788      24.8613      -0.10       0.9241
x                      174.9776     216.6259       0.81       0.4227
y                      698.7020     220.8435       3.16       0.0025 **
z                      254.2871     111.5729       2.28       0.0265 *
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 15 (Leaf ID 8) [n=566] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 547.6254 on 558.15 effective degrees of freedom
Multiple R-squared:  0.4087,  Adjusted R-squared:  0.4014
Effective df: 7.8523

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -9900.2560    2338.9552      -4.23     2.699e-5 ***
carat                  144.9288     312.5843       0.46       0.6431
cut                    -88.0813      23.9366      -3.68     2.561e-4 ***
color                  -92.4108      12.4110      -7.45    3.673e-13 ***
clarity                214.2194      15.5951      13.74      < 2e-16 ***
depth                   19.7113      17.6196       1.12       0.2637
table                    1.2800      13.2671       0.10       0.9232
x                       67.3546     274.1821       0.25       0.8060
y                     1535.8307     289.7444       5.30     1.665e-7 ***
z                      631.9341     106.6998       5.92     5.545e-9 ***
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 16 (Leaf ID 9) [n=186] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 791.9743 on 178.69 effective degrees of freedom
Multiple R-squared:  0.5742,  Adjusted R-squared:  0.5591
Effective df: 7.3114

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -27350.1292    5165.7648      -5.29     3.473e-7 ***
carat                 1506.3594     273.5280       5.51     1.254e-7 ***
cut                   -217.9846      69.9117      -3.12       0.0021 **
color                 -185.3506      32.3564      -5.73     4.225e-8 ***
clarity                320.0308      40.0504       7.99    1.599e-13 ***
depth                   80.0962      52.7884       1.52       0.1310
table                    0.6315      41.2885       0.02       0.9878
x                      792.6257     409.4810       1.94       0.0545 .
y                     2476.0583     417.8443       5.93     1.565e-8 ***
z                      929.5571     120.0667       7.74    6.992e-13 ***
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 18 (Leaf ID 10) [n=472] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 1336.7984 on 463.84 effective degrees of freedom
Multiple R-squared:  0.3607,  Adjusted R-squared:  0.3508
Effective df: 8.1649

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -8570.2590    6391.9111      -1.34       0.1806
carat                 2017.9860     739.4813       2.73       0.0066 **
cut                    -73.9609      66.8012      -1.11       0.2688
color                 -182.0096      28.4381      -6.40    3.803e-10 ***
clarity                317.1856      63.7368       4.98     9.141e-7 ***
depth                    0.1746      71.8636       0.00       0.9981
table                  -75.5745      37.5634      -2.01       0.0448 *
x                     -702.9133     721.9864      -0.97       0.3308
y                     2655.4229     727.2333       3.65     2.905e-4 ***
z                      996.9328     847.9984       1.18       0.2403
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 19 (Leaf ID 11) [n=213] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 2670.7129 on 205.41 effective degrees of freedom
Multiple R-squared:  0.2426,  Adjusted R-squared:  0.2183
Effective df: 7.5896

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           5779.8878   14439.7374       0.40       0.6894
carat                 -287.6203    1060.4922      -0.27       0.7865
cut                   -707.0816     200.1515      -3.53     5.079e-4 ***
color                 -155.0811      81.3097      -1.91       0.0579 .
clarity               -212.6185      67.3585      -3.16       0.0018 **
depth                 -136.9514     146.8777      -0.93       0.3522
table                  -27.1691     113.2257      -0.24       0.8106
x                    -2301.9697    1392.0067      -1.65       0.0997 .
y                     4393.2513    1444.9944       3.04       0.0027 **
z                      257.8596     720.8676       0.36       0.7209
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 22 (Leaf ID 12) [n=328] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 2153.1582 on 319.31 effective degrees of freedom
Multiple R-squared:  0.2907,  Adjusted R-squared:  0.2736
Effective df: 8.6939

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -21101.5050   12603.7775      -1.67       0.0951 .
carat                 2126.0826    1192.3707       1.78       0.0755 .
cut                   -197.9500     138.9264      -1.42       0.1552
color                 -366.0276      62.0553      -5.90     9.350e-9 ***
clarity                677.2131      96.2104       7.04    1.190e-11 ***
depth                  131.3057     110.0754       1.19       0.2338
table                  -90.9920      73.0502      -1.25       0.2138
x                      733.2343    1192.9082       0.61       0.5392
y                     2092.3167    1186.1911       1.76       0.0787 .
z                      822.4470     663.7715       1.24       0.2162
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 23 (Leaf ID 13) [n=130] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 3279.3951 on 122.59 effective degrees of freedom
Multiple R-squared:  0.1748,  Adjusted R-squared:  0.1316
Effective df: 7.4113

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          14584.8959   24738.6597       0.59       0.5566
carat                -2683.0682    1333.4854      -2.01       0.0464 *
cut                   -630.9787     337.2679      -1.87       0.0637 .
color                 -202.9782     154.6835      -1.31       0.1919
clarity               -307.4564     143.3258      -2.15       0.0339 *
depth                 -240.2536     216.2745      -1.11       0.2688
table                  -77.1346     166.8481      -0.46       0.6447
x                      965.9156    1721.3533       0.56       0.5757
y                     2434.9759    1767.8556       1.38       0.1709
z                     -262.7353     679.2753      -0.39       0.6996
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 25 (Leaf ID 14) [n=147] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 2652.0053 on 139.61 effective degrees of freedom
Multiple R-squared:  0.1097,  Adjusted R-squared:  0.0690
Effective df: 7.3888

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           3766.5871   23159.8477       0.16       0.8710
carat                  -57.8592    1375.0834      -0.04       0.9665
cut                   -550.0866     219.9648      -2.50       0.0135 *
color                 -274.6979     124.2982      -2.21       0.0287 *
clarity                159.6902     141.0155       1.13       0.2594
depth                  171.5109     176.0745       0.97       0.3317
table                  145.9058     114.1378       1.28       0.2033
x                    -2609.2727    1576.7355      -1.65       0.1002
y                     1704.8097    1510.4732       1.13       0.2610
z                       60.0807     626.6252       0.10       0.9238
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================


======================================================================
Leaf Node 26 (Leaf ID 15) [n=106] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 2272.2069 on 98.54 effective degrees of freedom
Multiple R-squared:  0.1596,  Adjusted R-squared:  0.1045
Effective df: 7.4606

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          36746.7296   18089.0541       2.03       0.0449 *
carat                 -301.4440    1192.7540      -0.25       0.8010
cut                   -460.2091     237.6465      -1.94       0.0557 .
color                  -36.2874     135.3858      -0.27       0.7892
clarity               -151.9387     147.7065      -1.03       0.3062
depth                 -313.5761     158.4316      -1.98       0.0506 .
table                 -226.7676     153.7131      -1.48       0.1433
x                     -627.9815    1115.1874      -0.56       0.5746
y                     2018.0743    1132.7660       1.78       0.0779 .
z                      255.5905     304.9838       0.84       0.4040
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================



=== Leaf 0 leaf_summary(0) ===
======================================================================
Leaf Node 0 (Leaf ID 0) [n=1315] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 153.2310 on 1307.31 effective degrees of freedom
Multiple R-squared:  0.2775,  Adjusted R-squared:  0.2738
Effective df: 7.6886

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           -543.1376     425.3121      -1.28       0.2018
carat                   62.4231      44.8348       1.39       0.1641
cut                    -25.0783       5.1228      -4.90     1.103e-6 ***
color                   -9.0927       1.9813      -4.59     4.878e-6 ***
clarity                  0.1176       2.3026       0.05       0.9593
depth                  -10.4484       4.7199      -2.21       0.0270 *
table                    0.6016       2.7963       0.22       0.8297
x                     1221.9024      75.6974      16.14      < 2e-16 ***
y                     -874.0673      77.1084     -11.34      < 2e-16 ***
z                      136.5295      37.2876       3.66     2.607e-4 ***
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================
```

**What to read in the output:**

- **Test metrics:** the global training-mean baseline gives RMSE 3,926.26. At depth 4, mean leaves drop RMSE to 1,248.40 (MAE 690.52, R² 0.8988), and linear leaves drop it further to 1,182.90 (MAE 598.75, R² 0.9092) — about 5.2% lower RMSE and 13.3% lower MAE than mean leaves.
- **Full `summary()`:** the header reports the tree depth (`4`), total nodes (`31`, meaning 16 leaves and 15 internal splits), and active features (`9`). Each block below it corresponds to one leaf node (`Leaf Node 0` through `Leaf Node 26`). The default `l2=0.5` makes every leaf a ridge fit, so each block shows its training sample count `n`, residual standard error, R-squared, adjusted R-squared, the effective degrees of freedom `tr(H)` and a coefficient table (`Estimate`, `Std. Error`, `t value`, `Pr(>|t|)`) with significance stars. The estimates are shrunk toward zero (biased); standard errors, t and p values use the ridge covariance `σ̂² (X'X + λI)⁻¹ X'X (X'X + λI)⁻¹` with `σ̂² = RSS / (n − tr(H))` (Cule, Vineis and De Iorio 2011). The intercept is not penalized and the penalty acts on the unstandardized columns. Set `l2=0` for the classical OLS table with an F-statistic. With `l1 > 0` a leaf prints its coefficients, the nonzero count, R-squared and adjusted R-squared, and states that p-values are not reported because naive inference is invalid after l1 selection.
- **Single `leaf_summary(0)`:** isolates the first leaf (`Leaf Node 0`, `n=1315`, effective degrees of freedom `7.69`, so the residual degrees of freedom are `1315 - 7.69 = 1307.31`). In that region, `cut`, `color`, `x` and `y` have small p-values while `carat` has a large standard error because `carat`, `x`, `y` and `z` are strongly collinear inside a narrow size leaf.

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

On the fixed random split in the block above, the selected linear-leaf tree (depth 4, `min_rows=30`) had test RMSE 1,225 and MAE 642, against 3,982 and 3,013 for the training-mean baseline. Section 3 uses `min_rows=40` and `prune="none"`, so its table (1,183 for linear leaves) differs. These values use the dataset's price units and describe this split, not a benchmark result. The selected real training columns contained no missing values, so the synthetic check supplies the missing-data exercise.

The real tree splits on named size measurements, including `x` and `y`, and exposes leaf support and coefficients. Inspect the feature definitions and leaf sample sizes before drawing business conclusions. Category values in fitted structures can appear as internal codes. Coefficients and paths describe the prediction model; they do not establish what happens if a business changes a feature.

For more on local slopes and the fair comparison setup, see the [model tree regression reference](../concepts/piecewise-linear-and-cubist.md).
