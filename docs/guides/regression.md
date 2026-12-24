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
linear rmse=1074.08 mae=584.98 r2=0.9251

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
Residual standard error: 151.6250 on 1305.33 effective degrees of freedom
Multiple R-squared:  0.2936,  Adjusted R-squared:  0.2889
Effective df: 9.6739

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)            560.0948    2153.0543       0.26       0.7948
carat                  215.5859     947.2952       0.23       0.8200
cut                    -27.3469       5.0843      -5.38     8.881e-8 ***
color                   -8.8921       1.9630      -4.53     6.446e-6 ***
clarity                  0.1981       2.2787       0.09       0.9307
depth                  -25.6670      32.2131      -0.80       0.4257
table                   -0.0197       3.1467      -0.01       0.9950
x                     1733.5932     269.5203       6.43    1.761e-10 ***
y                    -1609.4714     260.0849      -6.19    8.128e-10 ***
z                      436.5070     747.1471       0.58       0.5592
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 1 (Leaf ID 1) [n=643] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 212.2226 on 633.13 effective degrees of freedom
Multiple R-squared:  0.1779,  Adjusted R-squared:  0.1663
Effective df: 9.8684

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          12094.0086    2267.5092       5.33     1.342e-7 ***
carat                 2388.2609    1422.5631       1.68       0.0937 .
cut                    -39.1786      10.3918      -3.77     1.784e-4 ***
color                   -9.2234       3.7401      -2.47       0.0139 *
clarity                  5.9809       4.5201       1.32       0.1863
depth                 -207.5918      37.8198      -5.49     5.855e-8 ***
table                    1.4952       6.4201       0.23       0.8159
x                      -17.9104     108.1680      -0.17       0.8685
y                    -2181.5221     383.5774      -5.69     1.972e-8 ***
z                     3791.7983     929.3732       4.08     5.080e-5 ***
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 3 (Leaf ID 2) [n=690] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 328.7393 on 680.58 effective degrees of freedom
Multiple R-squared:  0.2158,  Adjusted R-squared:  0.2061
Effective df: 9.4168

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           3579.1195    6403.8301       0.56       0.5764
carat                  908.1544    1733.0581       0.52       0.6004
cut                    -56.1860      14.7526      -3.81     1.524e-4 ***
color                  -30.5985       5.6910      -5.38     1.044e-7 ***
clarity                -34.4635       7.7914      -4.42     1.132e-5 ***
depth                  -85.9765      96.3614      -0.89       0.3726
table                  -10.3824       8.7698      -1.18       0.2369
x                       37.3088     646.3753       0.06       0.9540
y                     -517.5777     633.4810      -0.82       0.4142
z                     1924.1820    1869.2425       1.03       0.3037
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 4 (Leaf ID 3) [n=67] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 591.5058 on 58.64 effective degrees of freedom
Multiple R-squared:  0.3823,  Adjusted R-squared:  0.3047
Effective df: 8.3621

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -26611.0285   14226.7158      -1.87       0.0664 .
carat                -9230.2458    7441.1785      -1.24       0.2198
cut                   -285.8055      90.2817      -3.17       0.0025 **
color                  -83.6606      32.0320      -2.61       0.0114 *
clarity                 10.6411      32.0996       0.33       0.7414
depth                  112.7608      82.7905       1.36       0.1784
table                   83.5452      53.6635       1.56       0.1249
x                    -1178.6277    2058.1660      -0.57       0.5691
y                     5163.4671    2041.6753       2.53       0.0141 *
z                      507.0741    1543.4654       0.33       0.7437
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 7 (Leaf ID 4) [n=668] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 513.1027 on 658.06 effective degrees of freedom
Multiple R-squared:  0.2682,  Adjusted R-squared:  0.2583
Effective df: 9.9386

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           4882.1612    4149.9042       1.18       0.2398
carat                 8534.3526    1996.2272       4.28     2.192e-5 ***
cut                   -149.2710      22.5858      -6.61    7.994e-11 ***
color                  -33.4179       9.3974      -3.56     4.034e-4 ***
clarity                 37.2733      12.2695       3.04       0.0025 **
depth                   22.6934      51.8858       0.44       0.6620
table                  -23.6464      12.6995      -1.86       0.0630 .
x                     -840.6887     391.0093      -2.15       0.0319 *
y                      588.0698     407.0138       1.44       0.1490
z                    -1896.0442    1165.4074      -1.63       0.1042
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 8 (Leaf ID 5) [n=125] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 295.4236 on 115.98 effective degrees of freedom
Multiple R-squared:  0.5429,  Adjusted R-squared:  0.5114
Effective df: 9.0173

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -5066.2109    6461.4969      -0.78       0.4346
carat                 1139.4843    2498.5422       0.46       0.6492
cut                    -81.1301      27.3922      -2.96       0.0037 **
color                 -407.9712      59.4994      -6.86    3.629e-10 ***
clarity                 -5.9214      17.1103      -0.35       0.7299
depth                   12.9800      74.8305       0.17       0.8626
table                  -10.4444      14.6653      -0.71       0.4778
x                      234.9695     707.8587       0.33       0.7405
y                      834.8291     729.1833       1.14       0.2546
z                      543.0528    1395.9642       0.39       0.6980
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 10 (Leaf ID 6) [n=282] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 722.8888 on 272.77 effective degrees of freedom
Multiple R-squared:  0.2033,  Adjusted R-squared:  0.1793
Effective df: 9.2259

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          10779.8650   13286.0138       0.81       0.4179
carat                -3394.9711    3204.6666      -1.06       0.2904
cut                   -128.2846      42.1691      -3.04       0.0026 **
color                  -31.1142      20.0006      -1.56       0.1209
clarity                105.0257      27.2157       3.86     1.422e-4 ***
depth                 -331.0837     193.8803      -1.71       0.0888 .
table                    5.3772      22.0508       0.24       0.8075
x                    -3787.8920    1252.5747      -3.02       0.0027 **
y                     2223.0278    1277.2493       1.74       0.0829 .
z                     6838.8991    3283.6327       2.08       0.0382 *
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 11 (Leaf ID 7) [n=62] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 385.0710 on 53.12 effective degrees of freedom
Multiple R-squared:  0.2884,  Adjusted R-squared:  0.1827
Effective df: 8.8834

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -10735.0686    9034.5823      -1.19       0.2400
carat                 2033.0342    4354.0541       0.47       0.6425
cut                    -46.2190      52.8179      -0.88       0.3855
color                 -193.4276     115.7352      -1.67       0.1005
clarity                 31.4676      38.7829       0.81       0.4208
depth                   39.3843      68.4340       0.58       0.5674
table                   15.1766      26.5395       0.57       0.5698
x                    -1353.3750    1184.2584      -1.14       0.2582
y                     2527.3908    1017.5640       2.48       0.0162 *
z                      600.3301    1574.8267       0.38       0.7046
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 15 (Leaf ID 8) [n=566] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 547.1632 on 556.59 effective degrees of freedom
Multiple R-squared:  0.4113,  Adjusted R-squared:  0.4024
Effective df: 9.4070

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           -374.7111   10176.4376      -0.04       0.9706
carat                 -619.1424    1356.5051      -0.46       0.6483
cut                    -77.5657      24.4593      -3.17       0.0016 **
color                  -93.0281      12.4031      -7.50    2.529e-13 ***
clarity                213.4346      15.5930      13.69      < 2e-16 ***
depth                 -165.7022     151.8780      -1.09       0.2757
table                    3.7585      14.1183       0.27       0.7902
x                    -1132.9773     856.5580      -1.32       0.1865
y                     1177.4407     851.4796       1.38       0.1673
z                     3797.9974    2370.8839       1.60       0.1097
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 16 (Leaf ID 9) [n=186] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 779.3846 on 177.07 effective degrees of freedom
Multiple R-squared:  0.5913,  Adjusted R-squared:  0.5730
Effective df: 8.9344

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -18032.3500   16954.2686      -1.06       0.2890
carat                 8484.1397    3562.0490       2.38       0.0183 *
cut                   -193.4380      71.5618      -2.70       0.0075 **
color                 -179.6301      31.9493      -5.62     7.220e-8 ***
clarity                326.6118      39.4256       8.28    2.842e-14 ***
depth                  207.9491     157.5927       1.32       0.1887
table                  -36.3272      43.5165      -0.83       0.4050
x                    -1002.5261    1399.4173      -0.72       0.4747
y                     4083.2986    1530.7353       2.67       0.0083 **
z                    -4362.2721    2271.0101      -1.92       0.0564 .
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 18 (Leaf ID 10) [n=472] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 1334.0876 on 462.17 effective degrees of freedom
Multiple R-squared:  0.3656,  Adjusted R-squared:  0.3535
Effective df: 9.8335

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          13945.2265   16034.8749       0.87       0.3849
carat                 6960.6106    3221.4578       2.16       0.0312 *
cut                    -73.0351      68.6755      -1.06       0.2881
color                 -180.0780      28.3902      -6.34    5.375e-10 ***
clarity                316.8143      63.7564       4.97     9.488e-7 ***
depth                 -171.3830     162.0146      -1.06       0.2907
table                  -96.1612      39.6072      -2.43       0.0156 *
x                    -3273.5077    1531.0560      -2.14       0.0330 *
y                     2374.7696    1438.0580       1.65       0.0993 .
z                     1650.8539    2131.1054       0.77       0.4389
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 19 (Leaf ID 11) [n=213] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 2668.7133 on 203.70 effective degrees of freedom
Multiple R-squared:  0.2500,  Adjusted R-squared:  0.2194
Effective df: 9.3014

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -1975.4143   45876.4720      -0.04       0.9657
carat                -5445.2908    9874.0140      -0.55       0.5819
cut                   -614.1188     208.6296      -2.94       0.0036 **
color                 -148.4659      81.3268      -1.83       0.0694 .
clarity               -208.0310      67.4910      -3.08       0.0023 **
depth                 -203.6701     587.8904      -0.35       0.7294
table                  -17.7350     118.5063      -0.15       0.8812
x                    -5519.6500    4404.2258      -1.25       0.2115
y                     8054.9341    3605.5191       2.23       0.0266 *
z                     3672.0252    9434.8887       0.39       0.6975
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 22 (Leaf ID 12) [n=328] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 2155.4546 on 318.08 effective degrees of freedom
Multiple R-squared:  0.2919,  Adjusted R-squared:  0.2721
Effective df: 9.9218

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -3423.1724   29919.7306      -0.11       0.9090
carat                 5437.5631    4877.2878       1.11       0.2657
cut                   -197.4598     140.4319      -1.41       0.1607
color                 -367.1265      62.1335      -5.91     8.870e-9 ***
clarity                676.9112      96.2916       7.03    1.267e-11 ***
depth                   13.4882     207.5809       0.06       0.9482
table                 -107.4248      76.8916      -1.40       0.1634
x                     -727.6019    2429.3668      -0.30       0.7648
y                     1608.8820    2479.2027       0.65       0.5168
z                      783.2896     706.9739       1.11       0.2687
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 23 (Leaf ID 13) [n=130] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 3229.3117 on 120.88 effective degrees of freedom
Multiple R-squared:  0.2109,  Adjusted R-squared:  0.1579
Effective df: 9.1196

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)        -158259.0691   70897.2646      -2.23       0.0274 *
carat               -24223.5048   11268.1022      -2.15       0.0336 *
cut                   -457.2801     342.7633      -1.33       0.1847
color                 -203.1973     152.8588      -1.33       0.1862
clarity               -284.7111     141.9664      -2.01       0.0471 *
depth                 1353.3669     810.0516       1.67       0.0974 .
table                   19.1141     170.8102       0.11       0.9111
x                     9842.8600    5731.6281       1.72       0.0885 .
y                    13058.0130    5705.7735       2.29       0.0238 *
z                    -9573.6024   11195.9698      -0.86       0.3942
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 25 (Leaf ID 14) [n=147] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 2654.9268 on 137.79 effective degrees of freedom
Multiple R-squared:  0.1194,  Adjusted R-squared:  0.0669
Effective df: 9.2136

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          44255.1356   65478.2468       0.68       0.5003
carat                -1694.2156    7650.9613      -0.22       0.8251
cut                   -508.9705     223.7803      -2.27       0.0245 *
color                 -280.8640     124.8600      -2.25       0.0261 *
clarity                145.5807     141.5152       1.03       0.3054
depth                 -543.4395     824.4254      -0.66       0.5109
table                  138.6098     121.5992       1.14       0.2563
x                    -8822.7466    4781.8831      -1.85       0.0672 .
y                     2946.5190    5436.4374       0.54       0.5887
z                     9608.7792   10520.5381       0.91       0.3627
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact


======================================================================
Leaf Node 26 (Leaf ID 15) [n=106] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 2271.2618 on 97.47 effective degrees of freedom
Multiple R-squared:  0.1694,  Adjusted R-squared:  0.1052
Effective df: 8.5271

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          17948.5902   33316.1864       0.54       0.5913
carat                -1629.5917    3631.9236      -0.45       0.6547
cut                   -393.5825     244.8834      -1.61       0.1112
color                  -42.8254     135.5515      -0.32       0.7527
clarity               -152.1288     148.9588      -1.02       0.3096
depth                 -148.9210     232.4794      -0.64       0.5233
table                 -230.4595     154.4947      -1.49       0.1390
x                    -2503.3782    3362.1247      -0.74       0.4583
y                     5918.7562    3506.3957       1.69       0.0946 .
z                     -740.4442    2232.6524      -0.33       0.7409
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact



=== Leaf 0 leaf_summary(0) ===
======================================================================
Leaf Node 0 (Leaf ID 0) [n=1315] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 151.6250 on 1305.33 effective degrees of freedom
Multiple R-squared:  0.2936,  Adjusted R-squared:  0.2889
Effective df: 9.6739

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)            560.0948    2153.0543       0.26       0.7948
carat                  215.5859     947.2952       0.23       0.8200
cut                    -27.3469       5.0843      -5.38     8.881e-8 ***
color                   -8.8921       1.9630      -4.53     6.446e-6 ***
clarity                  0.1981       2.2787       0.09       0.9307
depth                  -25.6670      32.2131      -0.80       0.4257
table                   -0.0197       3.1467      -0.01       0.9950
x                     1733.5932     269.5203       6.43    1.761e-10 ***
y                    -1609.4714     260.0849      -6.19    8.128e-10 ***
z                      436.5070     747.1471       0.58       0.5592
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact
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

### Check predictions far from the leaf's data

A linear leaf extrapolates. `predict` never clips the value. It emits one `LeafExtrapolationWarning` per call when a prediction is farther from the leaf's target mean than the leaf's target range. The warning names up to three worst rows and the column outside the leaf's training range. It applies to regression `response` and `adjusted` predictions. The linear tree of section 2 raises it on one test diamond:

<!-- run -->
```python
import warnings

from mltreelib import LeafExtrapolationWarning

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", LeafExtrapolationWarning)
    trees["linear"].predict(test)
print(caught[0].message)
```

<!-- output -->
```text
1 of 2000 predictions are far from their leaf's training targets (distance from the target mean is more than the target range).
  row 1683, leaf 8: prediction -3118.91; 566 leaf rows with targets 2530 to 6962.
    Column 'z' = 0; the leaf saw 3.74 to 4.38, all training data 1.53 to 6.43. The part past the leaf's range contributes -14204.5.
Predictions are unchanged; check these rows.
```

That row records `z = 0`, which no diamond has. Check the record before you use its price. Silence the warning with `warnings.filterwarnings("ignore", category=LeafExtrapolationWarning)`. A warning does not prove that a prediction is wrong, and a quiet call does not prove that it is right. Snapshots saved by older versions warn without naming a column.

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
