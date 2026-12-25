# Decision tree regression in Python: estimate diamond prices

Predict the listed price of a diamond from its measurements and grading labels. Compare a simple baseline and two tree configurations. Inspect the largest errors before using the score for a pricing decision.

## 1. Get the data and make the split

`Dataset.load("diamonds", target="price")` reads the [OpenML diamonds dataset 46923](https://www.openml.org/d/46923) (53,940 records) and marks `price` as the target. The input includes numeric measurements such as carat and raw labels for cut, color and clarity. Keep those labels as strings; the tree routes categories natively.

Take a seeded 8,000-row subset, then split it into 6,000 training rows and 2,000 held-out test rows. A production pricing study needs a split that respects listing date, seller and repeated items where available.

**Next:** fit mean-leaf and linear-leaf trees at depth 4 on the 6,000 training rows, score the 2,000 test rows with `MetricsReport`, and print `summary()` and `leaf_summary(0)`.

## 2. Fit, score and inspect the tree

This snippet loads the dataset with `Dataset.load`, makes a seeded 6,000 / 2,000 split, fits both a mean-leaf tree and a linear-leaf tree at `max_depth=4` (`min_rows=40`, `prune="none"`), and evaluates both against a training-mean baseline using `MetricsReport`. We use depth 4 because a shallower depth-2 tree leaves too much price variation inside each leaf for local slopes to matter, whereas depth 4 gives linear leaves enough room to lower test RMSE by about 37% without extra tuning. It then prints the full `summary()` of the linear-leaf tree and a single leaf's `leaf_summary(0)`.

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
linear rmse=781.29 mae=330.48 r2=0.9604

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
        18) clarity in {VS2,SI1,VS1,VVS2,SI2} 690 9.378918e+07 1644.4681 *
        19) clarity not-in {VS2,SI1,VS1,VVS2,SI2} 67 3.321397e+07 2213.9104 *
     5) y > 5.51 1137 8.321255e+08 3062.1469  
      10) carat <= 0.83 793 2.893800e+08 2712.5145  
        20) color in {F,E,G,H,D} 668 2.367482e+08 2797.3293 *
        21) color not-in {F,E,G,H,D} 125 2.214698e+07 2259.2640 *
      11) carat > 0.83 344 2.223411e+08 3868.1308  
        22) color in {G,F,E,H,D} 282 1.789247e+08 4011.9184 *
        23) color not-in {G,F,E,H,D} 62 1.106752e+07 3214.1290 *
   3) carat > 0.98 2148 3.326574e+10 8201.8031  
     6) y <= 7.18 1437 6.682242e+09 6153.3257  
      12) clarity in {SI2,SI1} 752 8.153484e+08 4985.9761  
        24) y <= 6.75 566 2.830683e+08 4643.0654 *
        25) y > 6.75 186 2.631989e+08 6029.4570 *
      13) clarity not-in {SI2,SI1} 685 3.717154e+09 7434.8540  
        26) clarity in {VS2,VS1} 472 1.296581e+09 6868.8962 *
        27) clarity not-in {VS2,VS1} 213 1.934366e+09 8688.9953 *
     7) y > 7.18 711 8.366209e+09 12341.9747  
      14) x <= 7.84 458 4.067234e+09 10946.8537  
        28) clarity in {SI1,VS2,SI2} 328 2.087058e+09 10371.4573 *
        29) clarity not-in {SI1,VS2,SI2} 130 1.597589e+09 12398.6231 *
      15) x > 7.84 253 1.793799e+09 14867.5296  
        30) y <= 8.17 147 1.102922e+09 14373.8367 *
        31) y > 8.17 106 6.053609e+08 15552.1792 *


======================================================================
Leaf Node 0 (Leaf ID 0) [n=1315] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 74.9894 on 1291.83 effective degrees of freedom
Multiple R-squared:  0.8290,  Adjusted R-squared:  0.8261
Effective df: 23.1671

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -2493.2169    1069.9318      -2.33       0.0199 *
carat                 1016.1795     473.5712       2.15       0.0321 *
cut[Fair]               -4.9935      27.1014      -0.18       0.8538
cut[Good]              -46.5712       9.4643      -4.92     9.734e-7 ***
cut[Premium]            -5.3188       6.8445      -0.78       0.4372
cut[Very Good]         -39.1111       6.1942      -6.31    3.727e-10 ***
color[D]                31.3886       6.7905       4.62     4.172e-6 ***
color[F]               -29.2788       6.8280      -4.29     1.937e-5 ***
color[G]               -82.2123       6.3813     -12.88      < 2e-16 ***
color[H]              -141.7062       7.0329     -20.15      < 2e-16 ***
color[I]              -222.0056       8.9396     -24.83      < 2e-16 ***
color[J]              -258.9129      15.7513     -16.44      < 2e-16 ***
clarity[I1]           -243.7394      50.0650      -4.87     1.263e-6 ***
clarity[IF]            276.4502       8.9787      30.79      < 2e-16 ***
clarity[SI1]          -106.9260       6.4778     -16.51      < 2e-16 ***
clarity[SI2]          -212.6064      10.8708     -19.56      < 2e-16 ***
clarity[VS1]            31.2525       6.5670       4.76     2.165e-6 ***
clarity[VVS1]          194.2831       7.0596      27.52      < 2e-16 ***
clarity[VVS2]          125.9419       7.3222      17.20      < 2e-16 ***
depth                   14.5551      15.9966       0.91       0.3631
table                    2.3439       1.6168       1.45       0.1474
x                     2096.0111     135.3964      15.48      < 2e-16 ***
y                    -1609.7877     130.9420     -12.29      < 2e-16 ***
z                      -86.8538     370.8435      -0.23       0.8149
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Ideal, color=E, clarity=VS2)


======================================================================
Leaf Node 1 (Leaf ID 1) [n=643] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 122.9878 on 619.45 effective degrees of freedom
Multiple R-squared:  0.7299,  Adjusted R-squared:  0.7200
Effective df: 23.5481

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          12217.4753    1426.8096       8.56      < 2e-16 ***
carat                 4901.8753     835.2386       5.87     7.153e-9 ***
cut[Fair]              -53.0431      39.2890      -1.35       0.1775
cut[Good]              -39.1011      22.7437      -1.72       0.0861 .
cut[Premium]           -10.3778      16.1742      -0.64       0.5214
cut[Very Good]         -48.1891      14.8816      -3.24       0.0013 **
color[D]               143.0503      16.2278       8.82      < 2e-16 ***
color[E]                84.1865      14.7495       5.71     1.776e-8 ***
color[F]                87.8645      14.7447       5.96     4.258e-9 ***
color[H]               -29.9242      18.6453      -1.60       0.1090
color[I]              -129.2528      20.9219      -6.18     1.177e-9 ***
color[J]              -221.0082      27.4213      -8.06    3.997e-15 ***
clarity[I1]            -66.4613      46.3761      -1.43       0.1523
clarity[IF]            529.6193      24.7116      21.43      < 2e-16 ***
clarity[SI2]          -122.4237      19.1633      -6.39    3.293e-10 ***
clarity[VS1]           196.8906      15.3490      12.83      < 2e-16 ***
clarity[VS2]           128.7519      14.9767       8.60      < 2e-16 ***
clarity[VVS1]          378.5073      17.8293      21.23      < 2e-16 ***
clarity[VVS2]          272.3400      16.7992      16.21      < 2e-16 ***
depth                 -177.7741      23.3988      -7.60    1.119e-13 ***
table                   -3.4564       3.8345      -0.90       0.3677
x                      -31.2248      64.0573      -0.49       0.6261
y                    -2227.3145     241.2935      -9.23      < 2e-16 ***
z                     2892.0723     557.3706       5.19     2.873e-7 ***
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Ideal, color=G, clarity=SI1)


======================================================================
Leaf Node 3 (Leaf ID 2) [n=690] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 154.1650 on 669.77 effective degrees of freedom
Multiple R-squared:  0.8303,  Adjusted R-squared:  0.8254
Effective df: 20.2258

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           2467.5190    3002.9872       0.82       0.4115
carat                 3694.9912     823.0213       4.49     8.403e-6 ***
cut[Fair]              -50.5178      44.7764      -1.13       0.2596
cut[Good]             -120.6801      25.6281      -4.71     3.029e-6 ***
cut[Premium]           -42.3787      19.2749      -2.20       0.0282 *
cut[Very Good]         -55.8878      17.2603      -3.24       0.0013 **
color[D]                99.5765      18.5925       5.36     1.173e-7 ***
color[F]               -44.4903      17.4033      -2.56       0.0108 *
color[G]              -205.6673      17.6859     -11.63      < 2e-16 ***
color[H]              -305.5794      22.2909     -13.71      < 2e-16 ***
color[I]              -538.9096      28.6708     -18.80      < 2e-16 ***
color[J]              -592.7030      38.6749     -15.33      < 2e-16 ***
clarity[SI1]          -227.7119      15.6441     -14.56      < 2e-16 ***
clarity[SI2]          -467.6536      21.0680     -22.20      < 2e-16 ***
clarity[VS1]           161.6891      17.8238       9.07      < 2e-16 ***
clarity[VVS2]          463.6438      19.8006      23.42      < 2e-16 ***
depth                  -29.4739      45.1252      -0.65       0.5139
table                   -5.8962       4.1987      -1.40       0.1607
x                      126.3852     307.2852       0.41       0.6810
y                     -495.6530     304.4486      -1.63       0.1040
z                      441.1854     876.3662       0.50       0.6148
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Ideal, color=E, clarity=VS2)


======================================================================
Leaf Node 4 (Leaf ID 3) [n=67] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 281.4058 on 51.67 effective degrees of freedom
Multiple R-squared:  0.8768,  Adjusted R-squared:  0.8426
Effective df: 15.3268

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -12176.8420    6583.7184      -1.85       0.0701 .
carat                   24.0886    3508.5589       0.01       0.9945
cut[Fair]             -226.9970     183.9653      -1.23       0.2228
cut[Good]             -161.0516     173.0932      -0.93       0.3565
cut[Premium]          -118.3294     145.2857      -0.81       0.4191
cut[Very Good]        -349.1971      92.0446      -3.79     3.905e-4 ***
color[D]              1098.4997     108.9290      10.08    8.349e-14 ***
color[E]               727.9046     116.8242       6.23     8.494e-8 ***
color[F]               416.7208      93.5687       4.45     4.543e-5 ***
color[H]              -201.6812     133.7920      -1.51       0.1378
color[I]              -372.6462     112.0754      -3.32       0.0016 **
color[J]              -517.6735     188.7238      -2.74       0.0083 **
clarity[I1]          -1515.4886     144.2029     -10.51    1.954e-14 ***
clarity[IF]            222.4068      77.5973       2.87       0.0060 **
depth                   19.4676      38.8742       0.50       0.6186
table                   51.0712      25.4509       2.01       0.0500 .
x                      282.5372    1051.3132       0.27       0.7892
y                     1280.2469    1062.6618       1.20       0.2338
z                      630.0260     728.3149       0.87       0.3910
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Ideal, color=G, clarity=VVS1)


======================================================================
Leaf Node 7 (Leaf ID 4) [n=668] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 291.6351 on 646.32 effective degrees of freedom
Multiple R-squared:  0.7678,  Adjusted R-squared:  0.7604
Effective df: 21.6805

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)            364.8933    2381.6173       0.15       0.8783
carat                 7615.7863    1151.8547       6.61    7.959e-11 ***
cut[Fair]             -313.9739      72.9384      -4.30     1.932e-5 ***
cut[Good]             -267.8332      46.6963      -5.74     1.493e-8 ***
cut[Premium]          -207.5628      35.6999      -5.81     9.583e-9 ***
cut[Very Good]        -169.8504      31.2550      -5.43     7.800e-8 ***
color[D]               266.8958      36.9630       7.22    1.459e-12 ***
color[E]               166.5238      32.0089       5.20     2.644e-7 ***
color[G]              -215.5438      33.9466      -6.35    4.071e-10 ***
color[H]              -356.3925      37.0692      -9.61      < 2e-16 ***
clarity[I1]           -847.9513     112.5503      -7.53    1.665e-13 ***
clarity[IF]           1136.8824      76.6740      14.83      < 2e-16 ***
clarity[SI2]          -321.6094      33.7825      -9.52      < 2e-16 ***
clarity[VS1]           537.5119      34.1540      15.74      < 2e-16 ***
clarity[VS2]           281.8113      32.4464       8.69      < 2e-16 ***
clarity[VVS1]         1095.7928      55.7352      19.66      < 2e-16 ***
clarity[VVS2]          827.4221      50.1284      16.51      < 2e-16 ***
depth                   -8.0044      29.6820      -0.27       0.7875
table                  -14.2914       7.3031      -1.96       0.0508 .
x                     -328.7393     233.3289      -1.41       0.1593
y                      311.9952     240.4898       1.30       0.1950
z                     -489.9647     668.1780      -0.73       0.4637
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Ideal, color=F, clarity=SI1)


======================================================================
Leaf Node 8 (Leaf ID 5) [n=125] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 233.4941 on 108.89 effective degrees of freedom
Multiple R-squared:  0.7320,  Adjusted R-squared:  0.6947
Effective df: 16.1138

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -7548.6475    5089.7626      -1.48       0.1409
carat                 2395.9083    1981.8426       1.21       0.2293
cut[Fair]             -384.1377     109.1708      -3.52     6.341e-4 ***
cut[Good]             -191.8709      75.3351      -2.55       0.0123 *
cut[Premium]          -239.3083      65.0763      -3.68     3.678e-4 ***
cut[Very Good]        -203.7877      54.5361      -3.74     2.987e-4 ***
color[J]              -397.8775      47.4990      -8.38    2.089e-13 ***
clarity[IF]            316.7387     157.1107       2.02       0.0463 *
clarity[SI2]          -219.8768      84.5789      -2.60       0.0106 *
clarity[VS1]           275.1005      57.5586       4.78     5.532e-6 ***
clarity[VS2]           126.2250      55.6781       2.27       0.0254 *
clarity[VVS1]          375.8569      90.8483       4.14     6.947e-5 ***
clarity[VVS2]          322.3904      70.9818       4.54     1.447e-5 ***
depth                   32.6031      57.6241       0.57       0.5727
table                    4.2550      11.9405       0.36       0.7223
x                      130.1091     572.5789       0.23       0.8207
y                      872.1512     595.7001       1.46       0.1461
z                       25.0151    1074.9265       0.02       0.9815
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Ideal, color=I, clarity=SI1)


======================================================================
Leaf Node 10 (Leaf ID 6) [n=282] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 386.3780 on 261.66 effective degrees of freedom
Multiple R-squared:  0.7817,  Adjusted R-squared:  0.7655
Effective df: 20.3369

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           6434.6775    6918.2690       0.93       0.3532
carat                 6819.2682    1798.4892       3.79     1.858e-4 ***
cut[Fair]             -398.5117      95.8802      -4.16     4.385e-5 ***
cut[Good]             -172.4371      71.4432      -2.41       0.0165 *
cut[Ideal]             348.1323      75.5574       4.61     6.371e-6 ***
cut[Premium]            37.2335      70.1603       0.53       0.5961
color[D]               608.3466      75.8651       8.02    3.575e-14 ***
color[E]               366.6662      70.0795       5.23     3.438e-7 ***
color[F]               332.0171      67.2254       4.94     1.402e-6 ***
color[H]              -239.8279      72.3310      -3.32       0.0010 **
clarity[I1]          -1163.0548     149.9604      -7.76    1.963e-13 ***
clarity[IF]           1366.9324     259.5866       5.27     2.914e-7 ***
clarity[SI1]           495.6790      56.2576       8.81    2.220e-16 ***
clarity[VS1]          1254.0689      80.8401      15.51      < 2e-16 ***
clarity[VS2]           966.7490      71.8960      13.45      < 2e-16 ***
clarity[VVS1]         2045.3012     196.7889      10.39      < 2e-16 ***
clarity[VVS2]         1739.5908     141.8116      12.27      < 2e-16 ***
depth                 -201.0849      99.9554      -2.01       0.0453 *
table                   -3.7603      12.5234      -0.30       0.7642
x                    -2257.5168     702.4268      -3.21       0.0015 **
y                      717.2332     708.6789       1.01       0.3124
z                     3370.5517    1698.0268       1.98       0.0482 *
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Very Good, color=G, clarity=SI2)


======================================================================
Leaf Node 11 (Leaf ID 7) [n=62] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 235.8187 on 47.10 effective degrees of freedom
Multiple R-squared:  0.7633,  Adjusted R-squared:  0.6935
Effective df: 14.8959

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -13826.6360    5476.1296      -2.52       0.0150 *
carat                 6182.4093    2888.3236       2.14       0.0375 *
cut[Fair]               14.2892     137.0724       0.10       0.9174
cut[Good]             -107.3944      83.6518      -1.28       0.2055
cut[Ideal]             127.2165      95.1492       1.34       0.1876
cut[Premium]             2.1529      91.7158       0.02       0.9814
color[J]              -284.2895      71.3443      -3.98     2.332e-4 ***
clarity[I1]          -1156.1644     161.6089      -7.15     4.718e-9 ***
clarity[SI1]          -286.1126      73.5308      -3.89     3.127e-4 ***
clarity[SI2]          -468.5458      83.8328      -5.59     1.114e-6 ***
clarity[VS1]           172.9090      97.4016       1.78       0.0823 .
clarity[VVS1]          282.7978     160.9881       1.76       0.0855 .
clarity[VVS2]          204.8020     161.4671       1.27       0.2109
depth                   35.0801      36.5330       0.96       0.3418
table                   14.1045      16.3799       0.86       0.3936
x                     -647.9641     815.6930      -0.79       0.4310
y                     1814.5734     669.5300       2.71       0.0093 **
z                      376.1513     935.6776       0.40       0.6895
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Very Good, color=I, clarity=VS2)


======================================================================
Leaf Node 15 (Leaf ID 8) [n=566] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 429.6000 on 548.75 effective degrees of freedom
Multiple R-squared:  0.6422,  Adjusted R-squared:  0.6316
Effective df: 17.2492

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)           -672.8545    7925.1897      -0.08       0.9324
carat                 1928.0425    1081.2577       1.78       0.0751 .
cut[Fair]             -381.5482      91.1551      -4.19     3.311e-5 ***
cut[Good]             -262.7433      65.0191      -4.04     6.082e-5 ***
cut[Ideal]             113.5848      53.7910       2.11       0.0352 *
cut[Very Good]        -150.1349      56.1935      -2.67       0.0078 **
color[D]               693.7226      60.9166      11.39      < 2e-16 ***
color[E]               501.2681      60.9481       8.22    1.332e-15 ***
color[F]               319.9414      56.7297       5.64     2.729e-8 ***
color[G]                83.2145      63.0430       1.32       0.1874
color[I]              -426.2044      64.4550      -6.61    8.981e-11 ***
color[J]              -770.4419      95.2258      -8.09    3.775e-15 ***
clarity[SI1]           738.9598      37.4521      19.73      < 2e-16 ***
depth                 -123.0407     118.3609      -1.04       0.2990
table                   -5.2253      11.4037      -0.46       0.6470
x                    -1947.6584     686.2270      -2.84       0.0047 **
y                     1769.8265     679.8188       2.60       0.0095 **
z                     2968.1239    1845.6434       1.61       0.1084
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Premium, color=H, clarity=SI2)


======================================================================
Leaf Node 16 (Leaf ID 9) [n=186] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 590.3237 on 169.52 effective degrees of freedom
Multiple R-squared:  0.7755,  Adjusted R-squared:  0.7551
Effective df: 16.4769

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -42643.5529   13043.7713      -3.27       0.0013 **
carat                 3832.8035    2753.2022       1.39       0.1657
cut[Fair]             -813.0702     261.5438      -3.11       0.0022 **
cut[Good]             -404.3346     201.9856      -2.00       0.0469 *
cut[Premium]          -192.3138     129.5902      -1.48       0.1397
cut[Very Good]        -327.8515     136.7123      -2.40       0.0176 *
color[D]               854.0786     172.1353       4.96     1.689e-6 ***
color[E]               590.2793     171.3003       3.45     7.176e-4 ***
color[F]               207.7509     147.6765       1.41       0.1613
color[G]                92.2946     140.5478       0.66       0.5123
color[I]              -629.9787     123.5661      -5.10     9.087e-7 ***
color[J]             -1322.2874     150.4114      -8.79    1.554e-15 ***
clarity[SI2]         -1001.9153      90.0275     -11.13      < 2e-16 ***
depth                  384.2852     118.7135       3.24       0.0015 **
table                  -31.8871      33.7202      -0.95       0.3457
x                     -829.8176    1130.7568      -0.73       0.4640
y                     6543.8984    1237.6302       5.29     3.782e-7 ***
z                    -3900.4886    1711.6332      -2.28       0.0239 *
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Ideal, color=H, clarity=SI1)


======================================================================
Leaf Node 18 (Leaf ID 10) [n=472] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 645.0350 on 454.35 effective degrees of freedom
Multiple R-squared:  0.8542,  Adjusted R-squared:  0.8489
Effective df: 17.6507

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -22499.3548    7901.7123      -2.85       0.0046 **
carat                 5120.9772    1568.8647       3.26       0.0012 **
cut[Fair]             -412.1830     177.3340      -2.32       0.0205 *
cut[Good]             -432.2864     129.3862      -3.34     9.035e-4 ***
cut[Premium]          -246.0167      87.5685      -2.81       0.0052 **
cut[Very Good]        -425.7530      90.6934      -4.69     3.545e-6 ***
color[D]              1213.5575     126.7216       9.58      < 2e-16 ***
color[E]              1016.8565     106.4304       9.55      < 2e-16 ***
color[F]               687.6214      88.5908       7.76    5.596e-14 ***
color[H]             -1130.5311      97.7616     -11.56      < 2e-16 ***
color[I]             -2142.0938      98.0507     -21.85      < 2e-16 ***
color[J]             -3037.8807     121.3486     -25.03      < 2e-16 ***
clarity[VS1]           651.8084      62.1707      10.48      < 2e-16 ***
depth                  117.2245      79.9582       1.47       0.1433
table                   -7.3959      19.6465      -0.38       0.7068
x                     -123.6057     809.8073      -0.15       0.8788
y                     2946.3899     736.8510       4.00     7.435e-5 ***
z                     -387.9392    1071.7573      -0.36       0.7175
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Ideal, color=G, clarity=VS2)


======================================================================
Leaf Node 19 (Leaf ID 11) [n=213] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 1113.7885 on 194.28 effective degrees of freedom
Multiple R-squared:  0.8754,  Adjusted R-squared:  0.8640
Effective df: 18.7176

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -16035.0817   19234.2643      -0.83       0.4055
carat                 6886.2151    4203.8722       1.64       0.1030
cut[Fair]              458.1606     517.1357       0.89       0.3767
cut[Good]            -1301.9752     335.6158      -3.88     1.433e-4 ***
cut[Premium]          -593.9281     230.3382      -2.58       0.0107 *
cut[Very Good]        -619.9108     220.4902      -2.81       0.0054 **
color[D]              3073.5106     280.7846      10.95      < 2e-16 ***
color[E]              2059.2565     244.6658       8.42    8.438e-15 ***
color[F]              1286.8194     210.4445       6.11     5.209e-9 ***
color[H]             -1259.1994     260.7035      -4.83     2.762e-6 ***
color[I]             -2216.3197     319.0747      -6.95    5.513e-11 ***
color[J]             -2085.5056     521.9586      -4.00     9.157e-5 ***
clarity[I1]          -5347.5334     252.8271     -21.15      < 2e-16 ***
clarity[IF]           1663.6762     231.8845       7.17    1.490e-11 ***
clarity[VVS1]          756.8020     196.4163       3.85     1.584e-4 ***
depth                   72.6335     244.2165       0.30       0.7665
table                   87.1391      49.8305       1.75       0.0819 .
x                      362.9533    1932.7585       0.19       0.8512
y                     1110.3052    1588.6994       0.70       0.4855
z                     -489.7347    3940.9567      -0.12       0.9012
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Ideal, color=G, clarity=VVS2)


======================================================================
Leaf Node 22 (Leaf ID 12) [n=328] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 1177.1255 on 309.36 effective degrees of freedom
Multiple R-squared:  0.7946,  Adjusted R-squared:  0.7829
Effective df: 18.6399

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -32041.6863   16536.9836      -1.94       0.0536 .
carat                 5843.1898    2702.0220       2.16       0.0313 *
cut[Fair]             -320.9476     462.3878      -0.69       0.4881
cut[Good]             -637.9480     273.1792      -2.34       0.0202 *
cut[Ideal]             320.6606     194.8796       1.65       0.1009
cut[Very Good]         -93.7141     190.5308      -0.49       0.6232
color[D]              2392.4055     243.4502       9.83      < 2e-16 ***
color[E]              2106.5257     236.7179       8.90      < 2e-16 ***
color[F]              2301.0685     225.4951      10.20      < 2e-16 ***
color[G]              1009.5134     222.7218       4.53     8.336e-6 ***
color[I]             -1326.4373     203.3675      -6.52    2.819e-10 ***
color[J]             -2902.7311     256.5775     -11.31      < 2e-16 ***
clarity[SI2]         -2124.0308     161.3983     -13.16      < 2e-16 ***
clarity[VS2]          1652.7968     160.6548      10.29      < 2e-16 ***
depth                  194.0215     114.0414       1.70       0.0899 .
table                   35.4137      43.2282       0.82       0.4133
x                    -3615.7635    1504.1544      -2.40       0.0168 *
y                     6135.4588    1427.5852       4.30     2.314e-5 ***
z                       27.0310     389.1298       0.07       0.9447
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Premium, color=H, clarity=SI1)


======================================================================
Leaf Node 23 (Leaf ID 13) [n=130] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 1074.2045 on 111.15 effective degrees of freedom
Multiple R-squared:  0.9197,  Adjusted R-squared:  0.9068
Effective df: 18.8542

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -9842.2314   24137.5257      -0.41       0.6842
carat                10657.8697    4066.0243       2.62       0.0100 **
cut[Fair]            -2293.0204     694.9379      -3.30       0.0013 **
cut[Good]             -695.2988     384.1482      -1.81       0.0730 .
cut[Ideal]             648.5728     281.3635       2.31       0.0230 *
cut[Very Good]        -133.9087     291.4530      -0.46       0.6468
color[D]              2675.3627     465.7253       5.74     8.156e-8 ***
color[E]              2264.9711     475.0079       4.77     5.675e-6 ***
color[F]              2349.7943     316.3225       7.43    2.404e-11 ***
color[H]             -2326.9855     291.3763      -7.99    1.397e-12 ***
color[I]             -3490.6945     249.7032     -13.98      < 2e-16 ***
color[J]             -5211.6112     330.8722     -15.75      < 2e-16 ***
clarity[I1]          -7924.6999     378.8911     -20.92      < 2e-16 ***
clarity[IF]            640.2777     567.4521       1.13       0.2616
clarity[VVS1]         1475.0304     359.3566       4.10     7.753e-5 ***
clarity[VVS2]          760.8765     251.7440       3.02       0.0031 **
depth                  136.6967     263.1391       0.52       0.6045
table                  -72.7195      63.9667      -1.14       0.2581
x                     1567.6421    2066.2531       0.76       0.4496
y                     1169.9694    2065.0743       0.57       0.5722
z                    -3808.8162    3646.7611      -1.04       0.2985
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Premium, color=G, clarity=VS1)


======================================================================
Leaf Node 25 (Leaf ID 14) [n=147] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 1718.6086 on 126.96 effective degrees of freedom
Multiple R-squared:  0.6600,  Adjusted R-squared:  0.6090
Effective df: 20.0352

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)         -65014.1319   42524.2338      -1.53       0.1288
carat                 2071.5791    5164.5871       0.40       0.6890
cut[Fair]            -1616.8689     670.5693      -2.41       0.0173 *
cut[Good]             -176.7768     511.1946      -0.35       0.7301
cut[Ideal]             336.1310     426.6252       0.79       0.4322
cut[Very Good]          55.3274     427.0314       0.13       0.8971
color[D]              1043.8818     815.0649       1.28       0.2026
color[E]              1478.8437     644.6639       2.29       0.0234 *
color[F]              1800.8331     509.2740       3.54     5.676e-4 ***
color[G]               402.5381     443.0852       0.91       0.3653
color[I]             -1689.8707     412.2415      -4.10     7.346e-5 ***
color[J]             -3259.3695     462.7969      -7.04    1.058e-10 ***
clarity[I1]          -5512.4934     746.2986      -7.39    1.766e-11 ***
clarity[SI1]          2236.7486     354.1269       6.32     4.135e-9 ***
clarity[VS1]          3881.1307     621.2706       6.25     5.806e-9 ***
clarity[VS2]          2932.6902     417.6457       7.02    1.178e-10 ***
clarity[VVS2]         3244.3869    1170.0370       2.77       0.0064 **
depth                  631.0496     520.6572       1.21       0.2278
table                   87.5291      83.6978       1.05       0.2977
x                    -3873.4504    3322.2058      -1.17       0.2458
y                    10052.3575    3580.3814       2.81       0.0058 **
z                    -3830.1238    6675.3517      -0.57       0.5671
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Premium, color=H, clarity=SI2)


======================================================================
Leaf Node 26 (Leaf ID 15) [n=106] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 1509.1804 on 87.17 effective degrees of freedom
Multiple R-squared:  0.6720,  Adjusted R-squared:  0.6049
Effective df: 18.8326

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          24164.7014   22645.2915       1.07       0.2889
carat                 3457.7137    2504.1098       1.38       0.1709
cut[Fair]             -555.1535     684.5550      -0.81       0.4196
cut[Good]            -1021.8288     587.7591      -1.74       0.0857 .
cut[Ideal]            1210.5419     443.2451       2.73       0.0076 **
cut[Very Good]         139.8232     412.9359       0.34       0.7357
color[D]              2363.8724     873.4041       2.71       0.0082 **
color[E]              1315.1090     606.1414       2.17       0.0328 *
color[F]                -3.3181     664.6983      -0.00       0.9960
color[G]              2016.9755     490.7841       4.11     8.927e-5 ***
color[H]               771.3602     396.8828       1.94       0.0552 .
color[J]             -1346.6572     445.7432      -3.02       0.0033 **
clarity[I1]          -6352.0535     770.7062      -8.24    1.575e-12 ***
clarity[SI1]          1946.7366     416.4071       4.68     1.064e-5 ***
clarity[VS1]           697.4440     755.7180       0.92       0.3586
clarity[VS2]          1833.0897     494.5748       3.71     3.687e-4 ***
clarity[VVS1]         1377.6145    1015.3789       1.36       0.1784
depth                 -288.0670     153.1186      -1.88       0.0633 .
table                 -170.3360     112.7274      -1.51       0.1344
x                    -2658.2939    2353.6940      -1.13       0.2618
y                     3741.7813    2397.6553       1.56       0.1222
z                      249.3117    1451.6821       0.17       0.8640
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Premium, color=I, clarity=SI2)



=== Leaf 0 leaf_summary(0) ===
======================================================================
Leaf Node 0 (Leaf ID 0) [n=1315] [Gaussian, link=identity, scale=mean response]
----------------------------------------------------------------------
Residual standard error: 74.9894 on 1291.83 effective degrees of freedom
Multiple R-squared:  0.8290,  Adjusted R-squared:  0.8261
Effective df: 23.1671

Coefficients:
                       Estimate   Std. Error    t value     Pr(>|t|)
(Intercept)          -2493.2169    1069.9318      -2.33       0.0199 *
carat                 1016.1795     473.5712       2.15       0.0321 *
cut[Fair]               -4.9935      27.1014      -0.18       0.8538
cut[Good]              -46.5712       9.4643      -4.92     9.734e-7 ***
cut[Premium]            -5.3188       6.8445      -0.78       0.4372
cut[Very Good]         -39.1111       6.1942      -6.31    3.727e-10 ***
color[D]                31.3886       6.7905       4.62     4.172e-6 ***
color[F]               -29.2788       6.8280      -4.29     1.937e-5 ***
color[G]               -82.2123       6.3813     -12.88      < 2e-16 ***
color[H]              -141.7062       7.0329     -20.15      < 2e-16 ***
color[I]              -222.0056       8.9396     -24.83      < 2e-16 ***
color[J]              -258.9129      15.7513     -16.44      < 2e-16 ***
clarity[I1]           -243.7394      50.0650      -4.87     1.263e-6 ***
clarity[IF]            276.4502       8.9787      30.79      < 2e-16 ***
clarity[SI1]          -106.9260       6.4778     -16.51      < 2e-16 ***
clarity[SI2]          -212.6064      10.8708     -19.56      < 2e-16 ***
clarity[VS1]            31.2525       6.5670       4.76     2.165e-6 ***
clarity[VVS1]          194.2831       7.0596      27.52      < 2e-16 ***
clarity[VVS2]          125.9419       7.3222      17.20      < 2e-16 ***
depth                   14.5551      15.9966       0.91       0.3631
table                    2.3439       1.6168       1.45       0.1474
x                     2096.0111     135.3964      15.48      < 2e-16 ***
y                    -1609.7877     130.9420     -12.29      < 2e-16 ***
z                      -86.8538     370.8435      -0.23       0.8149
---
Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
Ridge estimates are shrunk (biased toward zero); t and p follow the ridge covariance (Cule, Vineis & De Iorio 2011).
======================================================================

Solver: converged=true iterations=0 final_objective_gap=0.000000000000e0 stop_reason=exact

Categorical encoding: contrast (baseline cut=Ideal, color=E, clarity=VS2)
```

**What to read in the output:**

- **Test metrics:** the global training-mean baseline gives RMSE 3,926.26. At depth 4, mean leaves drop RMSE to 1,248.40 (MAE 690.52, R² 0.8988), and linear leaves drop it further to 781.29 (MAE 330.48, R² 0.9604) — about 37% lower RMSE and 52% lower MAE than mean leaves.
- **Full `summary()`:** the header reports the tree depth (`4`), total nodes (`31`, meaning 16 leaves and 15 internal splits), and active features (`9`). Each block below it corresponds to one leaf node (`Leaf Node 0` through `Leaf Node 26`). The default `l2=0.5` makes every leaf a ridge fit, so each block shows its training sample count `n`, residual standard error, R-squared, adjusted R-squared, the effective degrees of freedom `tr(H)` and a coefficient table (`Estimate`, `Std. Error`, `t value`, `Pr(>|t|)`) with significance stars. The estimates are shrunk toward zero (biased); standard errors, t and p values use the ridge covariance `σ̂² (X'X + λI)⁻¹ X'X (X'X + λI)⁻¹` with `σ̂² = RSS / (n − tr(H))` (Cule, Vineis and De Iorio 2011). The intercept is not penalized and the penalty acts on the unstandardized columns. Set `l2=0` for the classical OLS table with an F-statistic. With `l1 > 0` a leaf prints its coefficients, the nonzero count, R-squared and adjusted R-squared, and states that p-values are not reported because naive inference is invalid after l1 selection.
- **Single `leaf_summary(0)`:** isolates the first leaf (`Leaf Node 0`, `n=1315`, effective degrees of freedom `23.17`, so the residual degrees of freedom are `1315 - 23.17 = 1291.83`). Each `cut`, `color` and `clarity` row is the price difference from that column's baseline level in this leaf (`Ideal`, `E`, `VS2`). In that region most `color` and `clarity` levels and `x` and `y` have small p-values, while `carat` has a large standard error because `carat`, `x`, `y` and `z` are strongly collinear inside a narrow size leaf.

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
| Linear leaves (depth 4) | 781.29 | 330.48 |

The left panel summarizes error with RMSE. The right panel shows prediction minus observed price. Look for systematic underpricing below the zero line and overpricing above it. Review residuals by cut, price band and support. A shallow linear tree can follow a trend inside a leaf. Check for extrapolation, collinearity and sudden changes at split boundaries before relying on that trend.

Use `summary()` and `leaf_summary(i)` to inspect support and coefficients, and `splits()` to review named feature conditions. Printed splits show level names. `splits()` and rule conditions hold internal level codes, so keep that mapping available before showing them to a reviewer.

### Check predictions far from the leaf's data

A linear leaf extrapolates. `predict` never clips the value. It emits one `LeafExtrapolationWarning` per call when a prediction is farther from the leaf's target mean than the leaf's target range. The warning names up to three worst rows and the column outside the leaf's training range. It applies to regression `response` and `adjusted` predictions. The linear tree of section 2 raises it on one test diamond, and the same message carries the data check described below:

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
  row 1076, leaf 10: prediction -7618.64; 472 leaf rows with targets 3148 to 15152.
    Column 'y' = 0; the leaf saw 6.08 to 7.18, all training data 3.68 to 9.94. The part past the leaf's range contributes -17914.1.
4 of 2000 rows have a value that does not fit its leaf (more than 10 scales from the leaf's median).
  row 1683, leaf 8: 'z' = 0; 8 in 10 leaf rows have 3.89 to 4.16 (1 more in this row).
  row 1076, leaf 10: 'z' = 0; 8 in 10 leaf rows have 3.94 to 4.29 (2 more in this row).
  row 1306, leaf 15: 'z' = 0; 8 in 10 leaf rows have 4.88 to 5.45.
1 of 2000 rows have a level their leaf never saw, for example row 304: 'clarity' = 'IF'.
Predictions are unchanged; check these rows.
```

That row records `z = 0`, which no diamond has. Check the record before you use its price. Silence the warning with `warnings.filterwarnings("ignore", category=LeafExtrapolationWarning)`. `category=LeafDataWarning` also silences the data check reports, and `data_check="off"` turns that check off. A warning does not prove that a prediction is wrong, and a quiet call does not prove that it is right. Snapshots saved by older versions warn without naming a column.

### Find the rows that do not fit their leaf

The same call also checks the input values against what each leaf saw in training, and `fit` does the same for the training rows. `data_checks(x)` lists the records:

<!-- run -->
```python
records = trees["linear"].data_checks(test)["rows"]
print(len({r["row"] for r in records}), "test rows to check")
worst = max((r for r in records if r["kind"] == "far"), key=lambda r: r["score"])
print({k: worst[k] for k in ("row", "column", "value", "low", "high")})
```

<!-- output -->
```text
5 test rows to check
{'row': 1683, 'column': 'z', 'value': 0.0, 'low': 3.89, 'high': 4.16}
```

`low` and `high` hold 8 in 10 of the leaf's rows. A record is a reason to check the source, not proof of an error. The [model reference](../reference/model.md#leaf-data-checks) gives the rule, the `data_check` and `input_limit` settings and what the check misses.

**Next:** repeat the comparison on synthetic data with raw category labels and 15% missing numeric inputs, because the real training columns used so far had no missing values.

## 4. Repeat the comparison with missing inputs

The [regression comparison](https://github.com/jkapila/mltreelib/blob/main/examples/guides/regression_real_and_synthetic.py) first generates 5,000 records with raw category labels and 15% missing numeric inputs. It fits four `ModelTree` configurations on 3,000 rows, selects one using 1,000 validation rows, then checks it on 1,000 separate test rows. The test set contains 169 missing numeric values. No imputation or separate encoding step is applied: linear leaves encode categorical columns themselves.

```bash
uv run python examples/guides/regression_real_and_synthetic.py
```

| Synthetic configuration | Validation RMSE |
|---|---:|
| Mean leaves, depth 2 | 3.594 |
| Mean leaves, depth 4 | 2.704 |
| Linear leaves, depth 2 | 2.623 |
| Linear leaves, depth 4 | 2.632 |

For this seed and simulated data, linear leaves at depth 2 had the lowest validation RMSE, only 0.009 below depth 4. Its test RMSE was 2.937, against 6.385 for a training-mean baseline. This chooses among four settings on one synthetic problem. It does not establish the best model for other datasets.

![Synthetic model comparison and real held-out residuals](../assets/guides/regression-real-synthetic.svg)

The same configuration then fits 6,000 rows from the real [OpenML diamonds dataset 46923](https://www.openml.org/d/46923) and predicts 2,000 separate rows. The data has 53,940 total records. Download its parquet file to `datasets/diamonds.parquet`; see the [dataset manifest](https://github.com/jkapila/mltreelib/blob/main/datasets/MANIFEST.md). The example needs pandas, pyarrow and matplotlib.

On the fixed random split in the block above, the selected linear-leaf tree (depth 2, `min_rows=30`) had test RMSE 756 and MAE 433, against 3,982 and 3,013 for the training-mean baseline. Section 3 uses `min_rows=40` and `prune="none"`, so its table (781 for linear leaves at depth 4) differs. These values use the dataset's price units and describe this split, not a benchmark result. The selected real training columns contained no missing values, so the synthetic check supplies the missing-data exercise.

The real tree splits on named size measurements, including `x` and `y`, and exposes leaf support and coefficients. Inspect the feature definitions and leaf sample sizes before drawing business conclusions. Category values in `splits()` appear as internal codes. Coefficients and paths describe the prediction model; they do not establish what happens if a business changes a feature.

For more on local slopes and the fair comparison setup, see the [model tree regression reference](../concepts/piecewise-linear-and-cubist.md).
