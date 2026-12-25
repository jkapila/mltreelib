# Native Missing Data Routing & Surrogate Splits

This guide details `mltreelib`'s first-class handling of missing tabular data (`None` and `NaN`), evaluating learned missing split directions and surrogate splits on industrial telemetry without synthetic imputation.

Script: [`benchmarks/suites/missing_routing_benchmark.py`](https://github.com/jkapila/mltreelib/blob/main/benchmarks/suites/missing_routing_benchmark.py) (`uv run python benchmarks/suites/missing_routing_benchmark.py`).

---

## 1. Domain Context & The Imputation Failure Mode

In mission-critical sensor telemetry (such as heavy truck fleet diagnostics, aerospace health monitoring, and clinical vital tracking), missing values occur regularly due to intermittent sensor disconnections, telemetry dropouts, or power cycles.

Standard tabular workflows apply global mean, median, or MICE imputation before fitting. Imputation introduces three dangerous failure modes:
1. **Covariance Distortion**: Imputing a constant mean collapses the conditional variance of missing sensors and creates artificial point-mass spikes in the distribution.
2. **Destruction of Missingness Signal**: In engineering systems, the *fact* that a sensor stopped reporting is often highly correlated with system failure. Imputation erases this indicator.
3. **Serving-Time Dependency**: In production, streaming scoring pipelines must maintain online imputation buffers across dozens of historical distributions.

`mltreelib` eliminates imputation completely through **Native Rust-Level Missing Routing**:
- **Learned Missing Direction (`missing_left`)**: During node partition search, candidate splits score sending missing records to the left branch versus the right branch, selecting the direction that minimizes node deviance or SSE.
- **Surrogate Splits (`maxsurrogate=N`)**: When a primary split feature is missing at prediction time, the tree inspects pre-computed correlated surrogate features to route the sample along the optimal path.
- **Leaf missing-value policy (`leaf_na_policy`)**: the leaf models read missing values in their own columns under a separate setting. The default, `drop_fallback`, never imputes: it fits on observed rows and scores rows with gaps from a secondary model or the leaf mean (section 2.C).

```mermaid
flowchart LR
    A["Incoming Feature Vector\n[x1, x2, ..., xk]"] --> B{"Is Primary Split Feature\nx_j Observed?"}
    
    B -- "Observed" --> C{"Predicate Test:\nx_j <= Threshold?"}
    C -- "True" --> Left["Left Child Node"]
    C -- "False" --> Right["Right Child Node"]
    
    B -- "Missing (None / NaN)" --> D{"Are Surrogate Splits\nConfigured & Available?"}
    
    D -- "Surrogate Feature Available" --> E{"Surrogate Predicate Test:\nx_surrogate <= Threshold?"}
    E -- "Agrees Left" --> Left
    E -- "Agrees Right" --> Right
    
    D -- "No Surrogates Available" --> F{"Learned Missing Route\n(missing_left)"}
    F -- "missing_left = True" --> Left
    F -- "missing_left = False" --> Right

    classDef dataBox fill:#1e293b,stroke:#475569,stroke-width:2px,color:#ffffff;
    classDef gateBox fill:#b45309,stroke:#d97706,stroke-width:2px,color:#ffffff;
    classDef altGate fill:#4338ca,stroke:#6366f1,stroke-width:2px,color:#ffffff;
    classDef leafBox fill:#065f46,stroke:#059669,stroke-width:2px,color:#ffffff;

    class A dataBox;
    class B,C gateBox;
    class D,E,F altGate;
    class Left,Right leafBox;
```

**Next:** section 2 gives the three routing mechanisms the library uses in place of imputation.

---

## 2. Mathematical Mechanics of Native Routing & Surrogates

### A. Optimal Learned Missing Direction
Let $\mathcal{I}_{\text{obs}} = \{i \mid x_{ij} \neq \text{NA}\}$ and $\mathcal{I}_{\text{miss}} = \{i \mid x_{ij} = \text{NA}\}$.
For a candidate threshold $\theta$, the partition is evaluated under two competing routing assignments:

$$\Delta \mathcal{D}(\theta, \text{dir}) = \mathcal{D}(P) - [\mathcal{D}(L_{\text{dir}}) + \mathcal{D}(R_{\text{dir}})]$$

- If $\text{dir} = \text{left}$: $L = \{i \in \mathcal{I}_{\text{obs}} \mid x_{ij} \le \theta\} \cup \mathcal{I}_{\text{miss}}$ and $R = \{i \in \mathcal{I}_{\text{obs}} \mid x_{ij} > \theta\}$.
- If $\text{dir} = \text{right}$: $L = \{i \in \mathcal{I}_{\text{obs}} \mid x_{ij} \le \theta\}$ and $R = \{i \in \mathcal{I}_{\text{obs}} \mid x_{ij} > \theta\} \cup \mathcal{I}_{\text{miss}}$.

The parent $P$ is every row of the node, the missing ones included, so columns with and without gaps are scored from the same starting point.

The split engine stores the tuple $(\theta^*, \text{dir}^*)$ achieving maximum deviance reduction. Missingness acts as an informative categorical state evaluated in $O(N \log N)$ sorting time.

### B. Surrogate Split Agreement Metric
When `maxsurrogate = K` is enabled, `mltreelib` computes up to $K$ backup split rules for each internal node. Let primary split rule $s^*$ partition observed samples into $L$ and $R$. For any surrogate candidate $s_k$ on feature $k \neq j$:

$$\lambda(s^*, s_k) = \frac{n_{LL} + n_{RR}}{n_{\text{obs}}}$$

where $n_{LL}$ is the count of samples sent left by both rules, and $n_{RR}$ is the count sent right by both rules. The surrogate quality metric measures improvement over default majority routing:

$$\text{Agreement Ratio} = \frac{\lambda(s^*, s_k) - p_{\text{maj}}}{1 - p_{\text{maj}}}$$

Surrogates with $\text{Agreement Ratio} \le 0$ are discarded. At inference time, if feature $j$ is absent, the highest-ranking surrogate with an observed value decides the branch direction.

### C. Missing Values Inside Leaf Models (`leaf_na_policy`)

Splits route missing values with the rules above, whatever the leaf type. A leaf model that reads feature columns (linear and GLM leaves) needs its own rule for a row with a gap in one of those columns. `leaf_na_policy` picks it. The default is `"drop_fallback"` on every surface (Rust, Python and `LeafControl`).

| Policy | Fit | Predict, row has a missing leaf column | Imputes? |
|---|---|---|---|
| `"drop_fallback"` (default) | Primary model on the leaf's rows with no missing leaf column. Secondary model on the dropped rows, using only the columns observed in all of them. | Secondary model when every column it uses is observed, else the leaf mean. | No |
| `"impute_local"` (opt-in) | Fills each missing leaf column with the leaf's weighted mean, at fit time. A column with no observed value in the leaf is left out. | Fills the gap with the same stored fit-time mean. | Yes, model-internal: leaf means at fit and predict time |
| `"indicator"` (opt-in, not recommended for small leaves) | Adds one $\mathbb{1}\{\text{missing}\}$ term per leaf column ($\beta_{\text{NA}, j}$). | Uses the indicator term. | No, but the extra terms inflate small leaves |

**`drop_fallback` in detail.**

- *Primary model:* fit on the leaf's rows that are observed in every leaf-model column. A column with no observed value in the leaf is left out first.
- *Secondary model:* the rows that were dropped are the rows missing at least one leaf column. The secondary model uses the columns observed in all of those rows (the rule is one column set, so a leaf holds at most two models). It is fitted when those rows number at least `p_sub + 2` (`p_sub` columns plus the intercept plus one residual degree of freedom). With fewer rows, or no common observed column, the leaf has no secondary model.
- *Predict:* a row with no missing leaf column uses the primary model. A row whose missing columns are all outside the secondary model uses the secondary model. Any other row gets the leaf mean.
- *Warnings:* a leaf column missing in at least 90% of the leaf's rows, and a leaf that dropped at least 50% of its rows from the primary fit, add a `[warning]` line to `training_log()` (at every `verbose` level) and to that leaf's `leaf_summary()` and `leaves()["na_warnings"]`. The summary also prints the secondary model with its n and columns.

**Worked example.** Sixty rows follow `y = 1 + 2*x1 + 3*x2`. Forty more rows miss `x2` and follow `y = 10 + 2*x1`. One leaf (`max_depth=0`) fits each policy. The row `[0.5, None]` has true value 11.

<!-- run -->
```python
from mltreelib import ModelTree

x = [[(i % 10) / 10, ((i * 7) % 13) / 13] for i in range(60)]
y = [1 + 2 * a + 3 * b for a, b in x]
x += [[(i % 10) / 10, None] for i in range(40)]
y += [10 + 2 * (i % 10) / 10 for i in range(40)]

for policy in ("drop_fallback", "impute_local", "indicator"):
    tree = ModelTree(max_depth=0, min_rows=5, l1=0.0, l2=0.0, leaf_na_policy=policy)
    tree.fit(x, y)
    p_na, p_obs = tree.predict([[0.5, None], [0.5, 0.5]])
    print(f"{policy:14s} missing-x2 row: {p_na:7.3f}   complete row: {p_obs:7.3f}")

tree = ModelTree(max_depth=0, min_rows=5, l1=0.0, l2=0.0)
tree.fit(x, y)
leaf = tree.leaves()[0]
print("leaf mean (the old fallback):", round(leaf["mean"], 3))
print("secondary model:", leaf["na_fallback"]["cols"], "n =", leaf["na_fallback"]["n"])
```

<!-- output -->
```text
drop_fallback  missing-x2 row:  11.000   complete row:   3.500
impute_local   missing-x2 row:   6.412   complete row:   6.558
indicator      missing-x2 row:  11.000   complete row:   3.500
leaf mean (the old fallback): 6.312
secondary model: ['x0'] n = 40
```

`drop_fallback` scores the missing-`x2` row from its secondary model (11.000, the true value) and the complete row from the primary model. `impute_local` fills `x2` with the leaf's fit-time mean at fit and predict time, so both rows are pulled toward the pooled fit. `indicator` also recovers the missing row here because each regime is exactly linear, but it carries an extra term per column.

**Other leaf kinds.** `leaf_na_policy` applies to linear-type leaves only. The table lists what every other leaf does with a missing value in a column it reads. No leaf imputes silently.

| Leaf kind | Missing value in a column the leaf reads |
|---|---|
| mean, median, quantile, expectile, Huber, prob, odds (constant leaves) | Reads no feature columns: nothing to handle. |
| Linear / GLM (Gaussian, binomial, Poisson, gamma, ...) | `leaf_na_policy`, as above. |
| Softmax (multinomial linear leaves) | Multinomial class-0-reference linear models follow `leaf_na_policy` for fitting; at predict time a row with a gap gets the leaf class frequencies (no secondary model). |
| Survival (Kaplan-Meier, Nelson-Aalen, competing risks) | Reads no feature columns: nothing to handle. |
| Causal (uplift, CATE) | The difference-in-means effect reads no feature columns. The optional linear CATE follows `leaf_na_policy` per arm; at predict time a row with a gap gets the leaf's marginal effect. |
| kNN | Distances use only the coordinates observed in both rows (Gower-style pairwise deletion). A row with no observed coordinate is at distance 0 from every sample, so its neighbours are arbitrary: the prediction is the leaf average. |
| MARS | Fits on the leaf rows observed in every basis column. A row with a gap at predict time gets the leaf mean. (Before this change, MARS filled gaps with 0.) |
| AFT and cure (uncured AFT) | The fit adds indicator columns whatever `leaf_na_policy` says. At predict time a missing column contributes 0 to the linear predictor, which is the same as filling the value with 0, and the fitted indicator term is ignored. This is a known gap and is not changed here; prefer complete columns for these leaves. |
| Spline survival | Covariate coefficients are not fitted (they stay 0), so missing values have no effect. |

**Next:** section 3 fits a `ModelTree` with native routing and two surrogates per node on the Scania data, using the surrogate setting described in section 2.B.

---

## 3. Benchmark Study: Scania Truck Air Pressure System (APS) Failure

We evaluate native routing against standard mean imputation on the **Scania APS Failure** benchmark (76,000 industrial truck diagnostic records, 171 sensor channels).

<!-- run -->
```python
from mltreelib import MetricsReport, ModelTree
from mltreelib.data import Dataset

# 1. Load Scania truck telemetry benchmark (first 10,000 rows in file order)
features = [
    "aa_000", "ab_000", "ac_000", "ad_000", "ae_000", "af_000",
    "ag_000", "ag_001", "ag_002", "ag_003", "ag_004", "ag_005"
]
ds_full = Dataset.load(
    "APSFailure", target="AirPressureSystemFailure", features=features
)
ds_12k, _ = ds_full.split(test_size=ds_full.n_rows - 12000, time=True)
pct_missing = ds_12k.missing()["per_column"]["ab_000"]["pct_missing"]
print(f"ab_000 missing in first 12,000 rows: {pct_missing:.1f}%")

ds, _ = ds_full.split(test_size=ds_full.n_rows - 10000, time=True)
train, test = ds.split(test_size=2000, time=True)
y_train = [1 if v in ("pos", "1", 1) else 0 for v in train.y]
y_test = [1 if v in ("pos", "1", 1) else 0 for v in test.y]

# 2. Fit ModelTree with Native Missing Routing and 2 Surrogates per node
tree_native = ModelTree(
    max_depth=3,
    min_rows=50,
    maxsurrogate=2,
    leaf="mean",
    leaf_family="binomial",
    gain="deviance",
)
tree_native.fit(train.x, y_train, col_names=features, dtypes=train.dtypes)

# 3. Evaluate on held-out test telemetry
probs = tree_native.predict_proba(test)
rep = MetricsReport("classification", y_true=y_test, proba=probs)

print(f"Native Routing -> Average Precision: {rep['average_precision']:.4f}, ROC-AUC: {rep['auc']:.4f}")
```

<!-- output -->
```text
ab_000 missing in first 12,000 rows: 77.4%
Native Routing -> Average Precision: 0.4916, ROC-AUC: 0.9524
```

**Next:** section 4 explains what the printed metrics cover and which comparisons this page does not report.

---

## 4. Reading the benchmark result

The block in section 3 fits one `ModelTree` with native missing routing on the first 8,000 APS rows and scores 2,000 later rows. On that split it prints average precision 0.4916 and ROC-AUC 0.9524.

Missingness is high in this channel. In the first 12,000 records, `ab_000` is missing for 77.4% of rows, so a routing rule that handles missing values directly matters for this data.

Earlier drafts of this page compared native routing with mean imputation and reported Brier scores by complete and incomplete records. No block on this page produces those numbers, so they are not quoted here. Run such a comparison on your own split before making a claim about imputation.

---

## Domain Limitations & Failure Modes

1. **Uninformative Complete Blackout**:
   If an entire telemetry record arrives with all features missing ($x_{ij} = \text{NA} \quad \forall j$), surrogate splits cannot fire. The sample cascades down default `missing_left` branches to a single leaf. Upstream health monitors must flag complete packet loss.
2. **Surrogate Memory Overhead**:
   Computing $K$ surrogate splits per node scales tree serialization size as $O(K \cdot N_{\text{nodes}})$. For lean embedded deployment, set `maxsurrogate=0` and rely on `missing_left`.
3. **Imputation Leakage in Training Splits**:
   Mean/median imputation computes statistics across the training set, causing subtle leakage if applied prior to cross-validation splits. Native routing avoids all cross-split contamination.
