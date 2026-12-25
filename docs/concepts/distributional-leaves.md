# Distributional & Censored Leaf Families
Standard regression trees assume homoscedastic Gaussian errors: $Y \sim \mathcal{N}(\mu, \sigma^2)$ with identity link. This assumption breaks down on insurance claims (multiplicative skew), defect arrivals (discrete non-negative counts), credit defaults (latent utility thresholds), and corner-solution labor data (censoring at zero).

`mltreelib` implements native Rust-level Generalized Linear Model (GLM) and maximum likelihood leaves: **Probit**, **Gamma**, **Poisson**, **Tweedie**, and **Tobit (Censored Normal)**.

Script: [`benchmarks/suites/distributional_leaf_benchmarks.py`](https://github.com/jkapila/mltreelib/blob/main/benchmarks/suites/distributional_leaf_benchmarks.py) (`uv run python benchmarks/suites/distributional_leaf_benchmarks.py`).

---

## 1. Mathematical Formulation of Distributional Families

```mermaid
flowchart LR
    Target["Target Response Variable (Y)"] --> Support{"Support & Distributional Shape"}
    
    Support -- "Binary Threshold [0, 1]" --> Probit["Probit Leaf\ng(mu) = Phi^-1(mu)\nLatent Normal Utility"]
    Support -- "Strictly Positive Multiplicative [Y > 0]" --> Gamma["Gamma Leaf\ng(mu) = log(mu)\nVar(Y) proportional to mu^2"]
    Support -- "Non-Negative Discrete Counts [0, 1, 2, ...]" --> Poisson["Poisson Leaf\ng(mu) = log(mu)\nNo Negative Predictions"]
    Support -- "Zero-Inflated Continuous [Y >= 0]" --> Tweedie["Tweedie Compound Poisson\np in (1, 2)\nExact Pure Premium"]
    Support -- "Corner Solutions & Censored [Y >= c]" --> Tobit["Tobit Censored MLE\ny* = Xb + e, y = max(y*, c)\nFixed unit error scale"]

    classDef targetBox fill:#1e293b,stroke:#475569,stroke-width:2px,color:#ffffff;
    classDef gateBox fill:#b45309,stroke:#d97706,stroke-width:2px,color:#ffffff;
    classDef glmBox fill:#1e3a5f,stroke:#2b4c7e,stroke-width:2px,color:#ffffff;
    classDef mleBox fill:#065f46,stroke:#059669,stroke-width:2px,color:#ffffff;

    class Target targetBox;
    class Support gateBox;
    class Probit,Gamma,Poisson,Tweedie glmBox;
    class Tobit mleBox;
```

### A. Probit Leaf Family (Binary Latent Utility)
Models binary outcomes $Y_i \in \{0, 1\}$ through a latent Gaussian utility $Y_i^* = \mathbf{x}_i^T \boldsymbol{\beta} + \epsilon_i$ with $\epsilon_i \sim \mathcal{N}(0, 1)$:

$$P(Y_i = 1 \mid \mathbf{x}_i) = \Phi(\mathbf{x}_i^T \boldsymbol{\beta}) = \int_{-\infty}^{\mathbf{x}_i^T \boldsymbol{\beta}} \frac{1}{\sqrt{2\pi}} e^{-z^2/2} dz$$

The score equations are solved via Iteratively Reweighted Least Squares (IRLS) in pure Rust, generating calibrated probabilities that match classical econometric specifications.

### B. Gamma Leaf Family (Multiplicative Skew)
For strictly positive continuous outcomes ($Y > 0$) where variance scales quadratically with the mean ($\text{Var}(Y) = \phi \mu^2$):

$$\log(\mu_i) = \mathbf{x}_i^T \boldsymbol{\beta} \implies \mu_i = \exp(\mathbf{x}_i^T \boldsymbol{\beta})$$

Unit deviance minimized by the local leaf solver:

$$d(y_i, \mu_i) = 2 \left[ -\log\left(\frac{y_i}{\mu_i}\right) + \frac{y_i - \mu_i}{\mu_i} \right]$$

Coefficients act as multiplicative percentage shifts: a coefficient $\beta_j$ scales the expected outcome by $\exp(\beta_j)$.

### C. Poisson Leaf Family (Non-Negative Counts)
For event frequencies $Y_i \in \{0, 1, 2, \dots\}$:

$$\log(\mu_i) = \mathbf{x}_i^T \boldsymbol{\beta}, \quad P(Y_i = y \mid \mathbf{x}_i) = \frac{\mu_i^y e^{-\mu_i}}{y!}$$

Poisson leaves eliminate the primary failure mode of OLS trees: predicting negative event counts in low-intensity regions.

### D. Tobit Leaf Family (Censored Normal Corner Solutions)

!!! warning "Tobit leaves"
    Experimental: not yet fully validated against a reference implementation. Check the results before you rely on them. The fit can stop short of the best likelihood on some data.
When a continuous response is censored below threshold $c$ (e.g., hours worked or spending censored at zero):

$$y_i^* = \mathbf{x}_i^T \boldsymbol{\beta} + \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, \sigma^2), \quad y_i = \max(y_i^*, c)$$

Standard Ordinary Least Squares (OLS) treats corner zeros as uncensored linear observations. The Tobit leaf fits the censored log-likelihood:

$$\ln L = \sum_{y_i = c} \ln\left[ 1 - \Phi\left(\frac{\mathbf{x}_i^T \boldsymbol{\beta} - c}{\sigma}\right) \right] + \sum_{y_i > c} \left[ -\ln(\sigma) + \ln \phi\left(\frac{y_i - \mathbf{x}_i^T \boldsymbol{\beta}}{\sigma}\right) \right]$$

The implementation fixes $\sigma=1$; it does not estimate the error scale. Estimates depend on that assumption.

---

**Next:** fit four of these families (Probit, Gamma, Tweedie and Tobit) on real benchmark datasets, because the formulas above define each leaf's target but do not show how it performs on data.

## 2. Empirical Benchmark Suite Results

We evaluate all four families on canonical domain benchmarks using [`benchmarks/suites/distributional_leaf_benchmarks.py`](https://github.com/jkapila/mltreelib/blob/main/benchmarks/suites/distributional_leaf_benchmarks.py).

### A. Probit on German Credit (1,000 Loan Applicants)
- **Problem**: Credit default risk modeling $P(\text{Default} = 1)$.
- **Empirical Results**: Identifies 4 macro risk segments. Leaf 0 ($n=180$, high risk) estimates installment rate sensitivity $\beta = +0.1931$ and duration sensitivity $\beta = +0.0502$. Leaf 3 ($n=112$, low risk) achieves baseline intercept $-2.5390$, mapping to a default risk under 3%.

### B. Gamma on US Healthcare Expenses (1,338 Policyholders)
- **Problem**: Positive healthcare charges ($Y > 0$, Mean = $13,270.42).
- **Empirical Results**: Tree partitions into 4 cost regimes. Base expected costs scale from **$1,745.48** (Leaf 0, low-risk young) to **$20,960.24** (Leaf 3, severe risk).
- **Multiplicative Coefficients**: Age contributes a $+0.0294$ log-slope (**1.03x multiplier per year of age**); additional children contribute $+0.1609$ (**1.17x cost multiplier per child**).

### C. Tweedie on Fair's Extramarital Affairs (601 Observations)
- **Problem**: Annual affair frequency count with point mass at zero (75.0% zero clump).
- **Empirical Results**: Partitions population into 4 behavioral cohorts under Tweedie deviance ($p=1.5$). In Leaf 0 ($n=27$), religiousness contributes $\beta = -0.0612$, and marriage rating contributes $\beta = +0.9711$. In the largest cohort (Leaf 2, $n=288$), religiousness contributes $\beta = -0.2747$ and rating $\beta = -0.4071$. No negative event counts are predicted.

### D. Tobit on Mroz Female Labor Force Participation (753 Women)
- **Problem**: Annual hours worked (43.2% of women report 0 hours; corner solution at 0).
- **OLS and Tobit comparison**: The reported Leaf 1 experience difference is 60.7% in the script output. This compares coefficient magnitudes across two fits; it does not measure bias. The fits can also have opposite signs: one reported experience coefficient is Tobit -35 and OLS +2.8.
- The benchmark uses raw hours and fixes $\sigma=1$ hour. In thousands of hours, that scale is 0.001. A fit with $\sigma=1$ on thousands of hours is a different model. Neither comparison establishes unbiased recovery.

| Family | Benchmark Dataset | Sample ($N$) | Response Support | Key Empirical Finding |
| :--- | :--- | :---: | :--- | :--- |
| **Probit** | German Credit | 1,000 | Binary $Y \in \{0, 1\}$ | Smooth Gaussian latent utility thresholding; zero probability boundary violations. |
| **Gamma** | US Healthcare | 1,338 | Continuous $Y > 0$ | Exact multiplicative log-link multipliers; handles quadratic variance growth ($\phi \mu^2$). |
| **Tweedie** | Fair's Affairs | 601 | Zero-inflated $Y \ge 0$ | Compound Poisson-Gamma handles 75.0% zero mass and positive tail simultaneously. |
| **Tobit** | Mroz Labor | 753 | Censored $Y \ge 0$ | Fits a censored likelihood with a fixed unit error scale. |

![Leaf Family Comparison](../assets/leaf_family_comparison.png)

---

**Next:** call the same families from Python, because the benchmark results above come from a script and `leaf_family` is how a user picks a family on a `ModelTree`.

## 3. Python Usage Example

!!! warning "Tobit leaves"
    Experimental: not yet fully validated against a reference implementation. Check the results before you rely on them. The fit can stop short of the best likelihood on some data.

```python
from mltreelib import ModelTree

# 1. Tobit Censored ModelTree on corner-solution data
tobit_tree = ModelTree(
    max_depth=2,
    min_rows=40,
    leaf="linear",
    leaf_family="tobit",
    tobit_threshold=0.0,
)
tobit_tree.fit(X_train, y_hours, col_names=feature_names)
pred_latent = tobit_tree.predict(X_test)

# 2. Gamma Multiplicative ModelTree on insurance charges
gamma_tree = ModelTree(
    max_depth=3,
    min_rows=30,
    leaf="linear",
    leaf_family="gamma",
)
gamma_tree.fit(X_train, y_charges, col_names=feature_names)
pred_charges = gamma_tree.predict(X_test)
```

---

**Next:** the worked example below generates its own data and runs the Tweedie, Tobit and heteroscedastic options, because the Python snippet above uses `X_train`, `y_hours` and `y_charges` without defining them.

## 4. Worked example: Tweedie, Tobit and heteroscedastic trees

Classical decision trees minimize squared error (SSE) under the implicit assumption of homoscedastic Gaussian noise. Real-world business outcomes routinely violate this assumption:
- **Zero-Mass & Positive Skew**: Insurance claim amounts, operational losses, and customer lifetime spend have a point mass at zero and heavy positive tails.
- **Censored Boundaries**: Sensor readings, wage hours, and follow-up clinical durations are truncated or floored at a boundary $c$. OLS treats the boundary values as uncensored observations.
- **Regime Volatility Shifts**: Financial returns, algorithmic latencies, and machine vibrations exhibit shifts in variance with zero change in the conditional mean ($\Delta \mu = 0$).

`mltreelib` supports generalized distributional leaves and split gains directly in Rust:

```mermaid
flowchart TD
    A["Observed Response Distribution y"] --> B{"Distributional Characteristics"}

    B -- "Zero-Inflated Continuous (y >= 0)" --> C["Tweedie Quasi-Deviance\nVar(μ) = μ^p (1 < p < 2)"]
    B -- "Floored or Capped Boundary (y >= c)" --> D["Tobit Latent Censoring\nFixed Unit Error Scale"]
    B -- "Pure Volatility Shifts (Delta μ = 0)" --> E["Heteroscedastic Gaussian NLL\nDeviance = W * ln(sigma^2)"]
    B -- "Bounded Rates y in (0, 1)" --> F["Beta Regression Tree\nLogit link with precision phi"]

    C --> G["ModelTree(gain='tweedie', tweedie_p=1.5)"]
    D --> H["ModelTree(leaf_family='tobit', tobit_threshold=0.0)"]
    E --> I["ModelTree(gain='heteroscedastic')"]
    F --> J["ModelTree(leaf_family='beta')"]

    classDef blueBox fill:#1e3a8a,stroke:#3b82f6,stroke-width:2px,color:#ffffff;
    classDef greenBox fill:#14532d,stroke:#22c55e,stroke-width:2px,color:#ffffff;
    classDef grayBox fill:#334155,stroke:#64748b,stroke-width:2px,color:#ffffff;

    class A,B grayBox;
    class C,D,E,F blueBox;
    class G,H,I,J greenBox;
```

![Distributional Tree Benchmarks across Tweedie, Tobit, and Censored Datasets](../assets/distributional_leaf_benchmarks.png)

---

### 1. Zero-Inflated Skew: Tweedie Quasi-Deviance Splitting

On Miami Housing sales ([OpenML 46942](https://www.openml.org/d/46942)), positive home prices vary with property size and ocean proximity. Tweedie splitting scales variance with mean power $V(\mu) = \mu^p$ ($1 < p < 2$), prioritizing proportional relative accuracy over absolute error:

$$d(y, \mu) = 2 \left( \frac{y^{2-p}}{(1-p)(2-p)} - \frac{y \mu^{1-p}}{1-p} + \frac{\mu^{2-p}}{2-p} \right)$$

![Miami Housing Price Split Comparison: Tweedie vs Squared Error](../assets/guides/real-housing-splits.svg)

#### Complete Tweedie Quasi-Deviance Example

<!-- run -->
```python
import numpy as np
from mltreelib import ModelTree, Metrics

# 1. Generate zero-inflated claim amounts (Poisson frequency x Gamma severity)
rng = np.random.default_rng(2026)
n_policies = 2000

driver_age = rng.uniform(18.0, 75.0, n_policies)
vehicle_age = rng.uniform(0.0, 15.0, n_policies)
mileage = rng.uniform(5.0, 35.0, n_policies)

# Event probability (claim frequency)
p_claim = 1.0 / (1.0 + np.exp(2.0 - 0.04 * mileage + 0.02 * driver_age))
has_claim = rng.binomial(1, p_claim)

# Claim amount given claim occurs (Gamma severity)
claim_severity = rng.gamma(shape=2.5, scale=1200.0, size=n_policies)
y_claims = np.where(has_claim == 1, claim_severity, 0.0)

X = np.column_stack([driver_age, vehicle_age, mileage])
feature_names = ["driver_age", "vehicle_age", "mileage"]

# 2. Fit ModelTree with Tweedie quasi-deviance (p=1.5 compound Poisson-Gamma)
tweedie_tree = ModelTree(
    gain="tweedie",
    tweedie_p=1.5,
    leaf="mean",
    max_depth=3,
    min_rows=40,
)
tweedie_tree.fit(X, y_claims.tolist(), col_names=feature_names)
pred_claim_expected = tweedie_tree.predict(X)

print(f"Zero-Claim Prevalence: {(y_claims == 0).mean():.1%}")
print(f"Mean Observed Claim: ${y_claims.mean():.2f} | Mean Predicted: ${np.mean(pred_claim_expected):.2f}")
print("Top Tree Split:", tweedie_tree.splits()[0])
```

<!-- output -->
```text
Zero-Claim Prevalence: 89.1%
Mean Observed Claim: $329.66 | Mean Predicted: $329.66
Top Tree Split: {'col': 'vehicle_age', 'threshold': 11.611, 'missing_left': True, 'gain': 884.137993982089}
```

---

### 2. Tobit Regression Leaves with a Fixed Error Scale

!!! warning "Tobit leaves"
    Experimental: not yet fully validated against a reference implementation. Check the results before you rely on them. The fit can stop short of the best likelihood on some data.

When a response variable is censored at threshold $c$, OLS and Tobit fit different models. The Mroz survey includes 43.2% zero-hour observations.

The Tobit model assumes a latent variable $y^* = \mathbf{x}^\top \boldsymbol{\beta} + \epsilon$ with observed outcome $y = \max(y^*, c)$. `mltreelib` fixes $\sigma=1$ and fits the censored likelihood:

$$\ln L = \sum_{y_i = c} \ln \left[ 1 - \Phi\left(\frac{\mathbf{x}_i^\top \boldsymbol{\beta} - c}{\sigma}\right) \right] + \sum_{y_i > c} \left[ -\frac{1}{2}\ln(2\pi\sigma^2) - \frac{(y_i - \mathbf{x}_i^\top \boldsymbol{\beta})^2}{2\sigma^2} \right]$$

#### Synthetic Attenuation Correction Proof

<!-- run -->
```python
import numpy as np
from mltreelib import ModelTree

# 1. Generate latent variable y* with zero-censoring
rng = np.random.default_rng(2026)
n_workers = 1200

education = rng.uniform(8.0, 18.0, n_workers)
experience = rng.uniform(0.0, 30.0, n_workers)

# True latent relationship (market wage / labor supply hours)
true_latent = -15.0 + 2.4 * education + 1.2 * experience + rng.normal(0, 8.0, n_workers)
observed_hours = np.maximum(0.0, true_latent)

X = np.column_stack([education, experience])
feature_names = ["education", "experience"]

# 2. Fit piecewise Tobit tree with censoring at zero
tobit_tree = ModelTree(
    leaf="linear",
    leaf_family="tobit",
    tobit_threshold=0.0,  # Censored boundary floor
    max_depth=2,
    min_rows=40,
)
tobit_tree.fit(X, observed_hours.tolist(), col_names=feature_names)
pred_latent = tobit_tree.predict(X)

print(f"Censored Sample Fraction: {(observed_hours == 0).mean():.1%}")
print(f"Sample Latent Prediction Range: [{min(pred_latent):.2f}, {max(pred_latent):.2f}]")
```

<!-- output -->
```text
Censored Sample Fraction: 0.5%
Sample Latent Prediction Range: [6.82, 63.90]
```

---

### 3. Heteroscedastic Splitting: Detecting Risk & Volatility Breaks

Standard decision trees fail to split when two subgroups have identical means ($\mu_L = \mu_R$) but different variance regimes ($\sigma_L^2 \ne \sigma_R^2$). 

The heteroscedastic split criterion evaluates Gaussian negative log-likelihood deviance directly:

$$\text{Gain}_\text{Hetero} = W_P \ln \hat{\sigma}_P^2 - \left[ W_L \ln \hat{\sigma}_L^2 + W_R \ln \hat{\sigma}_R^2 \right]$$

<!-- run -->
```python
import numpy as np
from mltreelib import ModelTree

# 1. Generate regimes with identical means (0.0) but distinct volatility regimes
rng = np.random.default_rng(2026)
n_points = 1000

regime_indicator = rng.uniform(0.0, 100.0, n_points)
noise_scale = np.where(regime_indicator > 50.0, 5.0, 0.5)
returns = rng.normal(loc=0.0, scale=noise_scale, size=n_points)

X = regime_indicator.reshape(-1, 1)

# 2. Fit tree with heteroscedastic splitting
volatility_tree = ModelTree(
    gain="heteroscedastic",
    max_depth=2,
    min_rows=30,
)
volatility_tree.fit(X, returns.tolist(), col_names=["volatility_driver"])

print("Discovered Volatility Split Threshold:", volatility_tree.splits()[0]["threshold"])
```

<!-- output -->
```text
Discovered Volatility Split Threshold: 52.922
```

!!! tip "Related guides"
    - [Survival & Competing Risks Trees](survival-trees.md) for right-censored time-to-event outcomes.

---

## 5. Quantile, Huber, negative binomial and beta leaves

These four families fit a linear model in each leaf and report their own diagnostics in `leaves()[i]["family_fit"]` and in the leaf summary.

| `leaf_family` | What is fitted | Reported per leaf |
| :--- | :--- | :--- |
| `"quantile"` (`tau`) | Conditional quantile by pinball loss | `tau`, `pinball_loss`, `null_pinball_loss`, `pseudo_r1` |
| `"huber"` (`huber_delta`) | M-regression with a weighted MAD scale | `delta`, `scale`, `huber_loss`, `converged`, `iterations` |
| `"negative_binomial"` (`nb_alpha`) | Counts with `V = mu + alpha mu^2` (NB2), log link | `dispersion_parameter` (alpha), `estimated`, `at_bound`, `poisson_p_value` |
| `"beta"` (`beta_phi`) | Rates strictly inside (0, 1), logit link; quasi-likelihood mean fit with a moment estimate of the precision | `dispersion_parameter` (phi), `estimated`, `at_bound` |

??? example "Code"

    <!-- run -->
    ```python
    import math
    import random

    from mltreelib import ModelTree, fit_quantiles

    rng = random.Random(7)
    X = [[rng.uniform(0.0, 3.0)] for _ in range(600)]
    y = [1.0 + 2.0 * x[0] + rng.gauss(0.0, 0.3 + 0.3 * x[0]) for x in X]
    dirty = [v + 30.0 if i % 20 == 0 else v for i, v in enumerate(y)]
    one_leaf = dict(leaf="linear", max_depth=0, leaf_cols="all", l2=0.0)

    curves = fit_quantiles(X, y, [0.1, 0.5, 0.9], **one_leaf)
    low, mid, high = curves.predict([[2.0]])
    print(f"quantiles at x=2: {low[0]:.2f} {mid[0]:.2f} {high[0]:.2f}")
    print("crossing rows:", curves.crossings(X)["n_violating_rows"])

    huber = ModelTree(leaf_family="huber", **one_leaf).fit(X, dirty).leaves()[0]
    print(f"huber slope {huber['coef'][0]:.3f}, scale {huber['family_fit']['scale']:.3f}")

    def poisson(mean):
        count, product = 0, rng.random()
        while product > math.exp(-mean):
            count, product = count + 1, product * rng.random()
        return float(count)

    counts = [poisson(rng.gammavariate(2.0, 0.5 * math.exp(0.5 + 0.5 * x[0]))) for x in X]
    nb = ModelTree(leaf_family="negative_binomial", **one_leaf).fit(X, counts)
    info = nb.leaves()[0]["family_fit"]
    print(f"nb alpha {info['dispersion_parameter']:.3f}, Poisson vs NB p {info['poisson_p_value']:.1e}")

    rates = [rng.betavariate(20.0 * p, 20.0 * (1.0 - p)) for p in (x[0] / 4.0 + 0.1 for x in X)]
    beta = ModelTree(leaf_family="beta", **one_leaf).fit(X, rates)
    print(f"beta phi {beta.leaves()[0]['family_fit']['dispersion_parameter']:.1f}")
    ```

<!-- output -->
```text
quantiles at x=2: 3.86 5.00 6.12
crossing rows: 0
huber slope 1.965, scale 0.660
nb alpha 0.457, Poisson vs NB p 1.5e-209
beta phi 18.7
```

Rules that apply to these leaves:

- A leaf with no more complete rows than leaf columns falls back to a constant and its summary says why. Estimating alpha or phi needs one more row than that.
- `l1`, monotone and non-negative constraints raise an error for quantile, Huber and beta leaves (negative binomial accepts `l1`, not the constraints). `nb_alpha` and `beta_phi` raise for any other family.
- Quantile standard errors use the Powell kernel sandwich and appear only for unpenalized fits (`l2=0`). Huber leaves report no standard errors.

---

## Domain Limitations & Operational Boundaries

1. **Tobit Normality Sensitivity**:
   Tobit leaves assume normal errors with standard deviation fixed at 1. A different error scale, heteroscedasticity or non-normal errors can bias estimates.
2. **Gamma Support Constraint**:
   The Gamma deviance objective requires strictly positive outcomes ($y_i > 0$). If zero claims exist in insurance data, a Tweedie leaf ($p \in (1, 2)$) or two-stage hurdle model must be used instead.
3. **IRLS Convergence in Sparse Leaves**:
   Non-linear GLM leaves fit via iteratively reweighted least squares require sufficient positive and negative events per leaf. Set `min_rows >= 25` to prevent separation divergence.

---
