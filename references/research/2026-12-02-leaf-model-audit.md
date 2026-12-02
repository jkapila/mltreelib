# Leaf model audit: penalties, scaling, missing values

**Date:** 2026-12-02. **Method:** read-only code audit with small verifying fits (delegated agent). The main session re-checked the #59 root cause and the default mismatch in code.

| Family | l2 | l1 | Elastic net | Default solver | Internal scaling | Summary SE/p | NA policies |
|---|---|---|---|---|---|---|---|
| Gaussian | yes | yes | yes | IRLS (CCD option) | CCD, solve_elastic | yes with l2 (since #48); l1 gives estimates only | all 3 verified |
| Binomial | yes | IRLS only (L-BFGS raises) | IRLS | L-BFGS | L1 path only | only at l1=l2=0, no indicators | all 3 verified |
| Poisson | yes | IRLS only | IRLS | L-BFGS | L1 path only | same | all 3 verified |
| Probit/Gamma/Tweedie/Tobit | as GLM | untested | untested | L-BFGS/IRLS | L1 path only | Gamma/Tweedie at l2=0 | Indicator checked |
| NB, Beta | untested | untested | untested | L-BFGS | none | at l2=0 | Indicator checked |
| Quantile/Huber/Expectile | untested | untested | untested | own | none | none at default | not tested |
| Softmax | yes | yes | untested | `solver` ignored | none | none | not tested |
| Survival/AFT/Cure/Spline | n/a | n/a | n/a | internal | n/a | not checked | not checked |
| Ordinal | not implemented | | | | | | |

## Findings
1. **#59:** default L-BFGS discards its convergence reason (`solver/mod.rs` around L1122) and returns the zero start as a fit. It appears at a scale ratio of about 1000x. IRLS fails loudly instead.
2. **#60:** `group_l2` is honoured only by CCD; ignored silently elsewhere. L1 scaling differs between IRLS and CCD.
3. **#61:** NA default is Indicator in Rust but drop_fallback in Python. `impute_local` imputes per-column leaf means, contradicting the docs' "never imputes".
4. **DropFallback semantics:** joint complete cases over the leaf-model columns. A constant leaf if fewer than p+1 rows remain. Predict returns the node mean for any row with a missing leaf column. This matches the maintainer's "train without that row" request.
5. **No inference** for default-l2 GLM leaves or indicator fits (B-24).
6. **Missing vs Spec 23:** ordinal, LDA/QDA/NB, GAM leaf, SVM, GP, latent class, offsets and exposure, non-canonical links beyond probit. Softmax has no coefficient table.
7. **`retrain(leaf_features=...)`** selects columns from the same X; a separate matrix is not supported.
