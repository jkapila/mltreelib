# Penalized GLM solver conventions (statsmodels, glmnet, R)

**Date:** 2026-12-02. **Method:** delegated research from primary documentation; items marked *(unverified)* were not confirmed in a primary source.

## Reference conventions

- **statsmodels `GLM.fit_regularized(method="elastic_net")`** (https://www.statsmodels.org/stable/generated/statsmodels.genmod.generalized_linear_model.GLM.fit_regularized.html):
  - coordinate descent on −loglik/n + α((1−L1_wt)‖b‖²/2 + L1_wt‖b‖₁);
  - α may be a scalar or per-coefficient;
  - L1_wt=0 routes to a ridge solver;
  - `refit=True` refits unpenalized on the active set, with a warning;
  - default maxiter 50.
- **statsmodels `Logit.fit_regularized`:** methods "l1" and "l1_cvxopt_cp" (lasso only). Trim mode zeroes small coefficients.
- **glmnet** (Friedman, Hastie & Tibshirani 2010, JSS 33(1); Tay, Narasimhan & Hastie 2023, arXiv 2103.03475):
  - objective: Gaussian RSS/(2N), other families −loglik/N, plus λ((1−α)/2‖b‖² + α‖b‖₁);
  - IRLS (quadratic approximation) outer loop, coordinate descent inner loop;
  - `standardize=TRUE` by default, coefficients reported on the original scale;
  - `penalty.factor` per coefficient (0 = unpenalized); intercept unpenalized in practice *(unverified in docs)*;
  - thresh 1e-7;
  - families: gaussian, binomial, poisson, multinomial, cox, mgaussian, and any glm family (Gamma, Tweedie) via the 2023 extension.
- **R `glm`:** epsilon 1e-8 on relative deviance change, maxit 25; separation is not handled. **brglm2** (Kosmidis & Firth 2021) uses a Jeffreys-prior penalty for finite binomial estimates.
- **Group penalties:**
  - grpreg: group lasso / MCP / SCAD for gaussian, binomial and poisson; group multiplier √size.
  - quantreg: `rq(method="lasso")`. rqPen adds elastic net, SCAD and MCP for quantile regression.
  - hqreg: penalized Huber.
- **Solver agreement:** no package publishes a tolerance. Newton and IRLS agree to display precision at 1e-8 (SAS documentation). Use tight internal tolerances (about 1e-9) so that 1e-6 coefficient agreement is testable.

## Target matrix for mltreelib (standard = documented in glmnet/statsmodels/glum)

| Family | Ridge | Lasso / EN | Group | Status |
|---|---|---|---|---|
| Gaussian | ✓ | ✓ | ✓ | standard |
| Binomial (logit) | ✓ | ✓ | ✓ | standard |
| Binomial (probit) | ✓ | ✓ | – | semi-standard |
| Poisson | ✓ | ✓ | ✓ | standard |
| Multinomial / softmax | ✓ | ✓ | – | standard (needs its own coefficient table) |
| Gamma, Tweedie | ✓ | ✓ | – | semi-standard (Tay et al. 2023, glum) |
| Negative binomial | ✓ | L1 only (shape unpenalized) | – | exotic beyond L1 |
| Beta | ✓ | – | – | exotic |
| Quantile | – | lasso standard, EN exotic | – | quantreg / rqPen |
| Huber | – | exotic | – | hqreg |
