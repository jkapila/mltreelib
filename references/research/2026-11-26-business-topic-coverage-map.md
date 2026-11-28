# Business topic coverage map: what the package can serve, and what it cannot yet

**Date:** 2026-11-26
**Purpose:** a reference list of broad business topics that mltreelib could serve with posts, guides and later features. Written after PR 38 (v0.4.16). Not scheduled; to be used when choosing blog posts and specs after the current branch.
**Honesty note:** the verdicts below come from reading the package surface and specs, not from running each use case. Search demand for these topics was **not measured**; the only measured volumes are in `2026-11-16-seo-keyword-volume-and-search-intent.md`, `2026-11-16-global-regional-search-volumes-and-commercial-pockets.md` and `2026-11-16-tree-use-cases-prediction-explanation-intervention.md`. Measure before choosing titles (one DataForSEO call costs about $0.09 for up to 1,000 keywords).

Verdict scale: **Ready** (a runnable post or guide needs no new code), **Small** (a helper or one new table), **New capability** (needs a feature with a spec), **Out of scope** (a different class of tool).

## The map

| Topic | Business question | What the package has today | Gap | Verdict |
|---|---|---|---|---|
| Customer segmentation, clustering | Which customer groups exist, and what defines each? | `ClusterModel` (PCT, CLTree, HDBSCAN condensed tree, URF) with a rule and prototype per cluster; wine quality guide | Cluster report and summary (issue 25); `Dataset` on the facade; missing values in unsupervised engines to be audited | Ready after issue 25 |
| Marketing activity and response | Which campaign actions pay off? | Uplift and causal trees, honest estimation, policy table with confidence intervals, `uplift_threshold`, cost input | Causal linear leaf (issue 26); multi-arm treatments are not covered | Ready (binary treatment) |
| RFM (recency, frequency, monetary) | Which customers are valuable, lapsing or new? | Nothing specific. `ClusterModel` or a `ModelTree` can segment RFM columns | A helper that builds R, F and M from a transaction table (group by customer, with a reference date), plus a quantile scoring helper. It must never drop or impute, like the other data helpers | Small |
| Customer lifetime value (CLTV) | How much will this customer be worth? | Regression and distributional leaves (Tweedie, Poisson, gamma, quantile) fit spend; survival leaves fit time to churn | No BG/NBD or Pareto/NBD purchase-process model. A tree on future spend plus survival to churn is possible, but is not the classic probabilistic model | Small to New capability |
| Reorder points and replenishment | When and how much to order? | Quantile and linear leaves, `predict_interval`, the critical-fractile and joint dual solver in the inventory post | A reusable reorder-point helper (lead-time demand quantile) in the library, not only in the post | Ready (a post exists); Small to move code into the library |
| Demand under uncertainty (scenario replenishment) | How much to stock when demand is a distribution, not a number? | Quantile leaves and `predict_interval` give the demand distribution; the critical-fractile solve gives the closed form for one item | The maintainer's 2020 notebooks (`references/repos/paper-codebase/misc - work/stochastic_ml.ipynb`, `stochastic_ml_blend.ipynb`) predict demand, bootstrap the residuals into scenarios, discretise them (`cluster_1d`) and solve a stochastic program in PuLP. A scenario helper (bootstrap residual scenarios, discretise, expected cost per order quantity, then the critical fractile or a `solvers` optimiser) would carry that without PuLP or any new dependency | Small. Pairs with the reorder-point helper; the blog post below follows it |
| Volume optimization | How to allocate a limited volume or budget across items? | Constrained and global optimizers in `solvers`; knapsack-style pruning; the Lagrangian dual in the inventory post | A documented allocation helper | Small |
| Route optimization | Which route is shortest or cheapest? | Bounded continuous optimizers only | Vehicle routing is combinatorial (a different solver class) | Out of scope. A tree can predict travel times or delays that feed a router |
| Factor analysis | Which latent factors explain survey or sensor columns? | `ComponentModel` with PCA, SVD, ICA, NMF, rotations (varimax, promax); a factor-analysis path exists in the core | Check that maximum-likelihood factor analysis (uniquenesses, fit tests) is exposed and reported; a business guide on survey data | Small (verify first) |
| Warranty claims | How many claims, how soon, how costly? | Survival and competing risks (time to claim), Poisson and Tweedie leaves (counts and cost), predictive maintenance post | A guide that joins claim frequency and severity | Ready after a guide; no new code |
| Predictive health | Which asset or patient is deteriorating? | Survival trees, native missing values, the Scania maintenance post | None for the basic case. Time-varying covariates are not covered | Ready |
| Simulated trials and RCT design | How large a trial? What if the effect is heterogeneous? | A data generator with controlled effects and missingness; causal trees; the Hillstrom, JOBS II and NSW loaders | Power and sample-size calculations need hypothesis tests (issue 45) | Small to New capability |
| Conjoint analysis and market research | Which product attributes drive choice, and what is each worth? | Linear leaves give part-worths on rating-based conjoint; trees find attribute interactions; softmax leaves exist | No choice-based conjoint (multinomial logit with alternatives per task, or hierarchical Bayes). Survey weights are partly supported by sample weights | New capability for choice-based; Small for rating-based |
| Recommendations | What should this user see next? | k-NN and `TrieKNN`; association rules are specified (Spec 24) but not built | No collaborative filtering or matrix factorisation. `ComponentModel` NMF is a start | New capability |
| Ranking and sorting | In what order should items be shown or reviewed? | Review-queue ranking of anomaly scores; uplift and risk ranking metrics (Qini, AUUC, C-index) | No learning-to-rank objective and no ranking metrics for lists (NDCG, MAP). `MetricsReport` has no ranking task | New capability |

## What this says

- **Ready now with no new code:** clustering and segmentation (after issue 25), marketing uplift, replenishment, warranty claims, predictive health.
- **Small additions that unlock a business story:** an RFM helper, a reorder-point helper with a scenario option, an allocation helper, a factor-analysis check. Each stays inside the data and metrics rules (no silent imputing or dropping).
- **Worth a spec:** hypothesis testing (issue 45) opens trial design, power and clinical work. Ranking metrics (NDCG, MAP) would open search and recommendation. Choice-based conjoint opens market research.
- **Not our lane:** route optimization. Say so in the docs, and point to what a tree can feed into a router.

## Suggested use after the current branch

1. Write the RFM and CLTV story first. It needs only a small helper and the existing clustering and survival, and "customer segmentation" and "customer lifetime value" are broad business searches (volumes to be measured).
2. Pair hypothesis testing (issue 45) with simulated trials and factor analysis, as one "research methods" arc for clinicians and econometrics users.
3. Treat ranking, recommendations and conjoint as spec work with a benchmark, each behind an issue first.

Each new post needs real data and real output, the dated-estimate caveat on any volume, and the limits stated in plain words (see `2026-11-18-real-evaluation-and-blog-review.md`).

## Blog post this unlocks (queued)

- **Working title:** "Stock for the demand you might get, not the demand you forecast." A forecast gives one number; a quantile model gives a distribution; bootstrap scenarios turn that into an expected cost per order quantity and a reorder point. Builds on the existing inventory post (critical fractile, Lagrangian dual), so it is an enrichment or a sequel, not a new topic. Searched phrases: reorder point, replenishment, safety stock. Blocked on the scenario helper above. Queue it after the three already queued in the session handoff.
