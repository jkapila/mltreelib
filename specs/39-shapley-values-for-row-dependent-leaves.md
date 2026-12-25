# Spec 39: Shapley Values for Row-Dependent Leaves

Status: Proposed

Scope boundary: this spec owns the correctness of per-row Shapley attributions and Shapley feature importance for a single `ModelTree`. Forest attributions follow Spec 28, which averages member attributions once this spec is met. The defect state lives in the Spec 38 ledger. Gain and permutation importance are out of scope.

## Problem Statement

Audit findings of 2026-12-24 (verified against a brute-force Shapley computation on v0.4.22):

1. **Linear, MARS and k-NN leaves get wrong values.** The algorithm treats each leaf as one constant. For these leaves the value depends on the row. This covers linear leaves of every family, including softmax linear leaves. Linear is the default leaf, so the default model is affected.
2. **Oblique splits get wrong values.** A split on a combination of columns is attributed to one column. With mean leaves, the sum of base value and attributions missed the prediction by up to 12.26.
3. **Rules share the oblique defect.** Extracted rules differed from `predict` on 194 of 400 rows.

Until this spec ships, Shapley calls warn that the values are experimental, and oblique trees raise an error for both Shapley and rule extraction.

## Solution

A user asks for the attribution of one row and receives values that add up to the prediction and match the path-dependent Shapley definition, for mean and linear leaves alike. Where the library cannot compute a correct value, it says so and raises.

## User Stories

1. As an analyst, I want the attributions of a linear-leaf tree to include the effect of the row's own feature values, so that I can explain the default model.
2. As an analyst, I want base value plus attributions to equal the prediction, so that I can check the explanation myself.
3. As an analyst, I want a column that only the leaf model uses to receive a share, so that it does not look irrelevant.
4. As a risk reviewer, I want to know whether values are on the link scale or the response scale, so that I do not add probabilities that do not add.
5. As a user of MARS or k-NN leaves, I want either a correct value or a clear error, so that I never report a wrong number.
6. As a user of oblique splits, I want the same, so that rules and attributions never disagree with `predict` silently.
7. As a data scientist, I want Shapley feature importance to follow the same method as the row values, so that the two agree.
8. As a user with missing values, I want a missing leaf column handled the way `predict` handles it, so that the explanation describes the real prediction.
9. As a user of a saved model, I want attributions to survive a save and load, so that I can explain in production.
10. As a user of an old snapshot, I want a clear message that the needed leaf statistics are absent, so that I refit instead of trusting a guess.
11. As a forest user, I want member attributions that average to the forest attribution, so that Spec 28 needs no second algorithm.

## Implementation Decisions

- **Path-dependent method, as prototyped in the audit.** A leaf column that is not in the known set takes its training mean in that leaf. A linear leaf then adds one pass for each leaf column: the column joins the path with no weight on the unknown branch, and the leaf's coefficient times the distance from that mean is attributed. The prototype matched brute force to about 2e-14 on identity links, including categorical columns.
- **Stored leaf column means.** Each leaf stores the training mean of every column its model reads. This is separate from the per-column fill values that a leaf model keeps for missing inputs, because those depend on the missing-value policy. The training ranges added for the extrapolation warning are stored the same way.
- **Older snapshots** without the means raise for linear leaves. No value is guessed.
- **Missing values** follow `predict`: the same model or fallback that scores the row is the one explained. No value is imputed for the explanation alone.
- **Open decision: link or response scale for GLM leaves.** The method is exact on the link scale, where the leaf is linear. Response-scale values through a log or logit link need a background sample or an approximation. The result must name its scale.
- **MARS and k-NN leaves** either raise or use a background sample (interventional Shapley). Open until a background sample is part of the model surface. Raising is the default.
- **Oblique splits** raise until a definition for attributing a projection to its columns is chosen.
- **Forests (Spec 28)** average member attributions and base values. No forest-specific algorithm.
- The methods stay experimental until the tests below pass.

## Testing Decisions

- Compare with a brute-force computation over all column subsets on small fitted trees, to about 12 significant digits: mean and linear leaves, categorical columns, missing values, binomial and Poisson on the link scale.
- Check efficiency (base value plus attributions equals the prediction) through the public surface.
- Unsupported leaves and splits raise with a message that names the reason.
- A save and load round trip returns the same values.

## Out of Scope

- Changes to `predict`.
- Gain importance, permutation importance and break-down plots.
- Ensemble boosting attributions (Spec 29).

## Further Notes

The Quadrature-TreeSHAP paper (arXiv 2605.04497; unverified here, reported as part of XGBoost after 3.2.0) is a later option for speed and interaction values. It does not replace the correctness work above.

Spec 42 (`focus`) is built together with this spec: explanations default to the class or value range the user names.
