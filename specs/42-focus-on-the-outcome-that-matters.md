# Spec 42: Focus on the Outcome That Matters

Status: Parked

Scope boundary: this spec owns one setting, `focus`, that tells a model which part of the target the user cares about, and what each model does with it. It is built together with Spec 39 (Shapley values), because explanations are where it helps most. Class and value weights as fitting tools belong here only through `focus`; plain `sample_weight` stays as it is.

## Problem Statement

A user often cares about one part of the target: the middle class of three ordered classes, the rare class of two, or a price range. Today a user can say this only indirectly, with row weights. Weights change the fit, so predicted probabilities shift, and the reports, tie-breaks and explanations still do not know what the user is looking for.

Other tools have parts of this. scikit-learn has class weights, and R's `rpart` has priors and a loss matrix. Both change the fit.

## Solution

```python
ModelTree(focus="medium")      # a class
ModelTree(focus=(5000, 8000))  # a range of a numeric target
```

Two levels, chosen by the user:

| Level | What it does | Effect on predictions |
|---|---|---|
| **Guide** (default when `focus` is set) | Breaks ties toward the focus, puts it first in reports and explanations, reports its recall and precision and the leaves that hold it, and offers a focus score for tuning | None, except where two choices were tied |
| **Chase** (opt-in) | Also weights the focus class or value range during the fit | Changes them. The model warns, and the report states the weight used |

## User Stories

1. As an analyst with ordered classes, I want to name the middle class as my focus, so that reports show how well it is found instead of hiding it in the accuracy.
2. As an analyst with a rare class, I want tied choices to favour that class, so that a coin flip is settled by what I look for.
3. As a pricing analyst, I want to name a range of the target, so that I see the error in the range where I make decisions.
4. As a user who explains a model, I want Shapley values and rules for the focus by default, so that I do not have to select it on every call.
5. As a user, I want predicted probabilities to stay honest unless I ask otherwise, so that focus never quietly changes my model.
6. As a user who does ask, I want to give a class weight or a weight for a value range, so that the model works harder there.

## Implementation Decisions

- `focus` is one setting with the same name on every model class. It is saved with the model and shown in `summary()`.
- Guide never changes a split unless two candidates are equal within rounding.
- Category order: equally common levels are ordered by the share of the focus class. This gives multiclass targets the tie-break that regression and binary targets get from the target mean.
- Chase multiplies row weights inside the fit. Scoring and reports use the original weights.
- A focus that does not occur in the training target raises an error.
- Row order must never matter.

## Open Decisions

- Whether chase also offers a correction that returns probabilities to the original scale.
- How chase treats a numeric range: one weight inside it, or a weight that fades outside it.
- Which score tuning uses for a class focus: recall at a fixed precision, F1, or log loss on that class.

## Testing Decisions

- Guide on data without ties gives predictions identical to a model without `focus`.
- Chase with weight 1 is identical to guide.
- Chase with weight k equals giving those rows `sample_weight` k.
- Real data: `maternal_health_risk` (middle class), a rare-class dataset, and a price range in `diamonds`. Report the cost to the rest of the target along with the gain.

## Out of Scope

- A full cost matrix.
- Choosing the focus automatically.
