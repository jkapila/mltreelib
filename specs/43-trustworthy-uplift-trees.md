# Spec 43: Trustworthy Uplift Trees

Status: Accepted, starts after Spec 41

Scope boundary: this spec owns how an uplift (causal) `ModelTree` avoids reporting segments that do not exist, how it states the uncertainty of each leaf, and how it corrects for treatment that was not given at random. It builds part of [Spec 09](09-causal-and-uplift-trees.md): the doubly robust estimate only. Uplift forests, instrumental variables and regression discontinuity stay out.

## Problem Statement

An uplift tree is used to decide whom to treat. Today it can give a confident answer that is wrong, without a sign of it:

- With no difference between customers, the default tree still reported segments in 20 of 20 simulated trials.
- A leaf shows neither its number of treated and control rows nor a margin of error.
- A trial with 3 treated rows out of 1,000 fits without a warning.
- When treatment depends on a column that also drives the outcome, average leaves are biased, without a warning.

## Evidence

`benchmarks/suites/uplift_designs.py`: 40 simulated trials per cell, 2,000 rows, depth 3, average leaves. The columns give the true gap in effect between two groups; a gap of 0 means that every reported segment is false.

Treatment at random, share of trials with more than one segment:

| Design | Gap 0 | 0.2 | 0.5 | 1.0 | Error per row at 0.5 |
|---|---:|---:|---:|---:|---:|
| Now, average leaves | 55% | 70% | 92% | 100% | 0.222 |
| `cp_alpha=20` | 30% | 25% | 68% | 100% | 0.206 |
| `split_test="chow"`, 0.05 | 10% | 20% | 80% | 100% | 0.181 |
| `split_test="chow"`, 0.01 | 10% | 10% | 70% | 100% | **0.177** |
| Chow 0.05 and honesty | 10% | 15% | 42% | 98% | 0.229 |
| Corrected scores | 100% | 100% | 100% | 100% | 0.301 |
| Corrected scores, Chow 0.01 | 65% | 92% | 100% | 100% | 0.235 |

Treatment not at random, at gap 0.5:

| Design | Bias of the average effect | Error per row |
|---|---:|---:|
| Now, average leaves | +0.363 | 0.501 |
| Chow 0.05 | +0.418 | 0.521 |
| Corrected scores | **+0.004** | 0.345 |
| Corrected scores, Chow 0.01 | **+0.002** | **0.276** |

What this says:

1. A significance test on splits cuts false segments from 55% to 10%, and lowers the error too. The cost is missed segments when the gap is small.
2. Honesty on top of the test loses many real segments at this size and does not reduce false ones further.
3. The correction removes the bias, but its splits are not safe: false segments stay at 65% even with the strict test. The test does not account for the search over many cut points. This must be solved before the correction ships.

Limits: one outcome shape, normal noise, five columns, one sample size, and a simple correct propensity model.

## User Stories

1. As a marketer, I want the default uplift tree to report no segments when there are none, so that I do not target on noise.
2. As an analyst, I want each leaf to show its treated rows, control rows, effect and margin of error, so that I know how far to trust it.
3. As an analyst, I want a warning when a leaf has too few treated or control rows, so that I do not act on a handful of customers.
4. As an analyst with campaign data that was not randomised, I want the effect corrected for who was treated, so that it is not biased by the targeting rule.
5. As an analyst, I want to know when treated and control groups hardly overlap, because no correction can repair that.

## Implementation Decisions

- **Defaults apply to `gain="causal"` only.** Other trees do not change. A user's explicit setting always wins, and `config()` shows the values used.
- **Default test on splits.** Candidate: the Chow test. Its level, and whether it corrects for the number of cut points searched, are set by measurement. Target: false segments in at most 10% of trials with no effect, at 1,000, 4,000 and 20,000 rows.
- **Default leaf kind** for causal trees is measured, not assumed: linear leaves gave the widest false spread (5.2 with a true effect of 0).
- **Leaf report.** Treated rows, control rows, effect, standard error and a 95% interval, in `leaves()`, `summary()` and the printed tree. Without honesty the interval is too narrow, because the same rows chose the split; the output says so.
- **Too few rows.** One warning per fit naming the leaves. A minimum per arm in the split search, so that such leaves are rarely made.
- **Correction is opt-in** (doubly robust scores with cross-fitting, using our own models for the treatment probability and the outcome). A user may pass known probabilities instead. It never switches on by itself.
- **Imbalance warning.** When a simple model can predict treatment from the columns, the fit warns that treatment does not look random and names the option. Its false alarm rate on random trials is measured.
- **Overlap.** Rows with a treatment probability near 0 or 1 are counted and reported.

## Testing Decisions

- `uplift_designs.py` is the acceptance test: false segments, segments found, bias and error, before and after.
- Interval coverage on simulated trials, with and without honesty: a 95% interval should hold the true effect in about 95% of leaves with honesty.
- Results on the Hillstrom email data before and after, with the change stated in the guide and in the existing blog post.
- Two-class outcomes, sample weights, missing values and an outcome in different units are each tested.

## Out of Scope

- Uplift in `ModelForest`, instrumental variables, regression discontinuity, more than two treatments.
- Any claim that the correction handles causes that are not in the data.
