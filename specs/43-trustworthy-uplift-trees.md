# Spec 43: Trustworthy Uplift Trees

Status: Built, reviewed 2026-12-25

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

## What was built

- `split_test="effect"` (default for `gain="causal"`): Welch z of the difference between the children's effects; the maximally selected statistic approximation of Miller and Siegmund, capped by Bonferroni over the cut points counted per column (both missing-value directions, and the category cuts really searched), then Bonferroni over columns; level 0.05.
- Other causal defaults: average leaves, no pruning, honesty off, 20 treated and 20 control rows per child, 5 events and non-events per arm and child for two-valued outcomes.
- `chow`, `mob` and `ctree` are refused for causal trees: they test the outcome. The Chow candidate above was rejected on measurement: it never uses the treatment column, so with four columns driving the outcome and no effect it kept a false root split in most trials, and it found opposite effects (+1 and -1) in about one trial in twenty.
- Leaf report, `UpliftWarning`, `correction="doubly_robust"`, `propensity=`, `overlap_limits`. `retrain` is refused for causal trees.

## Measurements that chose the design (prototype, `uplift_designs.py`)

| Question | Finding |
|---|---|
| False root splits of `chow` at 0.05 | 66% to 74% when other columns drive the outcome (5 columns), 21% to 26% for binary outcomes |
| Effect test, final design, 30 null cells | 0.9% to 8.6% false |
| Without the event floor (binary, 10% treated) | 10.6% false: the floor is needed |
| Default `cp_alpha` pruning after the test | keeps only 2% (binary, gap 0.1) and 7% (opposite effects) of root splits |
| Interval on the rows that chose the split | "95%" covers 35% to 87% of leaves in trees that split; honest leaves 93% to 97% |
| Pooled standard error, unequal variances and 10% treated | covers 56% to 63%; Welch t about 95% |
| Wrong propensity model, right outcome model | unbiased, false splits 15%; both wrong: bias +1.80 |
| Capping instead of dropping extreme probabilities | creates false splits (up to 94%) |

## Acceptance on the built library

`uplift_designs.py now`: the table under Evidence, the same simulation through the library (2,000 rows; 200 trials; share with more than one segment; default depth).

| Treatment at random | Gap 0 | 0.2 | 0.5 | 1.0 | Effect error at 0.5 |
|---|---:|---:|---:|---:|---:|
| 0.4.22 settings, average leaves | 52% | 58% | 96% | 100% | 0.203 |
| New defaults | 8% | 16% | 82% | 100% | 0.172 |
| New, honesty | 6% | 9% | 42% | 99% | 0.227 |
| New, correction | 3% | 20% | 100% | 100% | 0.112 |

| Treatment not at random | Gap 0 | 0.2 | 0.5 | 1.0 | Bias at 0.5 | Effect error at 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| 0.4.22 settings, average leaves | 100% | 99% | 100% | 100% | +0.381 | 0.517 |
| New defaults | 70% | 66% | 93% | 100% | +0.512 | 0.574 |
| New, honesty | 24% | 27% | 52% | 99% | +0.558 | 0.605 |
| New, correction | 8% | 18% | 96% | 100% | +0.002 | 0.121 |

`uplift_designs.py built`, library defaults at full depth:

- **No effect anywhere** (1,000 trials per cell; 1,000 to 20,000 rows; 5 and 20 columns; 0/1 outcomes; 10% treated; 3, 12 and 50 categories with even and uneven frequencies, also `cat_search="single_vs_rest"`; 20% missing; sample weights): a split appears in 0.5% to 8.3% of trials. The highest is a 0/1 outcome with 10% treated, 20,000 rows and 20 columns.
- **A real difference** (500 trials per cell): a false split (on another column, or in a node where 98% of rows share one effect) appears in 3.4% to 11.4% of trials. Three of 14 cells are above the 10% target: opposite effects 11.4%, four columns driving the outcome 11.0%, unequal sample weights 11.0% (all at 4,000 rows). The level was not changed.
- **Imbalance warning** on randomised trials: 1.1% to 4.3%. When treatment depends on a column: 100%, except mild dependence (probability 0.4 to 0.6) at 1,000 rows, 67%.
- **95% interval with `honesty=True`**: covers 93.6% to 95.7% of leaves, with and without the correction.

Fit time, 100,000 rows x 10 columns, 6 threads. Causal default: 0.46 s (linear leaves) before, 0.31 s after. Like for like, average leaves went from 0.21 s to 0.30 s although the tree is smaller: a fit with `max_depth=0` already takes 0.32 s, so the time is outside the split search, most likely the imbalance check. Regression: 0.23 s and 0.25 s. The correction adds about 1 s.

## What goes against the design

- **Without the correction, treatment that is not random still produces segments** (70% with no difference) and the average effect is more biased than before (+0.51 against +0.38), because a smaller tree adjusts less. The fit warns and names the option; it never switches the correction on by itself.

- **Power.** At 4,000 rows and a gap of 0.2 the effect test finds the split less often than the Chow test did (12% against 17%); for a binary outcome, gap 0.1, 52% against 62%. Much of Chow's advantage was false positives.
- **Honesty is costly**: at 4,000 rows and gap 0.5 the right split is found in 67% of trials instead of 94%, and the error rises from 0.103 to 0.147.
- **The row-order guarantee covers the default design.** `honesty=True` and the correction draw seeded random folds by row position.
- **Rare and skewed outcomes** (5% events with 50 treated against 500; lognormal) reach about 90% to 92% coverage, not 95%.
- Nothing corrects for causes that are not in the data.
