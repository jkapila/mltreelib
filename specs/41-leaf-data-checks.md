# Spec 41: Leaf Data Checks

Status: Built, reviewed 2026-12-25

Scope boundary: this spec owns how a fitted tree reports input values that do not belong in their leaf, at fit and at prediction, and the user's choice to allow or refuse them. It extends the leaf extrapolation warning, which looks at the prediction. It starts after contrast coding lands. It does not repair data.

## Problem Statement

One bad value can ruin a good model, and nothing tells the analyst which one. In diamonds, 23 of 53,940 rows have a dimension of 0 or an impossible 31.8 or 58.9 mm. A linear tree of depth 6 with contrast leaves misses ordinary held-out rows by 280 on average, level with boosting (272 to 278), and the bad rows by 53,650. Boosting misses them by 2,400 to 2,900 and gives no sign of it.

The current warning compares the prediction with the leaf's targets. It caught 12 of the 31 times a bad row reached a test set. A bad input that leads to an ordinary-looking price passes unseen.

## Solution

The model tells the analyst which rows look wrong, in which column, and what the leaf normally sees. By default it only reports: every prediction is still made and unchanged. A user who wants to can refuse such rows, or limit how far a value may go beyond its leaf.

## Evidence

Prototype, 5 random 70/30 splits, depth 6. A leaf is a group of similar rows, so a value that is ordinary in the whole table can stand out in its leaf.

| Rule at prediction | Bad rows caught | Other rows flagged per 10,000 |
|---|---:|---:|
| Current warning on the prediction | 12 of 31 | 1.2 |
| Beyond the leaf's smallest or largest value | 15 of 31 | 97 |
| Beyond it by half the range | 15 of 31 | 3.7 |
| More than 10 interquartile ranges from the leaf's median | **31 of 31** | 3.6 |
| More than 15 interquartile ranges | **31 of 31** | 1.1 |

The minimum and maximum fail because bad training rows stretch them: once a leaf has seen a height of 0, another 0 looks normal. The median and quartiles barely move.

The same rule at fit, with 10 interquartile ranges, found the bad rows 84 of 84 times and all 23 distinct rows. It flagged about 16 other training rows per split. Several of those look like real errors that the hand-written definition missed: rows 3975, 20816 and 45979 have a height equal to their weight (1.41, 1.53 and 1.07), and rows 48037, 5337 and 23784 record a depth of 43 or 44 where their own sizes give 63 to 66.

The threshold was chosen on this dataset. The chosen rule below was then measured on others.

## Chosen rule

A value is reported when `|value - leaf median| / scale > 10`, with `scale = max(IQR, (q90 - q10) / 2, training IQR / 10)`. A leaf whose IQR is 0 uses the nearest ancestor's IQR, then the training standard deviation. Only columns on the leaf's path or line are scored. Quantiles are linear (numpy type 7), unweighted over rows with positive weight. A forest reports a cell when at least half of the members using its column do.

The column check at fit uses the whole column (median and IQR, standard deviation if the IQR is 0). It reports one value repeated among the far ones (at least 20 rows and 0.1%), otherwise a far share of at least 5%.

Reproduce with `benchmarks/suites/leaf_data_checks.py` (rules), `--patterns` (column check) and `--built` (the shipped check). Held-out rows, linear trees of depth 6, 5 splits:

| Data | Rows flagged per 10,000 | Interquartile rule above |
|---|---:|---:|
| diamonds (31 of 31 bad rows found) | 6 | |
| miami_housing | 23 | 95 |
| GiveMeSomeCredit | 132 | 1,982 |
| taiwanese_bankruptcy_prediction | 2,866 | 5,388 |

Held back from the design: heloc 43, physiochemical_protein 26, credit_card_clients_default 797, superconductivity 259.

**Against the rule.**

- It is quiet about bad values that are common. The floors that stop false alarms also hide the GiveMeSomeCredit codes 96 and 98, long-tailed money ratios and many planted zeros. The column check covers the codes, but not zeros planted in 10% of Miami's two area columns, which are within 10 interquartile ranges.
- `error` can refuse many honest rows: 29% on the Taiwanese data.
- On Food_Delivery_Time a deep tree isolates the zero coordinates, so they look normal in their leaf (674 of 6,202 found at depth 6, 5,562 at depth 3). The column check reports them.
- The column check uses the whole column because leaf scales found only 29 of 264 GiveMeSomeCredit codes at depth 6.
- A level missing from a leaf is common with many levels: 13% of Food_Delivery_Time test rows (rider ids) and 5% of churn rows.
- A forest rule of "any member" flagged 3 to 8 times as many rows on GiveMeSomeCredit and Food_Delivery_Time as "half of the members", and found no more of the bad diamonds.

## User Stories

1. As a data analyst, I want the fitted model to list training rows with values that do not fit their leaf, so that I find data errors I did not know to look for.
2. As a data analyst, I want each report to name the row, the column, the value and what the leaf normally sees, so that I can check the source.
3. As a user in production, I want a warning when a new row has such a value, so that a bad record is seen before its prediction is used.
4. As a user, I want predictions unchanged by default, so that the check never alters my model.
5. As a user with strict rules, I want to refuse such rows with an error, so that no decision rests on them.
6. As a user, I want to set how far a value may go beyond its leaf, so that one bad value cannot produce an absurd prediction.
7. As a user whose data grows over time, I want that limit off unless I choose it, so that honest growth is not cut.
8. As an analyst, I want repeated suspicious values, such as many zeros in one column, reported as a pattern, so that I can recognise missing values stored as numbers.
9. As a user of categories, I want levels the leaf never saw reported too.

## Implementation Decisions

- **Report by default, never change by default.** Maintainer decision, 2026-12-25.
- **One check setting** with three choices: warn (default), error, off. **One limit setting,** off by default, which holds an input column at a chosen distance beyond the leaf's normal span. It acts on the input, never on the prediction, and limited rows are always reported.
- **Leaf statistics:** median and quartiles for each numeric column, computed from the leaf's training rows and saved with the model. Older snapshots skip the check and say so.
- **Only columns that can affect the result by default:** those the leaf model or its path uses. A listing of all columns is available on request.
- **One warning per call,** naming the worst few rows and the total. The complete list is a method result with one record per row and column.
- **Zero spread.** See the chosen rule: ancestor IQR, then standard deviation; a column that never varied is not scored.
- **Unseen levels** are reported and never refused. How they are predicted is unchanged.
- **No repair.** The check never fills, drops or recodes a value.
- The existing prediction warning stays or merges into this one, so that a user sees one message, not two.

## Testing Decisions

- The diamonds rows are a permanent test case: all 23 found at fit.
- False alarms are measured on real datasets of different shapes, including skewed money columns, counts with many zeros, and data ordered in time. The default threshold is set from those, not from diamonds alone.
- Predictions with the default setting are identical to predictions with the check off.
- Fit and predict time are measured before and after on 100,000 rows.

## Out of Scope

- Repairing, imputing or removing values.
- Checks that need rules between columns, such as height against depth percentage. A leaf finds some of these indirectly.
- Drift monitoring across many prediction calls.

## Further Notes

The blog draft on the 23 diamonds rows uses this work and is published after it lands.
