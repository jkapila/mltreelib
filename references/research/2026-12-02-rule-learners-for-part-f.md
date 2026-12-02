# Rule learners for Spec 36 Part F (OneR and its family)

**Date:** 2026-12-02. **Method:** web research by a delegated agent. Items marked *(unverified)* came from memory, not from a source read in that session.

## OneR (Holte 1993)

- Holte, R.C. (1993). Very simple classification rules perform well on most commonly used datasets. *Machine Learning* 11, 63–90. https://www.doi.org/10.1023/A:1022631118932
- **Algorithm:** for each attribute, map each value (or numeric bucket) to its majority class, score training accuracy, and keep the best attribute. The output is one attribute plus a value-to-class table.
- **Numeric attributes:** sort the values and cut them into intervals, each holding more than a minimum count of one class (6 in the paper; Weka's default bucket size is 6). Adjacent intervals that predict the same class are merged *(unverified)*.
- **Missing values:** treated as their own value in the original. The R `OneR` package drops them by default. https://archive.linux.duke.edu/cran/web/packages/OneR/vignettes/OneR.html
- **Ties:** the R package takes the first attribute, with an optional chi-squared tie-break.
- **Performance:** "roughly comparable" to C4.5-era learners on the UCI sets used. Re-check this before citing parity.
- **Regression:** no classic variant. A mean-per-bucket version is an easy extension, and must be labelled as one.

## The family

| Learner | Output | Fit for a dependency-free Rust core |
|---|---|---|
| ZeroR | constant (majority / mean) | trivial; use as the floor |
| PRISM *(unverified)* | unordered rules per class | easy; overlaps need ordering |
| RIPPER / IREP (Cohen 1995) | ordered list per class | feasible, the largest direct learner |
| CN2 *(unverified)* | ordered or unordered | moderate (beam search + significance test) |
| PART (Frank & Witten 1998) | ordered list from partial trees | **best value**: reuses the tree code |
| Bayesian Rule Lists / SBRL (arXiv 1602.08610) | rule list | poor fit (MCMC) |
| CORELS (arXiv 1704.01701) | certifiably optimal list | heavy, categorical only; defer |
| SIRUS (arXiv 1908.06852) | stable rules from forests | good later; reuses forest paths |
| RuleFit (arXiv 0811.1679) | weighted rules (lasso) | only if a lasso exists |
| SLIPPER (AAAI 1999) | boosted weighted rules | more code than value |
| Skope-rules *(unverified)* | rules above precision/recall thresholds | idea easy to copy; package is scikit-learn based |

## Tree-path rules vs direct induction

- **Tree paths** are mutually exclusive and exhaustive: every row hits one leaf, and no conflict resolution is needed. They can be long and can repeat conditions.
- **Direct learners** optimise coverage. They give short, ordered lists with a default rule, and they resolve overlaps.
- **Ensemble rules** need selection to stay small.

## Explainability metrics

Rule length, number of rules, total conditions, coverage, support, precision/confidence, lift, fidelity to the explained model, and stability across resamples (SIRUS).

## Recommended build order (adopted into Spec 36 F3–F4)

1. Tree-path `rules(simplify="none"|"pessimistic")` (done, #55)
2. ZeroR floor
3. OneR
4. PART
5. `explain_rules(model, X)` surrogate
6. SIRUS after the forest slice

Defer CORELS, BRL and SLIPPER.
