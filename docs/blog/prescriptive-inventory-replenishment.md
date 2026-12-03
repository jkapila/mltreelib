---
title: "Inventory Replenishment with Model Trees: A Real-Sales Replay Under Shared Constraints"
description: "Safety stock calculation from sales forecasts: a UCI Online Retail replay of asymmetric stock costs and shared purchasing limits, with explicit assumptions."
keywords:
  - prescriptive analytics
  - inventory replenishment
  - newsvendor problem
  - model trees
  - sales forecasting
  - constrained optimization
  - retail supply chain
date: "2026-11-29"
updated: "2026-11-29"
version: "0.4.21"
---

# How Do You Calculate Safety Stock When Orders Share Budget and Space Limits? A Real-Sales Replay

A buyer cannot place an order for “a lower forecast error.” They need quantities for particular products, within the purchasing budget and the space available that day. A forecast helps, but the ordering decision also depends on what shortages and surplus stock cost.

**This safety stock calculation case study replays three ordering rules against real UCI Online Retail sales.** The cost-based quantity above the forecast plays the role of safety stock; reorder points and lead times are out of scope. The sales and selling prices are observed. Procurement costs, space weights, and budgets are explicit assumptions. We measure how the rules behave under those assumptions, without claiming an inventory policy was deployed or that recorded sales reveal all customer demand.

The distinction matters. A method can reduce an assumed shortage penalty while barely changing the fraction of units served. Which outcome does your buying team actually need?

## What ordering decision are we making?

Suppose several products compete for one daily purchasing allowance. Ordering every product's mean forecast can use the entire allowance before the buyer accounts for uncertainty. Ordering a high quantile for every product can exceed it even faster.

The problem has two layers. First, estimate a distribution of future sales for each product. Second, choose a joint allocation that reflects the economic assumptions and the shared limits. The model remains the same when the decision rule changes, which helps separate forecasting from allocation.

```mermaid
flowchart LR
    A["Historical invoice lines"] --> B["Training-only SKU selection<br/>and price estimates"]
    B --> C["One model tree per SKU"]
    C --> D["Mean and leaf sales quantiles"]
    D --> E{"Ordering rule"}
    E --> F["Mean + uniform scale"]
    E --> G["Critical fractile + scale"]
    E --> H["Dual prices + feasibility repair"]
    F --> I["Same held-out sales<br/>same daily caps"]
    G --> I
    H --> I
    I --> J["Penalty, service, resource use"]
```

*Read the diagram from left to right.* Every policy receives forecasts from the same fitted trees and faces the same resource limits. Differences in the replay therefore come from the ordering rule, rather than a different prediction model. This diagram describes the experiment, not a production inventory system.

A useful operational comparison must show what each rule sacrifices. Here we report shortage-plus-overage penalty, unit fill, selling-price-weighted fill, and peak use of both resources. A single cost number cannot describe all four.

## What is real, and what is assumed?

[UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), donated by Daqing Chen, contains invoice transactions for a UK-based non-store retailer. It is available under CC BY 4.0. The source includes cancellations and customers from several countries, and many customers are wholesalers.

This example uses positive-quantity, positive-price UK merchandise lines. Cancellation invoices and non-merchandise stock codes are excluded explicitly. Those choices define a **recorded positive-sales** target. They do not reconstruct demand lost to stockouts, net returns, or the company's actual procurement history.

| Component | Source or assumption | Why the distinction matters |
|---|---|---|
| Daily product units | Sum of qualifying invoice quantities | The observed target is sales, not unconstrained demand. |
| Product selection | Highest training-period unit totals | Future bestsellers cannot influence the selected portfolio. |
| Selling-price weight | Each SKU's training-period median UnitPrice | Price estimates do not use the evaluation period. |
| Procurement cost | 60% of that price | No purchase-cost ledger is available. |
| Shortage penalty | Selling price minus assumed procurement cost | An illustrative lost-margin proxy, not measured customer harm. |
| Overage penalty | 5% of selling price per surplus unit | A single-period assumption, not observed storage expense. |
| Space weight | Repeating normalized weights of 1, 1.25, 1.5, and 1.75 | The source has no product dimensions. |
| Daily caps | 85% of training-average weighted units; 75% of training-average procurement value | Limits are fixed before the evaluation period. |

An absent product-day invoice group becomes zero recorded positive sales. That is an aggregation convention, not evidence that latent demand was zero. Sundays, stockouts, unavailable products, and lack of customer interest can all produce the same observed zero.

The costs are deliberately simple enough to inspect. A team with an actual procurement ledger must replace them with its own accounting and operational definitions before interpreting the policy economically.

## How do you keep the chronology intact?

The replay chooses 12 products from the training period, fits their trees, then evaluates the following 28 complete calendar days. It excludes the source's final partial day. No product selection, price estimate, model fitting, or cap calculation uses those held-out dates.

```mermaid
flowchart LR
    A["2010-12-01 to 2011-11-10<br/>Training window"] --> B["Freeze 12 SKUs, median prices,<br/>model parameters and caps"]
    B --> C["2011-11-11 to 2011-12-08<br/>28-day recorded-sales replay"]
    C --> D["Score each policy<br/>without refitting"]
    D --> E["Inspect service and feasibility<br/>before any deployment claim"]
```

*The freeze point is the important boundary.* A SKU that becomes popular during the evaluation period cannot enter the portfolio retroactively. The evaluation also contains seasonal change near the end of the year. Chronological separation checks performance under that change; it does not guarantee robustness to every future season.

Each SKU receives a shallow ModelTree with mean leaves, max_depth=3, min_rows=20, prune="none", and seed 42. Its inputs are day of week, month, and day of month: calendar information available before ordering. The example does not use future sales or invented promotion indicators.

These are modest models. They do not know stock availability, supplier delays, promotions, or order-book demand. That restriction makes the decision mechanics easy to follow, while limiting the forecast quality a buying team can expect.

## How does a forecast become a safety stock quantity?

For product $k$, let $Y_k$ denote the next period's recorded-sales target, and let $q_k$ be the proposed quantity. Let $s_k$ be the shortage penalty and $h_k$ the overage penalty. The single-period loss is

$$
C_k(q_k,Y_k)=h_k(q_k-Y_k)_+ + s_k(Y_k-q_k)_+,
$$

where $(a)_+=\max(a,0)$. Too much stock incurs the first term. Too little incurs the second. This is the classical newsvendor shape, with the important qualification that our observed sales proxy does not identify true demand.

Without shared constraints, the critical fractile is

$$
\tau_k=\frac{s_k}{s_k+h_k},\qquad q_k=F_k^{-1}(\tau_k).
$$

Under this example's price-proportional costs, the fractile is $0.4/(0.4+0.05)$, or approximately 0.889, for every SKU. The selected quantity differs because the learned sales distributions differ.

The tree's quantile(x, tau) method provides an empirical training-leaf quantile. It is useful for this decision exercise, but a 5–95% leaf range is not a calibrated guarantee about future coverage. The held-out series can move outside its historical leaf distribution.

![Held-out recorded sales, mean forecasts, and training-leaf quantiles for four products](../assets/replenishment_prediction_intervals.svg)

*The dark line shows recorded sales, the dashed line shows the mean forecast, and the band shows historical leaf quantiles.* Large spikes expose what calendar-only trees miss. A wide band signals variation in training observations; it does not identify a stockout probability or establish the correct order quantity by itself.

## What do shared limits change?

Let $v_k$ be a product's assumed space weight and $c_k$ its assumed procurement cost. The daily allocation must satisfy

$$
\sum_k v_kq_k\le V_{\max},\qquad
\sum_k c_kq_k\le B_{\max},\qquad q_k\ge0.
$$

We compare these rules:

- **Mean + scale** proposes each mean forecast, then scales every quantity by the same factor until both caps hold.
- **Fractile + scale** proposes each critical-fractile quantity, then applies the same uniform repair.
- **Dual + repair** searches resource prices to adjust the product-specific fractiles, then checks and repairs feasibility explicitly.

The dual approach assigns nonnegative prices $\lambda$ to space and $\mu$ to purchasing capital. For a continuous idealization, its stationary condition is

$$
F_k(q_k)=\frac{s_k-\lambda v_k-\mu c_k}{s_k+h_k}.
$$

A product that consumes an expensive resource receives a lower target fractile. If its numerator is nonpositive, the proposal is zero. This is more selective than cutting all products proportionally.

The implementation searches the two prices with bounded coordinate bisection. Empirical quantiles are approximate and can jump. **The routine therefore checks both caps and scales any remaining violation away. It does not certify a global optimum.** Continuous orders also ignore case packs, minimum orders, and integer quantities.

![Average proposed quantities by training-selected product and policy](../assets/replenishment_allocation_shift.svg)

*Each group is one SKU, and each bar is its mean proposed daily allocation.* This picture explains the mechanism behind the aggregate results. Selective allocation changes which products receive the allowance. It does not create extra warehouse space or purchasing capital.

## What did the real-sales replay measure?

The following block is generated by the script's --update-docs option. The same command regenerates all three charts on this page.

<!-- replenishment-results:start -->
Training: **345 days**, ending **2011-11-10**. Evaluation: **28 days**, **2011-11-11** to **2011-12-08**, with **37,472 recorded units**.

Daily assumed caps: **1,284.953 normalized space units** and **£590.906 procurement budget**.

| Policy | Assumed penalty (£) | Unit fill | Price-weighted fill | Peak space use | Peak budget use |
|---|---:|---:|---:|---:|---:|
| Mean + scale | 10,378.96 | 37.05% | 40.18% | 100.00% | 100.00% |
| Fractile + scale | 10,446.02 | 37.61% | 40.24% | 100.00% | 100.00% |
| Dual + repair | 10,003.00 | 37.06% | 42.81% | 94.07% | 100.00% |

Training-selected stock codes: 23166, 84077, 85099B, 22197, 85123A, 84879, 21212, 22616, 17003, 22178, 15036, 21977.
<!-- replenishment-results:end -->

![Assumption-based penalty, unit fill, and price-weighted fill across the three policies](../assets/replenishment_financial_comparison.svg)

*Read the panels together.* The dual proposal has the lowest assumed penalty in this replay and serves a larger share of price-weighted sales. Unit fill remains close to the mean policy. Improving one objective does not imply a broad service improvement.

The large remaining shortfall deserves attention. This portfolio is selected for high historical volume, the resource caps are restrictive, and calendar-only predictions miss bursts of wholesale ordering. A buyer must diagnose that shortfall before interpreting a relative improvement as an adequate service level.

“Price-weighted fill” uses training median prices as fixed weights. It is not realized revenue, contribution margin, or customer lifetime value. Similarly, the penalty column evaluates the stated loss function. It is not money saved in an intervention at the retailer.

## What can a buying team use from this exercise?

The transferable idea is to keep three objects separate: the forecast distribution, the economic assumptions, and the allocation rule. Updating a shortage penalty need not change the forecasting model. Updating a purchasing cap need not redefine the outcome.

For an operational trial, retain the proposal before the day starts, record any manual override and its reason, and compare outcomes after sales and stock-availability data arrive. A retrospective replay alone cannot establish whether an intervention improves the business.

Supplier lead times, inventory carried between days, backorders, substitutions, and lost sales are absent here. Each evaluation day resets as an independent single-period exercise. The model does not track stock positions or claim to solve a multi-period replenishment system.

A sensible next experiment varies the assumed cost ratios and caps on validation periods, then freezes a policy for a new chronological evaluation. Do not select the best economic assumptions by inspecting the same held-out result repeatedly. With real availability data, investigate demand censoring before adding more complex model families.

## Reproduce and inspect

Run the script with the optional workbook reader. The archive downloads to the operating system's temporary directory, is checked against a pinned SHA-256 hash on every run, and receives a provenance sidecar. The raw workbook is never bundled with the package.

```bash
RAYON_NUM_THREADS=1 uv run --with openpyxl python scripts/prescriptive_replenishment.py --update-docs
```

Use --archive /path/to/online-retail.zip to reuse the official archive from another location. A changed archive fails the checksum check. The script prints the exact date windows, selected stock codes, caps, and policy results, and asserts daily feasibility before drawing figures.

The [implementation](https://github.com/jkapila/mltreelib/blob/main/scripts/prescriptive_replenishment.py) contains the selection and allocation rules. The [forecasting concept page](../concepts/timeseries-forecasting.md) explains the wider time-series workflow, while the [regression guide](../guides/regression.md) explains the model-tree surface. For the decision distinction behind targeting and ordering, compare the [uplift case study](uplift-modeling-with-causal-trees.md).

Source attribution: Chen, D. (2015), [Online Retail, UCI Machine Learning Repository](https://doi.org/10.24432/C5BW33), CC BY 4.0. This page replaces the earlier synthetic 50-SKU demonstration; its old simulation totals and timing claims are not evidence for this real-data replay.

Before buying more stock, which assumption in the loss function would your operations team challenge first?
