# Pricing perishables and auditing price changes: methods and results on synthetic data

This report covers the dynamic pricing half of the project, added in a December 2026 extension: how demand responds to price, how to mark down items near their sell-by date, and how a real audit of a price change should be designed and sized. The audit half (schema, ETL, mixed model, change points) is described in the README. Every number below is printed by `python scripts/extension_results.py`, and every figure is written by the same script with `--figures`. All data is synthetic: the simulators plant known effects so that each method can be checked against the truth.

## 1. Demand and price elasticity

### Model

For item i in store s on day t, expected units sold are

    E[units_sit] = exp(a_si + d_t + e_c(i) ln p_sit),

where a_si is a store-item level, d_t a day effect shared by every store (a weekday pattern plus a chain-wide shock), p_sit the shelf price and e_c the price elasticity of the item's category. The elasticity is the percent change in units for a 1% change in price. The simulator draws units as Poisson around a gamma multiplier with variance 0.2, so sales are overdispersed and slow items often sell nothing. Prices move with weekly promotions (20% of store-item weeks, 10% to 30% off) and same-day clearance markdowns (8% of days, 20% to 50% off). Both are drawn independently of demand, which is what makes the elasticity identifiable here (see Limits).

### Estimation

Taking logs of units fails on days with zero sales, and dropping those days keeps only the days when demand happened to be high, which biases the price coefficient toward zero; the log of a noisy count is also biased by itself, because E[ln y] is not ln E[y]. Poisson pseudo-maximum likelihood (PPML) avoids both problems. It fits the exponential mean above directly, keeps zeros, and is consistent whenever the mean is right, whatever the variance, so overdispersion costs efficiency but not bias. The model includes a dummy for each store-item and each day; Poisson regression has no incidental-parameter bias from such dummies. Standard errors are clustered by store-item.

### Results

On one panel of 12 stores, 24 items and 56 days (16,128 rows, 10.2% with no sales), PPML covers the planted elasticity in five of six categories; bakery, with only two items, is the exception (-1.809, interval -1.968 to -1.650, planted -2.0). OLS on log units, with zero days dropped, is closer to zero than the truth in every category.

![Elasticity estimates by category on one panel](figures/elasticity.png)

One panel shows little about bias, so the estimate was repeated on 20 panels with different seeds:

| Category | Planted | PPML mean | PPML sd across panels | Mean clustered se | Intervals covering | Log OLS mean |
|---|--:|--:|--:|--:|--:|--:|
| Prepared | -2.6 | -2.591 | 0.059 | 0.077 | 20 of 20 | -2.427 |
| Seafood | -2.2 | -2.195 | 0.088 | 0.098 | 19 of 20 | -2.079 |
| Bakery | -2.0 | -2.010 | 0.126 | 0.098 | 16 of 20 | -1.956 |
| Produce | -1.8 | -1.794 | 0.046 | 0.049 | 19 of 20 | -1.656 |
| Meat | -1.4 | -1.402 | 0.095 | 0.101 | 19 of 20 | -1.282 |
| Dairy | -0.8 | -0.800 | 0.121 | 0.078 | 15 of 20 | -0.695 |

The mean absolute bias is 0.005 for PPML and 0.118 for log OLS. The PPML intervals covered the planted value in 108 of 120 cases (90%). In bakery and dairy the spread of the estimates across panels is larger than the average clustered standard error, so those intervals are too narrow; with 2 and 4 items, each category's coefficient rests on 24 and 48 store-item clusters, and clustered errors are known to run small with few clusters. A real study should report intervals from a cluster bootstrap or widen them for such categories.

## 2. Markdowns for items near their sell-by date

### Problem

A store holds `stock` units with `days` days left to sell them. Each morning it chooses a discount from the ladder 0%, 10%, ..., 70%. Discounts may deepen but never come back up, since raising a price already cut confuses shoppers. Demand on day t at discount d is Poisson with mean

    lambda_t(d) = base x decay^t x (1 - d)^e,

so it falls as the item ages and rises with the discount according to the elasticity e. Units sold are the smaller of demand and stock. Units left after the last day are thrown away at a disposal cost w per unit ($0.30 unless stated). The purchase cost is already spent, so the objective is expected revenue minus w times expected waste.

### Dynamic program

With state (t, x, k), the day, the units left and the current discount index, the value function satisfies

    V_T(x, k) = -w x
    V_t(x, k) = max over j >= k of  p_j E[min(D_tj, x)] + sum over s of P(x' = s | x, D_tj) V_t+1(s, j),

where p_j is the price at discount j and D_tj is the Poisson demand. The expectation of min(D, x) and the transition probabilities are computed exactly from the Poisson distribution, the program is solved backward, and ties keep the current price. For 60 units, 4 days and 8 discounts this takes well under a second.

Every policy, optimal or fixed, is a table giving the discount for each state, so the same backward recursion with the action fixed gives its exact expected revenue and waste, and the same forward loop simulates it. The fixed rules compared are: no markdown; 30% off on the last day; 50% off on the last day; and 30% off on the second-to-last day, then 50% on the last.

### Results

Expected net revenue as a share of the optimal policy's, from the exact evaluation:

| Item | Stock, days, elasticity | No markdown | 30% off last day | 50% off last day | 30% then 50% | Optimal net | Waste: none, optimal |
|---|--:|--:|--:|--:|--:|--:|--:|
| Strawberries 1 lb | 60, 4, -1.8 | 81.4% | 87.8% | 94.5% | 96.8% | $179.49 | 36.3%, 2.3% |
| Salmon fillet per lb | 40, 3, -2.2 | 78.9% | 90.2% | 94.5% | 93.6% | $365.02 | 39.0%, 2.7% |
| Sourdough loaf | 30, 2, -2.0 | 89.4% | 98.1% | 90.2% | 83.7% | $121.68 | 25.8%, 3.9% |
| Sushi roll | 25, 2, -2.6 | 81.4% | 95.5% | 91.5% | 86.1% | $171.66 | 33.0%, 2.8% |
| Greek yogurt 32 oz | 40, 7, -0.8 | 100.0% | 99.3% | 98.6% | 97.6% | $162.07 | 24.8%, 24.8% |

Three points stand out. First, no fixed rule is best everywhere: the two-step rule is best for strawberries, a deep last-day cut for salmon, and a mild last-day cut for sourdough and sushi. The optimal policy beats the best fixed rule for each elastic item by 1.9% (sourdough) to 5.8% (salmon) because it reacts to the units actually left. Second, the optimal policy wastes 2% to 4% of stock on the elastic items, not zero: clearing the last unit costs more in price than it saves. Third, for yogurt every markdown loses money at a $0.30 disposal cost, because demand is inelastic and a cut gives up more revenue on units that would sell anyway than it gains in extra units.

### From estimate to decision

Planning with the PPML elasticities from section 1 (for example -1.83 for strawberries and -1.81 for sourdough) instead of the true values, and evaluating under the true demand, costs at most 0.013% of the optimum (sourdough). The policy is forgiving of moderate error. Planning with an elasticity off by 25% in either direction keeps at least 98.2% of the optimum on every item; halving it costs strawberries 11.3%:

| Item | Elasticity x 0.5 | x 0.75 | x 1.25 | x 1.5 |
|---|--:|--:|--:|--:|
| Strawberries | 0.887 | 0.996 | 0.995 | 0.983 |
| Salmon | 0.987 | 0.994 | 0.995 | 0.984 |
| Sourdough | 0.968 | 0.998 | 0.999 | 0.995 |
| Sushi roll | 0.980 | 0.994 | 0.995 | 0.991 |
| Greek yogurt | 1.000 | 1.000 | 0.982 | 0.973 |

### Checks, and demand noisier than planned

For strawberries, 20,000 simulated runs of the optimal policy average $179.50 (se 0.10) against an exact value of $179.49, and of the two-step rule $173.78 (se 0.11) against $173.80. When demand is more variable than the policy assumed (a gamma multiplier with variance 0.3 on each day's mean), the optimal policy still earns more than the two-step rule, $167.45 against $162.56, and wastes less, 5.6% of stock against 9.9%.

### Pricing waste

The disposal cost is also a policy lever: a retailer that counts the environmental cost of waste can raise w. Solving the yogurt problem for w from $0 to $20 traces the best achievable revenue for each level of waste. At w = $3 waste falls from 24.8% to 4.6% of stock for 5.6% less revenue. Every fixed rule lies below this curve: the two-step rule wastes 15.9% and earns $160.06, while the optimal policy at w = $1 wastes 12.7% and earns $161.18. Raising w can never raise expected waste, by a revealed-preference argument (if policy A is optimal at w1 and B at w2 > w1, adding the two optimality conditions gives (w2 - w1)(waste_A - waste_B) >= 0), and a test checks this.

![Revenue against waste for greek yogurt](figures/markdown-frontier.png)

## 3. Auditing a price change

### Design

A chain puts electronic shelf labels in 6 of its 12 stores on day 35 of 70, and the audit asks whether shelf prices in those stores then rose. The simulator draws log shelf prices as

    ln p_sit = a_si + g_t + u_s,week(t) + tau_st + e_sit,

with a store-item level a_si, a chain-wide day effect g_t (drift and promotions), a store-week shock u with sd 0.01, the planted effect tau (0.02 in the first week after the change in treated stores, 0.04 after that) and day noise e with sd 0.03. The store-week shock matters most: it moves every item in a store together, so items within a store are not independent, and the store is the unit that counts.

### Estimators

The difference-in-differences estimate comes from regressing ln p on treated x post with store-item and day fixed effects. On a balanced panel with one event date, this equals the simple two-by-two comparison, the mean pre-to-post change in treated stores minus that in control stores, which the code checks to 12 decimals. The fixed effects are removed by two-way demeaning, which is exact on a balanced panel, and the standard error is clustered by store with the usual small-sample factor and t critical values with G - 1 degrees of freedom.

With 12 clusters, clustered standard errors are themselves unreliable, so the main test is randomization inference. Under the sharp null that the change affected no store, the prices would have been the same whichever 6 stores were chosen. The estimate is recomputed for all C(12, 6) = 924 possible choices, and the p-value is the share at least as large in absolute value as the observed one. This test is exact for any number of stores, given that the rollout could as well have chosen any other six. Above 20,000 possible choices the code samples 2,000 of them and counts the observed one once, which keeps the test valid.

The event study replaces treated x post with treated x (week since the change = k) for every week except the one before the change, the reference. Coefficients before the change should be zero if treated and control stores were on parallel paths; an F test with (4, 11) degrees of freedom checks all four together.

### Results

| Quantity | Value |
|---|--:|
| Planted average effect over the five post weeks | 0.0360 |
| Difference-in-differences estimate | 0.0357 (3.63%) |
| Store-clustered standard error | 0.0038 |
| 95% interval | 0.0273 to 0.0441 |
| Randomization p-value | 0.0022 (2 of 924, the smallest possible) |
| Pre-trend F test | F = 1.04, p = 0.432 |
| Same panel with no effect: estimate, randomization p | -0.0003, 0.950 |

Every weekly interval in the event study contains the planted value, including the four pre-change weeks, whose estimates (0.006 to 0.013) are noise from the store-week shocks.

![Event study around the shelf-label rollout](figures/event-study.png)

## 4. How many stores a real study needs

Each simulated study draws a new world and a new set of treated stores (half of them), puts 4 weeks before and 4 after the change, plants a step effect, and runs the randomization test at the 5% level. Power is the share of 1,000 studies that reject:

| Stores | 0.5% effect | 1% effect | 2% effect |
|--:|--:|--:|--:|
| 8 | 0.078 | 0.236 | 0.770 |
| 12 | 0.186 | 0.595 | 0.990 |
| 20 | 0.291 | 0.827 | 1.000 |
| 30 | 0.472 | 0.943 | 1.000 |

With no effect, 12 stores reject in 5.1% of studies, the nominal rate. Three design lessons follow.

- Stores, not observations, set the power. With 12 stores and a 1% effect, power is 0.486 with 6 items per store, 0.595 with 24 and 0.575 with 96; quadrupling the price observations does nothing once the store-week shocks dominate. Without those shocks the same design has power 1.000, which is what a naive power calculation that treats every price as independent would promise.
- Below a minimum size the test cannot succeed at all. With 6 stores split 3 and 3 there are 20 assignments, and since an assignment and its mirror give estimates of equal size, the smallest attainable p-value is 2/20 = 0.1. A 6-store study had power 0.000 even for a 5% effect.
- A 1% effect needs about 20 stores for 80% power; a 2% effect needs about 8 to 12.

![Power by number of stores](figures/power.png)

## 5. Testing many products

The audit's loyalty question is often asked item by item: which items are priced differently for loyalty members? For each of the 24 items, the markup over the tag is regressed on loyalty and evening with store effects (removed by subtracting store means within the item) and HC1 errors. Lines charged more than 4% above the tag are left out of these per-item tests. They are scanning errors, reported by the discrepancy report, and with about 200 lines per item, two or three such lines in one group can dominate a test.

With 24 tests, an unadjusted 5% rule expects about one false finding per audit from the 18 items with no effect. Bonferroni rejects when p < 0.05/24 and controls the chance of any false finding. Benjamini-Hochberg sorts the p-values, finds the largest rank i with p_(i) <= 0.05 i / 24, and rejects the i smallest; it controls the expected share of false findings among findings, at 0.05 x m0/m when the tests are independent or positively dependent.

The simulation gave a 1% loyalty price to 6 items (strawberries, blueberries, salmon, greek yogurt, rotisserie chicken, sushi) and repeated the audit 200 times with 200 shoppers each:

| Rule | Findings | False findings | False discovery rate | Audits with a false finding | Targeted items found |
|---|--:|--:|--:|--:|--:|
| Unadjusted | 6.92 | 0.92 | 0.118 | 62.0% | 100% |
| Bonferroni | 6.04 | 0.04 | 0.005 | 3.5% | 100% |
| Benjamini-Hochberg | 6.25 | 0.25 | 0.034 | 21.5% | 100% |

Benjamini-Hochberg's false discovery rate, 0.034, sits under its bound of 0.0375. Because receipts in this simulated world are exact apart from cent rounding, a 1% targeted price is visible in every item and all three rules find all six; here Bonferroni gives up nothing. With noisier real receipts, effects near the noise level are where Benjamini-Hochberg keeps power that Bonferroni loses.

## 6. Verification

The 31 extension tests check each method against a known answer:

- Demand: the panel is reproducible and complete; PPML recovers the planted elasticities within 4 standard errors; with no price response, no elasticity is found.
- Markdowns: the Poisson transition matrices are proper distributions and sales equal demand when stock is ample; the dynamic program equals a brute-force search over all 3,888 monotone policies of a 3-unit, 2-day, 3-discount problem; on a one-day problem it matches the closed-form optimum; it beats every fixed rule on all five items; it never marks down when demand ignores price; simulation agrees with exact evaluation within 4 standard errors; higher waste costs never raise waste or revenue; planning with the true elasticity is never beaten.
- Price change: the regression equals the two-by-two difference of means and a dummy-variable regression with clustered errors; the effect, the effect path and flat pre-trends are recovered; a panel without an effect gives no finding; unbalanced panels are refused; the randomization test rejects at most 8% of the time under the null in 400 runs, cannot reject with 6 stores, and gains power with stores and effect size.
- Many products: Benjamini-Hochberg matches a hand calculation and statsmodels on 20 random sets of p-values; a targeted loyalty price reaches only the chosen items; the per-item coefficients and HC1 errors match a dummy-variable regression; Benjamini-Hochberg finds all six targeted items with at most one false finding on a seeded audit.
- The new command-line tools run.

## 7. Limits

- All data is synthetic. The results show that the methods recover effects that exist; they say nothing about real stores.
- Real promotions respond to demand: stores discount slow weeks, which biases naive elasticities toward zero. A real study needs randomized price tests or instruments such as wholesale cost shocks, and should allow elasticities to vary by item and store.
- The markdown model sells one item at a time, ignores shoppers switching between items and between days, and treats demand as known up to Poisson noise. A deployed system would learn the demand curve while selling and plan across a whole category.
- The price-change design assumes a single rollout date and parallel trends. A staggered rollout needs estimators built for staggered adoption, since two-way fixed effects can then weight some comparisons negatively. The randomization test assumes the treated stores could as well have been any others; if the chain chose them for a reason, that reason has to be modeled.
- Clustered intervals are too narrow in categories with few items (section 1); a cluster bootstrap would be the next step.

## Reproduce

```
pip install -e ".[test,report]"
python scripts/extension_results.py --figures   # about three minutes
python -m pytest -q tests/test_extension.py
```
