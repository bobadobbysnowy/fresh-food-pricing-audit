# Fresh-food pricing audit and dynamic pricing

Two halves of one fresh-food pricing project. The audit half stores what shelf tags showed (read by camera glasses, with OCR confidence and a link to the image), what the store's app showed and what the receipt charged, then tests whether some shoppers pay differently for the same tagged item and when shelf prices change. The dynamic pricing half estimates how demand for perishables responds to price, sets markdowns for items near their sell-by date by dynamic programming, and designs the study a real audit would need: a difference-in-differences test around a price change, false discovery control across many products, and a power analysis. All data is synthetic.

![Four results on synthetic data: elasticities recovered by category, revenue against waste for markdown policies, an event study around a price change, and power by number of stores](docs/figures/overview.png)

## About this rebuild

I designed the first version of this project as the data and analytics core of an AI-glasses pricing study ("AI-Enabled Dynamic Pricing for Fresh Food"). No real data was ever collected for it. The original source code was not saved, so this repository is a rebuild, written in December 2026 from my original project write-up. Screenshots of the original ETL and analysis code are in my project portfolio.

What the original did, per that write-up:

- A normalized PostgreSQL schema for products, stores, shelf observations (with `frame_uri`, `tag_conf`, `ocr_conf`), app price pulls and receipt lines.
- An idempotent ETL loader that upserts stores and products and inserts shelf observations without duplicates.
- A mixed-effects regression (`price ~ hour + loyalty`, grouped by store) to test for personalized pricing, and change-point detection (planned with Ruptures) for price breaks.
- A join of receipts to shelf readings within 15 minutes.

Added when it was rebuilt:

- Idempotent loading for every table, not only stores and products, with natural keys and constraints, so a batch can be loaded twice safely.
- A synthetic shopping world with effects planted on purpose, so every test can be checked against a known answer.
- A model on the markup over the tag, `ln(price paid / shelf price)`, which removes each product's price level, with a random intercept per store.
- Change-point detection with Ruptures (PELT), a shelf-versus-register discrepancy report, a filter for low-confidence OCR reads, and a power analysis for planning a real study.
- 16 tests and CI against a real PostgreSQL server.

Added in a later extension, also December 2026 (the dynamic pricing half):

- Price elasticity by category from a log-log demand model with store-item and day effects, estimated by Poisson pseudo-maximum likelihood so that days with no sales are kept.
- Markdown schedules for items near expiry, solved exactly by dynamic programming over day, units left and current discount, and compared with fixed discount rules on revenue and waste.
- A difference-in-differences and event-study design around a price change, with store-clustered errors and an exact randomization test that stays valid with few stores.
- Per-item loyalty tests with Benjamini-Hochberg control of the false discovery rate.
- A simulation-based power analysis of how many stores a price-change study needs.
- A technical report with figures, [docs/technical-report.md](docs/technical-report.md), and 31 more tests (47 in all).

## Install and run

Python 3.10 or newer. The audit commands need PostgreSQL 13 or newer; the dynamic pricing commands do not.

```
pip install -e ".[report]"
export DATABASE_URL=postgresql://USER:PASSWORD@localhost:5432/pricing_audit
pricing-audit init                           # tables and the receipt-to-shelf view (drops existing data)
pricing-audit simulate --shoppers 400        # writes sim.jsonl, all synthetic
pricing-audit load sim.jsonl                 # safe to run again: the second load adds nothing
pricing-audit analyze
pricing-audit power --effect -0.01 --shoppers 15 30 60

pricing-audit demand                         # elasticities on a synthetic sales panel
pricing-audit markdown                       # markdown policies for five perishable items
pricing-audit did                            # difference-in-differences and event study
pricing-audit did-power --effect 0.01        # power by number of stores
pricing-audit fdr                            # per-item loyalty tests with false discovery control
python scripts/extension_results.py --figures   # every extension number below, and the figures
```

## Results on the synthetic data

### Audit

The simulation plants these effects: loyalty members are charged 3% below the tag, every item rings up 5% lower after 6 PM, one product in one store rises 12% on day 30, 1.5% of lines are scanning overcharges, and some items run week-long 20%-off promotions.

With 400 simulated shoppers (13,028 receipt lines; 10,784 kept after dropping reads below 0.8 OCR confidence) the analysis reports:

| Effect | Planted | Estimated (95% CI) |
|---|--:|--:|
| Loyalty members vs others | -2.96% | -2.89% (-2.98% to -2.80%) |
| After 6 PM | -4.88% | -4.76% (-4.85% to -4.66%) |

(The planted effects are log effects of -0.03 and -0.05.) The loyalty interval contains the planted value. The evening estimate is a little closer to zero than planted, and its interval just misses it: an overcharged line pays no evening discount, so the 1.5% of lines with scanning errors pull the estimate toward zero. The discrepancy report shows how often lines ring up above the tag. The change-point scan found 102 breaks: the planted 12% rise, dated on the first day the new price was seen, and 101 starts and ends of promotions. No break came from a misread tag.

Power for a 1% loyalty effect (20 simulated studies each): 0.85 with 15 shoppers, 1.00 with 30 or 60. Real data would be noisier, so a real study should run this with its own noise estimate.

### Dynamic pricing and study design

Every number in this section comes from `python scripts/extension_results.py`.

Price elasticity, averaged over 20 synthetic panels of 12 stores, 24 items and 56 days (about 10% of store-item days sell nothing):

| Category | Planted | PPML mean | Intervals covering the planted value | Log OLS mean (zero days dropped) |
|---|--:|--:|--:|--:|
| Prepared | -2.6 | -2.591 | 20 of 20 | -2.427 |
| Seafood | -2.2 | -2.195 | 19 of 20 | -2.079 |
| Bakery | -2.0 | -2.010 | 16 of 20 | -1.956 |
| Produce | -1.8 | -1.794 | 19 of 20 | -1.656 |
| Meat | -1.4 | -1.402 | 19 of 20 | -1.282 |
| Dairy | -0.8 | -0.800 | 15 of 20 | -0.695 |

The PPML means are within 0.01 of the planted values in every category; OLS on log units understates every elasticity, by 0.118 on average. The PPML intervals covered the planted value in 108 of 120 cases, a little below the nominal 95%, mostly in bakery and dairy (see the report).

Markdown policies for items near their sell-by date, evaluated exactly. Each cell is expected net revenue (revenue minus a $0.30 disposal cost per wasted unit) as a share of the optimal policy's:

| Item | Stock, days | No markdown | 30% off last day | 50% off last day | 30% then 50% | Optimal net revenue | Waste: none, optimal |
|---|--:|--:|--:|--:|--:|--:|--:|
| Strawberries 1 lb | 60, 4 | 81.4% | 87.8% | 94.5% | 96.8% | $179.49 | 36.3%, 2.3% |
| Salmon fillet per lb | 40, 3 | 78.9% | 90.2% | 94.5% | 93.6% | $365.02 | 39.0%, 2.7% |
| Sourdough loaf | 30, 2 | 89.4% | 98.1% | 90.2% | 83.7% | $121.68 | 25.8%, 3.9% |
| Sushi roll | 25, 2 | 81.4% | 95.5% | 91.5% | 86.1% | $171.66 | 33.0%, 2.8% |
| Greek yogurt 32 oz | 40, 7 | 100.0% | 99.3% | 98.6% | 97.6% | $162.07 | 24.8%, 24.8% |

The best fixed rule differs by item, and the optimal policy beats it by 1.9% to 5.8% on the four elastic items. For yogurt, where demand is inelastic (elasticity -0.8), every markdown loses money at a $0.30 disposal cost, so the optimal policy never marks down; pricing waste at $3 a unit instead cuts its waste from 24.8% to 4.6% for 5.6% less revenue. Policies planned with the elasticities estimated by PPML earn within 0.02% of the optimum.

A price change in 6 of 12 stores, 24 items each, 70 days (log shelf prices rise 0.02 in the first week after the change and 0.04 after that, an average of 0.0360 over the five post weeks):

| Estimate | Store-clustered 95% CI | Randomization p | Pre-trend test |
|--:|--:|--:|--:|
| 0.0357 (3.63%) | 0.0273 to 0.0441 | 0.0022, the smallest possible with 924 assignments | F = 1.04, p = 0.432 |

On the same panel without the effect the estimate is -0.0003 with randomization p = 0.950.

Power of the randomization test (5% level, half the stores treated, 4 weeks before and 4 after, 1,000 simulated studies per cell):

| Stores | 0.5% effect | 1% effect | 2% effect |
|--:|--:|--:|--:|
| 8 | 0.078 | 0.236 | 0.770 |
| 12 | 0.186 | 0.595 | 0.990 |
| 20 | 0.291 | 0.827 | 1.000 |
| 30 | 0.472 | 0.943 | 1.000 |

A 1% effect needs about 20 stores for 80% power. Observing more items per store barely helps (12 stores: 0.486 with 6 items, 0.595 with 24, 0.575 with 96), because the store-week price shocks that items share set the noise; without those shocks, 12 stores reach 1.000. With 6 stores the test can never reject at 5%: its smallest possible p-value is 0.1.

Loyalty tests on all 24 items when only 6 carry a 1% loyalty price (200 simulated audits of 200 shoppers, 5% level):

| Rule | Findings per audit | False findings per audit | False discovery rate | Audits with any false finding | Targeted items found |
|---|--:|--:|--:|--:|--:|
| Unadjusted p < 0.05 | 6.92 | 0.92 | 0.118 | 62.0% | 100% |
| Bonferroni | 6.04 | 0.04 | 0.005 | 3.5% | 100% |
| Benjamini-Hochberg | 6.25 | 0.25 | 0.034 | 21.5% | 100% |

Benjamini-Hochberg keeps the false discovery rate under its bound of 0.05 x 18/24 = 0.0375. A 1% effect is easy to see in this simulated world, so every rule finds every targeted item; the rules differ only in false findings.

## Methods

- Audit: mixed-effects regression of the markup over the tag on loyalty and evening with a random store intercept; change points by PELT with a noise-scaled penalty; receipts joined to the nearest shelf reading within 15 minutes.
- Demand: `ln E[units] = a_store,item + d_day + e_category ln price`, fitted by Poisson pseudo-maximum likelihood with errors clustered by store-item.
- Markdowns: backward induction over (day, units left, current discount) with Poisson demand that falls as the item ages; discounts may deepen but not come back up; every policy, optimal or fixed, is evaluated by the same exact recursion and checked by simulation.
- Price-change study: two-way fixed effects difference-in-differences and event study, errors clustered by store, and randomization inference over every possible choice of treated stores.
- Many products: per-item regressions with store effects and HC1 errors, then unadjusted, Bonferroni and Benjamini-Hochberg rules.

Equations, assumptions and every check are in [docs/technical-report.md](docs/technical-report.md).

## Tests

```
pip install -e ".[test]"
DATABASE_URL=postgresql://USER:PASSWORD@localhost:5432/postgres python -m pytest -q
```

The original 16 tests check that the simulation is repeatable and its product codes valid, that the mixed model recovers the planted loyalty and evening effects and finds nothing when there is no effect, that low-confidence reads are dropped, that change-point detection dates a planted break exactly and finds none in a flat series, that power grows with sample size, that loading a batch twice changes nothing, that constraints refuse bad rows, that the database view matches an independent pandas join and uses a 15-minute window, and that the full analysis works on data read back from PostgreSQL. Without a reachable server the database tests are skipped; in CI they are required.

The 31 extension tests check that PPML recovers planted elasticities and finds none when demand ignores price; that the dynamic program equals a brute-force search over every policy on a small case and a closed form on a one-day case, beats every fixed rule, never marks down when demand is inelastic, and agrees with simulation; that a higher waste cost never raises waste; that the difference-in-differences estimate equals the two-by-two difference of means and a dummy-variable regression, recovers the planted effect path with flat pre-trends, and finds nothing on a panel without an effect; that the randomization test rejects at about its nominal rate under the null and its power grows with stores and effect size; that the Benjamini-Hochberg code matches a hand calculation and statsmodels; and that the per-item tests match a dummy-variable regression and find the targeted items.

## Limits

- All data here is synthetic. The results show the methods work when the planted effects exist; they say nothing about real stores.
- A receipt is matched to the nearest shelf reading within 15 minutes; a tag changed in between would be missed.
- The glasses and OCR pipeline that would feed this system is out of scope.
- The simulated promotions are set independently of demand. Real stores discount when demand is weak, which biases naive elasticity estimates; a real study needs randomized price tests or cost-based instruments.
- The markdown model treats each item and store alone, ignores customers switching between items, and assumes demand is known up to its Poisson noise; it does not learn while it sells.
- The difference-in-differences design assumes one rollout date and parallel trends. A staggered rollout needs estimators built for it, and the randomization test assumes the treated stores could as well have been any others.

## License

MIT. Made by Boba Dobby Snowy. All data in this repository is synthetic.
