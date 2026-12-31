# Fresh-food pricing audit

A data and analytics foundation for checking whether fresh-food prices are personalized. Camera glasses read shelf tags; the system stores what the tag showed (with OCR confidence and a link to the image), what the store's app showed, and what the receipt charged, then tests whether some shoppers pay differently for the same tagged item and when shelf prices change.

## About this rebuild

I designed the first version of this project as the data and analytics core of an AI-glasses pricing study. No real data was ever collected for it. The original source code was not saved, so this repository is a rebuild, written in December 2026 from my original project write-up. Screenshots of the original ETL and analysis code are in my project portfolio.

What the original did, per that write-up:

- A normalized PostgreSQL schema for products, stores, shelf observations (with `frame_uri`, `tag_conf`, `ocr_conf`), app price pulls and receipt lines.
- An idempotent ETL loader that upserts stores and products and inserts shelf observations without duplicates.
- A mixed-effects regression (`price ~ hour + loyalty`, grouped by store) to test for personalized pricing, and change-point detection (planned with Ruptures) for price breaks.
- A join of receipts to shelf readings within 15 minutes.

Added in this rebuild:

- Idempotent loading for every table, not only stores and products, with natural keys and constraints, so a batch can be loaded twice safely.
- A synthetic shopping world with effects planted on purpose, so every test can be checked against a known answer.
- A model on the markup over the tag, `ln(price paid / shelf price)`, which removes each product's price level, with a random intercept per store.
- Change-point detection with Ruptures (PELT), a shelf-versus-register discrepancy report, a filter for low-confidence OCR reads, and a power analysis for planning a real study.
- 16 tests and CI against a real PostgreSQL server.

## Install and run

You need PostgreSQL 13 or newer and Python 3.10 or newer.

```
pip install -e .
export DATABASE_URL=postgresql://USER:PASSWORD@localhost:5432/pricing_audit
pricing-audit init                           # tables and the receipt-to-shelf view (drops existing data)
pricing-audit simulate --shoppers 400        # writes sim.jsonl, all synthetic
pricing-audit load sim.jsonl                 # safe to run again: the second load adds nothing
pricing-audit analyze
pricing-audit power --effect -0.01 --shoppers 15 30 60
```

## Results on the synthetic data

The simulation plants these effects: loyalty members are charged 3% below the tag, every item rings up 5% lower after 6 PM, one product in one store rises 12% on day 30, 1.5% of lines are scanning overcharges, and some items run week-long 20%-off promotions.

With 400 simulated shoppers (13,028 receipt lines; 10,784 kept after dropping reads below 0.8 OCR confidence) the analysis reports:

| Effect | Planted | Estimated (95% CI) |
|---|--:|--:|
| Loyalty members vs others | -2.96% | -2.89% (-2.98% to -2.80%) |
| After 6 PM | -4.88% | -4.76% (-4.85% to -4.66%) |

(The planted effects are log effects of -0.03 and -0.05.) The loyalty interval contains the planted value. The evening estimate is a little closer to zero than planted, and its interval just misses it: an overcharged line pays no evening discount, so the 1.5% of lines with scanning errors pull the estimate toward zero. The discrepancy report shows how often lines ring up above the tag. The change-point scan found 102 breaks: the planted 12% rise, dated on the first day the new price was seen, and 101 starts and ends of promotions. No break came from a misread tag.

Power for a 1% loyalty effect (20 simulated studies each): 0.85 with 15 shoppers, 1.00 with 30 or 60. Real data would be noisier, so a real study should run this with its own noise estimate.

## Tests

```
pip install -e ".[test]"
DATABASE_URL=postgresql://USER:PASSWORD@localhost:5432/postgres python -m pytest -q
```

The 16 tests check that the simulation is repeatable and its product codes valid, that the mixed model recovers the planted loyalty and evening effects and finds nothing when there is no effect, that low-confidence reads are dropped, that change-point detection dates a planted break exactly and finds none in a flat series, that power grows with sample size, that loading a batch twice changes nothing, that constraints refuse bad rows, that the database view matches an independent pandas join and uses a 15-minute window, and that the full analysis works on data read back from PostgreSQL. Without a reachable server the database tests are skipped; in CI they are required.

## Limits

- All data here is synthetic. The results show the method works when the effect exists; they say nothing about real stores.
- A receipt is matched to the nearest shelf reading within 15 minutes; a tag changed in between would be missed.
- The glasses and OCR pipeline that would feed this system is out of scope.

## License

MIT. Made by Boba Dobby Snowy. All data in this repository is synthetic.
