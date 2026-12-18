# Setup rating study · US

Generated 2026-12-18 by `python -m scanner.rating_study --market us`. **Information only, not investment advice.**

## What was tested

- **Events:** 13,221 names that joined the watchlist between 2022-11-14 and 2026-11-13 (8,574 with a full 252-session future). Outcome: **fwd** = return 60 sessions later; **hit** = the close reached 2x of the watchlist-day close within 252 sessions.
- **Split by date:** the earliest 60% of the labelled events (5,144) fitted the multibagger lift table; the remaining **3,430** were rated with it and are what is shown below. Overall in the test part: 1267 hits (36.9%), mean fwd +9.0%.
- **Not tested:** fundamentals (Yahoo has no history, so they cannot be rated for the past).

## Read this first

- **Survivorship.** Only stocks listed today are in the data. Names that were delisted or collapsed are missing, so hit rates and returns are higher than a real-time list would have seen.
- **One short regime** and **few hits**: a difference of a few events between quintiles is noise.
- The lift table and every score were built on and tested with the same market data; passing here says the rating ranked the past, not that it will rank the future.

## Rank correlation with outcomes (test events, Spearman)

| Score | with fwd | with hit |
|---|---|---|
| momentum | -0.099 | -0.026 |
| trend | -0.044 | -0.039 |
| volatility | -0.088 | +0.011 |
| multibagger | -0.155 | +0.016 |
| setup | -0.009 | -0.003 |
| rating (without fundamentals) | -0.118 | -0.018 |

Zero means no relationship; +0.05 to +0.10 is a weak one in this kind of data.

## Outcomes by rating quintile (test events; 1 = lowest rated)

| Quintile | Events | Mean fwd | Median fwd | Share up | Multibagger rate |
|---|---|---|---|---|---|
| 1 | 686 | +11.4% | +6.2% | 56% | 38.5% |
| 2 | 686 | +12.2% | +4.8% | 55% | 36.9% |
| 3 | 686 | +13.3% | +4.0% | 54% | 36.7% |
| 4 | 686 | +7.2% | -2.1% | 48% | 37.2% |
| 5 | 686 | +0.8% | -9.7% | 42% | 35.4% |

Top minus bottom quintile: mean fwd -10.7 points, multibagger rate -3.1 points.

## The multibagger lift table (fitted on all labelled events, used by the live rating)

8,574 events, 2432 hits, base rate 28.4%. Hit rate by quintile of each feature (lowest to highest values):

| Feature | Edges | Hit rate by bin |
|---|---|---|
| rs6 | 42.9, 63.6, 77.9, 89.7 | 28.2%, 29.0%, 27.7%, 27.3%, 29.8% |
| rs3 | 51.9, 68.6, 80.5, 90.5 | 28.8%, 27.0%, 28.4%, 28.4%, 29.2% |
| trend_pct | 33.3, 66.7, 100 | 24.0%, 28.9%, 28.0%, 28.4% |
| adr | 5.64, 6.52, 7.8, 10 | 22.9%, 24.1%, 29.1%, 32.4%, 33.4% |
| below_high | 7.55, 14.4, 31.9, 51.4 | 26.5%, 28.4%, 30.4%, 27.3%, 29.3% |
| tightness | 0.764, 0.854, 0.937, 1.03 | 28.0%, 28.5%, 27.2%, 30.0%, 28.2% |
