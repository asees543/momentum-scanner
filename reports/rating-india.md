# Setup rating study · INDIA

Generated 2026-12-18 by `python -m scanner.rating_study --market india`. **Information only, not investment advice.**

## What was tested

- **Events:** 6,556 names that joined the watchlist between 2022-11-21 and 2026-11-13 (4,781 with a full 252-session future). Outcome: **fwd** = return 60 sessions later; **hit** = the close reached 2x of the watchlist-day close within 252 sessions.
- **Split by date:** the earliest 60% of the labelled events (2,868) fitted the multibagger lift table; the remaining **1,913** were rated with it and are what is shown below. Overall in the test part: 133 hits (7.0%), mean fwd -2.8%.
- **Not tested:** fundamentals (Yahoo has no history, so they cannot be rated for the past).

## Read this first

- **Survivorship.** Only stocks listed today are in the data. Names that were delisted or collapsed are missing, so hit rates and returns are higher than a real-time list would have seen.
- **One short regime** and **few hits**: a difference of a few events between quintiles is noise.
- The lift table and every score were built on and tested with the same market data; passing here says the rating ranked the past, not that it will rank the future.

## Rank correlation with outcomes (test events, Spearman)

| Score | with fwd | with hit |
|---|---|---|
| momentum | -0.044 | -0.015 |
| trend | -0.172 | -0.038 |
| volatility | -0.073 | -0.015 |
| multibagger | +0.118 | -0.004 |
| setup | -0.126 | +0.003 |
| rating (without fundamentals) | -0.099 | -0.023 |

Zero means no relationship; +0.05 to +0.10 is a weak one in this kind of data.

## Outcomes by rating quintile (test events; 1 = lowest rated)

| Quintile | Events | Mean fwd | Median fwd | Share up | Multibagger rate |
|---|---|---|---|---|---|
| 1 | 383 | +0.3% | -0.7% | 49% | 7.3% |
| 2 | 382 | -1.2% | -3.1% | 45% | 9.9% |
| 3 | 383 | -3.8% | -8.0% | 39% | 5.2% |
| 4 | 382 | -4.3% | -6.9% | 40% | 5.2% |
| 5 | 383 | -4.8% | -8.3% | 37% | 7.0% |

Top minus bottom quintile: mean fwd -5.1 points, multibagger rate -0.3 points.

## The multibagger lift table (fitted on all labelled events, used by the live rating)

4,781 events, 798 hits, base rate 16.7%. Hit rate by quintile of each feature (lowest to highest values):

| Feature | Edges | Hit rate by bin |
|---|---|---|
| rs6 | 54.2, 73.8, 86.5, 94.3 | 14.7%, 17.5%, 16.0%, 16.6%, 17.7% |
| rs3 | 64.7, 79.3, 88.9, 94.8 | 17.1%, 16.7%, 15.0%, 16.2%, 18.7% |
| trend_pct | 83.3, 100 | 12.4%, 16.4%, 17.7% |
| adr | 4.79, 5.35, 5.97, 6.78 | 17.8%, 17.7%, 15.8%, 15.9%, 16.3% |
| below_high | 3.75, 6.19, 9.41, 14.2 | 19.5%, 17.5%, 14.8%, 16.8%, 13.9% |
| tightness | 0.793, 0.902, 0.994, 1.11 | 15.7%, 16.9%, 16.4%, 15.8%, 18.6% |
