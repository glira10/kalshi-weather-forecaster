# Backtest results

Trained through 2014, validated 2015-2019, tested on every day from 2020 on. The model never saw the test years.

## New York (Central Park)

Data from 1940-01-01; test 2020-01-01 to 2026-12-22 (2,539 days).

| Forecast | MAE (F) | RMSE (F) | Within 2F | 2F bracket hit |
|---|---|---|---|---|
| With NWS forecast (v3) | 2.04 | 2.70 | 69% | 33% |
| History only (v2) | 4.83 | 6.18 | 33% | 14% |
| NWS GFS MOS alone | 2.23 | 2.99 | 65% | 29% |
| Yesterday's high | 5.68 | 7.50 | 30% | 12% |
| Normal for the date | 6.40 | 8.29 | 26% | 10% |
| Original 2024 model | 15.91 | 19.65 | 9% | 3% |

The With NWS forecast (v3) 80% forecast interval contained the actual high on 85% of test days (target: 80%).

## Miami (Miami International Airport)

Data from 1948-01-01; test 2020-01-01 to 2026-12-22 (2,535 days).

| Forecast | MAE (F) | RMSE (F) | Within 2F | 2F bracket hit |
|---|---|---|---|---|
| With NWS forecast (v3) | 1.27 | 1.74 | 88% | 51% |
| History only (v2) | 2.07 | 2.94 | 71% | 38% |
| NWS GFS MOS alone | 1.34 | 1.86 | 85% | 46% |
| Yesterday's high | 2.34 | 3.50 | 68% | 34% |
| Normal for the date | 3.50 | 4.39 | 42% | 16% |
| Original 2024 model | 6.54 | 8.66 | 31% | 13% |

The With NWS forecast (v3) 80% forecast interval contained the actual high on 83% of test days (target: 80%).

## Chicago (Midway Airport)

Data from 1997-05-01; test 2020-01-01 to 2026-12-23 (2,540 days).

| Forecast | MAE (F) | RMSE (F) | Within 2F | 2F bracket hit |
|---|---|---|---|---|
| With NWS forecast (v3) | 2.35 | 3.11 | 63% | 28% |
| History only (v2) | 5.88 | 7.58 | 28% | 12% |
| NWS GFS MOS alone | 2.58 | 3.48 | 59% | 26% |
| Yesterday's high | 6.25 | 8.38 | 30% | 13% |
| Normal for the date | 7.89 | 10.02 | 22% | 9% |
| Original 2024 model | 17.85 | 21.65 | 8% | 3% |

The With NWS forecast (v3) 80% forecast interval contained the actual high on 87% of test days (target: 80%).

## Austin (Bergstrom Airport)

Data from 1948-03-01; test 2020-01-01 to 2026-12-22 (2,539 days).

| Forecast | MAE (F) | RMSE (F) | Within 2F | 2F bracket hit |
|---|---|---|---|---|
| With NWS forecast (v3) | 2.06 | 2.85 | 71% | 35% |
| History only (v2) | 4.47 | 6.28 | 43% | 20% |
| NWS GFS MOS alone | 2.38 | 3.24 | 62% | 27% |
| Yesterday's high | 4.80 | 7.05 | 44% | 21% |
| Normal for the date | 7.12 | 9.11 | 22% | 10% |
| Original 2024 model | 11.84 | 15.42 | 13% | 5% |

The With NWS forecast (v3) 80% forecast interval contained the actual high on 85% of test days (target: 80%).
