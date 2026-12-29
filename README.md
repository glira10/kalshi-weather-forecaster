# Kalshi Weather Forecaster

This project forecasts the daily high temperature in New York, Miami, Chicago and Austin with a small PyTorch model. It turns each forecast into a probability for every one of Kalshi's temperature brackets and lists trades where the market price disagrees with the model by more than the fees.

I first built it in spring 2024 and ran it on Kalshi's daily-high markets. In December 2026 I went back over the code before sharing it. I found that the model wasn't doing what I thought it was, so I rebuilt it. This repo is the rebuilt version, and the section below explains what changed and why.

![New York backtest](results/nyc_backtest.png)

## What was wrong with the 2024 version

- **One input, not scaled.** The model's only input was "days since the first date in the file", which runs to about 45,000. A small network fed one ever-increasing number can't represent the seasons, so it predicted nearly the same temperature every day. For New York it said about 75°F all year (the red line above). Its average error was worse than just guessing the normal high for the date.
- **The test split hid the problem.** Training and test days were picked at random from the same years, so the test score never checked whether the model could forecast forward in time.
- **Three cities used the New York model.** The trading script called New York's prediction function for Miami, Chicago and Austin, so all four cities traded off one model.
- **The strategy didn't depend on the forecast.** It bought NO on the bracket furthest from the prediction. That bet usually wins whatever the forecast says, so a high win rate said little about the model.
- **Credentials sat in the code**, and Kalshi has since retired the order endpoint the script used.

## What the rebuild does

- **Features you'd actually have that morning:** time of year, the normal high for the date, how far each of the last three highs was from normal, the past week's average departure, yesterday's low, and a slow warming trend. A test checks that nothing from the day being forecast leaks in.
- **It predicts the departure from normal**, not the raw temperature. Normals and feature scaling come from the training years only.
- **A time-based split:** train on data through 2014, use 2015–2019 for early stopping and to measure the typical error, then score on every day from 2020 on.
- **Probabilities, not just a number.** The model's typical error for each month sets the width of a normal distribution, and the 80% forecast interval is checked against reality.
- **It only trades on an edge, with guardrails.** A trade has to beat the market price after Kalshi's taker fee by a set margin. It shows the official NWS forecast next to the model's and skips a city when they disagree by more than 4°F. It treats any "edge" above 25 cents as model error, not a real mispricing, skips long shots priced under 5 cents, and warns when it runs late enough in the day that the market can already see the day's temperatures. It places at most one trade per city (brackets in one city move together), caps spending, runs as a dry run by default, and asks you to type YES before any real order goes out.
- **The right stations.** History comes from the stations Kalshi settles on (Central Park, Miami International, Chicago Midway, Austin-Bergstrom) through NOAA's archive. The last few days, which the archive doesn't have yet, come from NWS hourly observations.
- **The current Kalshi API:** key-based request signing (RSA-PSS) and the V2 order endpoint. Secrets live in `.env` or a key file, never in the code.
- **One package for all four cities** instead of four copied scripts, with unit tests.

## Results

Out-of-sample average error in °F, from 2020 through the end of the data (lower is better). Full tables are in [`results/metrics.md`](results/metrics.md).

| City | This model | Yesterday's high | Normal for the date | Original 2024 model |
|---|---|---|---|---|
| New York | **4.82** | 5.67 | 6.40 | 15.88 |
| Miami | **2.06** | 2.33 | 3.50 | 6.52 |
| Chicago | **5.88** | 6.24 | 7.88 | 17.82 |
| Austin | **4.46** | 4.79 | 7.12 | 11.82 |

The test covers January 2020 through December 2026, about 2,500 days per city. The original model is retrained exactly as it was in 2024, on the same training years as the new one. Its training is unstable, so the table shows the best of three runs.

The 80% forecast intervals contained the actual high on 80–84% of test days, so the probabilities are about as confident as they should be.

**A live check (Dec 29, 2026, late morning):** the dry run flagged NO bets in all four cities, including one in Austin with a 70-cent "edge". The model had Austin near 67°F. The NWS forecast was 59°F, and the market had about 77% on the 58–59°F bracket. The market was following the NWS forecast, and the model was simply wrong. That's why the guardrails above exist.

**The honest takeaway:** the rebuild cuts error by about two-thirds compared with the original and has the lowest average error in every city. But it beats "same as yesterday" by less than 1°F, and on "within 2°F" the two are close. If you only use past observations, that's about as good as you can do. The next real improvement is to add forecast data (NWS forecasts or weather-model output) as inputs, since that's what the market is already pricing in.

## How to run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m kalshi_weather.update_data   # download history from NOAA into data/
python -m kalshi_weather.evaluate      # backtest; writes results/ (a few minutes)
python -m kalshi_weather.train         # train the models used for live forecasts
python -m kalshi_weather.trade         # today's forecasts vs. Kalshi prices (dry run)
python -m pytest                       # tests
```

Run `trade` on the morning of the day you're forecasting, after yesterday's high is recorded.

Placing real orders is optional. Create an API key in your Kalshi account, save the private key file outside this folder, copy `.env.example` to `.env` and fill it in, then run:

```bash
python -m kalshi_weather.trade --demo --live                    # Kalshi's demo exchange first
python -m kalshi_weather.trade --live --max-spend 10 --min-edge 0.08
```

## Layout

```
kalshi_weather/
  cities.py       stations and Kalshi series for each city
  data.py         NOAA download, loading, normals, features
  model.py        network, training with early stopping, save/load
  evaluate.py     out-of-sample backtest and charts
  train.py        trains the models used by trade.py
  brackets.py     bracket probabilities, fees, finding trades with an edge
  kalshi.py       small Kalshi API client (public data + signed orders)
  nws.py          recent observed highs and today's forecast from the NWS API
  trade.py        daily forecast and trade list
  legacy.py       the original 2024 model, kept only for comparison
  update_data.py  refreshes data/
tests/            unit tests
```

## Limitations

- The backtest scores forecast accuracy only. Historical Kalshi prices aren't in the data, so the trading rule itself hasn't been backtested.
- The market prices in the NWS forecast, which is more accurate than this model, so on its own the model is unlikely to have a real edge. Treat `trade` as a research tool, not a money-maker.
- Recent highs taken from hourly readings can miss the official high by a degree or so.
- Errors are assumed to follow a normal distribution, but real misses have heavier tails. The fee is approximated as 7% × P × (1 − P), rounded up to a cent.

Rebuilt in December 2026 with help from an AI coding assistant. I reviewed and ran all of the code. This is a personal research project, not financial advice.
