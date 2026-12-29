# Kalshi Weather Forecaster

**PyTorch forecasts of tomorrow's high temperature in New York, Miami, Chicago and Austin, turned into odds for Kalshi's weather markets, with an honest backtest and guardrails for when the market knows more than the model.**

[![tests](https://github.com/glira10/kalshi-weather-forecaster/actions/workflows/tests.yml/badge.svg)](https://github.com/glira10/kalshi-weather-forecaster/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Out-of-sample forecasts for all four cities](results/backtest_grid.png)

| **About ⅔ less error** | **2.1–5.9°F average error** | **80–84% inside the 80% range** |
|:---:|:---:|:---:|
| than my original 2024 model, on 2020–2026 data it never trained on | better than "same as yesterday" and "normal for the date" in every city | so the model's odds are about as confident as they should be |

## How it works

```mermaid
flowchart LR
    A["Weather history<br/>NOAA archive +<br/>NWS readings"] --> B["Features<br/>season · normals ·<br/>recent highs"]
    B --> C["PyTorch network<br/>forecast high<br/>± typical error"]
    C --> D["Odds for each<br/>Kalshi bracket"]
    D --> F{"Guardrails"}
    K["Kalshi prices +<br/>NWS forecast"] --> F
    F -->|real edge| G["Trade list<br/>dry run by default"]
    F -->|otherwise| H["No trade"]
```

## The story

I first built this in spring 2024 and ran it on Kalshi's daily-high markets. In December 2026 I went back over the code before sharing it, found that the model wasn't doing what I thought, and rebuilt it.

### What was wrong with the 2024 version

- **One input, not scaled.** The model's only input was "days since the first date in the file", which runs to about 45,000. A small network fed one ever-increasing number can't represent the seasons, so it predicted nearly the same temperature every day: about 75°F in New York all year (the dashed orange line above). Its error was worse than just guessing the normal high for the date.
- **The test split hid the problem.** Training and test days were picked at random from the same years, so the test score never checked whether the model could forecast forward in time.
- **Three cities used the New York model.** The trading script called New York's prediction function for Miami, Chicago and Austin.
- **The strategy didn't depend on the forecast.** It bought NO on the bracket furthest from the prediction. That bet usually wins whatever the forecast says, so a high win rate said little about the model.
- **Credentials sat in the code**, and Kalshi has since retired the order endpoint the script used.

### What the rebuild does

- **Features you'd actually have that morning:** time of year, the normal high for the date, how far each of the last three highs was from normal, the past week's average departure, yesterday's low, and a slow warming trend. A test checks that nothing from the day being forecast leaks in.
- **It predicts the departure from normal**, not the raw temperature. Normals and scaling come from the training years only.
- **A time-based split:** train through 2014, use 2015–2019 for early stopping and to measure the typical error, then score every day from 2020 on.
- **Odds, not just a number.** The model's typical error for each month sets the width of a normal distribution, which becomes a chance for every bracket.
- **It only trades on an edge, with guardrails.** A trade has to beat the price after Kalshi's fee by a set margin. The script shows the NWS forecast next to the model's and skips a city when they're more than 4°F apart. It treats any "edge" above 25 cents as model error, skips long shots priced under 5 cents, and warns when it runs late enough that the market can already see the day's temperatures. At most one trade per city, a spending cap, dry run by default, and you type YES before any real order goes out.
- **The right stations.** History comes from the stations Kalshi settles on (Central Park, Miami International, Chicago Midway, Austin-Bergstrom). The last few days, which NOAA's archive doesn't have yet, come from NWS hourly readings.
- **The current Kalshi API:** key-based request signing (RSA-PSS) and the V2 order endpoint. Secrets live in `.env` or a key file, never in the code.
- **One package for all four cities** instead of four copied scripts, with 16 tests that run on every push.

## Results

![Average forecast error by city](results/error_by_city.png)

| City | This model | Yesterday's high | Normal for the date | Original 2024 model |
|---|---|---|---|---|
| New York | **4.82°F** | 5.67 | 6.40 | 15.88 |
| Miami | **2.06°F** | 2.33 | 3.50 | 6.52 |
| Chicago | **5.88°F** | 6.24 | 7.88 | 17.82 |
| Austin | **4.46°F** | 4.79 | 7.12 | 11.82 |

Average error from January 2020 through December 2026, about 2,500 days per city. The original model is retrained exactly as it was in 2024, on the same training years. Its training is unstable, so the table shows the best of three runs. Full tables are in [`results/metrics.md`](results/metrics.md).

Every forecast becomes a chance for each bracket. Here's the most recent test day for New York (not a hand-picked example):

![Bracket probabilities for one day](results/bracket_example.png)

**The honest takeaway:** the rebuild beats both simple baselines on average error in every city, but it beats "same as yesterday" by less than 1°F. Past observations alone only take you so far. The next real improvement is to add forecast data (NWS forecasts or weather-model output) as inputs, since that's what the market is already pricing in.

### A live check

On Dec 29, 2026, the dry run flagged NO bets in all four cities, including one in Austin with a 70-cent "edge". The model had Austin near 68°F. The NWS forecast was 59°F, and the market had about 77% on 58–59°F. The market was following the forecast and the model was wrong, which is why the guardrails exist. With them in place, the same run gives:

```text
== Austin (Bergstrom Airport) | 2026-12-29 ==
  Model forecast high 68.4 F (typical error +/- 7.8 F)
  NWS forecast high 59 F
  Warning: it's after 11:00 local time; the market already sees today's temperatures.
  Bracket           Model  YES ask  NO ask
  ...
  60° to 61°           6%     0.16    0.87
  62° to 63°           8%     0.01       -
  64° to 65°           9%     0.01       -
  66° or above        65%     0.01       -
  No trade: the model is +9.4 F from the NWS forecast, so the market likely knows something it doesn't.
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m kalshi_weather.update_data   # download history from NOAA into data/
python -m kalshi_weather.evaluate      # backtest; writes results/ (a few minutes)
python -m kalshi_weather.train         # train the models used for live forecasts
python -m kalshi_weather.trade         # today's forecasts vs. Kalshi prices (dry run)
python -m pytest                       # tests
```

Run `trade` early on the morning of the day you're forecasting, after yesterday's high is recorded.

<details>
<summary><b>Placing real orders (optional)</b></summary>

Create an API key in your Kalshi account, save the private key file outside this folder, copy `.env.example` to `.env` and fill it in, then:

```bash
python -m kalshi_weather.trade --demo --live                    # Kalshi's demo exchange first
python -m kalshi_weather.trade --live --max-spend 10 --min-edge 0.08
```

</details>

<details>
<summary><b>Project layout</b></summary>

```
kalshi_weather/
  cities.py       stations and Kalshi series for each city
  data.py         NOAA download, loading, normals, features
  model.py        network, training with early stopping, save/load
  evaluate.py     out-of-sample backtest
  charts.py       the charts in this README
  train.py        trains the models used by trade.py
  brackets.py     bracket probabilities, fees, finding trades with an edge
  kalshi.py       small Kalshi API client (public data + signed orders)
  nws.py          recent observed highs and today's forecast from the NWS API
  trade.py        daily forecast and trade list
  legacy.py       the original 2024 model, kept only for comparison
  update_data.py  refreshes data/
tests/            16 tests, run by GitHub Actions on every push
```

</details>

## Limitations

- The backtest scores forecast accuracy only. Historical Kalshi prices aren't in the data, so the trading rule itself hasn't been backtested.
- The market prices in the NWS forecast, which is more accurate than this model, so on its own the model is unlikely to have a real edge. Treat `trade` as a research tool, not a money-maker.
- Recent highs taken from hourly readings can miss the official high by a degree or so.
- Errors are assumed to follow a normal distribution, but real misses have heavier tails. The fee is approximated as 7% × P × (1 − P), rounded up to a cent.

---

Rebuilt in December 2026 with help from an AI coding assistant; I reviewed and ran all of the code. A personal research project, not financial advice. MIT licensed.
