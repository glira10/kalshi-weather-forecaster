# Kalshi Weather Forecaster

**PyTorch forecasts of the daily high in New York, Miami, Chicago and Austin. The model starts from the National Weather Service's own forecast, learns its usual mistakes, and turns the result into odds for Kalshi's weather markets, with an honest backtest and guardrails for when the market knows more than the model.**

[![tests](https://github.com/glira10/kalshi-weather-forecaster/actions/workflows/tests.yml/badge.svg)](https://github.com/glira10/kalshi-weather-forecaster/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Out-of-sample forecasts for all four cities](results/backtest_grid.png)

| **1.3–2.4°F average error** | **About 10% better than the NWS forecast** | **85% less error than my 2024 model** |
|:---:|:---:|:---:|
| on every day from 2020 to 2026, none of which it trained on | that it starts from (GFS MOS), in every city | which predicted nearly the same temperature every day |

## How it works

```mermaid
flowchart LR
    M["NWS GFS MOS<br/>forecast, issued<br/>the night before"] --> B
    A["Weather history<br/>NOAA archive +<br/>NWS readings"] --> B["Features<br/>MOS's recent misses ·<br/>season · recent highs"]
    B --> C["PyTorch network<br/>corrects the MOS<br/>forecast ± error"]
    C --> D["Odds for each<br/>Kalshi bracket"]
    D --> F{"Guardrails"}
    K["Kalshi prices +<br/>latest NWS forecast"] --> F
    F -->|real edge| G["Trade list<br/>dry run by default"]
    F -->|otherwise| H["No trade"]
```

## The story

I first built this in spring 2024 and ran it on Kalshi's daily-high markets. In December 2026 I went back over the code before sharing it, found that the model wasn't doing what I thought, and rebuilt it in two steps: v2 fixed the original model, and v3 added the National Weather Service's forecast as its starting point.

### What was wrong with the 2024 version

- **One input, not scaled.** The model's only input was "days since the first date in the file", which runs to about 45,000. A small network fed one ever-increasing number can't represent the seasons, so it predicted nearly the same temperature every day: about 75°F in New York all year (the dashed orange line above). Its error was worse than just guessing the normal high for the date.
- **The test split hid the problem.** Training and test days were picked at random from the same years, so the test score never checked whether the model could forecast forward in time.
- **Three cities used the New York model.** The trading script called New York's prediction function for Miami, Chicago and Austin.
- **The strategy didn't depend on the forecast.** It bought NO on the bracket furthest from the prediction. That bet usually wins whatever the forecast says, so a high win rate said little about the model.
- **Credentials sat in the code**, and Kalshi has since retired the order endpoint the script used.

### v3: start from the NWS forecast

v2 (below) only knew past weather, and it couldn't beat "same as yesterday" by much: you can't see a cold front coming from yesterday's high. Forecasters can. The NWS publishes **GFS MOS**, a statistical forecast of each station's high, every six hours, and the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/mos/) archives it back to 2000.

- **What it uses:** the MOS forecast high from the run issued around 11 pm Eastern the night before, so it's available every morning and on every backtest day. Nothing from later in the day leaks in.
- **What it learns:** the network predicts *how wrong MOS will be*, from how wrong it was the last two days and the past week, the season, how unusual the forecast is, and yesterday's weather. Its output is added to the MOS forecast, so it stays close to MOS unless it has a reason not to.
- **The result:** 5–13% less error than MOS on its own (about 10% on average) and about 55% less than v2, in every city. It also picks the right 2°F bracket more often (28–51% of days, against 26–46% for MOS).

### What v2 fixed

- **Features you'd actually have that morning:** time of year, the normal high for the date, how far each of the last three highs was from normal, the past week's average departure, yesterday's low, and a slow warming trend. A test checks that nothing from the day being forecast leaks in.
- **It predicts the departure from normal**, not the raw temperature. Normals and scaling come from the training years only.
- **A time-based split:** train through 2014, use 2015–2019 for early stopping and to measure the typical error, then score every day from 2020 on.
- **Odds, not just a number.** The model's typical error for each month sets the width of a normal distribution, which becomes a chance for every bracket.
- **It only trades on an edge, with guardrails.** A trade has to beat the price after Kalshi's fee by a set margin. The script shows the NWS forecast next to the model's and skips a city when they're more than 4°F apart. It treats any "edge" above 25 cents as model error, skips long shots priced under 5 cents, and warns when it runs late enough that the market can already see the day's temperatures. At most one trade per city, a spending cap, dry run by default, and you type YES before any real order goes out.
- **The right stations.** History comes from the stations Kalshi settles on (Central Park, Miami International, Chicago Midway, Austin-Bergstrom). The last few days, which NOAA's archive doesn't have yet, come from NWS hourly readings.
- **The current Kalshi API:** key-based request signing (RSA-PSS) and the V2 order endpoint. Secrets live in `.env` or a key file, never in the code.
- **One package for all four cities** instead of four copied scripts, with 18 tests that run on every push.

## Results

![Average forecast error by city](results/error_by_city.png)

| City | v3 (with NWS forecast) | NWS GFS MOS alone | v2 (history only) | Yesterday's high | Normal for the date | Original 2024 model |
|---|---|---|---|---|---|---|
| New York | **2.04°F** | 2.23 | 4.83 | 5.68 | 6.40 | 15.91 |
| Miami | **1.27°F** | 1.34 | 2.07 | 2.34 | 3.50 | 6.54 |
| Chicago | **2.35°F** | 2.58 | 5.88 | 6.25 | 7.89 | 17.85 |
| Austin | **2.06°F** | 2.38 | 4.47 | 4.80 | 7.12 | 11.84 |

Average error from January 2020 through December 2026, about 2,500 days per city, with every forecast scored on exactly the same days. Everything trains on data through 2014 and uses 2015–2019 for early stopping. The original model is retrained exactly as it was in 2024; its training is unstable, so the table shows the best of three runs. Full tables, including how often each forecast lands in the right 2°F bracket, are in [`results/metrics.md`](results/metrics.md).

v3's 80% forecast ranges contained the actual high on 83–87% of test days, so its odds are, if anything, a little cautious.

Every forecast becomes a chance for each bracket. Here's the most recent test day for New York (not a hand-picked example):

![Bracket probabilities for one day](results/bracket_example.png)

**The honest takeaway:** most of the skill comes from the NWS forecast. The model's job is to correct its habits, which it does well, by about 10%. But the market sees the same forecasts, plus newer ones issued that morning, so beating it would take more than this.

### A live check

On Dec 29, 2026, before v3 existed, the dry run flagged NO bets in all four cities, including one in Austin with a 70-cent "edge". The history-only model (v2) had Austin near 68°F. The NWS forecast was 59°F, and the market had about 77% on 58–59°F. The market was following the forecast and the model was wrong, which is why the guardrails exist. With them in place, the same run gives:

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

python -m kalshi_weather.update_data   # NOAA history + the MOS forecast archive into data/ (~10 min)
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
  data.py         NOAA and MOS downloads, loading, normals, features
  model.py        v2 and v3 networks, training with early stopping, save/load
  evaluate.py     out-of-sample backtest
  charts.py       the charts in this README
  train.py        trains the models used by trade.py
  brackets.py     bracket probabilities, fees, finding trades with an edge
  kalshi.py       small Kalshi API client (public data + signed orders)
  nws.py          recent highs, today's NWS forecast, and today's MOS run
  trade.py        daily forecast and trade list
  legacy.py       the original 2024 model, kept only for comparison
  update_data.py  refreshes data/
tests/            18 tests, run by GitHub Actions on every push
```

</details>

## Limitations

- The backtest scores forecast accuracy only. Historical Kalshi prices aren't in the data, so the trading rule itself hasn't been backtested.
- The MOS input is the run issued the night before. Newer NWS forecasts come out that morning, and the market uses them, so `trade` still checks the latest NWS forecast before suggesting anything. Treat it as a research tool, not a money-maker.
- If the MOS forecast isn't available, `trade` falls back to v2, which is much less accurate.
- Recent highs taken from hourly readings can miss the official high by a degree or so.
- Errors are assumed to follow a normal distribution, but real misses have heavier tails. The fee is approximated as 7% × P × (1 − P), rounded up to a cent.

---

Rebuilt in December 2026 with help from an AI coding assistant; I reviewed and ran all of the code. A personal research project, not financial advice. MIT licensed.
