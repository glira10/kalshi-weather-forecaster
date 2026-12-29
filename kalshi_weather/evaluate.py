"""Out-of-sample backtest: train on old years, score on recent years it never saw.

    Train      1940 (or station start) - 2014
    Validation 2015 - 2019   (early stopping and error spread)
    Test       2020 - latest (all numbers below)

Compares the new model with the original 2024 model and two simple baselines,
and writes results/metrics.md plus a chart.

    python -m kalshi_weather.evaluate            # add --skip-v1 to save a minute
"""
import argparse

import numpy as np
import pandas as pd

from . import charts
from .cities import get_cities
from .data import FEATURES, ROOT, load_city, split_by_date
from .legacy import best_of_runs
from .model import train_model

RESULTS = ROOT / "results"
TRAIN_END, VAL_END = "2014-12-31", "2019-12-31"
Z80 = 1.2816  # half-width of an 80% normal interval, in standard deviations


def score(pred, actual):
    err = pred - actual
    k = np.round(pred - 0.5)                       # best 2-degree bracket [k, k+1]
    return {
        "MAE (F)": np.abs(err).mean(),
        "RMSE (F)": np.sqrt((err ** 2).mean()),
        "Within 2F": np.mean(np.abs(err) <= 2),
        "2F bracket hit": np.mean((actual >= k) & (actual <= k + 1)),
    }


def evaluate_city(city, skip_v1=False):
    df = load_city(city.key)
    train, val, test = split_by_date(df, TRAIN_END, VAL_END)
    model = train_model(city.key, train, val)

    feats = model.features(df).loc[test.index].dropna(subset=FEATURES + ["tmax"])
    actual = feats.tmax.values
    preds = {
        "This model (v2)": model.predict_rows(feats),
        "Yesterday's high": feats.clim.values + feats.anom_1.values,
        "Normal for the date": feats.clim.values,
    }
    if not skip_v1:
        preds["Original 2024 model"] = best_of_runs(pd.concat([train, val]), feats.index)

    rows = {name: score(p, actual) for name, p in preds.items()}
    sigma = np.array([model.sigma(m) for m in feats.index.month])
    coverage = np.mean(np.abs(preds["This model (v2)"] - actual) <= Z80 * sigma)
    meta = {"test_start": feats.index.min().date(), "test_end": feats.index.max().date(),
            "days": len(feats), "coverage80": coverage, "first_day": df.index.min().date()}
    return rows, meta, feats.index, actual, preds, model, feats


def to_markdown(results):
    lines = ["# Backtest results", "",
             f"Trained through {TRAIN_END[:4]}, validated {int(TRAIN_END[:4]) + 1}-{VAL_END[:4]}, "
             "tested on every day from 2020 on. The model never saw the test years.", ""]
    for city, (rows, meta) in results.items():
        lines += [f"## {city.name}", "",
                  f"Data from {meta['first_day']}; test {meta['test_start']} to {meta['test_end']} "
                  f"({meta['days']:,} days).", "",
                  "| Forecast | MAE (F) | RMSE (F) | Within 2F | 2F bracket hit |",
                  "|---|---|---|---|---|"]
        for name, s in rows.items():
            lines.append(f"| {name} | {s['MAE (F)']:.2f} | {s['RMSE (F)']:.2f} | "
                         f"{s['Within 2F']:.0%} | {s['2F bracket hit']:.0%} |")
        lines += ["", f"80% forecast interval contained the actual high on "
                      f"{meta['coverage80']:.0%} of test days (target: 80%).", ""]
    return "\n".join(lines)


def plot(city, index, actual, preds, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    year = index.year.max() - 1 if (index.year == index.year.max()).sum() < 300 else index.year.max()
    mask = index.year == year
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    ax.plot(index[mask], actual[mask], color="#222", lw=1.1, label="Actual high")
    ax.plot(index[mask], preds["This model (v2)"][mask], color="#1f6feb", lw=1.1, label="v2 forecast")
    if "Original 2024 model" in preds:
        ax.plot(index[mask], preds["Original 2024 model"][mask], color="#d1495b", lw=1.6,
                ls="--", label="Original 2024 model")
    ax.set_title(f"{city.name}: daily high, {year} (out-of-sample)")
    ax.set_ylabel("Degrees F")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", nargs="+", default=["all"])
    ap.add_argument("--skip-v1", action="store_true", help="skip retraining the original model")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    results, runs, examples = {}, {}, {}
    for city in get_cities(args.cities):
        print(f"Evaluating {city.name} ...")
        rows, meta, index, actual, preds, model, feats = evaluate_city(city, args.skip_v1)
        results[city] = (rows, meta)
        runs[city.key] = (index, actual, preds)
        last = feats.index[-1]                       # most recent test day, not cherry-picked
        examples[city.key] = (last, float(preds["This model (v2)"][-1]),
                              model.sigma(last.month), float(actual[-1]), city.name)
        for name, s in rows.items():
            print(f"  {name:22s} MAE {s['MAE (F)']:5.2f}  within 2F {s['Within 2F']:4.0%}  "
                  f"bracket hit {s['2F bracket hit']:4.0%}")
        print(f"  80% interval coverage {meta['coverage80']:.0%}")
        plot(city, index, actual, preds, RESULTS / f"{city.key}_backtest.png")
    (RESULTS / "metrics.md").write_text(to_markdown(results))
    charts.backtest_grid(runs, RESULTS / "backtest_grid.png")
    charts.error_dotplot({c.key: v for c, v in results.items()}, RESULTS / "error_by_city.png")
    if "nyc" in examples:
        charts.bracket_example(*examples["nyc"], RESULTS / "bracket_example.png")
    print(f"Wrote {RESULTS / 'metrics.md'}")


if __name__ == "__main__":
    main()
