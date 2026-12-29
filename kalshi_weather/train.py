"""Train the model used for live forecasts and save it to models/<city>.pt.

Uses all history except the last two years, which are held back to decide
when to stop training and to measure the model's typical error by month.

    python -m kalshi_weather.train
"""
import argparse

import numpy as np
import pandas as pd

from .cities import get_cities
from .data import FEATURES, ROOT, load_city
from .model import train_model

MODEL_DIR = ROOT / "models"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", nargs="+", default=["all"])
    ap.add_argument("--holdout-days", type=int, default=730)
    args = ap.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    for city in get_cities(args.cities):
        df = load_city(city.key)
        cut = df.index.max() - pd.Timedelta(days=args.holdout_days)
        model = train_model(city.key, df[df.index <= cut], df[df.index > cut])
        feats = model.features(df).loc[df.index > cut].dropna(subset=FEATURES + ["tmax"])
        mae = np.abs(model.predict_rows(feats) - feats.tmax.values).mean()
        path = MODEL_DIR / f"{city.key}.pt"
        model.save(path)
        print(f"{city.key}: holdout MAE {mae:.2f} F over {len(feats)} days, "
              f"{model.info['epochs']} epochs -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
