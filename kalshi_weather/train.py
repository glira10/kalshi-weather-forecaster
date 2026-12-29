"""Train the models used for live forecasts and save them to models/.

    models/<city>_mos.pt   v3: recent weather + the NWS GFS MOS forecast (used when MOS is available)
    models/<city>.pt       v2: recent weather only (the fallback)

Uses all history except the last two years, which are held back to decide
when to stop training and to measure each model's typical error by month.

    python -m kalshi_weather.train
"""
import argparse

import numpy as np
import pandas as pd

from .cities import get_cities
from .data import ROOT, load_city
from .model import train_v2, train_v3

MODEL_DIR = ROOT / "models"


def _fit(city, df, cut, trainer, path, label):
    model = trainer(city.key, df[df.index <= cut], df[df.index > cut])
    feats = model.features(df).loc[df.index > cut].dropna(subset=model.feature_names + [model.base, "tmax"])
    mae = np.abs(model.predict_rows(feats) - feats.tmax.values).mean()
    model.save(path)
    print(f"{city.key} {label}: holdout MAE {mae:.2f} F over {len(feats)} days, "
          f"{model.info['epochs']} epochs -> {path.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", nargs="+", default=["all"])
    ap.add_argument("--holdout-days", type=int, default=730)
    args = ap.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    for city in get_cities(args.cities):
        df = load_city(city.key)
        cut = df.index.max() - pd.Timedelta(days=args.holdout_days)
        _fit(city, df, cut, train_v2, MODEL_DIR / f"{city.key}.pt", "v2")
        if "mos_max" in df and df.mos_max.notna().sum() > 1000:
            _fit(city, df, cut, train_v3, MODEL_DIR / f"{city.key}_mos.pt", "v3")
        else:
            print(f"{city.key} v3: skipped (no data/{city.key}_mos.csv; run update_data --mos-only)")


if __name__ == "__main__":
    main()
