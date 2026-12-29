"""Loading NOAA daily data and building model features.

Every feature for day D uses only information available on the morning of D
(highs and lows from earlier days), so nothing leaks from the day being predicted.
"""
from datetime import date
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
NOAA_URL = "https://www.ncei.noaa.gov/access/services/data/v1"

FEATURES = [
    "doy_sin", "doy_cos",           # time of year
    "clim",                         # normal high for this date
    "anom_1", "anom_2", "anom_3",   # how far the last 3 highs were from normal
    "anom_7d",                      # average anomaly over the last week
    "tmin_anom_1",                  # yesterday's low vs. normal
    "year",                         # slow warming trend
]


def download_noaa(city, start="1940-01-01", end=None):
    """Download daily TMAX/TMIN for a city's settlement station from NOAA."""
    import requests

    params = {
        "dataset": "daily-summaries",
        "stations": city.noaa_station,
        "startDate": start,
        "endDate": end or date.today().isoformat(),
        "dataTypes": "TMAX,TMIN",
        "units": "standard",
        "format": "csv",
    }
    resp = requests.get(NOAA_URL, params=params, timeout=180)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    df = df.rename(columns={"DATE": "date", "TMAX": "tmax", "TMIN": "tmin"})
    return df[["date", "tmax", "tmin"]]


def import_legacy_csv(path):
    """Read one of the original 2024 CSVs (Date as MM/DD/YYYY, Max_Temp, Min_Temp)."""
    df = pd.read_csv(path)
    df = pd.DataFrame({
        "date": pd.to_datetime(df["Date"], format="%m/%d/%Y").dt.strftime("%Y-%m-%d"),
        "tmax": pd.to_numeric(df["Max_Temp"], errors="coerce"),
        "tmin": pd.to_numeric(df.get("Min_Temp"), errors="coerce"),
    })
    return df


def load_city(key, data_dir=DATA_DIR):
    """Daily series indexed by date, one row per calendar day (gaps are NaN)."""
    path = Path(data_dir) / f"{key}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python -m kalshi_weather.update_data")
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[["tmax", "tmin"]].astype(float).asfreq("D")
    # Drop obviously bad readings rather than let them skew training.
    df.loc[(df.tmax < -40) | (df.tmax > 125), "tmax"] = np.nan
    df.loc[(df.tmin < -50) | (df.tmin > 110), "tmin"] = np.nan
    return df


def climatology(df, column="tmax", window=15):
    """Average value for each day of the year, smoothed with a circular window.

    Returns a Series indexed 1..366.
    """
    by_doy = df[column].groupby(df.index.dayofyear).mean().reindex(range(1, 367))
    by_doy = by_doy.interpolate(limit_direction="both")
    padded = pd.concat([by_doy.iloc[-window:], by_doy, by_doy.iloc[:window]])
    smooth = padded.rolling(window, center=True, min_periods=1).mean()
    return smooth.iloc[window:-window]


def build_features(df, clim_max, clim_min):
    """Feature table for every day in df. `target` is the day's high minus normal."""
    doy = df.index.dayofyear
    clim = pd.Series(clim_max.loc[doy].values, index=df.index)
    clim_lo = pd.Series(clim_min.loc[doy].values, index=df.index)
    anom = df["tmax"] - clim
    out = pd.DataFrame(index=df.index)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["clim"] = clim
    for k in (1, 2, 3):
        out[f"anom_{k}"] = anom.shift(k)
    out["anom_7d"] = anom.shift(1).rolling(7, min_periods=5).mean()
    out["tmin_anom_1"] = (df["tmin"] - clim_lo).shift(1)
    out["year"] = (df.index.year - 2000) / 50.0
    out["target"] = anom
    out["tmax"] = df["tmax"]
    return out


def split_by_date(df, train_end, val_end):
    """Split a frame into train / validation / test by date (no shuffling)."""
    train = df[df.index <= train_end]
    val = df[(df.index > train_end) & (df.index <= val_end)]
    test = df[df.index > val_end]
    return train, val, test
