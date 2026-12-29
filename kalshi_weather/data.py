"""Loading NOAA daily data and building model features.

Every feature for day D uses only information available on the morning of D:
highs and lows from earlier days, plus (for the MOS model) the NWS's GFS MOS
forecast issued the evening before. Nothing leaks from the day being predicted.
"""
from datetime import date
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
NOAA_URL = "https://www.ncei.noaa.gov/access/services/data/v1"
MOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"

FEATURES = [
    "doy_sin", "doy_cos",           # time of year
    "clim",                         # normal high for this date
    "anom_1", "anom_2", "anom_3",   # how far the last 3 highs were from normal
    "anom_7d",                      # average anomaly over the last week
    "tmin_anom_1",                  # yesterday's low vs. normal
    "year",                         # slow warming trend
]
# The MOS model (v3) starts from the NWS's GFS MOS forecast and learns its usual mistakes:
# how wrong MOS was the last few days, the season, and how unusual the forecast is.
MOS_FEATURES = [
    "doy_sin", "doy_cos",
    "mos_anom",                     # MOS forecast vs. normal for the date
    "mos_err_1", "mos_err_2",       # how far off MOS was yesterday and the day before
    "mos_err_7d",                   # its average miss over the past week
    "mos_jump",                     # MOS forecast minus yesterday's actual high
    "anom_1",                       # yesterday's high vs. normal
    "tmin_anom_1",                  # yesterday's low vs. normal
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


def parse_mos_csv(text):
    """Day-D max from each 00Z GFS MOS run of day D (the X/N value valid at D+1 00Z).

    That run is issued around 11 pm-midnight Eastern the night before, so it is
    available on the morning of D.
    """
    df = pd.read_csv(StringIO(text), usecols=["runtime", "ftime", "n_x"])
    # Some years print midnight as a bare date ("2011-01-01"), so accept any ISO form.
    df["runtime"] = pd.to_datetime(df["runtime"], format="ISO8601")
    df["ftime"] = pd.to_datetime(df["ftime"], format="ISO8601")
    keep = ((df.runtime.dt.hour == 0) & (df.ftime - df.runtime == pd.Timedelta(hours=24))
            & df.n_x.notna())
    out = df[keep]
    return pd.DataFrame({"date": out.runtime.dt.strftime("%Y-%m-%d"),
                         "mos_max": out.n_x.astype(float)}).drop_duplicates("date")


def download_mos(city, start_year=2000, end_year=None, pause=1.0, log=print):
    """GFS MOS day-ahead highs for the city's station from the Iowa Environmental Mesonet."""
    import time
    import requests

    end_year = end_year or date.today().year
    frames = []
    for year in range(start_year, end_year + 1):
        params = {"station": city.nws_station, "model": "GFS", "format": "csv",
                  "sts": f"{year}-01-01T00:00Z", "ets": f"{year + 1}-01-01T00:00Z"}
        for attempt in range(3):
            try:
                resp = requests.get(MOS_URL, params=params, timeout=180)
                resp.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(5)
        if resp.text.count("\n") > 1:
            try:
                frames.append(parse_mos_csv(resp.text))
                log(f"    {year}: {len(frames[-1])} days")
            except (ValueError, KeyError) as exc:      # skip a bad year rather than lose the rest
                log(f"    {year}: skipped ({exc.__class__.__name__}: {str(exc)[:80]})")
        time.sleep(pause)                 # be polite to a free public service
    if not frames:
        return pd.DataFrame(columns=["date", "mos_max"])
    # Each request includes the next year's first 00Z run, so drop the overlap.
    return pd.concat(frames, ignore_index=True).drop_duplicates("date", keep="last").sort_values("date")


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
    mos_path = Path(data_dir) / f"{key}_mos.csv"
    if mos_path.exists():
        mos = pd.read_csv(mos_path, parse_dates=["date"]).set_index("date")["mos_max"]
        df["mos_max"] = mos[~mos.index.duplicated(keep="last")].reindex(df.index)
        df.loc[(df.mos_max < -40) | (df.mos_max > 125), "mos_max"] = np.nan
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
    mos = df["mos_max"] if "mos_max" in df else pd.Series(np.nan, index=df.index)
    miss = df["tmax"] - mos                                  # MOS error, known once the day is over
    out["mos_anom"] = mos - clim
    out["mos_err_1"] = miss.shift(1)
    out["mos_err_2"] = miss.shift(2)
    out["mos_err_7d"] = miss.shift(1).rolling(7, min_periods=4).mean()
    out["mos_jump"] = mos - df["tmax"].shift(1)
    out["mos_max"] = mos
    out["target_mos"] = miss                                 # v3 predicts the correction to MOS
    out["target"] = anom
    out["tmax"] = df["tmax"]
    return out


def split_by_date(df, train_end, val_end):
    """Split a frame into train / validation / test by date (no shuffling)."""
    train = df[df.index <= train_end]
    val = df[(df.index > train_end) & (df.index <= val_end)]
    test = df[df.index > val_end]
    return train, val, test
