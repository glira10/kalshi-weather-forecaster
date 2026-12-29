"""Recent observed highs and today's official forecast from the National Weather Service API.

NOAA's daily archive runs a few days behind, so for live forecasts the last
few highs come from the station's hourly observations instead. The max of
hourly readings can miss the true peak by a degree or so; the official
climate report is what Kalshi settles on.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

HEADERS = {"User-Agent": "kalshi-weather-forecaster (personal research project)",
           "Accept": "application/geo+json"}


def recent_daily_highs(city, start_day, end_day, min_obs=18):
    """Daily max/min (deg F) for local-standard-time days start_day..end_day."""
    tz = timezone(timedelta(hours=city.utc_offset))
    start = datetime.combine(start_day, datetime.min.time(), tz)
    end = datetime.combine(end_day + timedelta(days=1), datetime.min.time(), tz)
    url = f"https://api.weather.gov/stations/{city.nws_station}/observations"
    rows = []
    params = {"start": start.isoformat(), "end": end.isoformat()}
    while url:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        for f in data.get("features", []):
            p = f["properties"]
            temp_c = (p.get("temperature") or {}).get("value")
            if temp_c is not None:
                ts = datetime.fromisoformat(p["timestamp"]).astimezone(tz)
                rows.append((ts.date(), temp_c * 9 / 5 + 32))
        nxt = (data.get("pagination") or {}).get("next")
        url, params = (nxt, None) if nxt and data.get("features") else (None, None)

    days = pd.date_range(start_day, end_day, freq="D")
    out = pd.DataFrame(index=days, columns=["tmax", "tmin"], dtype=float)
    if not rows:
        return out
    obs = pd.DataFrame(rows, columns=["day", "temp"])
    for day, grp in obs.groupby("day"):
        if pd.Timestamp(day) in out.index and len(grp) >= min_obs:
            out.loc[pd.Timestamp(day)] = [np.round(grp.temp.max()), np.round(grp.temp.min())]
    return out


def forecast_high(city, day):
    """The NWS forecast high (deg F) for `day` at the station, or None if unavailable."""
    try:
        point = requests.get(f"https://api.weather.gov/points/{city.lat},{city.lon}",
                             headers=HEADERS, timeout=30)
        point.raise_for_status()
        fc = requests.get(point.json()["properties"]["forecast"], headers=HEADERS, timeout=30)
        fc.raise_for_status()
    except (requests.RequestException, KeyError, ValueError):
        return None
    for period in fc.json()["properties"]["periods"]:
        if period.get("isDaytime") and period["startTime"][:10] == day.isoformat():
            temp = period["temperature"]
            return temp if period.get("temperatureUnit", "F") == "F" else temp * 9 / 5 + 32
    return None


MOS_API = "https://mesonet.agron.iastate.edu/api/1/mos.json"


def mos_forecast_high(city, day):
    """Today's GFS MOS forecast high (deg F) from the 00Z run, via the Iowa Environmental Mesonet."""
    params = {"station": city.nws_station, "model": "GFS", "runtime": f"{day.isoformat()}T00:00Z"}
    try:
        resp = requests.get(MOS_API, params=params, headers=HEADERS, timeout=30)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
    except requests.RequestException:
        return None
    target = f"{(day + timedelta(days=1)).isoformat()} 00:00"
    for row in resp.json().get("data", []):
        if row.get("ftime") == target and row.get("n_x") is not None:
            return float(row["n_x"])
    return None
