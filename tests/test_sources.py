from datetime import date, datetime, timedelta, timezone

import pandas as pd

from kalshi_weather import data, nws
from kalshi_weather.cities import CITIES

# First lines of a real NOAA response (Dec 2026).
NOAA_CSV = '''"STATION","DATE","TMAX","TMIN"
"USW00094728","2026-12-20","44","30"
"USW00094728","2026-12-21","52","41"
"USW00094728","2026-12-22","47","37"
'''


class _Resp:
    def __init__(self, text="", payload=None):
        self.text, self._payload = text, payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_download_noaa_parses(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(NOAA_CSV))
    df = data.download_noaa(CITIES["nyc"], start="2026-12-20", end="2026-12-22")
    assert list(df.columns) == ["date", "tmax", "tmin"]
    assert df.tmax.tolist() == [44, 52, 47]


def test_nws_daily_highs_use_local_standard_time(monkeypatch):
    tz = timezone(timedelta(hours=-5))
    feats = []
    for h in range(24):                     # Dec 21 local: 0..23 deg C, peak 23 C = 73.4 F
        ts = datetime(2026, 12, 21, h, 30, tzinfo=tz).astimezone(timezone.utc)
        feats.append({"properties": {"timestamp": ts.isoformat(),
                                     "temperature": {"value": float(h)}}})
    monkeypatch.setattr(nws.requests, "get", lambda *a, **k: _Resp(payload={"features": feats}))
    out = nws.recent_daily_highs(CITIES["nyc"], date(2026, 12, 21), date(2026, 12, 21))
    assert out.loc[pd.Timestamp("2026-12-21"), "tmax"] == 73
    assert out.loc[pd.Timestamp("2026-12-21"), "tmin"] == 32


def test_nws_forecast_high_picks_the_right_day(monkeypatch):
    periods = [
        {"startTime": "2026-12-29T18:00:00-06:00", "isDaytime": False, "temperature": 30},
        {"startTime": "2026-12-30T06:00:00-06:00", "isDaytime": True, "temperature": 67,
         "temperatureUnit": "F"},
    ]
    replies = iter([_Resp(payload={"properties": {"forecast": "https://example/forecast"}}),
                    _Resp(payload={"properties": {"periods": periods}})])
    monkeypatch.setattr(nws.requests, "get", lambda *a, **k: next(replies))
    assert nws.forecast_high(CITIES["aus"], date(2026, 12, 30)) == 67
