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


# Rows from a real IEM GFS MOS download (KNYC, 2024-01-01 00Z and 12Z runs), trimmed to the columns used.
MOS_CSV = """runtime,ftime,model,n_x,tmp
2024-01-01 00:00:00,2024-01-01 12:00:00,GFS,31.0,33
2024-01-01 00:00:00,2024-01-02 00:00:00,GFS,44.0,41
2024-01-01 00:00:00,2024-01-02 12:00:00,GFS,32.0,33
2024-01-01 12:00:00,2024-01-02 12:00:00,GFS,32.0,33
2024-01-01 12:00:00,2024-01-03 00:00:00,GFS,45.0,41
2024-01-02 00:00:00,2024-01-03 00:00:00,GFS,46.0,41
2024-01-03,2024-01-04,GFS,47.0,41
"""


def test_parse_mos_keeps_the_night_before_forecast_of_each_days_high():
    out = data.parse_mos_csv(MOS_CSV)
    # 00Z run of Jan 1 -> high valid Jan 1 (reported at Jan 2 00Z); 12Z runs are ignored.
    # Midnight sometimes comes as a bare date, which must still parse.
    assert out.set_index("date").mos_max.to_dict() == {"2024-01-01": 44.0, "2024-01-02": 46.0, "2024-01-03": 47.0}


def test_live_mos_lookup_reads_the_days_high(monkeypatch):
    rows = [{"ftime": "2026-12-29 12:00", "n_x": 28}, {"ftime": "2026-12-30 00:00", "n_x": 63},
            {"ftime": "2026-12-30 12:00", "n_x": 31}]

    class R(_Resp):
        status_code = 200

    monkeypatch.setattr(nws.requests, "get", lambda *a, **k: R(payload={"data": rows}))
    assert nws.mos_forecast_high(CITIES["aus"], date(2026, 12, 29)) == 63.0
