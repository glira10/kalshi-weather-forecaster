import numpy as np
import pandas as pd

from kalshi_weather.data import FEATURES, build_features, climatology


def _toy(days=800, seed=0):
    idx = pd.date_range("2000-01-01", periods=days, freq="D")
    rng = np.random.default_rng(seed)
    season = 60 + 20 * np.sin(2 * np.pi * (idx.dayofyear - 110) / 365.25)
    tmax = season + rng.normal(0, 5, days)
    return pd.DataFrame({"tmax": tmax, "tmin": tmax - 15}, index=idx)


def test_features_never_use_the_day_being_predicted():
    df = _toy()
    cmax, cmin = climatology(df, "tmax"), climatology(df, "tmin")
    base = build_features(df, cmax, cmin)
    changed = df.copy()
    day = df.index[500]
    changed.loc[day, ["tmax", "tmin"]] += 40          # make the target day wildly different
    after = build_features(changed, cmax, cmin)
    assert np.allclose(base.loc[day, FEATURES].values, after.loc[day, FEATURES].values)
    assert after.loc[day, "target"] != base.loc[day, "target"]


def test_climatology_is_smooth_and_complete():
    clim = climatology(_toy(days=3000))
    assert list(clim.index) == list(range(1, 367))
    assert clim.isna().sum() == 0
    assert np.abs(np.diff(clim.values)).max() < 2.0
