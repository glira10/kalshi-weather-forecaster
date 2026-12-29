import numpy as np
import pandas as pd

from kalshi_weather.data import FEATURES
from kalshi_weather.model import ForecastModel, train_model


def _toy(days=4000, seed=1):
    idx = pd.date_range("2000-01-01", periods=days, freq="D")
    rng = np.random.default_rng(seed)
    season = 60 + 20 * np.sin(2 * np.pi * (idx.dayofyear - 110) / 365.25)
    noise = np.zeros(days)
    for i in range(1, days):                      # persistent weather, like the real thing
        noise[i] = 0.6 * noise[i - 1] + rng.normal(0, 4)
    tmax = season + noise
    return pd.DataFrame({"tmax": tmax, "tmin": tmax - 15}, index=idx)


def test_train_beats_normals_and_round_trips(tmp_path):
    df = _toy()
    train, val = df.iloc[:3300], df.iloc[3300:]
    model = train_model("toy", train, val, max_epochs=15, patience=5)
    feats = model.features(df).iloc[3300:].dropna(subset=FEATURES + ["tmax"])
    pred = model.predict_rows(feats)
    mae_model = np.abs(pred - feats.tmax.values).mean()
    mae_normal = np.abs(feats.clim.values - feats.tmax.values).mean()
    assert mae_model < mae_normal                 # yesterday's weather should help
    assert set(model.sigma_by_month) == set(range(1, 13))

    path = tmp_path / "toy.pt"
    model.save(path)
    again = ForecastModel.load(path)
    assert np.allclose(again.predict_rows(feats), pred, atol=1e-4)
