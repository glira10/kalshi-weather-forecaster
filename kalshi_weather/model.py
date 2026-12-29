"""Neural network that predicts the day's high as a departure from normal."""
import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import FEATURES, build_features, climatology


class TempNet(nn.Module):
    def __init__(self, n_inputs, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


@dataclass
class ForecastModel:
    """Everything needed to make a forecast: weights, scaling, normals, uncertainty."""
    city: str
    net: TempNet
    feat_mean: np.ndarray
    feat_std: np.ndarray
    clim_max: pd.Series
    clim_min: pd.Series
    sigma_by_month: dict          # month -> std. dev. of errors (deg F) on validation days
    trained_through: str
    info: dict = field(default_factory=dict)

    def features(self, df):
        return build_features(df, self.clim_max, self.clim_min)

    def predict_rows(self, feats):
        """Predicted high (deg F) for each row of a feature table."""
        x = (feats[FEATURES].values - self.feat_mean) / self.feat_std
        with torch.no_grad():
            anom = self.net(torch.tensor(x, dtype=torch.float32)).numpy().ravel()
        return feats["clim"].values + anom

    def sigma(self, month):
        return self.sigma_by_month[int(month)]

    def save(self, path):
        torch.save({
            "city": self.city,
            "state_dict": self.net.state_dict(),
            "feat_mean": self.feat_mean.tolist(),
            "feat_std": self.feat_std.tolist(),
            "clim_max": self.clim_max.tolist(),
            "clim_min": self.clim_min.tolist(),
            "sigma_by_month": self.sigma_by_month,
            "trained_through": self.trained_through,
            "info": self.info,
            "features": FEATURES,
        }, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=False)
        if d["features"] != FEATURES:
            raise SystemExit(f"{path} was trained with different features; retrain it.")
        net = TempNet(len(FEATURES))
        net.load_state_dict(d["state_dict"])
        net.eval()
        idx = range(1, 367)
        return cls(d["city"], net, np.array(d["feat_mean"]), np.array(d["feat_std"]),
                   pd.Series(d["clim_max"], index=idx), pd.Series(d["clim_min"], index=idx),
                   {int(k): v for k, v in d["sigma_by_month"].items()},
                   d["trained_through"], d.get("info", {}))


def _tensors(feats, mean, std):
    x = (feats[FEATURES].values - mean) / std
    return (torch.tensor(x, dtype=torch.float32),
            torch.tensor(feats["target"].values[:, None], dtype=torch.float32))


def train_model(city, train_df, val_df, max_epochs=200, patience=10, batch_size=256,
                lr=1e-3, seed=0, verbose=False):
    """Fit on train_df, stop early on val_df, and estimate monthly uncertainty on val_df.

    Normals and feature scaling come from the training years only.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    clim_max = climatology(train_df, "tmax")
    clim_min = climatology(train_df, "tmin")

    tr = build_features(train_df, clim_max, clim_min).dropna(subset=FEATURES + ["target"])
    va = build_features(pd.concat([train_df.iloc[-10:], val_df]), clim_max, clim_min)
    va = va.loc[val_df.index.min():].dropna(subset=FEATURES + ["target"])

    mean = tr[FEATURES].values.mean(axis=0)
    std = tr[FEATURES].values.std(axis=0) + 1e-6
    xtr, ytr = _tensors(tr, mean, std)
    xva, yva = _tensors(va, mean, std)

    net = TempNet(len(FEATURES))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best, best_loss, stale = None, float("inf"), 0
    for epoch in range(max_epochs):
        net.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(net(xtr[b]), ytr[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_loss = loss_fn(net(xva), yva).item()
        if verbose and epoch % 10 == 0:
            print(f"  epoch {epoch:3d}  val MSE {val_loss:.2f}")
        if val_loss < best_loss - 1e-4:
            best, best_loss, stale = copy.deepcopy(net.state_dict()), val_loss, 0
        else:
            stale += 1
            if stale >= patience:
                break
    net.load_state_dict(best)
    net.eval()

    model = ForecastModel(city, net, mean, std, clim_max, clim_min, {},
                          str(val_df.index.max().date()),
                          {"epochs": epoch + 1, "train_days": len(tr), "val_days": len(va)})
    # Monthly error spread on validation days, smoothed with neighbouring months.
    err = va["tmax"].values - model.predict_rows(va)
    months = va.index.month.values
    raw = {m: float(np.sqrt(np.mean(err[months == m] ** 2))) if (months == m).sum() > 20
           else float(np.sqrt(np.mean(err ** 2))) for m in range(1, 13)}
    model.sigma_by_month = {m: (raw[(m - 2) % 12 + 1] + 2 * raw[m] + raw[m % 12 + 1]) / 4
                            for m in range(1, 13)}
    return model
