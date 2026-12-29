"""The original 2024 model, kept only so the evaluation can compare against it.

Its only input was "days since the first date in the file", fed in unscaled.
With one rising input and a small ReLU network, the output is close to a
straight line in time, so it cannot represent the seasons and ends up
predicting nearly the same temperature every day.
"""
import numpy as np
import torch
import torch.nn as nn


class TempPredictor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, output_size=1):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def fit_predict_v1(train_df, predict_index, epochs=10000, lr=0.01, seed=0):
    """Train the 2024 model the way the original script did, then predict."""
    torch.manual_seed(seed)
    d = train_df.dropna(subset=["tmax"])
    start = d.index.min()
    lo, hi = d.tmax.min(), d.tmax.max()               # MinMaxScaler on the target only
    x = torch.tensor(((d.index - start).days.values[:, None]), dtype=torch.float32)
    y = torch.tensor(((d.tmax.values - lo) / (hi - lo))[:, None], dtype=torch.float32)
    perm = np.random.default_rng(seed).permutation(len(x))[: int(0.8 * len(x))]
    x, y = x[perm], y[perm]                           # original used a random 80/20 split
    net = TempPredictor()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.mse_loss(net(x), y)
        loss.backward()
        opt.step()
    xp = torch.tensor(((predict_index - start).days.values[:, None]), dtype=torch.float32)
    with torch.no_grad():
        return net(xp).numpy().ravel() * (hi - lo) + lo, loss.item()


def best_of_runs(train_df, predict_index, runs=3):
    """Training this model is unstable: some runs diverge. To keep the comparison
    fair to it, train a few times and keep the run with the lowest training loss."""
    results = [fit_predict_v1(train_df, predict_index, seed=s) for s in range(runs)]
    return min(results, key=lambda r: r[1])[0]
