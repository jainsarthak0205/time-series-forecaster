"""Small LSTM forecaster in PyTorch."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LSTMTrainStats:
    losses: list[float] = field(default_factory=list)
    final_loss: float = float("nan")


class LSTMForecaster:
    """A 1-layer LSTM + linear head, fit on overlapping windows."""

    name = "lstm"

    def __init__(
        self,
        *,
        window: int = 48,
        hidden_size: int = 32,
        n_epochs: int = 30,
        lr: float = 1e-2,
        batch_size: int = 32,
        seed: int = 0,
    ) -> None:
        if window < 2:
            raise ValueError("window must be >= 2")
        self.window = window
        self.hidden_size = hidden_size
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.mean_: float = 0.0
        self.std_: float = 1.0
        self.model = None  # type: ignore[assignment]
        self.history_: np.ndarray | None = None
        self.stats: LSTMTrainStats = LSTMTrainStats()

    def _build(self):
        import torch
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self, hidden: int) -> None:
                super().__init__()
                self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
                self.head = nn.Linear(hidden, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                _, (h, _) = self.lstm(x)
                return self.head(h[-1]).squeeze(-1)

        return _Net(self.hidden_size)

    def _make_windows(self, series: np.ndarray) -> tuple["np.ndarray", "np.ndarray"]:
        n = len(series)
        if n <= self.window:
            raise ValueError(f"series too short for LSTM window={self.window}; need > {self.window}")
        xs = np.stack([series[i : i + self.window] for i in range(n - self.window)])
        ys = series[self.window :]
        return xs, ys

    def fit(self, series: np.ndarray) -> "LSTMForecaster":
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        series = np.asarray(series, dtype=np.float32).ravel()
        self.mean_ = float(series.mean())
        self.std_ = float(series.std() or 1.0)
        normed = (series - self.mean_) / self.std_

        xs, ys = self._make_windows(normed)
        xs_t = torch.from_numpy(xs).unsqueeze(-1)  # (N, T, 1)
        ys_t = torch.from_numpy(ys)

        self.model = self._build()
        optim = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        n = xs_t.shape[0]
        self.stats = LSTMTrainStats()
        for _ in range(self.n_epochs):
            perm = torch.randperm(n)
            total = 0.0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = xs_t[idx]
                yb = ys_t[idx]
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                optim.zero_grad()
                loss.backward()
                optim.step()
                total += float(loss.detach()) * xb.shape[0]
            self.stats.losses.append(total / n)
        self.stats.final_loss = self.stats.losses[-1] if self.stats.losses else float("nan")
        self.history_ = normed.copy()
        return self

    def predict(self, horizon: int) -> np.ndarray:
        import torch

        if self.model is None or self.history_ is None:
            raise RuntimeError("call fit() first")
        self.model.eval()
        window = list(self.history_[-self.window :])
        preds: list[float] = []
        with torch.no_grad():
            for _ in range(horizon):
                x = torch.tensor(window[-self.window :], dtype=torch.float32).view(1, -1, 1)
                yhat = float(self.model(x).item())
                preds.append(yhat)
                window.append(yhat)
        out = np.asarray(preds, dtype=float) * self.std_ + self.mean_
        return out
