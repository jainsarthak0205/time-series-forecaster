"""Linear AR(p) model fit by least squares.

This is the smallest classical model that can beat the naive baselines
on a series with trend and seasonality. ``p`` is the autoregressive
order — the number of past observations the next prediction depends on.
"""

from __future__ import annotations

import numpy as np


class ARForecaster:
    """Autoregressive model of order ``p`` with an intercept."""

    name = "ar"

    def __init__(self, p: int = 24) -> None:
        if p < 1:
            raise ValueError("p must be >= 1")
        self.p = p
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.history_: np.ndarray | None = None

    def _design_matrix(self, series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(series)
        if n <= self.p:
            raise ValueError(f"series too short for AR({self.p}); need > {self.p}, got {n}")
        rows: list[np.ndarray] = []
        targets: list[float] = []
        for i in range(self.p, n):
            rows.append(series[i - self.p : i][::-1])  # newest lag first
            targets.append(series[i])
        return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)

    def fit(self, series: np.ndarray) -> "ARForecaster":
        series = np.asarray(series, dtype=float).ravel()
        X, y = self._design_matrix(series)
        X_aug = np.hstack([np.ones((X.shape[0], 1)), X])  # intercept column
        beta, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:]
        self.history_ = series.copy()
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.coef_ is None or self.history_ is None:
            raise RuntimeError("call fit() first")
        preds = np.empty(horizon, dtype=float)
        window = list(self.history_[-self.p :])
        for i in range(horizon):
            lags = np.array(window[-self.p :][::-1], dtype=float)
            yhat = self.intercept_ + float(self.coef_ @ lags)
            preds[i] = yhat
            window.append(yhat)
        return preds
