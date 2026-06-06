"""Naive baselines — the bar every model has to clear."""

from __future__ import annotations

import numpy as np


class NaiveForecaster:
    """Predict every future point as the last observed value."""

    name = "naive"

    def __init__(self) -> None:
        self.last_: float | None = None

    def fit(self, series: np.ndarray) -> "NaiveForecaster":
        series = np.asarray(series, dtype=float).ravel()
        if len(series) == 0:
            raise ValueError("series is empty")
        self.last_ = float(series[-1])
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.last_ is None:
            raise RuntimeError("call fit() first")
        return np.full(horizon, self.last_, dtype=float)


class SeasonalNaiveForecaster:
    """Repeat the last full season."""

    name = "seasonal_naive"

    def __init__(self, season: int) -> None:
        if season < 1:
            raise ValueError("season must be >= 1")
        self.season = season
        self.last_season_: np.ndarray | None = None

    def fit(self, series: np.ndarray) -> "SeasonalNaiveForecaster":
        series = np.asarray(series, dtype=float).ravel()
        if len(series) < self.season:
            raise ValueError(f"series shorter than season ({len(series)} < {self.season})")
        self.last_season_ = series[-self.season:].copy()
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.last_season_ is None:
            raise RuntimeError("call fit() first")
        out = np.empty(horizon, dtype=float)
        for i in range(horizon):
            out[i] = self.last_season_[i % self.season]
        return out


class MovingAverageForecaster:
    """Predict the mean of the last ``window`` observations."""

    name = "moving_average"

    def __init__(self, window: int = 7) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.mean_: float | None = None

    def fit(self, series: np.ndarray) -> "MovingAverageForecaster":
        series = np.asarray(series, dtype=float).ravel()
        if len(series) == 0:
            raise ValueError("series is empty")
        self.mean_ = float(series[-self.window :].mean())
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("call fit() first")
        return np.full(horizon, self.mean_, dtype=float)
