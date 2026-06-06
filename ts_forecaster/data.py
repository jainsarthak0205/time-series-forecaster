"""Synthetic time-series generation and train/test split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TimeSeries:
    values: np.ndarray
    season: int = 1

    def __len__(self) -> int:
        return int(len(self.values))


def generate_series(
    n: int = 600,
    *,
    season: int = 24,
    trend: float = 0.02,
    noise: float = 0.5,
    amplitude: float = 5.0,
    random_state: int = 0,
) -> TimeSeries:
    """Generate a synthetic univariate series with linear trend, sinusoidal
    seasonality, and gaussian noise.

    The defaults give a "hourly demand"-like series with a daily season.
    """
    rng = np.random.default_rng(random_state)
    t = np.arange(n, dtype=float)
    seasonal = amplitude * np.sin(2 * np.pi * t / season)
    series = trend * t + seasonal + rng.normal(0, noise, size=n) + 10.0
    return TimeSeries(values=series.astype(np.float32), season=season)


def train_test_split_series(
    series: TimeSeries, *, test_size: int = 60
) -> tuple[TimeSeries, TimeSeries]:
    if test_size <= 0 or test_size >= len(series):
        raise ValueError(f"test_size out of range: {test_size}")
    train = TimeSeries(values=series.values[:-test_size], season=series.season)
    test = TimeSeries(values=series.values[-test_size:], season=series.season)
    return train, test
