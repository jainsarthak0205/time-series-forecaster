"""ts_forecaster — univariate time-series forecasting: baselines, AR(p), LSTM."""

from .data import generate_series, train_test_split_series, TimeSeries
from .baselines import NaiveForecaster, SeasonalNaiveForecaster, MovingAverageForecaster
from .ar import ARForecaster
from .lstm import LSTMForecaster
from .metrics import mae, rmse, mape, evaluate

__all__ = [
    "generate_series",
    "train_test_split_series",
    "TimeSeries",
    "NaiveForecaster",
    "SeasonalNaiveForecaster",
    "MovingAverageForecaster",
    "ARForecaster",
    "LSTMForecaster",
    "mae",
    "rmse",
    "mape",
    "evaluate",
]
__version__ = "0.1.0"
