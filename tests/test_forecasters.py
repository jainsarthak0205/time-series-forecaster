"""Tests for every forecaster, the metrics, and the CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ts_forecaster import (
    ARForecaster,
    LSTMForecaster,
    MovingAverageForecaster,
    NaiveForecaster,
    SeasonalNaiveForecaster,
    evaluate,
    generate_series,
    mae,
    mape,
    rmse,
    train_test_split_series,
)
from ts_forecaster.cli import main as cli_main


@pytest.fixture(scope="module")
def series():
    return generate_series(n=400, season=24, trend=0.03, noise=0.4, random_state=0)


def test_generate_series_shape(series):
    assert len(series) == 400
    assert series.season == 24
    assert series.values.dtype == np.float32


def test_train_test_split_lengths(series):
    train, test = train_test_split_series(series, test_size=48)
    assert len(train) + len(test) == len(series)
    assert len(test) == 48


def test_naive_forecaster_predicts_last_value(series):
    train, test = train_test_split_series(series, test_size=24)
    f = NaiveForecaster().fit(train.values)
    preds = f.predict(len(test))
    assert preds.shape == (24,)
    assert np.all(preds == preds[0])  # constant
    assert preds[0] == float(train.values[-1])


def test_seasonal_naive_repeats_last_season():
    season_arr = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    history = np.concatenate([np.zeros(20), season_arr])
    f = SeasonalNaiveForecaster(season=6).fit(history)
    preds = f.predict(12)
    np.testing.assert_allclose(preds[:6], season_arr)
    np.testing.assert_allclose(preds[6:], season_arr)


def test_moving_average_uses_window():
    history = np.array([1, 2, 3, 100, 100, 100, 100], dtype=float)
    f = MovingAverageForecaster(window=4).fit(history)
    preds = f.predict(3)
    np.testing.assert_allclose(preds, np.full(3, 100.0))


def test_ar_forecaster_beats_naive_on_seasonal_data(series):
    train, test = train_test_split_series(series, test_size=48)
    naive = NaiveForecaster().fit(train.values)
    ar = ARForecaster(p=24).fit(train.values)
    naive_rmse = rmse(test.values, naive.predict(len(test)))
    ar_rmse = rmse(test.values, ar.predict(len(test)))
    assert ar_rmse < naive_rmse


def test_ar_requires_enough_history():
    with pytest.raises(ValueError):
        ARForecaster(p=10).fit(np.arange(5, dtype=float))


def test_lstm_runs_and_lowers_training_loss():
    series = generate_series(n=300, season=24, random_state=0)
    f = LSTMForecaster(window=24, hidden_size=16, n_epochs=8, lr=5e-3, batch_size=16, seed=0)
    f.fit(series.values)
    assert f.stats.losses[-1] < f.stats.losses[0]
    preds = f.predict(12)
    assert preds.shape == (12,)
    assert np.all(np.isfinite(preds))


def test_metrics_basic():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.0, 2.0, 3.5])
    assert mae(y, p) == pytest.approx(0.5 / 3)
    assert rmse(y, p) > 0
    assert mape(y, p) > 0
    metrics = evaluate(y, p)
    assert set(metrics) == {"mae", "rmse", "mape"}


def test_metric_perfect_prediction_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    assert mae(y, y) == 0
    assert rmse(y, y) == 0
    assert mape(y, y) == 0


def test_unfitted_models_raise():
    with pytest.raises(RuntimeError):
        NaiveForecaster().predict(5)
    with pytest.raises(RuntimeError):
        SeasonalNaiveForecaster(season=4).predict(5)
    with pytest.raises(RuntimeError):
        ARForecaster(p=4).predict(5)
    with pytest.raises(RuntimeError):
        LSTMForecaster(window=4).predict(5)


def test_cli_compare(capsys):
    rc = cli_main(["--n", "300", "--lstm-epochs", "5", "compare", "--horizon", "24"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Leaderboard" in out


def test_cli_forecast_json(capsys):
    rc = cli_main(
        [
            "--n",
            "300",
            "forecast",
            "--model",
            "ar(24)",
            "--horizon",
            "12",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out.strip().splitlines()
    payload = json.loads(out[-1])
    assert payload["model"] == "ar(24)"
    assert len(payload["predictions"]) == 12
