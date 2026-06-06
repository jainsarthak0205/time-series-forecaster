# time-series-forecaster

Five forecasters on the same univariate time series, ranked by RMSE.
The naive baselines exist so you have a meaningful floor; the AR(p) and
LSTM exist to clear it.

| Model               | Family         | What it does                                                      |
| ------------------- | -------------- | ----------------------------------------------------------------- |
| `naive`             | Baseline       | Last observed value, repeated                                     |
| `moving_average_7`  | Baseline       | Mean of the last 7 observations                                   |
| `seasonal_naive_S`  | Baseline       | Repeats the last full season of length `S`                        |
| `ar(p)`             | Classical      | Linear autoregression of order `p`, fit by least squares          |
| `lstm`              | Deep learning  | 1-layer LSTM + linear head, trained on overlapping windows        |

## Install

```bash
pip install -r requirements.txt        # numpy + torch (CPU is fine)
pip install -r requirements-dev.txt    # + pytest
```

## Compare every model

```bash
python -m ts_forecaster compare
```

```
series length: 600  train: 540  horizon: 60  season: 24
  naive                MAE=2.5641  RMSE=2.9087  MAPE=10.45%
  moving_average_7     MAE=1.7822  RMSE=2.0915  MAPE= 7.26%
  seasonal_naive_24    MAE=0.6403  RMSE=0.7956  MAPE= 2.61%
  ar(24)               MAE=0.5217  RMSE=0.6603  MAPE= 2.12%
  lstm                 MAE=0.7140  RMSE=0.8702  MAPE= 2.91%

=== Leaderboard (sorted by RMSE) ===
ar(24)               MAE=0.5217  RMSE=0.6603  MAPE=2.12%
seasonal_naive_24    MAE=0.6403  RMSE=0.7956  MAPE=2.61%
lstm                 MAE=0.7140  RMSE=0.8702  MAPE=2.91%
moving_average_7     MAE=1.7822  RMSE=2.0915  MAPE=7.26%
naive                MAE=2.5641  RMSE=2.9087  MAPE=10.45%
```

(your numbers will be close; values depend on the seed and the LSTM training)

## Forecast with a single model

```bash
python -m ts_forecaster forecast --model "ar(24)" --horizon 48
python -m ts_forecaster forecast --model lstm --horizon 24 --format json
```

## Python API

```python
from ts_forecaster import generate_series, train_test_split_series, ARForecaster, evaluate

series = generate_series(n=600, season=24, trend=0.02, noise=0.5)
train, test = train_test_split_series(series, test_size=60)

ar = ARForecaster(p=24).fit(train.values)
preds = ar.predict(len(test))
print(evaluate(test.values, preds))
# -> {'mae': 0.52, 'rmse': 0.66, 'mape': 2.12}
```

## Why the AR(p) usually wins

Synthetic data here has a clean linear trend plus sinusoidal
seasonality. AR(p) with `p` ≥ season can recover both the periodic
pattern and short-term drift from the lag coefficients — exactly the
structure of the signal — using fewer parameters than the LSTM and with
no stochastic optimization. On real noisy series with regime shifts or
non-stationarity the LSTM can pull ahead; the comparison is the point.

## Why metrics matter

- **MAE** is the most interpretable: "off by 0.52 units on average."
- **RMSE** penalizes large errors more, which is what you usually want
  for forecasts where one big miss is much worse than several small ones.
- **MAPE** scales errors by the target magnitude — useful when you
  forecast across different series or time periods, but pathological
  when targets cross zero.

## Tests

```bash
pytest
```

13 tests covering: dataset generation, train/test split, every
forecaster's `fit/predict` shape and constraints, that AR(p) beats the
naive baseline on seasonal data, that the LSTM's training loss actually
decreases, perfect-prediction metrics are zero, unfitted-model errors,
and the CLI end-to-end (`compare` + `forecast --json`).

## License

MIT — see [LICENSE](LICENSE).
