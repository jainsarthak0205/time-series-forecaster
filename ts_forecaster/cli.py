"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .ar import ARForecaster
from .baselines import MovingAverageForecaster, NaiveForecaster, SeasonalNaiveForecaster
from .data import generate_series, train_test_split_series
from .lstm import LSTMForecaster
from .metrics import evaluate


def _build_forecasters(season: int, ar_p: int, lstm_window: int, lstm_epochs: int):
    return {
        "naive": NaiveForecaster(),
        "moving_average_7": MovingAverageForecaster(window=7),
        f"seasonal_naive_{season}": SeasonalNaiveForecaster(season=season),
        f"ar({ar_p})": ARForecaster(p=ar_p),
        "lstm": LSTMForecaster(window=lstm_window, n_epochs=lstm_epochs),
    }


def _cmd_compare(args: argparse.Namespace) -> int:
    series = generate_series(
        n=args.n,
        season=args.season,
        trend=args.trend,
        noise=args.noise,
        random_state=args.seed,
    )
    train, test = train_test_split_series(series, test_size=args.horizon)
    print(f"series length: {len(series)}  train: {len(train)}  horizon: {len(test)}  season: {args.season}")

    rows: list[dict[str, float | str]] = []
    for name, model in _build_forecasters(
        season=args.season, ar_p=args.ar_p, lstm_window=args.lstm_window, lstm_epochs=args.lstm_epochs
    ).items():
        model.fit(train.values)
        preds = model.predict(len(test))
        metrics = evaluate(test.values, preds)
        rows.append({"name": name, **metrics})
        print(f"  {name:22s} MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}  MAPE={metrics['mape']:.2f}%")

    rows.sort(key=lambda r: r["rmse"])
    print("\n=== Leaderboard (sorted by RMSE) ===")
    for r in rows:
        print(
            f"{r['name']:22s} MAE={r['mae']:.4f}  RMSE={r['rmse']:.4f}  MAPE={r['mape']:.2f}%"
        )
    return 0


def _cmd_forecast(args: argparse.Namespace) -> int:
    series = generate_series(
        n=args.n, season=args.season, trend=args.trend, noise=args.noise, random_state=args.seed
    )
    models = _build_forecasters(
        season=args.season, ar_p=args.ar_p, lstm_window=args.lstm_window, lstm_epochs=args.lstm_epochs
    )
    if args.model not in models:
        print(f"unknown model {args.model!r}; pick one of {sorted(models)}", file=sys.stderr)
        return 2
    model = models[args.model]
    model.fit(series.values)
    preds = model.predict(args.horizon)
    if args.format == "json":
        print(json.dumps({"model": args.model, "horizon": args.horizon, "predictions": [float(x) for x in preds]}))
    else:
        for i, p in enumerate(preds, start=1):
            print(f"{i:>3}  {p:.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ts-forecaster",
        description="Compare classical baselines, AR(p), and an LSTM on a synthetic univariate series.",
    )
    parser.add_argument("--n", type=int, default=600, help="series length")
    parser.add_argument("--season", type=int, default=24, help="seasonal period")
    parser.add_argument("--trend", type=float, default=0.02)
    parser.add_argument("--noise", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ar-p", type=int, default=24, help="AR order")
    parser.add_argument("--lstm-window", type=int, default=48)
    parser.add_argument("--lstm-epochs", type=int, default=30)

    sub = parser.add_subparsers(dest="command", required=True)
    p_cmp = sub.add_parser("compare", help="rank every model by RMSE on a held-out horizon")
    p_cmp.add_argument("--horizon", type=int, default=60)
    p_cmp.set_defaults(func=_cmd_compare)

    p_fc = sub.add_parser("forecast", help="produce a forecast from one model")
    p_fc.add_argument("--model", default="ar(24)")
    p_fc.add_argument("--horizon", type=int, default=48)
    p_fc.add_argument("--format", choices=("text", "json"), default="text")
    p_fc.set_defaults(func=_cmd_forecast)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
