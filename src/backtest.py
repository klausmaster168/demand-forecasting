"""Rolling-origin backtesting -- the correct way to evaluate a forecaster.

Random k-fold cross-validation LEAKS the future into the past and is invalid for
time series. Instead we use an expanding window: train on everything up to a
cutoff, forecast the next ``horizon`` days, slide the cutoff forward, repeat.
Training data always precedes the test data in every fold (asserted in tests).

The harness takes a *factory* (a zero-arg callable returning a fresh model) so
no state leaks between folds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .metrics import all_metrics


@dataclass
class FoldResult:
    fold: int
    train_end: pd.Timestamp
    y_true: np.ndarray
    y_pred: np.ndarray
    metrics: dict[str, float]


@dataclass
class BacktestReport:
    model_name: str
    folds: list[FoldResult] = field(default_factory=list)

    @property
    def mean_metrics(self) -> dict[str, float]:
        keys = self.folds[0].metrics.keys()
        return {k: float(np.mean([f.metrics[k] for f in self.folds])) for k in keys}

    def summary(self) -> str:
        m = self.mean_metrics
        return (
            f"{self.model_name:<16} "
            f"MASE={m['MASE']:.3f}  MAE={m['MAE']:.1f}  "
            f"RMSE={m['RMSE']:.1f}  MAPE={m['MAPE']:.1f}%  "
            f"({len(self.folds)} folds)"
        )


def expanding_window_backtest(
    y: pd.Series,
    model_factory: Callable[[], object],
    model_name: str,
    horizon: int = 14,
    n_folds: int = 6,
    seasonality: int = 7,
    min_train: int | None = None,
) -> BacktestReport:
    n = len(y)
    if min_train is None:
        min_train = n - n_folds * horizon
    if min_train <= seasonality:
        raise ValueError("series too short for the requested folds/horizon")

    report = BacktestReport(model_name=model_name)
    for i in range(n_folds):
        train_end = min_train + i * horizon
        y_train = y.iloc[:train_end]
        y_test = y.iloc[train_end : train_end + horizon]
        if len(y_test) < horizon:
            break

        model = model_factory()
        model.fit(y_train)
        y_pred = model.predict(horizon)

        report.folds.append(
            FoldResult(
                fold=i,
                train_end=y_train.index[-1],
                y_true=y_test.to_numpy(),
                y_pred=y_pred,
                metrics=all_metrics(y_test.to_numpy(), y_pred,
                                    y_train.to_numpy(), seasonality),
            )
        )
    return report


def error_by_horizon(report: BacktestReport) -> np.ndarray:
    """Mean absolute error at each step of the horizon, averaged across folds.

    Forecasts should degrade as the horizon lengthens; showing this is a mark of
    someone who reads their errors rather than just quoting a single number.
    """
    errs = np.array([np.abs(f.y_true - f.y_pred) for f in report.folds])
    return errs.mean(axis=0)
