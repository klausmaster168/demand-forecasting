"""Forecast error metrics.

The important one is MASE (Mean Absolute Scaled Error). MAPE blows up near
zero and punishes over- vs under-forecasting asymmetrically; MASE scales the
error by the in-sample error of a *naive seasonal* forecast, so:
    MASE < 1  -> you beat the naive baseline
    MASE > 1  -> you're worse than doing nothing clever
That single interpretable threshold is why practitioners trust it, and being
able to explain it is a clean interview point.
"""

from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    seasonality: int = 1,
) -> float:
    """Scale forecast MAE by the in-sample seasonal-naive MAE on the train set."""
    y_train = np.asarray(y_train, dtype=float)
    if len(y_train) <= seasonality:
        raise ValueError("y_train too short for the given seasonality")
    naive_errors = np.abs(y_train[seasonality:] - y_train[:-seasonality])
    scale = np.mean(naive_errors)
    if scale == 0:
        return float("nan")
    return mae(y_true, y_pred) / scale


def all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    seasonality: int = 7,
) -> dict[str, float]:
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train, seasonality),
    }
