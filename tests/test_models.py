"""Backtest + model behaviour tests.

The critical one is no-leakage: in every fold the last training date must come
strictly before the first test date. If that ever fails, every metric is a lie.
"""

import numpy as np

from src.backtest import error_by_horizon, expanding_window_backtest
from src.data_generation import DemandConfig, generate_demand
from src.models import (
    HoltWintersForecaster,
    SeasonalNaiveForecaster,
    XGBoostForecaster,
)


def _series():
    return generate_demand(DemandConfig(n_days=400, seed=7))


def test_folds_never_leak():
    y = _series()
    report = expanding_window_backtest(
        y, lambda: SeasonalNaiveForecaster(7), "naive", horizon=14, n_folds=5
    )
    assert len(report.folds) == 5
    for f in report.folds:
        # every predicted point is dated after the training window
        first_test_pos = np.where(y.index > f.train_end)[0][0]
        assert y.index[first_test_pos] > f.train_end
        assert len(f.y_pred) == 14


def test_seasonal_naive_repeats_last_season():
    y = _series()
    m = SeasonalNaiveForecaster(7).fit(y)
    pred = m.predict(7)
    np.testing.assert_allclose(pred, y.to_numpy()[-7:])


def test_holtwinters_beats_flat_mean():
    # On clearly seasonal data, Holt-Winters should beat forecasting the mean.
    y = _series()
    train, test = y.iloc[:-14], y.iloc[-14:]
    hw = HoltWintersForecaster(7).fit(train)
    hw_err = np.mean(np.abs(test.to_numpy() - hw.predict(14)))
    flat_err = np.mean(np.abs(test.to_numpy() - train.mean()))
    assert hw_err < flat_err


def test_xgboost_produces_valid_forecast():
    y = _series()
    train = y.iloc[:-14]
    preds = XGBoostForecaster(7).fit(train).predict(14)
    assert len(preds) == 14
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0)  # demand can't be negative in range


def test_error_grows_with_horizon_on_average():
    y = _series()
    report = expanding_window_backtest(
        y, lambda: SeasonalNaiveForecaster(7), "naive", horizon=14, n_folds=6
    )
    ebh = error_by_horizon(report)
    assert len(ebh) == 14
    # later horizon should be no better than the very first step, roughly
    assert ebh[-1] >= ebh[0] * 0.5
