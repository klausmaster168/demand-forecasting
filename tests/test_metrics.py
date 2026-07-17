"""Metric tests against hand-computed values."""

import numpy as np
import pytest

from src.metrics import mae, mape, mase, rmse


def test_mae_rmse_basic():
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 33.0])
    assert mae(y, p) == pytest.approx((2 + 2 + 3) / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt((4 + 4 + 9) / 3))


def test_perfect_forecast_is_zero_error():
    y = np.array([1.0, 2.0, 3.0])
    assert mae(y, y) == 0.0
    assert rmse(y, y) == 0.0


def test_mape_ignores_zero_actuals():
    y = np.array([0.0, 100.0])
    p = np.array([5.0, 90.0])
    # Only the non-zero actual contributes: |100-90|/100 = 10%.
    assert mape(y, p) == pytest.approx(10.0)


def test_mase_less_than_one_beats_naive():
    # Train has strong seasonal-1 differences (scale large); a good forecast
    # on test should score MASE < 1.
    train = np.array([1.0, 5.0, 1.0, 5.0, 1.0, 5.0])  # naive-1 MAE = 4
    y_true = np.array([3.0, 3.0])
    y_pred = np.array([3.0, 3.0])  # perfect -> MASE 0
    assert mase(y_true, y_pred, train, seasonality=1) == 0.0


def test_mase_raises_on_short_train():
    with pytest.raises(ValueError):
        mase(np.array([1.0]), np.array([1.0]), np.array([1.0]), seasonality=7)
