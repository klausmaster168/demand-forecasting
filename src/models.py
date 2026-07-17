"""Three forecasters behind ONE interface: fit(y) -> predict(horizon).

    SeasonalNaiveForecaster  -- the baseline you must beat.
    HoltWintersForecaster    -- classical exponential smoothing (statsmodels).
    XGBoostForecaster        -- ML on lag + calendar features, forecast recursively.

Keeping the interface uniform lets the backtest harness stay model-agnostic and
lets us compare a baseline, a classical method, and an ML method on exactly the
same folds -- which is the honest way to justify a model choice.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor


class SeasonalNaiveForecaster:
    """Forecast = the value from one season (m steps) ago. The baseline."""

    def __init__(self, seasonality: int = 7):
        self.m = seasonality
        self._last_season: np.ndarray | None = None

    def fit(self, y: pd.Series) -> "SeasonalNaiveForecaster":
        self._last_season = np.asarray(y, dtype=float)[-self.m :]
        return self

    def predict(self, horizon: int) -> np.ndarray:
        reps = int(np.ceil(horizon / self.m))
        return np.tile(self._last_season, reps)[:horizon]


class HoltWintersForecaster:
    """Additive trend + additive seasonal exponential smoothing."""

    def __init__(self, seasonality: int = 7):
        self.m = seasonality
        self._fit = None

    def fit(self, y: pd.Series) -> "HoltWintersForecaster":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._fit = ExponentialSmoothing(
                np.asarray(y, dtype=float),
                trend="add",
                seasonal="add",
                seasonal_periods=self.m,
                initialization_method="estimated",
            ).fit()
        return self

    def predict(self, horizon: int) -> np.ndarray:
        return np.asarray(self._fit.forecast(horizon), dtype=float)


class XGBoostForecaster:
    """Gradient-boosted trees on lag + calendar features, forecast recursively.

    Recursive multi-step: predict one day, append the prediction, rebuild
    features, repeat. Features never look ahead of the point being predicted,
    which is the leakage trap that sinks most notebook forecasts.
    """

    def __init__(self, seasonality: int = 7, lags: tuple[int, ...] = (1, 2, 3, 7, 14)):
        self.m = seasonality
        self.lags = lags
        self.model = XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=0,
            verbosity=0,
        )
        self._history: pd.Series | None = None

    def _features(self, series: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
        feats = pd.DataFrame(index=index)
        for lag in self.lags:
            feats[f"lag_{lag}"] = series.shift(lag).reindex(index)
        feats["roll7"] = series.shift(1).rolling(7).mean().reindex(index)
        feats["roll28"] = series.shift(1).rolling(28).mean().reindex(index)
        feats["dow"] = index.weekday
        feats["month"] = index.month
        return feats

    def fit(self, y: pd.Series) -> "XGBoostForecaster":
        self._history = y.copy()
        feats = self._features(y, y.index).dropna()
        target = y.loc[feats.index]
        self.model.fit(feats.values, target.values)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        series = self._history.copy()
        last = series.index[-1]
        future = pd.date_range(last + pd.Timedelta(days=1), periods=horizon, freq="D")
        preds = []
        for day in future:
            series.loc[day] = np.nan  # placeholder so shifts see the new slot
            row = self._features(series, pd.DatetimeIndex([day]))
            yhat = float(self.model.predict(row.values)[0])
            series.loc[day] = yhat
            preds.append(yhat)
        return np.array(preds)
