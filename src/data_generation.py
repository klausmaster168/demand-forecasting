"""Generate synthetic daily part-demand with a KNOWN structure.

Framed around material-shortage forecasting: we forecast daily demand for a
manufacturing part so procurement can anticipate shortfalls. As with any good
simulation, the components are set explicitly (trend + weekly seasonality +
occasional demand spikes + noise), so a model can be *validated* -- e.g. the
seasonal model should recover the weekly pattern, and any real model should
beat a naive baseline.

Weekly seasonality (period = 7) is used because it is the dominant cycle in
most operational demand and it keeps the seasonal-naive baseline and
Holt-Winters (seasonal_periods=7) directly demonstrable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DemandConfig:
    n_days: int = 730  # ~2 years
    base_level: float = 200.0
    trend_per_day: float = 0.15  # gentle upward drift in demand
    weekly_amplitude: float = 45.0  # size of the weekly seasonal swing
    noise_sd: float = 12.0
    spike_rate: float = 0.02  # probability a day gets a demand spike
    spike_size: float = 120.0
    start: str = "2023-01-02"  # a Monday, so weekday 0 == Monday
    seed: int = 7


def generate_demand(config: DemandConfig) -> pd.Series:
    """Return a daily demand Series indexed by date (non-negative integers)."""
    rng = np.random.default_rng(config.seed)
    idx = pd.date_range(config.start, periods=config.n_days, freq="D")
    t = np.arange(config.n_days)

    trend = config.base_level + config.trend_per_day * t

    # Weekly pattern: higher mid-week, lower on weekends (typical for B2B parts).
    weekday = idx.weekday.to_numpy()  # 0=Mon .. 6=Sun
    weekly_shape = np.array([0.6, 0.9, 1.0, 0.9, 0.7, -0.6, -0.9])
    seasonal = config.weekly_amplitude * weekly_shape[weekday]

    noise = rng.normal(0.0, config.noise_sd, size=config.n_days)

    spikes = rng.random(config.n_days) < config.spike_rate
    spike = spikes * rng.uniform(0.5, 1.0, size=config.n_days) * config.spike_size

    demand = np.clip(trend + seasonal + noise + spike, 0, None)
    return pd.Series(np.round(demand), index=idx, name="demand")
