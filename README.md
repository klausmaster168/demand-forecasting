# Demand / Supply Forecasting

A tested time-series forecasting toolkit built around **material-shortage forecasting**: predict daily demand for a manufacturing part so procurement can anticipate shortfalls. It pits a baseline, a classical method, and an ML method against each other on **leakage-safe rolling-origin backtests**, and ranks them on a metric you can actually interpret.

```bash
pip install -r requirements.txt
python run_forecast.py     # generate -> backtest 3 models -> compare -> error analysis
python -m pytest -q        # 10 tests, incl. a no-leakage fold check
```

## The problem

Most forecasting portfolio projects fit one model, quote a MAPE, and stop. They usually also commit the cardinal time-series sin — random k-fold cross-validation, which leaks future data into training and produces error numbers that collapse in production. And they rarely compare against a baseline, so "the model works" is unfalsifiable.

## The approach

1. **Simulate** (`data_generation.py`) — daily demand with a *known* structure: gentle trend + weekly seasonality + occasional demand spikes + noise, so models can be validated against ground truth.
2. **Three forecasters behind one interface** (`models.py`):
   - `SeasonalNaiveForecaster` — the baseline you must beat.
   - `HoltWintersForecaster` — additive trend + seasonal exponential smoothing (statsmodels).
   - `XGBoostForecaster` — gradient-boosted trees on lag + calendar features, forecasting **recursively** with no lookahead.
3. **Rolling-origin backtest** (`backtest.py`) — expanding window: train up to a cutoff, forecast the next horizon, slide forward. Training always precedes test (asserted in tests).
4. **Interpretable metrics** (`metrics.py`) — MAE, RMSE, MAPE, and **MASE**: forecast error scaled by the in-sample seasonal-naive error, so `MASE < 1` literally means "better than the naive baseline."
5. **Error analysis** — error-by-horizon shows how far ahead the forecast can be trusted.

## What it proves

On the backtest, both real models beat the seasonal-naive baseline (MASE < 1): Holt-Winters ≈ 0.70 and XGBoost ≈ 0.80 vs the baseline ≈ 0.93. The classical method edges out the ML one here — an honest, defensible finding, and exactly the kind of "the simpler model won, and here's why" result that reads as maturity rather than model-hoarding.

## Project structure

```
src/
  data_generation.py   synthetic demand with a known structure
  metrics.py           MAE, RMSE, MAPE, MASE (scaled vs naive)
  models.py            SeasonalNaive, HoltWinters, recursive XGBoost
  backtest.py          expanding-window rolling-origin evaluation
tests/                 metric checks + no-leakage fold verification
run_forecast.py        end-to-end narrated demonstration
```

## Talking points (for interviews)

- **Why rolling-origin, not k-fold.** Time has an arrow; k-fold trains on the future to predict the past, leaking information. Expanding-window folds preserve causality and are the only honest estimate of production error.
- **Why MASE over MAPE.** MAPE is undefined at zero, unstable near it, and asymmetric. MASE is scaled by the naive baseline, so it's comparable across series and has a hard interpretation at 1.0.
- **Recursive forecasting and its trap.** Multi-step forecasts feed predictions back as inputs; the feature builder must never reference a value at or beyond the point being predicted. That's the leakage bug that flatters offline results and dies in production.
- **When the simple model should win.** With clean seasonality and limited history, a well-specified classical model often beats a hungry ML model. Reporting that honestly — instead of forcing XGBoost to "win" — is the point.
- **Tie to real work.** This is the forecasting layer that would sit in front of a material-shortage dashboard: instead of only reporting today's shortages, it projects demand forward so procurement acts before the shortfall.

## License

MIT
