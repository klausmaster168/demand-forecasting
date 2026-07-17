"""End-to-end demo: generate -> backtest three models -> compare -> analyse.

Run:  python run_forecast.py

Tells the whole story: a seasonal-naive baseline, a classical method, and an ML
method are evaluated on identical rolling-origin folds and ranked by MASE (lower
is better; below 1.0 beats the baseline). Then we show how error grows with the
forecast horizon -- the kind of read that anticipates the material-shortage
question "how far ahead can we actually trust this?".
"""

from __future__ import annotations

from src.backtest import error_by_horizon, expanding_window_backtest
from src.data_generation import DemandConfig, generate_demand
from src.models import (
    HoltWintersForecaster,
    SeasonalNaiveForecaster,
    XGBoostForecaster,
)

HORIZON = 14
N_FOLDS = 6
M = 7


def main() -> None:
    y = generate_demand(DemandConfig())
    print("DEMAND FORECASTING -- material-shortage flavoured demonstration")
    print(f"Series: {len(y)} daily observations "
          f"({y.index[0].date()} -> {y.index[-1].date()})")
    print(f"Backtest: expanding window, {N_FOLDS} folds, {HORIZON}-day horizon\n")

    models = {
        "SeasonalNaive": lambda: SeasonalNaiveForecaster(M),
        "HoltWinters": lambda: HoltWintersForecaster(M),
        "XGBoost": lambda: XGBoostForecaster(M),
    }

    reports = {}
    print("Model comparison (ranked by MASE):")
    for name, factory in models.items():
        reports[name] = expanding_window_backtest(
            y, factory, name, horizon=HORIZON, n_folds=N_FOLDS, seasonality=M
        )

    ranked = sorted(reports.values(), key=lambda r: r.mean_metrics["MASE"])
    for r in ranked:
        marker = "  <-- best" if r is ranked[0] else ""
        print("  " + r.summary() + marker)

    best = ranked[0]
    print(f"\nBest model: {best.model_name}")
    baseline_mase = reports["SeasonalNaive"].mean_metrics["MASE"]
    print(f"  MASE {best.mean_metrics['MASE']:.3f} vs baseline "
          f"{baseline_mase:.3f} "
          f"({'beats' if best.mean_metrics['MASE'] < baseline_mase else 'does not beat'} "
          f"the seasonal-naive baseline)")

    print("\nError-by-horizon for the best model (mean abs error at each day out):")
    ebh = error_by_horizon(best)
    for day, err in enumerate(ebh, start=1):
        bar = "#" * int(err / max(ebh) * 40)
        print(f"  day {day:>2}: {err:6.1f}  {bar}")

    print("\nTakeaways")
    print("- Evaluation uses rolling-origin folds; training always precedes test.")
    print("- MASE ranks models on one interpretable scale (<1 beats naive).")
    print("- A baseline is always included -- 'better than doing nothing' is the bar.")
    print("- Error grows with horizon, which bounds how far ahead to trust the plan.")


if __name__ == "__main__":
    main()
