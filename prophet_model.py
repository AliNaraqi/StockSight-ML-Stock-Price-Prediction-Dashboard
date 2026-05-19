import importlib.resources
import shutil
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _ensure_cmdstan() -> None:
    """Prophet may ship a partial CmdStan tree; use a full cmdstanpy install instead."""
    bundled = Path(str(importlib.resources.files("prophet") / "stan_model" / "cmdstan-2.33.1"))
    if bundled.is_dir() and not (bundled / "makefile").is_file():
        shutil.rmtree(bundled, ignore_errors=True)
    import cmdstanpy

    try:
        cmdstanpy.cmdstan_path()
    except Exception:
        cmdstanpy.install_cmdstan()


def train_prophet(df: pd.DataFrame, forecast_days: int = 30):
    """
    Train a Prophet model on closing prices and return predictions + metrics.

    Returns
    -------
    dict with keys:
        train_dates, train_actual,
        test_dates,  test_actual,  test_pred,
        future_dates, future_pred, future_lower, future_upper,
        mae, rmse, mape
    """
    try:
        _ensure_cmdstan()
        from prophet import Prophet
    except ImportError:
        raise ImportError("Prophet is required. Install it with: pip install prophet")

    # Prepare Prophet DataFrame
    prophet_df = df[["Close"]].reset_index()
    prophet_df.columns = ["ds", "y"]
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])

    split = int(len(prophet_df) * 0.8)
    train_df = prophet_df.iloc[:split]
    test_df = prophet_df.iloc[split:]

    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        changepoint_prior_scale=0.05,
        interval_width=0.95,
    )
    model.fit(train_df)

    # Predict on test period
    test_future = model.make_future_dataframe(periods=len(test_df), freq="B")
    test_forecast = model.predict(test_future)
    test_pred_df = test_forecast[test_forecast["ds"].isin(test_df["ds"])]

    test_actual = test_df["y"].values
    test_pred = test_pred_df["yhat"].values[: len(test_actual)]

    mae = float(mean_absolute_error(test_actual, test_pred))
    rmse = float(np.sqrt(mean_squared_error(test_actual, test_pred)))
    mape = float(np.mean(np.abs((test_actual - test_pred) / test_actual)) * 100)

    # Future forecast
    future = model.make_future_dataframe(periods=len(test_df) + forecast_days, freq="B")
    full_forecast = model.predict(future)
    future_only = full_forecast.tail(forecast_days)

    future_dates = pd.to_datetime(future_only["ds"].values)
    future_pred = future_only["yhat"].values
    future_lower = future_only["yhat_lower"].values
    future_upper = future_only["yhat_upper"].values

    return {
        "train_dates": train_df["ds"].values,
        "train_actual": train_df["y"].values,
        "test_dates": test_df["ds"].values,
        "test_actual": test_actual,
        "test_pred": test_pred,
        "future_dates": future_dates,
        "future_pred": future_pred,
        "future_lower": future_lower,
        "future_upper": future_upper,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
    }
