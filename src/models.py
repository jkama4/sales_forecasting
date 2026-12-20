"""Forecast methods reused by the ensemble (notebook 06) and the final forecast (notebook 07).

Each method takes the sales up to the origin (items x days) and returns a forecast for the next h days (items x h).
The same methods are explained and tested one by one in notebooks 02 to 04.
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

import utils

TRAIN_DAYS = 728  # models are fitted on the last two years (104 weeks) before the origin


def benchmark(history: np.ndarray, h: int = 28) -> np.ndarray:
    """Mean of the last 28 days times the item's weekday profile (notebook 02)."""
    return history[:, -28:].mean(axis=1, keepdims=True) * np.tile(utils.weekday_profile(history), h // 7)


def tsb_weekday(history: np.ndarray, h: int = 28) -> np.ndarray:
    """TSB times the item's weekday profile (notebook 03)."""
    return np.tile(utils.tsb(history[:, -TRAIN_DAYS:])[:, None], h) * np.tile(utils.weekday_profile(history), h // 7)


def top_down(store_forecast: np.ndarray, history: np.ndarray, h: int = 28) -> np.ndarray:
    """Split a store total forecast over the items in proportion to the benchmark forecast (notebook 04)."""
    shares = benchmark(history, h) / benchmark(history, h).sum(axis=0)
    return shares * np.asarray(store_forecast)


def sarima(history: np.ndarray, h: int = 28) -> np.ndarray:
    """SARIMA(1,0,1)(0,1,1)7 on the store total, split over the items (notebook 04)."""
    total = history[:, -TRAIN_DAYS:].sum(axis=0)
    model = SARIMAX(total, order=(1, 0, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    return top_down(model.forecast(h), history, h)


def calendar_regressors(calendar: pd.DataFrame) -> pd.DataFrame:
    """Weekday dummies, SNAP, one dummy per event and five pairs of yearly Fourier terms for every calendar day (notebook 04)."""
    weekday = pd.get_dummies(calendar["weekday"]).drop(columns="Wednesday").astype(float)
    snap = calendar[["snap_TX"]].astype(float)
    events = pd.get_dummies(pd.concat([calendar["event_name_1"], calendar["event_name_2"]]).dropna()).groupby(level=0).max()
    events = events.reindex(calendar.index, fill_value=0).astype(float)
    t = np.arange(1, len(calendar) + 1)
    fourier = pd.DataFrame({f"{name}{k}": f(2 * np.pi * k * t / 365.25) for k in range(1, 6) for name, f in [("sin", np.sin), ("cos", np.cos)]})
    return pd.concat([weekday, snap, events, fourier], axis=1)


def regression(history: np.ndarray, regressors: pd.DataFrame, h: int = 28) -> np.ndarray:
    """Store total on calendar regressors with SNAP plus ARIMA(1,0,1) errors, split over the items (notebook 04)."""
    origin = history.shape[1]
    total = history[:, -TRAIN_DAYS:].sum(axis=0)
    X = regressors.iloc[origin - TRAIN_DAYS:origin]
    used = X.columns[X.std() > 0]
    model = ARIMA(total, exog=X[used], order=(1, 0, 1), trend="c").fit()
    return top_down(model.forecast(h, exog=regressors.iloc[origin:origin + h][used]), history, h)
