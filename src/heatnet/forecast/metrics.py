"""Forecast error metrics."""

from __future__ import annotations

import numpy as np


def smape(y_true, y_pred, eps: float = 1e-8) -> float:
    """Symmetric MAPE in percent: 100 * mean(2|y - y_hat| / (|y| + |y_hat|))."""
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(100.0 * np.mean(2.0 * np.abs(y - p) / (np.abs(y) + np.abs(p) + eps)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def seasonal_naive_scale(y_train, m: int = 24) -> float:
    """In-sample MAE of the seasonal-naive forecast y[t] = y[t - m]."""
    y = np.asarray(y_train, float)
    if len(y) <= m:
        raise ValueError("training series must be longer than the season length")
    return float(np.nanmean(np.abs(y[m:] - y[:-m])))


def mase(y_true, y_pred, y_train, m: int = 24) -> float:
    """Mean absolute scaled error against the m-step seasonal-naive forecast.

    Below 1 means the model beats "same hour yesterday" (for m = 24).
    """
    return mae(y_true, y_pred) / seasonal_naive_scale(y_train, m)
