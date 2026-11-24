"""Feature construction for direct multi-horizon forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

SEASONAL_LAGS = (24, 168)
MAX_STEP = min(SEASONAL_LAGS)


def calendar(times: pd.DatetimeIndex) -> np.ndarray:
    """Cyclical hour-of-day and day-of-week encodings, shape (n, 4)."""
    h = times.hour.to_numpy() / 24.0
    d = times.day_of_week.to_numpy() / 7.0
    return np.column_stack([np.sin(2 * np.pi * h), np.cos(2 * np.pi * h), np.sin(2 * np.pi * d), np.cos(2 * np.pi * d)])


def design_matrix(inputs: np.ndarray, target: np.ndarray, times: pd.DatetimeIndex, origins: np.ndarray, step: int) -> np.ndarray:
    """Features for predicting the target ``step`` hours after each origin.

    Only information available at the origin hour is used:
      * every input channel at the origin (its latest reading);
      * the target one day and one week before the predicted hour
        (``origin + step - 24`` and ``- 168``, both <= origin for step <= 24);
      * the calendar of the predicted hour (known in advance).

    ``inputs`` (n, k), ``target`` (n,) and ``times`` (n,) must be hourly and
    aligned; ``origins`` are row positions.
    """
    if not 1 <= step <= MAX_STEP:
        raise ValueError(f"step must be in 1..{MAX_STEP}")
    origins = np.asarray(origins, dtype=int)
    if origins.size and origins.min() + step < max(SEASONAL_LAGS):
        raise ValueError("origin too early for the weekly lag")
    if origins.size and origins.max() >= len(target):
        raise ValueError("origin beyond the available history")
    lagged = [target[origins + step - lag] for lag in SEASONAL_LAGS]
    future_times = pd.DatetimeIndex(times[origins]) + pd.Timedelta(hours=step)
    return np.column_stack([inputs[origins], *lagged, calendar(future_times)])
