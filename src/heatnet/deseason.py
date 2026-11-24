"""Seasonal decomposition and scaling before visual scoring."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULT_PERIODS: tuple[int, ...] = (24, 168, 8760)  # daily, weekly, yearly (hours)


@dataclass
class Deseasoned:
    residual: np.ndarray
    periods_used: tuple[int, ...]
    method: str
    variance_share: dict[str, float] = field(default_factory=dict)


def linear_detrend(x: np.ndarray) -> np.ndarray:
    """Subtract the least-squares straight line."""
    from scipy.signal import detrend

    return detrend(np.asarray(x, dtype=float), type="linear")


# Periods at least this long are removed with a smooth harmonic fit instead of
# an STL smoother (see ``mstl_residual``).
LONG_PERIOD = 2000
YEARLY_HARMONICS = 3


def harmonic_fit(x: np.ndarray, period: int, harmonics: int = YEARLY_HARMONICS) -> np.ndarray:
    """Least-squares fit of ``harmonics`` sine/cosine pairs of ``period``.

    An intercept and a linear term are fitted alongside so they do not leak
    into the harmonics; only the periodic part is returned.
    """
    x = np.asarray(x, dtype=float)
    t = np.arange(len(x), dtype=float)
    waves = []
    for k in range(1, harmonics + 1):
        w = 2 * np.pi * k * t / period
        waves += [np.sin(w), np.cos(w)]
    design = np.column_stack([np.ones_like(t), t / len(t), *waves])
    coef, *_ = np.linalg.lstsq(design, x, rcond=None)
    return design[:, 2:] @ coef[2:]


def mstl_residual(x: np.ndarray, periods: tuple[int, ...] = DEFAULT_PERIODS) -> Deseasoned:
    """Remove the given seasonal cycles and return the residual.

    A period is only used when the series holds at least two full cycles of
    it. If no period qualifies, fall back to a linear detrend.

    Short periods (daily, weekly) go through MSTL. Long periods (yearly) are
    removed first with a few harmonics: with only two or three yearly cycles,
    STL's per-position smoother has just two or three points per hour-of-year
    and fits them almost exactly, so the yearly "seasonal" component swallows
    the faults along with the season.

    ``variance_share`` reports how much of the input variance ended up in the
    trend, the seasonal components and the residual. On heating data the
    seasonal share dominates, which is why a linear detrend alone leaves the
    visual detector looking mostly at seasonality.
    """
    from statsmodels.tsa.seasonal import MSTL

    x = np.asarray(x, dtype=float)
    usable = tuple(p for p in periods if 2 * p <= len(x))
    if not usable:
        return Deseasoned(linear_detrend(x), (), "linear")

    long_seasonal = np.zeros_like(x)
    for p in (p for p in usable if p >= LONG_PERIOD):
        long_seasonal += harmonic_fit(x - long_seasonal, p)
    short = [p for p in usable if p < LONG_PERIOD]
    rest = x - long_seasonal
    if short:
        # robust=True down-weights outliers inside the STL fits; without it a
        # spike leaks into the weekly seasonal and reappears as a smaller
        # "ghost" at the same hour of every other week.
        fit = MSTL(rest, periods=short, stl_kwargs={"robust": True}).fit()
        seasonal = np.asarray(fit.seasonal)
        seasonal = seasonal.sum(axis=1) if seasonal.ndim == 2 else seasonal
        trend, resid = np.asarray(fit.trend), np.asarray(fit.resid)
    else:
        seasonal, trend = np.zeros_like(x), rest - linear_detrend(rest)
        resid = rest - trend
    total = x.var()
    shares = {
        "trend": float(trend.var() / total),
        "seasonal": float((seasonal + long_seasonal).var() / total),
        "residual": float(resid.var() / total),
    }
    return Deseasoned(resid, usable, "mstl", shares)


def mstl_residual_hourly(values: np.ndarray, times, periods: tuple[int, ...] = DEFAULT_PERIODS) -> Deseasoned:
    """``mstl_residual`` for a series whose rows may have gaps in time.

    Cleaning removes rows, so row positions stop being hours: after a 12 h
    gap the daily cycle would be fitted half a period out of phase. Here the
    series is placed on a regular hourly grid, gaps are filled by linear
    interpolation only for the decomposition, and the residual is returned
    for the original rows.
    """
    import pandas as pd

    index = pd.DatetimeIndex(times)
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("times must be strictly increasing (a repeated hour usually means local "
                         "wall-clock time across a daylight-saving change; use UTC)")
    series = pd.Series(np.asarray(values, dtype=float), index=index)
    grid = series.reindex(pd.date_range(index[0], index[-1], freq="h"))
    positions = grid.index.get_indexer(index)
    if (positions < 0).any():
        raise ValueError("times must fall on whole hours")
    out = mstl_residual(grid.interpolate(limit_direction="both").to_numpy(), periods)
    out.residual = out.residual[positions]
    return out


def min_max(x: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]. A (near-)constant series maps to all zeros."""
    x = np.asarray(x, dtype=float)
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-10:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)
