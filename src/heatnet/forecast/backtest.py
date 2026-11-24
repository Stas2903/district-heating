"""Rolling-origin backtest with periodic refits on a fixed-size window.

Each fold forecasts the next ``horizon`` hours from an origin hour. Before a
refit, the training window is cleaned of outliers (STL residual + IQR fences,
then interpolation) using **only that window**. Cleaning the full series up
front would let the imputation see the test period, a small look-ahead that
flatters the score.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from heatnet.forecast import metrics
from heatnet.forecast.direct import DirectForecaster


@dataclass(frozen=True)
class BacktestConfig:
    horizon: int = 24
    n_folds: int = 56  # consecutive days at the end of the series
    refit_every: int = 7  # folds between refits (1 = refit every day)
    train_hours: int = 365 * 24
    clean_outliers: bool = True
    iqr_multiplier: float = 1.5
    stl_period: int = 168
    stl_seasonal: int = 25

    def __post_init__(self) -> None:
        for name in ("horizon", "n_folds", "refit_every", "train_hours"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")


def clean_target(y: np.ndarray, period: int = 168, k: float = 1.5, seasonal: int = 25) -> tuple[np.ndarray, int]:
    """Replace STL-residual outliers with interpolated values.

    ``seasonal`` is the STL seasonal smoother length in cycles (odd). The
    statsmodels default of 7 follows each hour-of-week too closely, so noise
    gets into the seasonal component and the IQR fences become too tight.

    Returns the cleaned copy and the number of points replaced.
    """
    from statsmodels.tsa.seasonal import STL

    s = pd.Series(np.asarray(y, float)).interpolate(limit_direction="both")
    fit = STL(s.to_numpy(), period=period, seasonal=seasonal, robust=True).fit()
    resid = pd.Series(fit.resid)
    q1, q3 = resid.quantile(0.25), resid.quantile(0.75)
    out = (resid < q1 - k * (q3 - q1)) | (resid > q3 + k * (q3 - q1))
    resid[out] = np.nan
    resid = resid.interpolate(limit_direction="both")
    return fit.trend + fit.seasonal + resid.to_numpy(), int(out.sum())


def fit_window(train: pd.DataFrame, target: str, inputs: list[str], cfg: BacktestConfig,
               params: dict | None = None) -> tuple[DirectForecaster, int]:
    """Clean the target inside one training window and fit the direct model on it."""
    override, n_replaced = (None, 0)
    if cfg.clean_outliers:
        override, n_replaced = clean_target(train[target].to_numpy(), period=cfg.stl_period,
                                            k=cfg.iqr_multiplier, seasonal=cfg.stl_seasonal)
    return DirectForecaster(target, inputs, cfg.horizon, params).fit(train, override), n_replaced


@dataclass
class BacktestResult:
    predictions: pd.DataFrame  # origin, step, time, actual, model, naive_24h, naive_168h
    metrics: dict
    refits: list[dict]


def rolling_backtest(df: pd.DataFrame, target: str, inputs: list[str], cfg: BacktestConfig = BacktestConfig(),
                     params: dict | None = None, workers: int = 1) -> BacktestResult:
    """``df`` must be a contiguous hourly frame with a ``date`` column.

    Refits are independent of each other, so with ``workers > 1`` they run in
    separate processes; LightGBM is deterministic and single-threaded here,
    so the predictions are identical to the serial run.
    """
    n, h = len(df), cfg.horizon
    first_origin = n - cfg.n_folds * h - 1
    if first_origin - cfg.train_hours + 1 < 0:
        raise ValueError("not enough history for the requested folds and training window")
    y = df[target].to_numpy(float)

    windows = {}
    for fold in range(0, cfg.n_folds, cfg.refit_every):
        origin = first_origin + fold * h
        train = df.iloc[origin - cfg.train_hours + 1 : origin + 1]  # ends at the origin: no future rows
        windows[fold] = train
    if workers > 1 and len(windows) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(windows))) as pool:
            futures = {fold: pool.submit(fit_window, train, target, inputs, cfg, params) for fold, train in windows.items()}
            fitted = {fold: f.result() for fold, f in futures.items()}
    else:
        fitted = {fold: fit_window(train, target, inputs, cfg, params) for fold, train in windows.items()}
    refits = [{"fold": fold, "train_start": str(train["date"].iloc[0]), "train_end": str(train["date"].iloc[-1]),
               "outliers_replaced": fitted[fold][1]} for fold, train in windows.items()]

    rows = []
    for fold in range(cfg.n_folds):
        origin = first_origin + fold * h
        model = fitted[fold - fold % cfg.refit_every][0]
        pred = model.predict(df.iloc[: origin + 1])
        for step in range(1, h + 1):
            t = origin + step
            rows.append({"origin": origin, "step": step, "time": df["date"].iloc[t], "actual": y[t], "model": pred[step - 1],
                         "naive_24h": y[t - 24], "naive_168h": y[t - 168]})
    pred_df = pd.DataFrame(rows)
    history = y[: first_origin + 1]
    m = {
        "folds": cfg.n_folds,
        "horizon_hours": h,
        "refit_every_folds": cfg.refit_every,
        "train_hours": cfg.train_hours,
        "smape_model": metrics.smape(pred_df["actual"], pred_df["model"]),
        "smape_naive_24h": metrics.smape(pred_df["actual"], pred_df["naive_24h"]),
        "smape_naive_168h": metrics.smape(pred_df["actual"], pred_df["naive_168h"]),
        "mase_model": metrics.mase(pred_df["actual"], pred_df["model"], history, 24),
        "mase_naive_24h": metrics.mase(pred_df["actual"], pred_df["naive_24h"], history, 24),
        "mase_naive_168h": metrics.mase(pred_df["actual"], pred_df["naive_168h"], history, 24),
    }
    return BacktestResult(pred_df, m, refits)
