"""Direct multi-horizon forecasting: one gradient-boosted model per step.

Unlike a recursive forecaster (predict t+1, feed it back, predict t+2, ...),
the direct strategy trains a separate model for each horizon step, so errors
do not compound across the 24-hour horizon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from heatnet.forecast.features import MAX_STEP, SEASONAL_LAGS, design_matrix

# Native LightGBM parameter names (lightgbm.train).
DEFAULT_PARAMS = {
    "objective": "regression",
    "num_iterations": 200,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "max_depth": 4,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 1.0,
    "seed": 42,
    "num_threads": 1,  # with deterministic=True, results do not depend on the machine
    "deterministic": True,
    "force_col_wise": True,
    "verbose": -1,
}


class DirectForecaster:
    def __init__(self, target: str, inputs: list[str], horizon: int = 24, params: dict | None = None):
        if not 1 <= horizon <= MAX_STEP:
            raise ValueError(f"horizon must be in 1..{MAX_STEP}")
        self.target = target
        self.inputs = list(inputs)
        self.horizon = horizon
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.models: list = []
        self.trained_through: pd.Timestamp | None = None

    def _arrays(self, df: pd.DataFrame):
        return df[self.inputs].to_numpy(float), df[self.target].to_numpy(float), pd.DatetimeIndex(df["date"])

    def fit(self, train: pd.DataFrame, target_override: np.ndarray | None = None) -> "DirectForecaster":
        """Fit on ``train`` only. Every training target lies inside ``train``.

        ``target_override`` replaces the target column (e.g. an outlier-cleaned
        copy) for both the label and its lagged features. ``predict`` builds
        its lag features from the raw history instead: the model learns from
        clean examples, but at forecast time only the observed past exists.
        """
        import lightgbm as lgb

        x_in, y, times = self._arrays(train)
        if target_override is not None:
            y = np.asarray(target_override, float)
        self.models = []
        first = max(SEASONAL_LAGS) - 1
        for step in range(1, self.horizon + 1):
            origins = np.arange(first, len(train) - step)
            ok = ~np.isnan(y[origins + step])
            X = design_matrix(x_in, y, times, origins[ok], step)
            data = lgb.Dataset(X, y[origins[ok] + step])
            self.models.append(lgb.train(self.params, data))
        self.trained_through = times[-1]
        return self

    def predict(self, history: pd.DataFrame) -> np.ndarray:
        """Forecast the ``horizon`` hours after the last row of ``history``."""
        if not self.models:
            raise RuntimeError("fit() first")
        x_in, y, times = self._arrays(history)
        origin = np.array([len(history) - 1])
        return np.array([m.predict(design_matrix(x_in, y, times, origin, step))[0]
                         for step, m in enumerate(self.models, start=1)])
