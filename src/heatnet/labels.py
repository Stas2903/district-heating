"""Statistical pseudo-labels: weekly z-score, weekly IQR and rate of change.

These labels are not ground truth. On real data there is none, so they act
as a reference set that the visual pipeline's recall is measured against.
Each detector flags a different shape of outlier; a point is labelled when
at least two of the three agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LabelConfig:
    z_threshold: float = 4.0
    iqr_multiplier: float = 2.5
    roc_multiplier: float = 5.0
    min_votes: int = 2


def _by_iso_week(df: pd.DataFrame, column: str):
    iso = df["date"].dt.isocalendar()
    return df.groupby([iso.year, iso.week])[column]


def weekly_zscore(df: pd.DataFrame, column: str, threshold: float) -> np.ndarray:
    """|value - weekly mean| > threshold * weekly std."""
    g = _by_iso_week(df, column)
    std = g.transform("std").replace(0, np.nan)
    z = (df[column] - g.transform("mean")) / std
    return (z.abs() > threshold).to_numpy()


def weekly_iqr(df: pd.DataFrame, column: str, multiplier: float) -> np.ndarray:
    """Outside the weekly Tukey fences [Q1 - k*IQR, Q3 + k*IQR]."""
    g = _by_iso_week(df, column)
    q1, q3 = g.transform("quantile", 0.25), g.transform("quantile", 0.75)
    iqr = q3 - q1
    v = df[column]
    return ((v < q1 - multiplier * iqr) | (v > q3 + multiplier * iqr)).to_numpy()


def rate_of_change(df: pd.DataFrame, column: str, multiplier: float) -> np.ndarray:
    """Hour-over-hour jump larger than multiplier * MAD of all jumps.

    Both ends of a jump are flagged, since either reading may be the bad one.
    """
    delta = df[column].diff()
    mad = (delta - delta.median()).abs().median()
    jump = delta.abs() > multiplier * mad
    return (jump | jump.shift(-1, fill_value=False)).to_numpy()


def pseudo_labels(df: pd.DataFrame, column: str, cfg: LabelConfig = LabelConfig()) -> np.ndarray:
    """Boolean per-hour labels from a 2-of-3 vote of the detectors above."""
    votes = (
        weekly_zscore(df, column, cfg.z_threshold).astype(int)
        + weekly_iqr(df, column, cfg.iqr_multiplier).astype(int)
        + rate_of_change(df, column, cfg.roc_multiplier).astype(int)
    )
    return votes >= cfg.min_votes
