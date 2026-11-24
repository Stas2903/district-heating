"""Load and clean raw hourly telemetry."""

from __future__ import annotations

import pandas as pd


def load(path: str) -> pd.DataFrame:
    """Read a telemetry CSV with a ``date`` column."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def dropout_mask(df: pd.DataFrame, key_column: str = "temp_return") -> pd.Series:
    """True where the key sensor is missing or reads exactly zero."""
    if key_column not in df.columns:
        raise KeyError(f"column {key_column!r} not in data")
    return df[key_column].isna() | (df[key_column] == 0)


def clean(df: pd.DataFrame, key_column: str = "temp_return") -> pd.DataFrame:
    """Drop rows where the key sensor is missing or reads exactly zero.

    A return temperature of exactly 0 C is not physical for a running
    heating network, so it is treated as a sensor dropout. Valid negative
    values in other channels (e.g. ``temp_diff``) are kept: they are what
    the physics detector looks for.

    Returns a copy sorted by date with a fresh 0..n-1 index. All interval
    indices downstream refer to rows of this cleaned frame.
    """
    return df.loc[~dropout_mask(df, key_column)].sort_values("date").reset_index(drop=True)
