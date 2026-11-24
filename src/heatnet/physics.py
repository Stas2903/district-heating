"""Hard physical-constraint checks.

These need no training and no thresholds learned from data beyond a robust
spread estimate:

1. ``temp_diff < temp_diff_tol``: return hotter than feed. Heat flows from
   the network to consumers, so the return side must be cooler.
2. ``thermal_energy < energy_tol``: energy flowing back into the network.
3. ``|mass_imbalance - median| > z * 1.4826 * MAD``: water in != water out
   beyond normal metering noise (leak, drift or a metering fault).

Each check is skipped if its column is absent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from heatnet.intervals import Interval, drop_short, from_mask

MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class PhysicsConfig:
    temp_diff_tol: float = -1.0
    energy_tol: float = -0.1
    mass_balance_z: float = 4.0
    min_interval: int = 3


def violation_mask(df: pd.DataFrame, cfg: PhysicsConfig = PhysicsConfig()) -> np.ndarray:
    """Per-hour boolean mask of physics violations (before length filtering)."""
    flag = np.zeros(len(df), dtype=bool)

    if "temp_diff" in df.columns:
        td = df["temp_diff"].to_numpy(dtype=float)
        flag |= ~np.isnan(td) & (td < cfg.temp_diff_tol)

    if "thermal_energy" in df.columns:
        te = df["thermal_energy"].to_numpy(dtype=float)
        flag |= ~np.isnan(te) & (te < cfg.energy_tol)

    if "mass_imbalance" in df.columns:
        mb = df["mass_imbalance"].to_numpy(dtype=float)
        finite = ~np.isnan(mb)
        if finite.any():
            med = np.median(mb[finite])
            scaled_mad = MAD_TO_SIGMA * np.median(np.abs(mb[finite] - med))
            if scaled_mad > 0:
                flag |= finite & (np.abs(mb - med) > cfg.mass_balance_z * scaled_mad)

    return flag


def detect(df: pd.DataFrame, cfg: PhysicsConfig = PhysicsConfig()) -> list[Interval]:
    """Physics-violation intervals lasting at least ``cfg.min_interval`` hours."""
    return drop_short(from_mask(violation_mask(df, cfg)), cfg.min_interval)
