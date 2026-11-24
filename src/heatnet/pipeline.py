"""Stage 1 (no language model): per-channel visual screening, channel
agreement, physics union and confidence tiers.

For each channel:
  deseason on an hourly grid (robust MSTL for 24/168 h, harmonic fit for the
  8760 h cycle) -> overlapping 6-month slices, each scaled
  to [0, 1] on its own -> ViT4TS -> merge intervals starting <= 48 h after the
  previous one ends -> drop intervals shorter than 6 h.

Then:
  agreed  = hours flagged by >= ``min_agreement`` channels (the overlap of two
            channels can be shorter than the 6 h per-channel minimum)
  final   = agreed  OR  physics violations
  tier 1  = final interval touching both agreed and physics hours
  tier 2  = agreed only
  tier 3  = physics only
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from heatnet import deseason as ds
from heatnet import intervals as iv
from heatnet import physics
from heatnet.intervals import Interval
from heatnet.vit4ts import detect as vit
from heatnet.vit4ts.encoders import PatchEncoder

HOURS_PER_MONTH = 730


@dataclass(frozen=True)
class Stage1Config:
    channels: tuple[str, ...] = ("temp_return", "temp_feed", "temp_diff")
    min_agreement: int = 2
    deseason: str = "mstl"  # "mstl" or "linear"
    periods: tuple[int, ...] = ds.DEFAULT_PERIODS
    slice_hours: int | None = 6 * HOURS_PER_MONTH  # None = score the whole series at once
    slice_stride: int = 3 * HOURS_PER_MONTH
    merge_gap: int = 48
    min_length: int = 6
    use_physics: bool = True
    vit: vit.Vit4tsConfig = vit.Vit4tsConfig()
    physics: physics.PhysicsConfig = physics.PhysicsConfig()

    def __post_init__(self) -> None:
        if not 1 <= self.min_agreement <= len(self.channels):
            raise ValueError("min_agreement must be between 1 and the number of channels")
        if self.deseason not in ("mstl", "linear"):
            raise ValueError(f"unknown deseason method {self.deseason!r}")


# The faithful paper-style replication that the project started from: linear
# detrend, one pass over the whole series, 224 h windows, one channel, no
# physics. Kept for the ablation in the evaluation.
BASELINE = Stage1Config(
    channels=("temp_return",),
    min_agreement=1,
    deseason="linear",
    slice_hours=None,
    use_physics=False,
    vit=vit.Vit4tsConfig(window=224, stride=56),
)


@dataclass
class Stage1Result:
    length: int
    per_channel: dict[str, list[Interval]]
    agreed: list[Interval]
    physics: list[Interval]
    final: list[Interval]
    tiers: list[int]
    variance_share: dict[str, dict[str, float]] = field(default_factory=dict)

    def tier_counts(self) -> dict[int, int]:
        return {t: self.tiers.count(t) for t in (1, 2, 3)}


def derive_tier(interval: Interval, agreed_mask: np.ndarray, physics_mask: np.ndarray) -> int:
    """1 = agreed and physics, 2 = agreed only, 3 = physics only, 0 = neither."""
    s, e = interval
    a = bool(agreed_mask[s : e + 1].any())
    p = bool(physics_mask[s : e + 1].any())
    if a and p:
        return 1
    if a:
        return 2
    if p:
        return 3
    return 0


def _as_clean_array(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if np.isnan(values).any():
        raise ValueError("channel contains NaN; clean the data first")
    return values


def deseason_channel(values: np.ndarray, cfg: Stage1Config, times=None) -> tuple[np.ndarray, dict[str, float]]:
    """Residual and variance shares for one channel (the expensive step).

    ``times`` (one timestamp per row) lets the decomposition run on a true
    hourly grid when cleaning has removed rows. Without it, rows are assumed
    to be consecutive hours.
    """
    if cfg.deseason == "mstl":
        d = ds.mstl_residual(values, cfg.periods) if times is None else ds.mstl_residual_hourly(values, times, cfg.periods)
        return d.residual, d.variance_share
    return ds.linear_detrend(values), {}


def channel_intervals(values: np.ndarray, encoder: PatchEncoder, cfg: Stage1Config, times=None,
                      deseasoned: tuple[np.ndarray, dict[str, float]] | None = None) -> tuple[list[Interval], dict[str, float]]:
    """Visual-screening intervals for one channel, in row indices of ``values``.

    ``deseasoned`` can carry a precomputed ``deseason_channel`` result.
    """
    values = _as_clean_array(values)
    residual, shares = deseasoned if deseasoned is not None else deseason_channel(values, cfg, times)

    if cfg.slice_hours is None:
        bounds = [(0, len(values))]
    else:
        bounds = iv.slice_bounds(len(values), cfg.slice_hours, cfg.slice_stride)

    found: list[Interval] = []
    for start, end in bounds:
        local = vit.detect(ds.min_max(residual[start:end]), encoder, cfg.vit)
        local = iv.drop_short(iv.merge(local, cfg.merge_gap), cfg.min_length)
        found += [[s + start, e + start] for s, e in local]
    return iv.drop_short(iv.merge(found, cfg.merge_gap), cfg.min_length), shares


def run_stage1(df: pd.DataFrame, encoder: PatchEncoder, cfg: Stage1Config = Stage1Config(), progress=None,
               workers: int = 1) -> Stage1Result:
    """Run Stage 1 on a cleaned frame. ``progress`` is an optional print-like callable.

    With ``workers > 1`` the per-channel decompositions (the slow part) run in
    separate processes. The results are identical to the serial run.
    """
    missing = [c for c in cfg.channels if c not in df.columns]
    if missing:
        raise KeyError(f"channels not in data: {missing}")
    n = len(df)
    times = df["date"] if "date" in df.columns else None
    columns = {ch: _as_clean_array(df[ch].to_numpy()) for ch in cfg.channels}

    deseasoned: dict[str, tuple[np.ndarray, dict[str, float]]] = {}
    if workers > 1 and len(cfg.channels) > 1:
        if progress:
            progress(f"  deseasoning {len(cfg.channels)} channels in parallel")
        with ProcessPoolExecutor(max_workers=min(workers, len(cfg.channels))) as pool:
            futures = {ch: pool.submit(deseason_channel, columns[ch], cfg, times) for ch in cfg.channels}
            deseasoned = {ch: f.result() for ch, f in futures.items()}

    per_channel: dict[str, list[Interval]] = {}
    shares: dict[str, dict[str, float]] = {}
    votes = np.zeros(n, dtype=int)
    for ch in cfg.channels:
        if progress:
            progress(f"  visual screening: {ch}")
        per_channel[ch], shares[ch] = channel_intervals(columns[ch], encoder, cfg, times, deseasoned.get(ch))
        votes += iv.to_mask(per_channel[ch], n)

    agreed_mask = votes >= cfg.min_agreement
    agreed = iv.from_mask(agreed_mask)

    phys = physics.detect(df, cfg.physics) if cfg.use_physics else []
    physics_mask = iv.to_mask(phys, n)
    final = iv.from_mask(agreed_mask | physics_mask)
    tiers = [derive_tier(f, agreed_mask, physics_mask) for f in final]
    return Stage1Result(n, per_channel, agreed, phys, final, tiers, shares)
