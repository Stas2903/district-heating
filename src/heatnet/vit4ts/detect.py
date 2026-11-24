"""Run ViT4TS screening on one normalised series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from heatnet.intervals import Interval
from heatnet.vit4ts import scoring
from heatnet.vit4ts.encoders import GRID, PatchEncoder
from heatnet.vit4ts.render import render_windows


@dataclass(frozen=True)
class Vit4tsConfig:
    window: int = 112  # 8 hours per patch column; 224 (the paper default) missed short events
    stride: int = 28  # 75% overlap: every hour appears in ~4 windows
    pool_kernels: tuple[int, ...] = (2, 3)
    row_quantile: float = 0.25
    ewma_span: int = 10
    k_sigma: float = 2.0  # alpha ~= 0.023 under a normal score distribution


def score(x: np.ndarray, encoder: PatchEncoder, cfg: Vit4tsConfig = Vit4tsConfig()) -> np.ndarray:
    """Smoothed per-hour anomaly score for ``x`` (expected in [0, 1])."""
    images, starts = render_windows(x, cfg.window, cfg.stride)
    if not images:
        return np.zeros(len(x))
    feats = encoder.encode(images)
    scales = scoring.multi_scale_pool(feats, cfg.pool_kernels)
    per_scale = [scoring.cross_patch_dissimilarity(s) for s in scales]
    fused = scoring.fuse_harmonic(per_scale, GRID)
    raw = scoring.to_timeseries(fused, starts, cfg.window, len(x), cfg.row_quantile)
    return scoring.ewma(raw, cfg.ewma_span)


def detect(x: np.ndarray, encoder: PatchEncoder, cfg: Vit4tsConfig = Vit4tsConfig()) -> list[Interval]:
    return scoring.threshold_intervals(score(x, encoder, cfg), cfg.k_sigma)
