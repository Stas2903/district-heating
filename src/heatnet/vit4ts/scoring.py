"""ViT4TS scoring: patch embeddings -> per-hour anomaly score -> intervals.

Follows the training-free screening stage of VLM4TS (arXiv:2506.06836):
multi-scale average pooling of the patch grid, cross-patch dissimilarity
against a median reference window, harmonic fusion across scales, a
quantile collapse over the vertical axis, EWMA smoothing and a
mean + k * std threshold.

Implemented in NumPy so it runs identically with the real CLIP encoder and
with the offline stand-in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import zoom

from heatnet.intervals import Interval, from_mask


def _grid_side(n_patches: int) -> int:
    side = int(round(np.sqrt(n_patches)))
    if side * side != n_patches:
        raise ValueError(f"{n_patches} patches do not form a square grid")
    return side


def multi_scale_pool(features: np.ndarray, kernels: tuple[int, ...] = (2, 3)) -> list[np.ndarray]:
    """Base scale plus stride-1 k x k average pools of the patch grid.

    features: (N, P*P, D). Returns [base, pool_k1, pool_k2, ...] where a k-pool
    has shape (N, (P-k+1)^2, D).
    """
    n, n_patches, dim = features.shape
    side = _grid_side(n_patches)
    grid = features.reshape(n, side, side, dim)
    scales = [features]
    for k in kernels:
        windows = sliding_window_view(grid, (k, k), axis=(1, 2))  # (n, out, out, dim, k, k)
        pooled = windows.mean(axis=(-2, -1), dtype=np.float64)
        scales.append(pooled.reshape(n, -1, dim).astype(features.dtype))
    return scales


def _l2_normalize(a: np.ndarray, axis: int) -> np.ndarray:
    norm = np.linalg.norm(a, axis=axis, keepdims=True)
    return a / np.maximum(norm, 1e-12)


def cross_patch_dissimilarity(features: np.ndarray) -> np.ndarray:
    """1 - best cosine match of each patch against the median reference window.

    The reference is the per-position median over all windows. Anomalies are
    rare, so the median stays "normal", and a patch with no good match
    anywhere in the reference scores high. features: (N, M, D) -> (N, M).
    """
    ref = _l2_normalize(np.median(features, axis=0), axis=1)  # (M, D)
    feats = _l2_normalize(features, axis=2)  # (N, M, D)
    sim = feats @ ref.T  # (N, M, M)
    return 1.0 - sim.max(axis=2)


def upsample_bilinear(grid: np.ndarray, size: int) -> np.ndarray:
    """Resize (N, h, w) grids to (N, size, size), matching torch's
    ``F.interpolate(mode='bilinear', align_corners=False)``: pixel-centre
    alignment (``grid_mode=True``) with edge values repeated outside."""
    _, h, w = grid.shape
    return zoom(np.asarray(grid, dtype=float), (1, size / h, size / w), order=1, mode="nearest", grid_mode=True)


def fuse_harmonic(scores_per_scale: list[np.ndarray], side: int, eps: float = 1e-8) -> np.ndarray:
    """Harmonic mean across scales after upsampling to the base grid.

    The harmonic mean is pulled towards the smallest value, so a patch only
    scores high when every scale agrees it is unusual. Returns (N, side*side).
    """
    n = scores_per_scale[0].shape[0]
    grids = []
    for s in scores_per_scale:
        k = _grid_side(s.shape[1])
        g = s.reshape(n, k, k)
        grids.append(g if k == side else upsample_bilinear(g, side))
    stacked = np.stack(grids)
    fused = len(grids) / (1.0 / (stacked + eps)).sum(axis=0)
    return fused.reshape(n, side * side)


def to_timeseries(fused: np.ndarray, starts: list[int], window: int, length: int, quantile: float = 0.25) -> np.ndarray:
    """Map patch scores back to one score per hour.

    Each patch column covers ``window / side`` hours. Rows (the amplitude
    axis) are collapsed with a low quantile so an anomaly touching only part
    of the vertical range still counts. Overlapping windows are averaged.
    """
    n, n_patches = fused.shape
    side = _grid_side(n_patches)
    columns = np.quantile(fused.reshape(n, side, side), quantile, axis=1)  # (N, side)
    per_col = window / side
    total = np.zeros(length)
    count = np.zeros(length)
    for w, start in enumerate(starts):
        for c in range(side):
            a = start + int(c * per_col)
            b = min(start + int((c + 1) * per_col), length)
            total[a:b] += columns[w, c]
            count[a:b] += 1
    return total / np.maximum(count, 1)


def ewma(scores: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(scores).ewm(span=span, adjust=False).mean().to_numpy()


def threshold_intervals(scores: np.ndarray, k: float) -> list[Interval]:
    """Intervals where the score exceeds mean + k * std."""
    threshold = scores.mean() + k * scores.std()
    return from_mask(scores > threshold)
