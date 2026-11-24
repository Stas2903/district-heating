"""Helpers for inclusive ``[start, end]`` hour intervals and binary masks."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

Interval = list[int]  # [start, end], both inclusive


def merge(intervals: Iterable[Iterable[int]], gap: int = 1) -> list[Interval]:
    """Merge an interval into the previous one when it starts at most ``gap``
    hours after the previous end (so at most ``gap - 1`` hours lie between).

    ``[0, 5]`` and ``[7, 9]`` have one missing hour (6) between them; the
    second starts 2 hours after the first ends, so they merge when ``gap >= 2``.
    """
    ivs = sorted(([int(s), int(e)] for s, e in intervals), key=lambda iv: iv[0])
    if not ivs:
        return []
    out = [ivs[0][:]]
    for s, e in ivs[1:]:
        if s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def drop_short(intervals: Iterable[Iterable[int]], min_length: int) -> list[Interval]:
    """Keep intervals that span at least ``min_length`` hours."""
    return [[int(s), int(e)] for s, e in intervals if (e - s + 1) >= min_length]


def slice_bounds(length: int, slice_len: int, stride: int) -> list[tuple[int, int]]:
    """Overlapping ``[start, end)`` slices that always cover the series tail."""
    if slice_len <= 0 or stride <= 0:
        raise ValueError("slice_len and stride must be positive")
    if slice_len >= length:
        return [(0, length)]
    starts = list(range(0, length - slice_len + 1, stride))
    if starts[-1] + slice_len < length:
        starts.append(length - slice_len)
    return [(s, s + slice_len) for s in starts]


def to_mask(intervals: Iterable[Iterable[int]], length: int) -> np.ndarray:
    """Boolean mask with True on every hour covered by an interval (clipped)."""
    mask = np.zeros(length, dtype=bool)
    for s, e in intervals:
        s, e = max(0, int(s)), min(length - 1, int(e))
        if e >= s:
            mask[s : e + 1] = True
    return mask


def from_mask(mask: np.ndarray) -> list[Interval]:
    """Contiguous True runs of a mask as inclusive intervals."""
    m = np.asarray(mask, dtype=bool).astype(np.int8)
    if m.size == 0:
        return []
    edges = np.diff(np.concatenate([[0], m, [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return [[int(s), int(e)] for s, e in zip(starts, ends)]


def overlaps(a: Iterable[int], b: Iterable[int]) -> bool:
    """True if two inclusive intervals share at least one hour."""
    a0, a1 = a
    b0, b1 = b
    return a0 <= b1 and b0 <= a1
