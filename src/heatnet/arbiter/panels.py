"""Zoomed multi-panel images and factual grounding for one candidate interval."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from heatnet.physics import MAD_TO_SIGMA  # noqa: E402

PANEL_CHANNELS = ("temp_return", "temp_feed", "temp_diff")
MARGIN_FLOOR = 48  # hours of context per side, at least
MARGIN_CAP = 336  # and at most (14 days)


def context_window(interval: list[int], length: int, floor: int = MARGIN_FLOOR, cap: int = MARGIN_CAP) -> tuple[int, int]:
    """``[w_start, w_end]`` around an interval. The margin per side equals the
    interval width, clamped to ``[floor, cap]`` hours."""
    s, e = int(interval[0]), int(interval[1])
    margin = max(floor, min(cap, e - s + 1))
    return max(0, s - margin), min(length - 1, e + margin)


def interval_facts(df: pd.DataFrame, interval: list[int], physics_hours: int, channels=PANEL_CHANNELS,
                   floor: int = MARGIN_FLOOR, cap: int = MARGIN_CAP) -> dict:
    """Numbers about the interval and its surrounding context. No interpretation."""
    s, e = int(interval[0]), int(interval[1])
    w0, w1 = context_window(interval, len(df), floor, cap)
    facts = {"start": s, "end": e, "duration_hours": e - s + 1, "physics_hours": int(physics_hours), "channels": {}}
    for ch in channels:
        if ch not in df.columns:
            continue
        col = df[ch].to_numpy(dtype=float)
        inside = col[s : e + 1]
        ctx = np.concatenate([col[w0:s], col[e + 1 : w1 + 1]])
        inside, ctx = inside[~np.isnan(inside)], ctx[~np.isnan(ctx)]
        if inside.size == 0:
            continue
        entry = {"min": float(inside.min()), "max": float(inside.max()), "mean": float(inside.mean())}
        if ctx.size:
            med = float(np.median(ctx))
            entry["context_median"] = med
            entry["context_sigma"] = float(MAD_TO_SIGMA * np.median(np.abs(ctx - med)))
        facts["channels"][ch] = entry
    return facts


def grounding_text(facts: dict) -> str:
    """The factual block sent to the arbiter next to the image."""
    d = facts["duration_hours"]
    lines = [f"Interval: hours {facts['start']}-{facts['end']} (duration: {d} h / {d / 24:.1f} days)"]
    for ch, st in facts["channels"].items():
        lines.append(f"{ch:11s}: min {st['min']:.1f}, max {st['max']:.1f}, mean {st['mean']:.1f}")
    ph = facts["physics_hours"]
    lines.append(f"Physics violation in interval: YES ({ph} hours)" if ph > 0 else "Physics violation in interval: NO")
    return "\n".join(lines)


def render_panels(df: pd.DataFrame, interval: list[int], path: str, channels=PANEL_CHANNELS,
                  floor: int = MARGIN_FLOOR, cap: int = MARGIN_CAP) -> str:
    """Stacked panels (one per channel) with the candidate region shaded."""
    s, e = int(interval[0]), int(interval[1])
    w0, w1 = context_window(interval, len(df), floor, cap)
    x = np.arange(w0, w1 + 1)
    fig, axes = plt.subplots(len(channels), 1, figsize=(11, 2.6 * len(channels)), sharex=True, dpi=120)
    axes = np.atleast_1d(axes)
    for ax, ch in zip(axes, channels):
        ax.set_ylabel(ch, fontsize=10)
        if ch not in df.columns:
            ax.text(0.5, 0.5, f"channel '{ch}' missing", ha="center", va="center", transform=ax.transAxes)
            continue
        ax.plot(x, df[ch].to_numpy()[w0 : w1 + 1], color="steelblue", linewidth=0.8)
        ax.axvspan(s, e, alpha=0.2, color="orange")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("Hour index", fontsize=10)
    axes[0].set_title(f"Candidate interval [{s}, {e}] (duration {e - s + 1} h), window [{w0}, {w1}]", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path
