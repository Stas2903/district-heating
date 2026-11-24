"""Render sliding windows of a series as clean line-plot images."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DPI = 100
LINE_WIDTH = 0.8


def window_starts(length: int, window: int, stride: int) -> list[int]:
    """Start indices of full windows; a trailing partial window is not rendered."""
    if length < window:
        return []
    return list(range(0, length - window + 1, stride))


def render_windows(x: np.ndarray, window: int, stride: int, size: int | None = None) -> tuple[list[np.ndarray], list[int]]:
    """Render every window of ``x`` as a ``size x size`` RGB image.

    The plots carry no axes, ticks or labels: a frozen image encoder should
    see only the shape of the signal. All windows share the y-range of the
    whole input, so equal amplitudes look equal across windows.

    ``size`` defaults to the window length, i.e. one pixel column per hour.
    """
    x = np.asarray(x, dtype=float)
    size = size or window
    starts = window_starts(len(x), window, stride)
    if not starts:
        return [], []

    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    pad = (hi - lo) * 0.05 or 1.0
    inches = size / DPI
    fig, ax = plt.subplots(figsize=(inches, inches), dpi=DPI)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.axis("off")
    ax.set_xlim(0, window - 1)
    ax.set_ylim(lo - pad, hi + pad)
    (line,) = ax.plot(np.arange(window), x[:window], color="black", linewidth=LINE_WIDTH)

    images = []
    try:
        for s in starts:
            line.set_ydata(x[s : s + window])
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            images.append(rgba[:, :, :3].copy())
    finally:
        plt.close(fig)

    if images and images[0].shape[:2] != (size, size):
        from PIL import Image

        images = [np.asarray(Image.fromarray(im).resize((size, size), Image.LANCZOS)) for im in images]
    return images, starts
