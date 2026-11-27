"""README figures, regenerated from the synthetic run only."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

LABEL_COLORS = {
    "tier_1": "#b2182b",
    "tier_1.5": "#ef8a62",
    "tier_2": "#2166ac",
    "tier_3": "#67a9cf",
    "review": "#999999",
}


def overview(df: pd.DataFrame, events: pd.DataFrame, final: list[list[int]], final_labels: list[str], path: str) -> str:
    """Two temperature channels with injected faults and detections by tier."""
    fig, axes = plt.subplots(3, 1, figsize=(13, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.2]})
    x = range(len(df))
    for ax, ch in zip(axes[:2], ("temp_feed", "temp_return")):
        ax.plot(x, df[ch], color="#333333", linewidth=0.35)
        for _, ev in events.iterrows():
            ax.axvspan(ev["start"], ev["end"] + 1, color="#d73027", alpha=0.18, linewidth=0)
        ax.set_ylabel(f"{ch} (°C)", fontsize=9)
        ax.grid(alpha=0.25)
    axes[0].set_title("Synthetic series: injected faults (red bands) and detected intervals by final tier", fontsize=11)
    ax = axes[2]
    for (s, e), lab in zip(final, final_labels):
        ax.axvspan(s, e + 1, color=LABEL_COLORS.get(lab, "black"), linewidth=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in LABEL_COLORS.values()]
    ax.legend(handles, list(LABEL_COLORS), ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.45), frameon=False)
    ax.set_yticks([])
    ax.set_xlabel("hour index (cleaned series)", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def forecast_week(pred: pd.DataFrame, path: str, hours: int = 168) -> str:
    """Actual vs direct LightGBM vs seasonal-naive over the last week of the backtest."""
    tail = pred.tail(hours)
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(tail["time"], tail["actual"], color="#333333", linewidth=1.2, label="actual")
    ax.plot(tail["time"], tail["model"], color="#2166ac", linewidth=1.1, label="direct LightGBM (1-24 h ahead of each daily origin)")
    ax.plot(tail["time"], tail["naive_24h"], color="#ef8a62", linewidth=0.9, linestyle="--", label="seasonal naive (same hour yesterday)")
    ax.set_ylabel("return flow (t/h)", fontsize=9)
    ax.set_title("Rolling backtest, last week (synthetic data)", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


ACTION_TEXT = {"demoted": "sent to review", "promoted": "promoted to tier 1.5", "unchanged": "unchanged"}


def choose_panel(records: list[dict]) -> dict | None:
    """The arbiter record shown in the README.

    Preference: a tier-2 interval the arbiter sent to review (in the mock run a
    single-sensor spike), then a promoted tier-3 interval, then the first record.
    """
    for wanted in ((2, "demoted"), (3, "promoted")):
        found = next((r for r in records if (r["original_tier"], r["action"]) == wanted), None)
        if found is not None:
            return found
    return records[0] if records else None


def copy_panel(records: list[dict], path: str) -> str | None:
    """Save the chosen arbiter input panel with a title that marks it as synthetic.

    The arbiter's own input image is left as it is; the title is added only to
    this copy.
    """
    chosen = choose_panel(records)
    if chosen is None:
        return None
    image = plt.imread(chosen["image"])
    height, width = image.shape[:2]
    dpi, title_inches = 110, 0.45
    fig = plt.figure(figsize=(width / dpi, height / dpi + title_inches), dpi=dpi)
    ax = fig.add_axes((0.0, 0.0, 1.0, height / (height + title_inches * dpi)))
    ax.imshow(image)
    ax.axis("off")
    s, e = chosen["interval"]
    fig.suptitle(f"Synthetic data: arbiter input for tier-{chosen['original_tier']} interval [{s}, {e}], "
                 f"{ACTION_TEXT.get(chosen['action'], chosen['action'])}", fontsize=11, y=0.995, va="top")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
