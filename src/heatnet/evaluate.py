"""Evaluation against the synthetic ground truth.

On real data there is no ground truth, so the project measured recall
against statistical pseudo-labels and validated the arbiter by consistency.
On synthetic data the injected faults are known exactly, so this module can
also report true event recall and precision.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from heatnet import labels
from heatnet.intervals import Interval, from_mask, overlaps

DETECTABLE = ("spike", "drop", "sensor_swap", "mass_imbalance", "shutdown", "drift")


def truth_to_clean_index(truth: pd.DataFrame, clean_dates: pd.Series) -> pd.DataFrame:
    """Map ground-truth events (by timestamp) onto rows of the cleaned frame.

    Dropout rows no longer exist after cleaning, so dropouts are excluded.
    """
    dates = pd.DatetimeIndex(clean_dates)
    events = truth[truth["kind"].isin(DETECTABLE)].copy()
    events["start"] = dates.searchsorted(pd.to_datetime(events["start_time"]), side="left")
    events["end"] = dates.searchsorted(pd.to_datetime(events["end_time"]), side="right") - 1
    # An event whose rows were all removed by cleaning has start > end; it can
    # no longer be detected, and overlaps() would misjudge an inverted interval.
    return events[events["start"] <= events["end"]].reset_index(drop=True)


def event_recall(events: list[Interval], detected: list[Interval]) -> tuple[int, int]:
    hit = sum(1 for ev in events if any(overlaps(ev, d) for d in detected))
    return hit, len(events)


def interval_precision(detected: list[Interval], events: list[Interval]) -> tuple[int, int]:
    """Share of detected intervals that overlap at least one true event."""
    good = sum(1 for d in detected if any(overlaps(d, ev) for ev in events))
    return good, len(detected)


def detection_report(events: pd.DataFrame, detected: list[Interval]) -> dict:
    ivs = events[["start", "end"]].to_numpy().tolist()
    hit, total = event_recall(ivs, detected)
    good, n_det = interval_precision(detected, ivs)
    per_kind = {}
    for kind in DETECTABLE:
        sub = events[events["kind"] == kind][["start", "end"]].to_numpy().tolist()
        if sub:
            per_kind[kind] = list(event_recall(sub, detected))
    return {"recall": [hit, total], "precision": [good, n_det], "per_kind": per_kind}


def pseudo_label_events(df: pd.DataFrame, channels: tuple[str, ...]) -> list[Interval]:
    """Contiguous runs of the statistical pseudo-labels, OR-ed over channels."""
    mask = np.zeros(len(df), dtype=bool)
    for ch in channels:
        mask |= labels.pseudo_labels(df, ch)
    return from_mask(mask)


def ablation(df: pd.DataFrame, events: pd.DataFrame, channels: tuple[str, ...],
             detectors: list[tuple[str, list[Interval]]]) -> list[dict]:
    """Score several detectors' intervals against the truth and the pseudo-labels."""
    pseudo = pseudo_label_events(df, channels)
    rows = []
    for name, found in detectors:
        rep = detection_report(events, found)
        rows.append({"name": name, "intervals": len(found), "recall": rep["recall"], "precision": rep["precision"],
                     "pseudo_recall": list(event_recall(pseudo, found))})
    return rows
