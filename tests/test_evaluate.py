import numpy as np
import pandas as pd

from heatnet import evaluate


def _truth(rows):
    return pd.DataFrame(rows, columns=["kind", "start_time", "end_time"])


def test_truth_maps_onto_cleaned_rows_by_timestamp():
    dates = pd.Series(pd.date_range("2030-01-01", periods=10, freq="h"))
    clean = dates.drop(index=[4, 5]).reset_index(drop=True)  # rows for 04:00 and 05:00 removed
    truth = _truth([
        ("spike", "2030-01-01 02:00", "2030-01-01 03:00"),
        ("drop", "2030-01-01 03:00", "2030-01-01 05:00"),  # ends on a removed row
        ("drift", "2030-01-01 04:00", "2030-01-01 05:00"),  # every row removed
        ("dropout", "2030-01-01 04:00", "2030-01-01 04:00"),  # not a detectable kind
    ])
    ev = evaluate.truth_to_clean_index(truth, clean)
    assert ev["kind"].tolist() == ["spike", "drop"]
    assert ev[["start", "end"]].to_numpy().tolist() == [[2, 3], [3, 3]]


def test_event_recall_and_interval_precision():
    events = [[0, 5], [10, 12], [20, 30]]
    detected = [[5, 6], [40, 41]]
    assert evaluate.event_recall(events, detected) == (1, 3)  # one overlap is enough
    assert evaluate.interval_precision(detected, events) == (1, 2)
    assert evaluate.event_recall([[0, 5]], [[0, 1], [50, 60]]) == (1, 1)  # any detection, not all
    assert evaluate.event_recall([], detected) == (0, 0)


def test_detection_report_per_kind_and_ablation():
    dates = pd.Series(pd.date_range("2030-01-07", periods=24 * 14, freq="h"))
    df = pd.DataFrame({"date": dates, "v": 50.0})
    events = evaluate.truth_to_clean_index(_truth([
        ("spike", "2030-01-08 00:00", "2030-01-08 02:00"),
        ("spike", "2030-01-09 00:00", "2030-01-09 02:00"),
        ("shutdown", "2030-01-12 00:00", "2030-01-14 00:00"),
    ]), dates)
    found = [[24, 26], [130, 140]]  # first spike, and the shutdown
    rep = evaluate.detection_report(events, found)
    assert rep == {"recall": [2, 3], "precision": [2, 2], "per_kind": {"spike": [1, 2], "shutdown": [1, 1]}}
    rows = evaluate.ablation(df, events, ("v",), [("a", found), ("b", [])])
    assert [(r["name"], r["intervals"], r["recall"]) for r in rows] == [("a", 2, [2, 3]), ("b", 0, [0, 3])]
    assert rows[0]["pseudo_recall"] == [0, 0]  # a constant channel has no pseudo-label events


def test_ablation_scores_recall_against_real_pseudo_label_events():
    rng = np.random.default_rng(1)
    v = 50 + rng.normal(0, 0.5, 24 * 14)
    v[100] += 30.0
    v[250] -= 30.0
    df = pd.DataFrame({"date": pd.date_range("2030-01-07", periods=len(v), freq="h"), "v": v})
    assert evaluate.pseudo_label_events(df, ("v",)) == [[100, 100], [250, 250]]
    empty = evaluate.truth_to_clean_index(_truth([]), df["date"])
    rows = evaluate.ablation(df, empty, ("v",), [("one", [[95, 105]]), ("both", [[90, 110], [249, 251]]), ("none", [])])
    assert [r["pseudo_recall"] for r in rows] == [[1, 2], [2, 2], [0, 2]]
