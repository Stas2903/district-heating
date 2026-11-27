import numpy as np
import pandas as pd
import pytest

from heatnet import pipeline
from heatnet.intervals import to_mask
from heatnet.pipeline import Stage1Config, derive_tier, run_stage1


class StubEncoder:
    """Not used: channel_intervals is replaced in these tests."""

    name = "stub"


def test_derive_tier_table():
    agreed = to_mask([[10, 20]], 100)
    phys = to_mask([[18, 25], [60, 70]], 100)
    assert derive_tier([10, 25], agreed, phys) == 1
    assert derive_tier([10, 17], agreed, phys) == 2
    assert derive_tier([60, 70], agreed, phys) == 3
    assert derive_tier([80, 90], agreed, phys) == 0


def test_config_validation():
    with pytest.raises(ValueError):
        Stage1Config(min_agreement=4)
    with pytest.raises(ValueError):
        Stage1Config(min_agreement=0)
    with pytest.raises(ValueError):
        Stage1Config(deseason="fft")


def _frame(n=300):
    df = pd.DataFrame({"date": pd.date_range("2030-01-01", periods=n, freq="h"),
                       "temp_return": 40.0, "temp_feed": 80.0, "temp_diff": 40.0,
                       "thermal_energy": 30.0, "mass_imbalance": 8.0 + np.tile([-1.0, 1.0], n // 2)})
    return df


def test_agreement_union_and_tiers(monkeypatch):
    per_channel = {
        "temp_return": [[10, 30], [100, 110]],
        "temp_feed": [[20, 40]],
        "temp_diff": [[25, 35], [200, 205]],
    }
    calls = iter(per_channel.values())
    monkeypatch.setattr(pipeline, "channel_intervals", lambda values, enc, cfg, times=None, deseasoned=None: (next(calls), {}))
    df = _frame()
    df.loc[150:160, "temp_diff"] = -5.0  # physics only
    df.loc[30:33, "temp_diff"] = -5.0  # physics overlapping the agreed block
    res = run_stage1(df, StubEncoder(), Stage1Config())
    # >= 2 of 3 channels: hours 20..35
    assert res.agreed == [[20, 35]]
    assert res.physics == [[30, 33], [150, 160]]
    assert res.final == [[20, 35], [150, 160]]
    assert res.tiers == [1, 3]
    assert res.tier_counts() == {1: 1, 2: 0, 3: 1}


def test_single_channel_hits_are_not_agreed(monkeypatch):
    calls = iter([[[10, 30]], [], []])
    monkeypatch.setattr(pipeline, "channel_intervals", lambda values, enc, cfg, times=None, deseasoned=None: (next(calls), {}))
    res = run_stage1(_frame(), StubEncoder(), Stage1Config(use_physics=False))
    assert res.agreed == [] and res.final == []


def test_missing_channel_raises():
    with pytest.raises(KeyError):
        run_stage1(_frame().drop(columns=["temp_feed"]), StubEncoder(), Stage1Config())


def test_channel_intervals_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        pipeline.channel_intervals(np.array([1.0, np.nan]), StubEncoder(), Stage1Config())


def test_channel_intervals_offsets_slices_to_global_indices(monkeypatch):
    seen = []

    def fake_detect(x, enc, cfg):
        seen.append(len(x))
        return [[5, 20]]  # local indices inside each slice

    monkeypatch.setattr(pipeline.vit, "detect", fake_detect)
    cfg = Stage1Config(deseason="linear", slice_hours=100, slice_stride=60, merge_gap=0, min_length=6)
    found, _ = pipeline.channel_intervals(np.arange(250, dtype=float), StubEncoder(), cfg)
    assert seen == [100, 100, 100, 100]  # slices (0,100), (60,160), (120,220) and the tail (150,250)
    assert found == [[5, 20], [65, 80], [125, 140], [155, 170]]


def test_derive_tier_counts_the_first_and_last_hour():
    n = 100
    only_last_agreed = to_mask([[30, 30]], n)
    only_first_physics = to_mask([[20, 20]], n)
    empty = to_mask([], n)
    assert derive_tier([20, 30], only_last_agreed, empty) == 2
    assert derive_tier([20, 30], empty, only_first_physics) == 3
    assert derive_tier([20, 30], only_last_agreed, only_first_physics) == 1


def test_slices_are_scaled_locally_and_merged_across_slices(monkeypatch):
    ranges = []

    def fake_detect(x, enc, cfg):
        ranges.append((float(x.min()), float(x.max())))
        return [[50, 95]]  # near the slice end, so neighbouring slices overlap

    monkeypatch.setattr(pipeline.vit, "detect", fake_detect)
    cfg = Stage1Config(deseason="linear", slice_hours=100, slice_stride=60, merge_gap=0, min_length=6)
    values = np.r_[np.zeros(125), np.full(125, 1000.0)] + np.arange(250) % 7
    found, _ = pipeline.channel_intervals(values, StubEncoder(), cfg)
    assert ranges == [(0.0, 1.0)] * 4  # every slice is scaled to [0, 1] on its own
    # global [50,95], [110,155], [170,215], [200,245]: the last two overlap and are merged
    assert found == [[50, 95], [110, 155], [170, 245]]


def test_stage1_passes_timestamps_so_gaps_are_deseasoned_on_an_hourly_grid(monkeypatch):
    seen = {}

    def spy(values, enc, cfg, times=None, deseasoned=None):
        seen.setdefault("times", times)
        return [], {}

    monkeypatch.setattr(pipeline, "channel_intervals", spy)
    df = _frame().drop(index=range(100, 112)).reset_index(drop=True)
    run_stage1(df, StubEncoder(), Stage1Config(use_physics=False))
    assert list(seen["times"]) == list(df["date"])


def test_parallel_deseasoning_gives_identical_results():
    rng = np.random.default_rng(9)
    n = 24 * 7 * 4
    t = np.arange(n)
    df = pd.DataFrame({"date": pd.date_range("2030-01-01", periods=n, freq="h")})
    for i, ch in enumerate(("a", "b", "c")):
        df[ch] = 10 * np.sin(2 * np.pi * t / 24 + i) + rng.normal(0, 0.3, n)
        df.loc[300:305, ch] += 8.0
    cfg = Stage1Config(channels=("a", "b", "c"), periods=(24, 168), slice_hours=None, use_physics=False,
                       vit=pipeline.vit.Vit4tsConfig(window=56, stride=14))
    from heatnet.vit4ts.encoders import PixelPatchEncoder
    serial = run_stage1(df, PixelPatchEncoder(), cfg, workers=1)
    parallel = run_stage1(df, PixelPatchEncoder(), cfg, workers=3)
    assert parallel.per_channel == serial.per_channel and parallel.final == serial.final
    assert parallel.variance_share == serial.variance_share


def test_stage1_uses_its_own_physics_config(monkeypatch):
    monkeypatch.setattr(pipeline, "channel_intervals", lambda values, enc, cfg, times=None, deseasoned=None: ([], {}))
    df = _frame()
    df.loc[150:151, "temp_diff"] = -5.0  # 2 h: shorter than the default 3 h minimum
    assert run_stage1(df, StubEncoder(), Stage1Config()).physics == []
    cfg = Stage1Config(physics=pipeline.physics.PhysicsConfig(min_interval=1))
    res = run_stage1(df, StubEncoder(), cfg)
    assert res.physics == [[150, 151]] and res.final == [[150, 151]] and res.tiers == [3]


def test_short_fragments_inside_a_slice_are_merged_before_the_length_filter(monkeypatch):
    monkeypatch.setattr(pipeline.vit, "detect", lambda x, enc, cfg: [[5, 8], [12, 15]])  # 4 h each
    cfg = Stage1Config(deseason="linear", slice_hours=None, merge_gap=48, min_length=6)
    found, _ = pipeline.channel_intervals(np.arange(250, dtype=float), StubEncoder(), cfg)
    assert found == [[5, 15]]  # merged to 11 h and kept, not dropped as two short pieces
