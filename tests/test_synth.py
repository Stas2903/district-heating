import numpy as np
import pandas as pd
import pytest

from heatnet import synth


@pytest.fixture(scope="module")
def generated():
    return synth.generate()


def test_same_seed_gives_identical_data(generated):
    data2, truth2 = synth.generate()
    pd.testing.assert_frame_equal(generated[0], data2)
    pd.testing.assert_frame_equal(generated[1], truth2)


def test_different_seed_changes_noise_but_not_schedule(generated):
    data_b, truth_b = synth.generate(seed=8)
    assert not np.allclose(generated[0]["temp_feed"], data_b["temp_feed"])
    faults_a = generated[1][generated[1]["kind"] != "dropout"]
    faults_b = truth_b[truth_b["kind"] != "dropout"]
    pd.testing.assert_frame_equal(faults_a.reset_index(drop=True), faults_b.reset_index(drop=True))


def test_shape_columns_and_hourly_dates(generated):
    data, _ = generated
    assert list(data.columns) == synth.COLUMNS
    assert len(data) == synth.DEFAULT_HOURS == 17856
    assert (data["date"].diff().dropna() == pd.Timedelta(hours=1)).all()


def test_truth_table_matches_schedule_and_dropouts(generated):
    data, truth = generated
    faults = truth[truth["kind"] != "dropout"]
    assert len(faults) == len(synth.FAULT_SCHEDULE) == 11
    assert sorted(faults["kind"].unique()) == ["drift", "drop", "mass_imbalance", "sensor_swap", "shutdown", "spike"]
    dropouts = truth[truth["kind"] == "dropout"]
    block = 1 + synth.DROPOUT_BLOCK[1] - synth.DROPOUT_BLOCK[0]
    missing = data["temp_return"].isna() | (data["temp_return"] == 0)
    assert missing.sum() == block + synth.N_SCATTERED_NAN + synth.N_ZERO == 47
    # every dropout row in the table is actually missing or zero in the data
    for _, row in dropouts.iterrows():
        assert missing.iloc[row["start_index"] : row["end_index"] + 1].all()
    # and no dropout falls inside a fault window
    for f in synth.FAULT_SCHEDULE:
        assert not missing.iloc[f.start : f.end + 1].any()


def test_faults_are_where_the_table_says(generated):
    data, _ = generated
    baseline, _ = _no_fault_copy()
    for f in synth.FAULT_SCHEDULE:
        seg = slice(f.start, f.end + 1)
        if f.kind == "spike":
            delta = (data["temp_return"].iloc[seg] - baseline["temp_return"].iloc[seg]).to_numpy()
            assert np.isfinite(delta).sum() == 3  # no dropout in either series at the spike
            assert np.allclose(delta, 12.0, atol=1e-3)
        if f.kind == "sensor_swap":
            assert (data["temp_diff"].iloc[seg] < 0).all()
            assert (data["thermal_energy"].iloc[seg] < 0).all()
        if f.kind == "mass_imbalance":
            assert data["mass_imbalance"].iloc[seg].mean() > 60
    # outside faults the return side is always cooler than the feed side
    in_fault = np.zeros(len(data), dtype=bool)
    for f in synth.FAULT_SCHEDULE:
        in_fault[f.start : f.end + 1] = True
    td = data["temp_diff"].to_numpy()
    ok = ~in_fault & ~np.isnan(td) & (data["temp_return"].to_numpy() != 0)
    assert (td[ok] > 5).all()


def _no_fault_copy():
    return synth.generate(faults=())


def test_daily_weekly_and_yearly_cycles_present():
    data, _ = synth.generate(faults=())
    flow = data["flow_feed"]
    by_hour = flow.groupby(data["date"].dt.hour).mean()
    assert 60 < by_hour.max() - by_hour.min() < 100  # daily cycle, amplitude 40
    weekend = data["date"].dt.day_of_week >= 5
    assert 20 < flow[~weekend].mean() - flow[weekend].mean() < 40  # weekend dip of 30
    feed = data["temp_feed"]
    january = feed[data["date"].dt.month == 1].mean()
    july = feed[data["date"].dt.month == 7].mean()
    assert january - july > 20  # yearly heating curve


def test_too_short_series_rejected():
    with pytest.raises(ValueError, match="too short"):
        synth.generate(hours=1000)


def test_custom_short_schedule_keeps_dropouts_away_from_faults():
    faults = (synth.Fault("spike", 400, 402, "temp_return", "test"),)
    data, truth = synth.generate(hours=24 * 7 * 6, faults=faults)
    assert len(data) == 1008
    drop = truth[truth["kind"] == "dropout"]
    assert len(drop) == synth.N_SCATTERED_NAN + synth.N_ZERO  # the 12 h block does not fit in a short series
    assert ((drop["end_index"] < 400 - 24) | (drop["start_index"] > 402 + 24)).all()
    with pytest.raises(ValueError, match="too short"):
        synth.generate(hours=420, faults=faults)
