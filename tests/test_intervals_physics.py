import numpy as np
import pandas as pd
import pytest

from heatnet import intervals as iv
from heatnet import physics


def test_merge_gap_boundary():
    # an interval merges when it starts at most `gap` hours after the previous end
    assert iv.merge([[0, 10], [58, 60]], gap=48) == [[0, 60]]
    assert iv.merge([[0, 10], [59, 60]], gap=48) == [[0, 10], [59, 60]]


def test_merge_sorts_overlaps_and_does_not_mutate_input():
    data = [[20, 25], [0, 5], [3, 8]]
    assert iv.merge(data, gap=1) == [[0, 8], [20, 25]]
    assert data == [[20, 25], [0, 5], [3, 8]]
    assert iv.merge([], gap=48) == []
    assert iv.merge([[5, 9], [0, 20]], gap=0) == [[0, 20]]  # containment


def test_drop_short_boundary():
    assert iv.drop_short([[0, 5], [10, 14]], 6) == [[0, 5]]  # 6 h kept, 5 h dropped


def test_slice_bounds_cover_tail_without_overrun():
    assert iv.slice_bounds(10, 4, 3) == [(0, 4), (3, 7), (6, 10)]
    assert iv.slice_bounds(11, 4, 3) == [(0, 4), (3, 7), (6, 10), (7, 11)]
    assert iv.slice_bounds(5, 10, 3) == [(0, 5)]
    with pytest.raises(ValueError):
        iv.slice_bounds(10, 0, 3)


def test_mask_round_trip_and_clipping():
    ivs = [[0, 0], [3, 5], [9, 9]]
    mask = iv.to_mask(ivs, 10)
    assert mask.tolist() == [1, 0, 0, 1, 1, 1, 0, 0, 0, 1]
    assert iv.from_mask(mask) == ivs
    assert iv.to_mask([[-5, 1], [8, 50]], 10).tolist() == [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]
    assert iv.from_mask(np.zeros(0)) == []


def test_overlaps_inclusive():
    assert iv.overlaps([0, 5], [5, 9])
    assert not iv.overlaps([0, 5], [6, 9])


def _phys_frame(n=200, **cols):
    base = {"temp_diff": np.full(n, 30.0), "thermal_energy": np.full(n, 40.0),
            "mass_imbalance": 8.0 + np.tile([-1.0, 1.0], n // 2)}
    base.update(cols)
    return pd.DataFrame(base)


def test_temp_diff_threshold_is_strict():
    td = np.full(200, 30.0)
    td[10:13] = -1.0  # exactly at tolerance: allowed
    td[50:53] = -1.01
    assert physics.detect(_phys_frame(temp_diff=td)) == [[50, 52]]


def test_energy_threshold_and_min_interval():
    te = np.full(200, 40.0)
    te[20:22] = -0.2  # only 2 h: dropped
    te[80:83] = -0.2  # 3 h: kept
    te[120:125] = -0.1  # exactly at tolerance: allowed
    assert physics.detect(_phys_frame(thermal_energy=te)) == [[80, 82]]


def test_mass_imbalance_robust_threshold():
    mb = 8.0 + np.tile([-1.0, 1.0], 100)
    # After overwriting 8 points with high values: 96 sevens, 96 nines, 8 highs,
    # so the median is 9, the MAD is 2 and the threshold is 4 * 1.4826 * 2 = 11.8608.
    mb[30:34] = 9.0 + 11.85
    mb[60:64] = 9.0 + 11.87
    assert physics.detect(_phys_frame(mass_imbalance=mb)) == [[60, 63]]


def test_missing_columns_and_nans_are_skipped():
    df = pd.DataFrame({"temp_diff": [np.nan] * 5 + [-5.0] * 5})
    assert physics.detect(df) == [[5, 9]]
    assert physics.detect(pd.DataFrame({"other": [1.0, 2.0]})) == []


@pytest.mark.parametrize("stride", [0, -1])
def test_slice_bounds_rejects_non_positive_stride(stride):
    with pytest.raises(ValueError):
        iv.slice_bounds(10, 4, stride)


def test_mass_imbalance_flags_a_negative_deviation():
    mb = 8.0 + np.tile([-1.0, 1.0], 100)
    # Overwriting 8 points with low values leaves 96 sevens, 96 nines and 8 lows,
    # so the median is 7, the MAD is 2 and the threshold is again 11.8608 (now below 7).
    mb[30:34] = 7.0 - 11.85
    mb[60:64] = 7.0 - 11.87
    assert physics.detect(_phys_frame(mass_imbalance=mb)) == [[60, 63]]
