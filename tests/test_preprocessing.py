import numpy as np
import pandas as pd
import pytest

from heatnet import cleaning, deseason, labels


def _frame(values, start="2030-01-05"):
    return pd.DataFrame({"date": pd.date_range(start, periods=len(values), freq="h"), "temp_return": values,
                         "temp_diff": -np.arange(len(values), dtype=float)})


def test_clean_drops_exactly_nan_and_zero_rows_and_keeps_negatives():
    df = _frame([40.0, np.nan, 41.0, 0.0, -3.0, 42.0])
    out = cleaning.clean(df)
    assert out["temp_return"].tolist() == [40.0, 41.0, -3.0, 42.0]
    assert out.index.tolist() == [0, 1, 2, 3]
    assert out["temp_diff"].tolist() == [0.0, -2.0, -4.0, -5.0]  # rows kept with their own values


def test_clean_sorts_by_date():
    df = _frame([1.0, 2.0, 3.0]).iloc[::-1]
    assert cleaning.clean(df)["temp_return"].tolist() == [1.0, 2.0, 3.0]


def test_clean_missing_key_column():
    with pytest.raises(KeyError):
        cleaning.clean(pd.DataFrame({"date": [], "x": []}))


def test_linear_detrend_removes_exact_line():
    t = np.arange(100, dtype=float)
    assert np.allclose(deseason.linear_detrend(3.0 * t - 7.0), 0.0, atol=1e-9)


def test_min_max_range_and_constant_series():
    assert deseason.min_max(np.array([2.0, 4.0, 6.0])).tolist() == [0.0, 0.5, 1.0]
    assert deseason.min_max(np.full(5, 3.3)).tolist() == [0.0] * 5


def test_mstl_removes_daily_and_weekly_sines_but_keeps_a_spike():
    t = np.arange(24 * 7 * 6, dtype=float)
    x = 5 * np.sin(2 * np.pi * t / 24) + 3 * np.sin(2 * np.pi * t / 168)
    x[500:503] += 10.0
    out = deseason.mstl_residual(x, periods=(24, 168))
    assert out.periods_used == (24, 168) and out.method == "mstl"
    quiet = np.r_[0:450, 560:len(x)]
    # robust fitting: no "ghost" of the spike at the same hour of other weeks
    assert np.abs(out.residual[quiet]).max() < 0.2
    assert out.residual[500:503].min() > 9.0
    assert out.variance_share["seasonal"] > 0.9


def test_harmonic_fit_recovers_the_periodic_part_exactly():
    t = np.arange(2 * 8760, dtype=float)
    periodic = (3 * np.sin(2 * np.pi * t / 8760) + 1.5 * np.cos(4 * np.pi * t / 8760)
                + 0.8 * np.sin(6 * np.pi * t / 8760))
    x = periodic + 0.01 * t + 5.0  # trend and level must not leak into the fit
    assert np.allclose(deseason.harmonic_fit(x, 8760), periodic, atol=1e-6)


def test_yearly_cycle_goes_to_the_seasonal_part_and_faults_stay_in_the_residual():
    rng = np.random.default_rng(0)
    t = np.arange(2 * 8760, dtype=float)
    x = 20 * np.cos(2 * np.pi * t / 8760) + 2 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.2, len(t))
    x[3000:3010] += 8.0  # a fault that occurs in one year only
    out = deseason.mstl_residual(x, periods=(24, 8760))  # weekly omitted to keep the test fast
    assert out.periods_used == (24, 8760)
    # the yearly cycle is removed as seasonality, not left for the trend smoother
    assert out.variance_share["seasonal"] > 0.95 and out.variance_share["trend"] < 0.02
    # with an STL yearly smoother this fault would be absorbed into the season
    assert out.residual[3000:3010].mean() > 7.0
    # and there is no mirrored "ghost" one year later
    assert abs(out.residual[3000 + 8760 : 3010 + 8760].mean()) < 1.0


def test_gap_in_rows_is_deseasoned_on_an_hourly_grid():
    rng = np.random.default_rng(4)
    times = pd.date_range("2030-01-01", periods=24 * 7 * 6, freq="h")
    x = 10 * np.sin(2 * np.pi * np.arange(len(times)) / 24) + rng.normal(0, 0.1, len(times))
    keep = np.ones(len(times), dtype=bool)
    keep[500:512] = False  # 12 missing hours, like a sensor dropout removed by cleaning
    xs, ts = x[keep], times[keep]
    gridded = deseason.mstl_residual_hourly(xs, ts, periods=(24, 168)).residual
    by_row = deseason.mstl_residual(xs, periods=(24, 168)).residual
    after_gap = slice(500, 560)
    assert len(gridded) == keep.sum()
    assert np.abs(gridded[after_gap]).max() < 1.0  # nothing left to detect after the gap
    assert np.abs(by_row[after_gap]).max() > 5.0  # treating rows as hours shifts the daily phase


def test_hourly_grid_rejects_unordered_or_off_hour_times():
    times = pd.date_range("2030-01-01", periods=400, freq="h")
    with pytest.raises(ValueError):
        deseason.mstl_residual_hourly(np.zeros(400), times[::-1], periods=(24,))
    with pytest.raises(ValueError):
        off_hour = times.to_series().reset_index(drop=True)
        off_hour[5] += pd.Timedelta(minutes=30)
        deseason.mstl_residual_hourly(np.zeros(400), off_hour, periods=(24,))


def test_periods_longer_than_half_the_series_are_dropped_or_linear_fallback():
    x = np.sin(2 * np.pi * np.arange(100) / 24)
    assert deseason.mstl_residual(x, periods=(24, 168)).periods_used == (24,)
    fallback = deseason.mstl_residual(np.arange(30, dtype=float), periods=(24,))
    assert fallback.method == "linear" and np.allclose(fallback.residual, 0.0, atol=1e-9)


def _weekly_frame(values):
    return pd.DataFrame({"date": pd.date_range("2030-01-07", periods=len(values), freq="h"), "v": values})


def test_rate_of_change_flags_both_ends_of_a_jump():
    v = np.tile([10.0, 10.2, 10.1, 9.9], 42)[:168].copy()
    v[100] = 30.0
    flags = labels.rate_of_change(_weekly_frame(v), "v", multiplier=5.0)
    assert np.flatnonzero(flags).tolist() == [99, 100, 101]


def test_pseudo_labels_need_two_of_three_votes():
    rng = np.random.default_rng(1)
    v = 50 + rng.normal(0, 0.5, 168 * 2)
    v[200] = 80.0  # z, IQR and rate of change all fire
    df = _weekly_frame(v)
    lab = labels.pseudo_labels(df, "v")
    assert lab[200]
    single = labels.LabelConfig(min_votes=3)
    assert labels.pseudo_labels(df, "v", single)[200]
    # a point that only the rate-of-change detector flags (the neighbour) is not labelled
    assert labels.rate_of_change(df, "v", 5.0)[199] and not lab[199]


def _one_week(values):
    # 2030-01-07 is a Monday, so 168 hours are exactly one ISO week
    return pd.DataFrame({"date": pd.date_range("2030-01-07", periods=168, freq="h"), "v": values})


def test_weekly_zscore_threshold_boundary():
    v = np.tile([49.0, 51.0], 84)
    v[100] = 56.0
    z = (56.0 - v.mean()) / v.std(ddof=1)  # pandas uses the sample std
    df = _one_week(v)
    assert labels.weekly_zscore(df, "v", threshold=z - 0.01)[100]
    assert not labels.weekly_zscore(df, "v", threshold=z + 0.01)[100]
    assert labels.weekly_zscore(df, "v", threshold=z - 0.01).sum() == 1


def test_weekly_iqr_fence_boundary():
    v = np.tile([49.0, 51.0], 84)
    v[100] = 56.0
    q1, q3 = np.quantile(v, [0.25, 0.75])  # same linear interpolation as pandas
    k = (56.0 - q3) / (q3 - q1)  # the multiplier at which 56 sits exactly on the upper fence
    df = _one_week(v)
    assert labels.weekly_iqr(df, "v", k - 0.01)[100]
    assert not labels.weekly_iqr(df, "v", k + 0.01)[100]


def test_weekly_zscore_flags_low_outliers_too():
    v = np.tile([49.0, 51.0], 84)
    v[100] = 44.0
    z = abs(44.0 - v.mean()) / v.std(ddof=1)
    df = _one_week(v)
    assert np.flatnonzero(labels.weekly_zscore(df, "v", threshold=z - 0.01)).tolist() == [100]
    assert not labels.weekly_zscore(df, "v", threshold=z + 0.01).any()


def test_weekly_iqr_lower_fence_boundary():
    v = np.tile([49.0, 51.0], 84)
    v[100] = 44.0
    q1, q3 = np.quantile(v, [0.25, 0.75])  # 49 and 51
    k = (q1 - 44.0) / (q3 - q1)  # 2.5: 44 sits exactly on the lower fence
    df = _one_week(v)
    assert np.flatnonzero(labels.weekly_iqr(df, "v", k - 0.01)).tolist() == [100]
    assert not labels.weekly_iqr(df, "v", k + 0.01).any()
