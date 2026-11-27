import numpy as np
import pandas as pd
import pytest

from heatnet.forecast import backtest, direct, metrics
from heatnet.forecast.backtest import BacktestConfig, clean_target, rolling_backtest
from heatnet.forecast.features import calendar, design_matrix


def test_smape_exact():
    assert metrics.smape([100, 100], [110, 90]) == pytest.approx(100 * (20 / 210 + 20 / 190) / 2)
    assert metrics.smape([5.0], [5.0]) == 0.0


def test_mase_exact():
    y_train = np.tile([0.0, 2.0], 30)  # seasonal-naive (m=2) error 0; use m=1: |diff| = 2
    assert metrics.seasonal_naive_scale(y_train, m=1) == pytest.approx(2.0)
    assert metrics.mase([1.0, 1.0], [2.0, 0.0], y_train, m=1) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        metrics.seasonal_naive_scale([1.0, 2.0], m=24)


def _hourly(n, seed=0, noise=0.5):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = 100 + 10 * np.sin(2 * np.pi * t / 24) + 5 * np.sin(2 * np.pi * t / 168) + rng.normal(0, noise, n)
    return pd.DataFrame({"date": pd.date_range("2030-01-01", periods=n, freq="h"), "y": y, "x": rng.normal(0, 1, n)})


def test_design_matrix_uses_only_past_target_values():
    df = _hourly(400)
    target = np.arange(400, dtype=float)  # value == index, so lags are readable
    X = design_matrix(df[["x"]].to_numpy(), target, pd.DatetimeIndex(df["date"]), np.array([200]), step=5)
    assert X[0, 1] == 200 + 5 - 24 and X[0, 2] == 200 + 5 - 168
    assert max(X[0, 1], X[0, 2]) <= 200
    with pytest.raises(ValueError):
        design_matrix(df[["x"]].to_numpy(), target, pd.DatetimeIndex(df["date"]), np.array([200]), step=25)
    with pytest.raises(ValueError):
        design_matrix(df[["x"]].to_numpy(), target, pd.DatetimeIndex(df["date"]), np.array([100]), step=1)


def test_clean_target_replaces_spike_only():
    y = _hourly(24 * 7 * 52)["y"].to_numpy()  # one year, like a real training window
    y_spiked = y.copy()
    y_spiked[5000] += 80.0
    cleaned, n = clean_target(y_spiked)
    assert abs(cleaned[5000] - y[5000]) < 2.0  # the +80 spike is gone
    assert 1 <= n < 0.02 * len(y)  # Gaussian noise alone trips the 1.5 IQR fence for ~1% of points
    # everything else only moves by noise-sized amounts (noise sigma 0.5)
    assert np.abs(np.delete(cleaned - y_spiked, 5000)).max() < 2.5


def test_no_fold_trains_or_cleans_on_the_future(monkeypatch):
    df = _hourly(24 * 40)
    fits, cleans = [], []
    real_fit = direct.DirectForecaster.fit
    real_clean = backtest.clean_target

    def spy_fit(self, train, target_override=None):
        fits.append(train["date"].iloc[-1])
        return real_fit(self, train, target_override)

    def spy_clean(y, *a, **k):
        cleans.append(len(y))
        return real_clean(y, *a, **k)

    monkeypatch.setattr(direct.DirectForecaster, "fit", spy_fit)
    monkeypatch.setattr(backtest, "clean_target", spy_clean)
    cfg = BacktestConfig(n_folds=6, refit_every=2, train_hours=24 * 21, stl_period=24)
    res = rolling_backtest(df, "y", ["x"], cfg, params={"num_iterations": 20})
    origins = sorted(res.predictions["origin"].unique())
    assert len(fits) == 3 and cleans == [24 * 21] * 3
    for fold, trained_through in zip((0, 2, 4), fits):
        origin_time = df["date"].iloc[origins[fold]]
        assert trained_through == origin_time  # trained up to and including the origin, never after
    first_pred_time = res.predictions.groupby("origin")["time"].min()
    assert (first_pred_time.to_numpy() == df["date"].iloc[np.array(origins) + 1].to_numpy()).all()
    assert len(res.predictions) == 6 * 24


def test_backtest_beats_naive_on_seasonal_series():
    df = _hourly(24 * 60, noise=0.3)
    res = rolling_backtest(df, "y", ["x"], BacktestConfig(n_folds=7, refit_every=7, train_hours=24 * 42, stl_period=24))
    m = res.metrics
    # measured: model MASE 0.127, sMAPE 0.357%; 24 h naive MASE 0.99 (the weekly cycle defeats it)
    assert m["mase_model"] < 0.2 and m["mase_model"] < m["mase_naive_24h"] / 5
    assert m["smape_model"] < 0.6
    assert m["horizon_hours"] == 24 and m["folds"] == 7


def test_backtest_rejects_insufficient_history():
    with pytest.raises(ValueError, match="not enough history"):
        rolling_backtest(_hourly(500), "y", ["x"], BacktestConfig(n_folds=10, train_hours=400))


def test_predict_before_fit_fails():
    with pytest.raises(RuntimeError):
        direct.DirectForecaster("y", ["x"]).predict(_hourly(200))


def test_design_matrix_inputs_and_calendar_come_from_the_right_hours():
    df = _hourly(400)
    times = pd.DatetimeIndex(df["date"])
    X = design_matrix(df[["x"]].to_numpy(), df["y"].to_numpy(), times, np.array([200]), step=5)
    assert X[0, 0] == df["x"].iloc[200]  # input channels: the latest reading at the origin, never later
    assert np.allclose(X[0, 3:], calendar(times[[205]])[0])  # calendar of the predicted hour


def test_design_matrix_weekly_lag_boundary():
    df = _hourly(400)
    args = (df[["x"]].to_numpy(), df["y"].to_numpy(), pd.DatetimeIndex(df["date"]))
    assert design_matrix(*args, np.array([167]), step=1).shape == (1, 7)  # lag 168 reaches row 0
    with pytest.raises(ValueError):
        design_matrix(*args, np.array([166]), step=1)  # would wrap around to the last row


def test_predict_uses_the_last_row_of_history():
    rng = np.random.default_rng(5)
    n = 600
    x = rng.uniform(0, 1, n)
    y = np.r_[0.0, 10 * x[:-1]]  # y[t + 1] = 10 * x[t]: the next hour is set by the current input
    df = pd.DataFrame({"date": pd.date_range("2030-01-01", periods=n, freq="h"), "x": x, "y": y})
    model = direct.DirectForecaster("y", ["x"], horizon=1, params={"num_iterations": 100}).fit(df.iloc[:500])
    history = df.iloc[:520].copy()
    history.loc[518, "x"], history.loc[519, "x"] = 0.05, 0.95
    assert model.predict(history)[0] == pytest.approx(9.5, abs=1.0)


def test_naive_baselines_and_mase_scale_are_wired_exactly():
    df = _hourly(24 * 30)
    cfg = BacktestConfig(n_folds=2, refit_every=2, train_hours=24 * 14, stl_period=24)
    res = rolling_backtest(df, "y", ["x"], cfg, params={"num_iterations": 10})
    y = df["y"].to_numpy()
    p = res.predictions
    t = (p["origin"] + p["step"]).to_numpy()
    assert np.array_equal(p["actual"].to_numpy(), y[t])
    assert np.array_equal(p["naive_24h"].to_numpy(), y[t - 24])
    assert np.array_equal(p["naive_168h"].to_numpy(), y[t - 168])
    first_origin = int(p["origin"].min())
    scale = metrics.seasonal_naive_scale(y[: first_origin + 1], 24)  # history only, never the test period
    assert res.metrics["mase_model"] == pytest.approx(metrics.mae(p["actual"], p["model"]) / scale)
    assert res.metrics["train_hours"] == 24 * 14


@pytest.mark.parametrize("field", ["n_folds", "refit_every", "train_hours", "horizon"])
def test_backtest_config_rejects_non_positive_values(field):
    with pytest.raises(ValueError):
        BacktestConfig(**{field: 0})


def test_parallel_refits_give_identical_predictions():
    df = _hourly(24 * 40)
    cfg = BacktestConfig(n_folds=4, refit_every=2, train_hours=24 * 21, stl_period=24)
    serial = rolling_backtest(df, "y", ["x"], cfg, params={"num_iterations": 20}, workers=1)
    parallel = rolling_backtest(df, "y", ["x"], cfg, params={"num_iterations": 20}, workers=2)
    pd.testing.assert_frame_equal(serial.predictions, parallel.predictions)
    assert serial.refits == parallel.refits and len(serial.refits) == 2


def test_each_fold_is_forecast_by_the_latest_model_trained_up_to_its_origin(monkeypatch):
    # refit_every=2: folds 0-1 use the fold-0 model, 2-3 the fold-2 model, 4-5 the fold-4 model.
    # Reusing a later model for an earlier fold would forecast with a model that saw the future.
    df = _hourly(24 * 40)
    used = []
    real_predict = direct.DirectForecaster.predict

    def spy_predict(self, history):
        used.append((history["date"].iloc[-1], self.trained_through))
        return real_predict(self, history)

    monkeypatch.setattr(direct.DirectForecaster, "predict", spy_predict)
    cfg = BacktestConfig(n_folds=6, refit_every=2, train_hours=24 * 21, stl_period=24)
    res = rolling_backtest(df, "y", ["x"], cfg, params={"num_iterations": 5})
    origins = sorted(res.predictions["origin"].unique())
    origin_times = df["date"].iloc[origins].tolist()
    assert [u[0] for u in used] == origin_times  # one forecast per fold, from its own origin
    assert [u[1] for u in used] == [origin_times[f - f % 2] for f in range(6)]
    assert all(trained <= origin for origin, trained in used)


def test_fit_trains_on_the_target_override():
    df = _hourly(24 * 30)
    override = df["y"].to_numpy() * 0.5 + 40.0 * np.cos(2 * np.pi * np.arange(len(df)) / 168)
    params = {"num_iterations": 20}
    history = df.iloc[: 24 * 25]
    with_override = direct.DirectForecaster("y", ["x"], horizon=3, params=params).fit(df, override)
    on_the_series = direct.DirectForecaster("y", ["x"], horizon=3, params=params).fit(df.assign(y=override))
    raw = direct.DirectForecaster("y", ["x"], horizon=3, params=params).fit(df)
    # same labels and lag features as a model trained on the override series itself
    assert np.array_equal(with_override.predict(history), on_the_series.predict(history))
    assert np.abs(with_override.predict(history) - raw.predict(history)).min() > 1.0
    constant = direct.DirectForecaster("y", ["x"], horizon=2, params=params).fit(df, np.full(len(df), 50.0))
    assert np.allclose(constant.predict(history), 50.0)  # every label is 50, whatever the raw target says


def test_smape_with_negative_values_and_opposite_signs():
    assert metrics.smape([-100, -100], [-110, -90]) == pytest.approx(100 * (20 / 210 + 20 / 190) / 2)
    assert metrics.smape([10.0], [-10.0]) == pytest.approx(200.0)  # the maximum: opposite signs
    assert metrics.smape([-4.0, 6.0], [4.0, 6.0]) == pytest.approx(100.0)
