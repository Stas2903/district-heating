"""Synthetic district-heating telemetry with a labelled fault schedule.

Everything in this module is generated from a fixed random seed. No real
measurements are used anywhere in this repository.

The series imitates one pumping station of a heating network at hourly
resolution:

* an outdoor-temperature driver with yearly and daily cycles plus slow
  weather noise;
* feed temperature set by a heating curve (colder outside -> hotter feed);
* return temperature, feed/return mass flow, and the derived channels
  ``temp_diff``, ``thermal_energy`` and ``mass_imbalance``;
* daily and yearly cycles in every channel, plus a weekend dip in the
  temperatures and flows.

On top of that a fixed schedule of faults is injected (spikes, drops, a
sensor swap, a mass-balance leak, a sensor drift and a three-week shutdown),
plus sensor dropouts (missing or zero readings) that the cleaning step is
expected to remove. The schedule is returned as a ground-truth table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 8760
# Two full years plus two weeks: after cleaning removes the dropout rows the
# series is still >= 2 * 8760 hours, so MSTL can keep the yearly period.
DEFAULT_HOURS = 2 * HOURS_PER_YEAR + 14 * 24
DEFAULT_SEED = 7
START = "2030-01-01 00:00"

COLUMNS = [
    "date",
    "outdoor_temp",
    "temp_feed",
    "temp_return",
    "temp_diff",
    "flow_feed",
    "flow_return",
    "thermal_energy",
    "mass_imbalance",
]


@dataclass(frozen=True)
class Fault:
    """One injected fault. ``start``/``end`` are inclusive raw hour indices."""

    kind: str
    start: int
    end: int
    channels: str
    description: str


FAULT_SCHEDULE: tuple[Fault, ...] = (
    Fault("spike", 1500, 1502, "temp_return", "return sensor reads +12 C for 3 h"),
    Fault("drop", 2600, 2611, "temp_feed,temp_return", "feed temperature drops 15 C for 12 h"),
    Fault("spike", 4100, 4102, "temp_return", "return sensor reads +12 C for 3 h"),
    Fault("sensor_swap", 5200, 5247, "temp_feed,temp_return", "feed and return sensors swapped for 48 h"),
    Fault("drop", 6900, 6923, "temp_feed,temp_return", "feed temperature drops 15 C for 24 h"),
    Fault("mass_imbalance", 8000, 8119, "flow_return", "return flow 8% low for 5 days (leak)"),
    Fault("spike", 9800, 9802, "temp_return", "return sensor reads +12 C for 3 h"),
    Fault("shutdown", 11760, 12263, "all", "three-week shutdown: flow near zero, temperatures sag"),
    Fault("drift", 13500, 13739, "temp_return", "return sensor drifts up to +5 C over 10 days"),
    Fault("drop", 15000, 15011, "temp_feed,temp_return", "feed temperature drops 15 C for 12 h"),
    Fault("spike", 16000, 16002, "temp_return", "return sensor reads +12 C for 3 h"),
)

# Sensor dropouts: a 12-hour gap plus scattered single hours (NaN) and a few
# zero readings. These rows are removed by cleaning and are not "faults" the
# detectors should find.
DROPOUT_BLOCK = (7500, 7511)
N_SCATTERED_NAN = 25
N_ZERO = 10


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """Stationary AR(1) noise: x[t] = phi * x[t-1] + N(0, sigma)."""
    eps = rng.normal(0.0, sigma, n)
    out = np.empty(n)
    out[0] = eps[0] / np.sqrt(1.0 - phi**2)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _daily(hour: np.ndarray, peak_hour: float) -> np.ndarray:
    return np.cos(2 * np.pi * (hour - peak_hour) / 24.0)


def _has_dropout_block(hours: int) -> bool:
    return DROPOUT_BLOCK[1] + 24 < hours


def _dropout_rows(rng: np.random.Generator, hours: int, faults: tuple[Fault, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Pick scattered NaN rows and zero rows at least a day away from every fault."""
    blocked = np.zeros(hours, dtype=bool)
    for f in faults:
        blocked[max(0, f.start - 24) : f.end + 25] = True
    if _has_dropout_block(hours):
        blocked[DROPOUT_BLOCK[0] : DROPOUT_BLOCK[1] + 1] = True
    blocked[:168] = True  # keep the first week intact
    candidates = np.flatnonzero(~blocked)
    picked = rng.choice(candidates, size=N_SCATTERED_NAN + N_ZERO, replace=False)
    return np.sort(picked[:N_SCATTERED_NAN]), np.sort(picked[N_SCATTERED_NAN:])


def generate(hours: int = DEFAULT_HOURS, seed: int = DEFAULT_SEED,
             faults: tuple[Fault, ...] = FAULT_SCHEDULE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate the synthetic series and its ground-truth table.

    Returns:
        (data, truth). ``data`` has the columns in :data:`COLUMNS`.
        ``truth`` has one row per injected fault or dropout with
        ``kind, start_index, end_index, start_time, end_time, channels,
        description``. Indices refer to rows of ``data`` (before cleaning).
        ``faults`` defaults to :data:`FAULT_SCHEDULE`; pass ``()`` for a
        series with no injected faults (dropouts are still added), or a
        shorter custom schedule together with a smaller ``hours``.
    """
    if faults and hours <= max(f.end for f in faults) + 24:
        raise ValueError(f"hours={hours} is too short for the fault schedule")
    if hours <= 2 * 168:
        raise ValueError(f"hours={hours} is too short; need more than two weeks")

    rng = np.random.default_rng(seed)
    date = pd.date_range(START, periods=hours, freq="h")
    t = np.arange(hours, dtype=float)
    hour = date.hour.to_numpy().astype(float)
    weekend = (date.day_of_week.to_numpy() >= 5).astype(float)
    yearly = np.cos(2 * np.pi * t / HOURS_PER_YEAR)  # +1 at new year (coldest)

    outdoor = -2.0 - 14.0 * yearly + 3.0 * _daily(hour, 15) + _ar1(rng, hours, 0.995, 0.35)

    heating_load = np.clip(8.0 - outdoor, 0.0, None)
    feed = (
        66.0
        + 1.3 * heating_load
        + 1.5 * _daily(hour, 7)
        - 1.0 * weekend
        + rng.normal(0.0, 0.4, hours)
    )
    ret = (
        38.0
        + 0.25 * (feed - 66.0)
        + 1.0 * _daily(hour, 9)
        - 0.5 * weekend
        + rng.normal(0.0, 0.3, hours)
    )
    flow_feed = (
        900.0
        + 75.0 * yearly
        + 40.0 * _daily(hour, 8)
        - 30.0 * weekend
        + 4.0 * (heating_load - heating_load.mean())  # colder -> more demand
        + _ar1(rng, hours, 0.97, 12.0)  # slow demand swings a forecaster can track
        + rng.normal(0.0, 6.0, hours)
    )
    flow_ret = flow_feed - 8.0 + rng.normal(0.0, 3.0, hours)

    for f in faults:
        s, e = f.start, f.end + 1
        n = e - s
        if f.kind == "spike":
            ret[s:e] += 12.0
        elif f.kind == "drop":
            feed[s:e] -= 15.0
            ret[s:e] -= 6.0
        elif f.kind == "sensor_swap":
            feed[s:e], ret[s:e] = ret[s:e].copy(), feed[s:e].copy()
        elif f.kind == "mass_imbalance":
            flow_ret[s:e] -= 0.08 * flow_feed[s:e]
        elif f.kind == "shutdown":
            sag = np.exp(-np.arange(n) / 12.0)  # temperatures sag over ~a day
            feed[s:e] = 30.0 + (feed[s] - 30.0) * sag + rng.normal(0.0, 0.3, n)
            ret[s:e] = 32.0 + (ret[s] - 32.0) * sag + rng.normal(0.0, 0.3, n)
            flow_feed[s:e] = 40.0 + rng.normal(0.0, 3.0, n)
            flow_ret[s:e] = flow_feed[s:e] - 0.5 + rng.normal(0.0, 1.0, n)
        elif f.kind == "drift":
            ret[s:e] += np.linspace(0.0, 5.0, n)
        else:  # pragma: no cover - schedule is a module constant
            raise ValueError(f"unknown fault kind {f.kind!r}")

    data = pd.DataFrame(
        {
            "date": date,
            "outdoor_temp": outdoor,
            "temp_feed": feed,
            "temp_return": ret,
            "flow_feed": flow_feed,
            "flow_return": flow_ret,
        }
    )

    nan_rows, zero_rows = _dropout_rows(rng, hours, faults)
    block = np.arange(DROPOUT_BLOCK[0], DROPOUT_BLOCK[1] + 1) if _has_dropout_block(hours) else np.array([], int)
    data.loc[np.concatenate([block, nan_rows]), "temp_return"] = np.nan
    data.loc[zero_rows, "temp_return"] = 0.0
    # Derived channels are computed from what the "meter" reported, dropouts included.
    data["temp_diff"] = data["temp_feed"] - data["temp_return"]
    data["thermal_energy"] = (
        data["flow_feed"] * data["temp_feed"] - data["flow_return"] * data["temp_return"]
    ) * 1e-3
    data["mass_imbalance"] = data["flow_feed"] - data["flow_return"]
    data = data[COLUMNS].round({c: 3 for c in COLUMNS if c != "date"})

    rows = [(f.kind, f.start, f.end, f.channels, f.description) for f in faults]
    if block.size:
        rows.append(("dropout", DROPOUT_BLOCK[0], DROPOUT_BLOCK[1], "temp_return", "12 h of missing return readings"))
    rows += [("dropout", int(i), int(i), "temp_return", "missing return reading") for i in nan_rows]
    rows += [("dropout", int(i), int(i), "temp_return", "return sensor reads exactly 0") for i in zero_rows]
    truth = pd.DataFrame(rows, columns=["kind", "start_index", "end_index", "channels", "description"])
    truth.insert(3, "start_time", date[truth["start_index"]].strftime("%Y-%m-%d %H:%M"))
    truth.insert(4, "end_time", date[truth["end_index"]].strftime("%Y-%m-%d %H:%M"))
    truth = truth.sort_values(["start_index", "kind"]).reset_index(drop=True)
    return data, truth


def write(data_path: str, truth_path: str, hours: int = DEFAULT_HOURS, seed: int = DEFAULT_SEED) -> None:
    """Generate and write both CSV files."""
    data, truth = generate(hours=hours, seed=seed)
    data.to_csv(data_path, index=False, date_format="%Y-%m-%d %H:%M")
    truth.to_csv(truth_path, index=False)
