import json
import sys
from pathlib import Path

import numpy as np
import pytest

from heatnet import cli, synth
from heatnet.pipeline import Stage1Config, Stage1Result


def _results(**over):
    r = {
        "encoder": "pixel-patch (offline stand-in)",
        "arbiter": "mock (rule-based, offline)",
        "rows_raw": 100, "rows_clean": 98, "n_events": 2, "runtime_seconds": 12.4,
        "ablation": [{"name": "Full", "intervals": 3, "recall": [1, 2], "precision": [2, 3], "pseudo_recall": [0, 0]}],
        "per_kind": {"spike": [1, 2]},
        "stage2": {"arbitrated": 2, "promoted": 1, "demoted": 0, "unchanged": 1, "tier_1_untouched": 1,
                   "fallback_verdicts": 0, "final_labels": {"tier_1": 1, "tier_1.5": 1, "tier_2": 1}},
        "consistency": {"n_tier2": 1, "n_tier3": 1, "coherent_yes": {"tier2": 1, "tier3": 0},
                        "artifact_yes": {"tier2": 0, "tier3": 1}, "coherence_lift_t2_over_t3": None,
                        "stability": {"n": 2, "same_coherent": 2, "same_confidence": 1, "fallbacks": 0}},
        "forecast": {"folds": 3, "horizon_hours": 24, "refit_every_folds": 1, "train_hours": 24 * 14,
                     "smape_model": 2.5, "smape_naive_24h": 4.0, "smape_naive_168h": 5.0,
                     "mase_model": 0.6, "mase_naive_24h": 0.9, "mase_naive_168h": 1.1},
        "variance_share": {"trend": 0.1, "seasonal": 0.7, "residual": 0.2},
    }
    r.update(over)
    return r


def test_render_markdown_exact_lines():
    md = cli.render_markdown(_results())
    lines = md.splitlines()
    assert "| Full | 3 | 1/2 (50%) | 2/3 (67%) | n/a |" in lines
    assert "| spike | 1/2 (50%) |" in lines
    assert "Fallback verdicts (failed or unparseable calls, counted as \"unclear\"): 0 of 2." in lines
    assert "Coherence lift (tier 2 over tier 3): undefined (no tier-3 interval was judged coherent)." in lines
    assert "Stability rerun of the first 2: coherence identical 2/2, confidence identical 1/2, fallbacks 0/2." in lines
    assert cli.MOCK_NOTE in lines
    assert "14 h ahead" not in md and "## Forecasting: 24 h ahead return flow, rolling-origin backtest" in lines
    assert "3 folds, refit every 1 folds on a fixed 14-day window; outlier cleaning fitted inside each training window." in lines
    assert "| Direct LightGBM | 2.50% | 0.600 |" in lines
    assert "| 10.0% | 70.0% | 20.0% |" in lines
    assert not any(line.startswith("> Warning") for line in lines)


def test_render_markdown_warns_about_fallbacks_and_prints_lift():
    r = _results(arbiter="gemini (some-model)")
    r["stage2"]["fallback_verdicts"] = 2
    r["consistency"]["coherence_lift_t2_over_t3"] = 1.6875
    lines = cli.render_markdown(r).splitlines()
    assert any(line.startswith("> Warning: some arbiter calls failed.") for line in lines)
    assert not any("rerun calls failed" in line for line in lines)
    r["consistency"]["stability"]["fallbacks"] = 1
    assert "> Warning: some rerun calls failed, so the stability figures above overstate agreement." in         cli.render_markdown(r).splitlines()
    assert "Coherence lift (tier 2 over tier 3): 1.69x." in lines
    assert cli.MOCK_NOTE not in lines


# measured on the small series of the end-to-end test below (pixel stand-in encoder): the sensor
# swap dominates every channel, so all four detectors return the same single interval there
ABLATION_ROWS = [
    {"name": "Paper-style baseline (linear detrend, 224 h windows, 1 channel)", "intervals": 1, "recall": [1, 2],
     "precision": [1, 1], "pseudo_recall": [4, 5]},
    {"name": "Visual only, 2-of-3 channel agreement", "intervals": 1, "recall": [1, 2], "precision": [1, 1],
     "pseudo_recall": [4, 5]},
    {"name": "Physics checks only", "intervals": 1, "recall": [1, 2], "precision": [1, 1], "pseudo_recall": [4, 5]},
    {"name": "Full Stage 1 (agreement OR physics)", "intervals": 1, "recall": [1, 2], "precision": [1, 1],
     "pseudo_recall": [4, 5]},
]


def test_ablation_rows_take_each_detector_from_its_own_stage1_field():
    def s1(agreed, physics, final):
        return Stage1Result(length=100, per_channel={}, agreed=agreed, physics=physics, final=final, tiers=[])

    full = s1([[10, 20]], [[50, 55]], [[10, 20], [50, 55]])
    base = s1([[0, 1]], [], [[0, 1], [90, 95]])
    rows = cli.ablation_detectors(full, base, Stage1Config())
    assert rows == [
        ("Paper-style baseline (linear detrend, 224 h windows, 1 channel)", [[0, 1], [90, 95]]),
        ("Visual only, 2-of-3 channel agreement", [[10, 20]]),
        ("Physics checks only", [[50, 55]]),
        ("Full Stage 1 (agreement OR physics)", [[10, 20], [50, 55]]),
    ]


def _no_demo(monkeypatch):
    """Replace the demo with a recorder, so a broken argument guard fails at once instead of
    running the full pipeline for many minutes and writing into the repository."""
    seen = []

    def fake_demo(args):
        seen.append(args)
        return 0

    monkeypatch.setattr(cli, "demo", fake_demo)
    return seen


@pytest.mark.parametrize("value", ["0", "-2"])
@pytest.mark.parametrize("flag", ["--folds", "--refit-every", "--train-days", "--workers"])
def test_demo_rejects_non_positive_counts(monkeypatch, flag, value):
    seen = _no_demo(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["demo", flag, value])
    assert excinfo.value.code == 2  # argparse usage error, raised before any work starts
    assert seen == []


def test_demo_accepts_one_as_the_smallest_count(monkeypatch):
    seen = _no_demo(monkeypatch)
    argv = ["demo", "--folds", "1", "--refit-every", "1", "--train-days", "1", "--workers", "1"]
    assert cli.main(argv) == 0
    a = seen[0]
    assert (a.folds, a.refit_every, a.train_days, a.workers) == (1, 1, 1, 1)


def test_output_dirs_default_by_encoder(monkeypatch):
    seen = _no_demo(monkeypatch)
    cli.main(["demo"])  # CLIP: the committed results and README figures
    cli.main(["demo", "--encoder", "fake"])  # stand-in: never over the committed files
    cli.main(["demo", "--encoder", "fake", "--results", "mine"])
    cli.main(["demo", "--encoder", "clip", "--figures", "figs", "--results", "res"])
    got = [(Path(a.results), Path(a.figures)) for a in seen]
    assert got == [
        (Path("results"), Path("docs/figures")),
        (Path("outputs/fake/results"), Path("outputs/fake/figures")),
        (Path("mine"), Path("outputs/fake/figures")),
        (Path("res"), Path("figs")),
    ]


def test_missing_vision_extra_is_one_clear_line(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "open_clip", None)  # makes "import open_clip" fail
    data = tmp_path / "data.csv"
    code = cli.main(["demo", "--data", str(data), "--truth", str(tmp_path / "truth.csv"),
                     "--results", str(tmp_path / "res"), "--figures", str(tmp_path / "fig")])
    out, err = capsys.readouterr()
    assert code == 2
    assert err == ('error: the CLIP encoder needs the vision extra: pip install -e ".[vision]"'
                   '  (or run with --encoder fake)\n')
    assert out == ""
    assert not data.exists() and not (tmp_path / "res").exists()  # failed before generating or writing anything


def test_demo_end_to_end_on_a_small_offline_series(tmp_path, monkeypatch, capsys):
    faults = (
        synth.Fault("spike", 400, 402, "temp_return", "test spike"),
        synth.Fault("sensor_swap", 700, 730, "temp_feed,temp_return", "test swap"),
    )
    data, truth = synth.generate(hours=24 * 7 * 6, faults=faults)
    data_path, truth_path = tmp_path / "data.csv", tmp_path / "truth.csv"
    data.to_csv(data_path, index=False, date_format="%Y-%m-%d %H:%M")
    truth.to_csv(truth_path, index=False)
    out = tmp_path / "out"
    seen = {}
    real_backtest = cli.rolling_backtest

    def spy_backtest(df, *args, **kwargs):
        seen["hourly"] = df.copy()
        return real_backtest(df, *args, **kwargs)

    monkeypatch.setattr(cli, "rolling_backtest", spy_backtest)
    code = cli.main(["demo", "--encoder", "fake", "--data", str(data_path), "--truth", str(truth_path),
                     "--folds", "2", "--refit-every", "1", "--train-days", "14",
                     "--out", str(tmp_path / "scratch"), "--results", str(out), "--figures", str(out / "fig")])
    assert code == 0
    res = json.loads((out / "eval_results.json").read_text(encoding="utf-8"))
    assert res["n_events"] == 2 and res["rows_raw"] == 24 * 7 * 6
    assert res["arbiter"] == "mock (rule-based, offline)"
    physics_row = next(r for r in res["ablation"] if r["name"] == "Physics checks only")
    assert physics_row["recall"][0] >= 1  # the sensor swap is physically impossible
    assert res["ablation"] == ABLATION_ROWS
    assert physics_row["intervals"] == res["stage1"]["physics"]
    assert res["per_kind"]["sensor_swap"] == [1, 1]
    assert res["forecast"]["folds"] == 2 and len(res["forecast_refits"]) == 2
    assert res["stage2"]["fallback_verdicts"] == 0
    assert (out / "eval_results.md").read_text(encoding="utf-8").startswith("# Synthetic evaluation results")
    for name in ("overview.png", "forecast_week.png"):
        assert (out / "fig" / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    # the backtest gets the contiguous raw frame with every dropout (NaN or exact 0) turned into NaN
    hourly = seen["hourly"]
    dropped = data["temp_return"].isna() | (data["temp_return"] == 0)
    assert len(hourly) == len(data) and int(dropped.sum()) == synth.N_SCATTERED_NAN + synth.N_ZERO
    assert hourly["temp_return"].isna().tolist() == dropped.tolist()
    assert (hourly["temp_return"] != 0).all()
    assert np.allclose(hourly["flow_return"], data["flow_return"], atol=1e-9)
    assert capsys.readouterr().out.splitlines()[-1] == f"Results written to {out}, figures to {out / 'fig'}"
