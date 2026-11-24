import json

import pytest

from heatnet import cli, synth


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


@pytest.mark.parametrize("flag", ["--folds", "--refit-every", "--train-days"])
def test_demo_rejects_non_positive_counts(flag):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["demo", flag, "0"])
    assert excinfo.value.code == 2  # argparse usage error, raised before any work starts


def test_demo_end_to_end_on_a_small_offline_series(tmp_path):
    faults = (
        synth.Fault("spike", 400, 402, "temp_return", "test spike"),
        synth.Fault("sensor_swap", 700, 730, "temp_feed,temp_return", "test swap"),
    )
    data, truth = synth.generate(hours=24 * 7 * 6, faults=faults)
    data_path, truth_path = tmp_path / "data.csv", tmp_path / "truth.csv"
    data.to_csv(data_path, index=False, date_format="%Y-%m-%d %H:%M")
    truth.to_csv(truth_path, index=False)
    out = tmp_path / "out"
    code = cli.main(["demo", "--encoder", "fake", "--data", str(data_path), "--truth", str(truth_path),
                     "--folds", "2", "--refit-every", "1", "--train-days", "14",
                     "--out", str(out), "--results", str(out), "--figures", str(out / "fig")])
    assert code == 0
    res = json.loads((out / "eval_results.json").read_text(encoding="utf-8"))
    assert res["n_events"] == 2 and res["rows_raw"] == 24 * 7 * 6
    assert res["arbiter"] == "mock (rule-based, offline)"
    physics_row = next(r for r in res["ablation"] if r["name"] == "Physics checks only")
    assert physics_row["recall"][0] >= 1  # the sensor swap is physically impossible
    assert res["per_kind"]["sensor_swap"] == [1, 1]
    assert res["forecast"]["folds"] == 2 and len(res["forecast_refits"]) == 2
    assert res["stage2"]["fallback_verdicts"] == 0
    assert (out / "eval_results.md").read_text(encoding="utf-8").startswith("# Synthetic evaluation results")
    for name in ("overview.png", "forecast_week.png"):
        assert (out / "fig" / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
