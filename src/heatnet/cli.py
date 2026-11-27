"""Command line: ``python -m heatnet {demo,generate}``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from heatnet import cleaning, evaluate, figures, synth
from heatnet.arbiter.run import run_stage2, select_arbiter
from heatnet.forecast.backtest import BacktestConfig, rolling_backtest
from heatnet.pipeline import BASELINE, Stage1Config, Stage1Result, run_stage1
from heatnet.vit4ts.encoders import make_encoder

DATA = Path("data/synthetic/heating_synthetic.csv")
TRUTH = Path("data/synthetic/faults.csv")
FORECAST_TARGET = "flow_return"
FORECAST_INPUTS = ["outdoor_temp", "temp_feed", "temp_return", "flow_feed", "flow_return"]
# The committed results/ and docs/figures/ come from the CLIP run. A fake-encoder
# run writes here instead unless --results / --figures say otherwise.
FAKE_OUTPUTS = Path("outputs") / "fake"
MISSING_EXTRA_HINT = "(or run with --encoder fake)"
MOCK_NOTE = ("> With the mock arbiter these numbers test the Stage 2 plumbing, not a vision-language model. "
             "The mock is deterministic, so its stability is 100% by construction.")


def _pct(pair: list[int] | tuple[int, int]) -> str:
    n, d = pair
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "n/a"


def _detection_section(r: dict) -> list[str]:
    lines = [
        "## Detection (Stage 1) against the injected faults",
        "",
        "| Detector | Intervals | Event recall | Interval precision | Recall vs pseudo-labels |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in r["ablation"]:
        lines.append(f"| {row['name']} | {row['intervals']} | {_pct(row['recall'])} | "
                     f"{_pct(row['precision'])} | {_pct(row['pseudo_recall'])} |")
    lines += ["", "Event recall by fault type (full Stage 1):", "", "| Fault type | Detected |", "|---|---:|"]
    lines += [f"| {kind} | {_pct(pair)} |" for kind, pair in r["per_kind"].items()]
    return lines


def _arbiter_section(r: dict) -> list[str]:
    s, c = r["stage2"], r["consistency"]
    lines = ["## Tiers after the arbiter (Stage 2)", "", "| Final label | Intervals |", "|---|---:|"]
    lines += [f"| {lab} | {n} |" for lab, n in s["final_labels"].items()]
    lines += [
        "",
        f"Arbitrated {s['arbitrated']} tier-2/3 intervals: {s['promoted']} promoted, {s['demoted']} demoted, "
        f"{s['unchanged']} unchanged. {s['tier_1_untouched']} tier-1 intervals were not sent to the arbiter.",
        f"Fallback verdicts (failed or unparseable calls, counted as \"unclear\"): "
        f"{s['fallback_verdicts']} of {s['arbitrated']}.",
    ]
    if s["fallback_verdicts"]:
        lines.append("> Warning: some arbiter calls failed. Re-tiering ignores them, but the consistency "
                     "numbers below are diluted by these \"unclear\" answers.")
    lines += [
        "",
        "## Arbiter consistency (no ground truth used)",
        "",
        "| Check | Tier 2 | Tier 3 |",
        "|---|---:|---:|",
        f"| channels_coherent = yes | {_pct([c['coherent_yes']['tier2'], c['n_tier2']])} | "
        f"{_pct([c['coherent_yes']['tier3'], c['n_tier3']])} |",
        f"| likely_sensor_artifact = yes | {_pct([c['artifact_yes']['tier2'], c['n_tier2']])} | "
        f"{_pct([c['artifact_yes']['tier3'], c['n_tier3']])} |",
        "",
    ]
    lift = c["coherence_lift_t2_over_t3"]
    lines.append("Coherence lift (tier 2 over tier 3): "
                 + (f"{lift:.2f}x." if lift is not None else "undefined (no tier-3 interval was judged coherent)."))
    st = c.get("stability")
    if st:
        lines.append(f"Stability rerun of the first {st['n']}: coherence identical {st['same_coherent']}/{st['n']}, "
                     f"confidence identical {st['same_confidence']}/{st['n']}, fallbacks {st['fallbacks']}/{st['n']}.")
        if st["fallbacks"]:
            lines.append("> Warning: some rerun calls failed, so the stability figures above overstate agreement.")
    if "mock" in r["arbiter"]:
        lines += ["", MOCK_NOTE]
    return lines


def _forecast_section(r: dict) -> list[str]:
    f = r["forecast"]
    return [
        f"## Forecasting: {f['horizon_hours']} h ahead return flow, rolling-origin backtest",
        "",
        f"{f['folds']} folds, refit every {f['refit_every_folds']} folds on a fixed {f['train_hours'] // 24}-day "
        "window; outlier cleaning fitted inside each training window.",
        "",
        "| Model | sMAPE | MASE (vs 24 h seasonal naive, in-sample scale) |",
        "|---|---:|---:|",
        f"| Direct LightGBM | {f['smape_model']:.2f}% | {f['mase_model']:.3f} |",
        f"| Seasonal naive, 24 h | {f['smape_naive_24h']:.2f}% | {f['mase_naive_24h']:.3f} |",
        f"| Seasonal naive, 168 h | {f['smape_naive_168h']:.2f}% | {f['mase_naive_168h']:.3f} |",
    ]


def render_markdown(r: dict) -> str:
    """The results file shown in the README, built from the results dict."""
    lines = [
        "# Synthetic evaluation results",
        "",
        "Generated by `python -m heatnet demo` on the **synthetic** data in `data/synthetic/`.",
        "These numbers describe this synthetic run only. They are not the results on the private real dataset.",
        "",
        f"- Image encoder: {r['encoder']}",
        f"- Arbiter: {r['arbiter']}",
        f"- Series: {r['rows_raw']} raw hours, {r['rows_clean']} after cleaning; {r['n_events']} injected fault events",
        f"- Runtime: {r['runtime_seconds']:.0f} s",
        "",
        *_detection_section(r),
        "",
        *_arbiter_section(r),
        "",
        *_forecast_section(r),
    ]
    share = r.get("variance_share")
    if share:
        lines += ["", "## Seasonal decomposition variance share (temp_return)", "",
                  "| Trend | Seasonal | Residual |", "|---:|---:|---:|",
                  "| " + " | ".join(f"{100 * share[k]:.1f}%" for k in ("trend", "seasonal", "residual")) + " |"]
    return "\n".join(lines) + "\n"


def ablation_detectors(s1: Stage1Result, base: Stage1Result, config: Stage1Config) -> list[tuple[str, list]]:
    """The rows of the detection ablation: (name, intervals) per detector."""
    baseline_name = (f"Paper-style baseline (linear detrend, {BASELINE.vit.window} h windows, "
                     f"{len(BASELINE.channels)} channel)")
    return [
        (baseline_name, base.final),
        (f"Visual only, {config.min_agreement}-of-{len(config.channels)} channel agreement", s1.agreed),
        ("Physics checks only", s1.physics),
        ("Full Stage 1 (agreement OR physics)", s1.final),
    ]


def demo(args) -> int:
    start = time.time()
    try:  # first, so a missing optional extra fails before any data is generated or loaded
        encoder = make_encoder(args.encoder)
    except ImportError as exc:
        print(f"error: {exc}  {MISSING_EXTRA_HINT}", file=sys.stderr)
        return 2
    data_path, truth_path = Path(args.data), Path(args.truth)
    if not data_path.exists() or not truth_path.exists():
        print("Generating synthetic data ...")
        data_path.parent.mkdir(parents=True, exist_ok=True)
        synth.write(str(data_path), str(truth_path))

    raw = cleaning.load(str(data_path))
    truth = pd.read_csv(truth_path)
    df = cleaning.clean(raw)
    events = evaluate.truth_to_clean_index(truth, df["date"])
    print(f"Loaded {len(raw)} rows, {len(df)} after cleaning, {len(events)} fault events (synthetic)")

    config = Stage1Config()
    print(f"Stage 1 with encoder: {encoder.name}")
    s1 = run_stage1(df, encoder, config, progress=print, workers=args.workers)
    print("Baseline (paper-style) for the ablation ...")
    base = run_stage1(df, encoder, BASELINE)

    arbiter = select_arbiter()
    print(f"Stage 2 with arbiter: {arbiter.name}")
    s2 = run_stage2(df, s1, arbiter, panels_dir=str(Path(args.out) / "panels"), delay_seconds=args.delay_seconds)

    print("Forecast backtest ...")
    # The backtest needs the contiguous hourly frame, so dropouts become NaN
    # (LightGBM handles missing inputs) instead of being removed.
    hourly = raw.copy()
    hourly.loc[cleaning.dropout_mask(hourly), "temp_return"] = np.nan
    bt_cfg = BacktestConfig(n_folds=args.folds, refit_every=args.refit_every, train_hours=args.train_days * 24)
    bt = rolling_backtest(hourly, FORECAST_TARGET, FORECAST_INPUTS, bt_cfg, workers=args.workers)

    results = {
        "encoder": encoder.name,
        "arbiter": s2.arbiter_name,
        "rows_raw": len(raw),
        "rows_clean": len(df),
        "n_events": len(events),
        "ablation": evaluate.ablation(df, events, config.channels, ablation_detectors(s1, base, config)),
        "per_kind": evaluate.detection_report(events, s1.final)["per_kind"],
        "stage1": {"per_channel": {k: len(v) for k, v in s1.per_channel.items()}, "agreed": len(s1.agreed),
                   "physics": len(s1.physics), "final": len(s1.final), "tiers": s1.tier_counts()},
        "stage2": s2.summary,
        "consistency": s2.report,
        "forecast": bt.metrics,
        "forecast_refits": bt.refits,
        "variance_share": s1.variance_share.get("temp_return", {}),
        "runtime_seconds": time.time() - start,
    }

    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(results)
    (out / "eval_results.json").write_text(json.dumps(results, indent=2, default=int) + "\n", encoding="utf-8")
    (out / "eval_results.md").write_text(markdown, encoding="utf-8")

    if not args.no_figures:
        fig_dir = Path(args.figures)
        fig_dir.mkdir(parents=True, exist_ok=True)
        figures.overview(df, events, s1.final, s2.labels, str(fig_dir / "overview.png"))
        figures.forecast_week(bt.predictions, str(fig_dir / "forecast_week.png"))
        figures.copy_panel(s2.records, str(fig_dir / "arbiter_panel.png"))

    print()
    print(markdown)
    print(f"Results written to {out}" + ("" if args.no_figures else f", figures to {args.figures}"))
    return 0


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def resolve_output_dirs(args) -> None:
    """Fill in --results / --figures when they were not given."""
    fake = args.encoder == "fake"
    if args.results is None:
        args.results = str(FAKE_OUTPUTS / "results") if fake else "results"
    if args.figures is None:
        args.figures = str(FAKE_OUTPUTS / "figures") if fake else "docs/figures"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="heatnet", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run the full pipeline and evaluation on the synthetic data")
    d.add_argument("--encoder", choices=["clip", "fake"], default="clip",
                   help="clip = frozen OpenCLIP ViT-B/16 (default); fake = offline pixel stand-in, "
                        "which writes under outputs/fake/ unless --results / --figures are given")
    d.add_argument("--data", default=str(DATA), help="telemetry CSV (generated if missing)")
    d.add_argument("--truth", default=str(TRUTH), help="ground-truth fault table CSV")
    d.add_argument("--folds", type=_positive_int, default=56, help="forecast backtest folds (one per day)")
    d.add_argument("--refit-every", type=_positive_int, default=7, help="refit the forecaster every N folds")
    d.add_argument("--train-days", type=_positive_int, default=365, help="fixed training window, days")
    d.add_argument("--workers", type=_positive_int, default=min(4, os.cpu_count() or 1),
                   help="processes for deseasoning and forecast refits (1 = serial; results are identical)")
    d.add_argument("--delay-seconds", type=float, default=0.0, help="pause between real arbiter calls")
    d.add_argument("--out", default="outputs", help="scratch outputs (arbiter panels)")
    d.add_argument("--results", default=None,
                   help="where eval_results.md/.json go (default: results, or outputs/fake/results with --encoder fake)")
    d.add_argument("--figures", default=None,
                   help="where the README figures go (default: docs/figures, or outputs/fake/figures with --encoder fake)")
    d.add_argument("--no-figures", action="store_true")

    g = sub.add_parser("generate", help="regenerate the synthetic CSVs")
    g.add_argument("--seed", type=int, default=synth.DEFAULT_SEED)

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        resolve_output_dirs(args)
        return demo(args)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    synth.write(str(DATA), str(TRUTH), seed=args.seed)
    print(f"Wrote {DATA} and {TRUTH}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
