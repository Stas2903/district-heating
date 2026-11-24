"""Stage 2 orchestration: arbitrate tier-2 and tier-3 intervals, then re-tier."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from heatnet.arbiter import consistency, panels
from heatnet.arbiter.mock import MockArbiter
from heatnet.arbiter.parse import parse_verdict, safe_default
from heatnet.arbiter.prompt import build_prompt
from heatnet.arbiter.retier import retier
from heatnet.intervals import to_mask
from heatnet.pipeline import Stage1Result

STABILITY_SAMPLE = 10


def select_arbiter(env: Mapping[str, str] = os.environ):
    """Mock by default; the real Gemini arbiter only when explicitly requested."""
    provider = env.get("ARBITER_PROVIDER", "mock").strip().lower() or "mock"
    if provider == "mock":
        return MockArbiter()
    if provider == "gemini":
        from heatnet.arbiter.gemini import DEFAULT_MODEL, GeminiArbiter

        key = env.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("ARBITER_PROVIDER=gemini needs GEMINI_API_KEY to be set")
        return GeminiArbiter(api_key=key, model=env.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL)
    raise ValueError(f"unknown ARBITER_PROVIDER {provider!r}; use 'mock' or 'gemini'")


@dataclass
class Stage2Result:
    arbiter_name: str
    records: list[dict]
    labels: list[str]  # final label for every Stage 1 final interval, same order
    report: dict
    summary: dict = field(default_factory=dict)


FALLBACK_PREFIXES = ("api_error", "parse_error")


def is_fallback(verdict: dict) -> bool:
    """True for a safe default produced by a failed call or an unparseable reply."""
    return str(verdict.get("visible_evidence", "")).startswith(FALLBACK_PREFIXES)


def _ask(arbiter, prompt: str, image: bytes, facts: dict) -> dict:
    try:
        return parse_verdict(arbiter.respond(prompt, image, facts))
    except Exception as exc:  # any provider failure becomes a verdict the rules never act on
        # Keep only the error type and status code: provider messages can carry
        # request details that do not belong in results.
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        code = code if isinstance(code, int) and not isinstance(code, bool) else None
        return safe_default(f"api_error: {type(exc).__name__}" + (f" ({code})" if code else ""))


def run_stage2(df: pd.DataFrame, stage1: Stage1Result, arbiter, panels_dir: str,
               stability_n: int = STABILITY_SAMPLE, delay_seconds: float = 0.0, sleep=time.sleep) -> Stage2Result:
    physics_mask = to_mask(stage1.physics, stage1.length)
    labels = [f"tier_{t}" for t in stage1.tiers]
    records = []
    calls = 0

    def throttle():
        nonlocal calls
        if calls and delay_seconds > 0:
            sleep(delay_seconds)
        calls += 1

    for idx, (interval, tier) in enumerate(zip(stage1.final, stage1.tiers)):
        if tier not in (2, 3):
            continue
        s, e = interval
        facts = panels.interval_facts(df, interval, physics_hours=int(physics_mask[s : e + 1].sum()))
        png = panels.render_panels(df, interval, os.path.join(panels_dir, f"tier{tier}_{s}_{e}.png"))
        with open(png, "rb") as fh:
            image = fh.read()
        prompt = build_prompt(panels.grounding_text(facts))
        throttle()
        verdict = _ask(arbiter, prompt, image, facts)
        new_label, action = retier(tier, verdict)
        labels[idx] = new_label
        records.append({"interval": [s, e], "original_tier": tier, "image": png, "prompt": prompt, "facts": facts,
                        "verdict": verdict, "new_label": new_label, "action": action})

    stability = None
    if stability_n and records:
        sample = records[:stability_n]
        same_coh = same_conf = fallbacks = 0
        for r in sample:
            with open(r["image"], "rb") as fh:
                image = fh.read()
            throttle()
            v2 = _ask(arbiter, r["prompt"], image, r["facts"])
            same_coh += v2["channels_coherent"] == r["verdict"]["channels_coherent"]
            same_conf += v2["confidence_real_anomaly"] == r["verdict"]["confidence_real_anomaly"]
            fallbacks += is_fallback(v2)
        stability = {"n": len(sample), "same_coherent": same_coh, "same_confidence": same_conf,
                     "fallbacks": fallbacks}

    actions = [r["action"] for r in records]
    summary = {
        "tier_1_untouched": stage1.tiers.count(1),
        "arbitrated": len(records),
        "promoted": actions.count("promoted"),
        "demoted": actions.count("demoted"),
        "unchanged": actions.count("unchanged"),
        # Failed or unparseable calls fall back to "unclear". Counting them keeps
        # a run full of rate-limit errors from looking like a run of honest answers.
        "fallback_verdicts": sum(is_fallback(r["verdict"]) for r in records),
        "tokens": getattr(arbiter, "total_tokens", None),
        "final_labels": {lab: labels.count(lab) for lab in sorted(set(labels))},
    }
    name = getattr(arbiter, "name", type(arbiter).__name__)
    return Stage2Result(name, records, labels, consistency.analyze(records, stability), summary)
