"""Deterministic offline stand-in for the vision-language arbiter.

It is not a model and does not look at the image. It applies a fixed rule to
numbers computed for the same interval (each sensor against its surrounding
context; the real arbiter instead gets the image plus a min/max/mean summary),
and answers in the same JSON format, so the rest of Stage 2 (parsing, re-tiering, consistency
analysis) runs end to end without a network or an API key.

Rule: compare each *measured* temperature sensor (feed and return; the
difference channel is derived from them) inside the interval against its
surrounding context, in robust sigmas.

* both sensors deviate  -> coherent system event, not an artifact
* exactly one deviates  -> looks like a single faulty sensor
* neither deviates      -> unclear
"""

from __future__ import annotations

import json

SENSORS = ("temp_feed", "temp_return")
DEVIATION_SIGMAS = 3.0
STRONG_SIGMAS = 6.0
SIGMA_FLOOR = 0.5  # degrees; avoids dividing by a near-zero context spread


def deviation(stats: dict) -> float | None:
    """Largest distance of the interval's min or max from the context median,
    in robust sigmas. Using the extremes (not the mean) keeps a short event
    visible when the candidate interval is wider than the event itself."""
    if "context_median" not in stats:
        return None
    sigma = max(stats.get("context_sigma", 0.0), SIGMA_FLOOR)
    med = stats["context_median"]
    return max(abs(stats["max"] - med), abs(stats["min"] - med)) / sigma


def verdict_from_facts(facts: dict) -> dict:
    devs = {ch: deviation(facts["channels"][ch]) for ch in SENSORS if ch in facts.get("channels", {})}
    devs = {ch: d for ch, d in devs.items() if d is not None}
    if len(devs) < len(SENSORS):
        return {"channels_coherent": "unclear", "likely_sensor_artifact": "unclear",
                "confidence_real_anomaly": 1, "visible_evidence": "not enough context to compare"}
    moving = sorted(ch for ch, d in devs.items() if d > DEVIATION_SIGMAS)
    if len(moving) == len(SENSORS):
        strong = min(devs.values()) > STRONG_SIGMAS
        return {"channels_coherent": "yes", "likely_sensor_artifact": "no",
                "confidence_real_anomaly": 3 if strong else 2,
                "visible_evidence": "feed and return both shift away from their context"}
    if len(moving) == 1:
        return {"channels_coherent": "no", "likely_sensor_artifact": "yes",
                "confidence_real_anomaly": 1,
                "visible_evidence": f"only {moving[0]} deviates while the other sensor stays in range"}
    return {"channels_coherent": "unclear", "likely_sensor_artifact": "unclear",
            "confidence_real_anomaly": 1, "visible_evidence": "no channel clearly deviates from its context"}


class MockArbiter:
    name = "mock (rule-based, offline)"

    def respond(self, prompt: str, image_png: bytes, facts: dict) -> str:
        return json.dumps(verdict_from_facts(facts))
