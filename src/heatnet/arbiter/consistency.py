"""Validate the arbiter without ground truth.

The arbiter is never told which tier an interval came from. If its answers
still line up with that hidden signal, that is evidence it sees something
real:

* coherence lift: "channels_coherent = yes" should be more common for tier 2
  (several channels agreed visually) than for tier 3 (physics only);
* artifact concentration: "likely_sensor_artifact = yes" should concentrate
  in tier 3, where single-sensor faults are most likely;
* stability: re-asking the same question should give the same answer.
"""

from __future__ import annotations


def _rate(n: int, d: int) -> float:
    return n / d if d else 0.0


def _ratio(a: float, b: float) -> float | None:
    return a / b if b > 0 else None


def analyze(records: list[dict], stability: dict | None = None) -> dict:
    t2 = [r for r in records if r["original_tier"] == 2]
    t3 = [r for r in records if r["original_tier"] == 3]

    def count(rs, key):
        return sum(1 for r in rs if r["verdict"][key] == "yes")

    coh2, coh3 = count(t2, "channels_coherent"), count(t3, "channels_coherent")
    art2, art3 = count(t2, "likely_sensor_artifact"), count(t3, "likely_sensor_artifact")
    return {
        "n_tier2": len(t2),
        "n_tier3": len(t3),
        "coherent_yes": {"tier2": coh2, "tier3": coh3},
        "coherent_rate": {"tier2": _rate(coh2, len(t2)), "tier3": _rate(coh3, len(t3))},
        "coherence_lift_t2_over_t3": _ratio(_rate(coh2, len(t2)), _rate(coh3, len(t3))),
        "artifact_yes": {"tier2": art2, "tier3": art3},
        "artifact_rate": {"tier2": _rate(art2, len(t2)), "tier3": _rate(art3, len(t3))},
        "stability": stability,
    }
