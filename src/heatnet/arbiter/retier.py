"""Re-tiering rules applied to arbiter verdicts.

Tier 1 (visual agreement AND physics) is never sent to the arbiter and never
changed: two independent detectors already agree, and a language model
should not be able to overrule that.
"""

from __future__ import annotations

PROMOTED = "tier_1.5"
DEMOTED = "review"


def retier(original_tier: int, verdict: dict) -> tuple[str, str]:
    """Return ``(new_label, action)`` for a tier-2 or tier-3 interval.

    * tier 3 (physics only) is promoted to tier 1.5 when the arbiter sees a
      coherent multi-channel event, not an artifact, with confidence >= 2;
    * tier 2 (visual agreement only) is demoted to manual review when the
      arbiter calls it a likely sensor artifact with confidence <= 2;
    * everything else is unchanged.
    """
    if original_tier not in (2, 3):
        raise ValueError(f"only tier 2 and tier 3 intervals can be re-tiered, got tier {original_tier}")
    coherent = verdict.get("channels_coherent")
    artifact = verdict.get("likely_sensor_artifact")
    conf = int(verdict.get("confidence_real_anomaly", 1))
    if original_tier == 3 and coherent == "yes" and artifact == "no" and conf >= 2:
        return PROMOTED, "promoted"
    if original_tier == 2 and artifact == "yes" and conf <= 2:
        return DEMOTED, "demoted"
    return f"tier_{original_tier}", "unchanged"
