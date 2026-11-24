"""Closed-form prompt for the Stage 2 vision-language arbiter.

The model is never asked for a cause. It answers four constrained questions
about what is visible, which leaves little room for invented narratives
about events nobody has ground truth for.
"""

PROMPT_TEMPLATE = """You are analyzing a candidate anomaly in district heating network telemetry.
You see three stacked panels sharing an x-axis (hour index): temp_return,
temp_feed and temp_diff. The shaded region is the candidate interval.

Below the image is a factual summary of the interval.

Answer ONLY these questions about what is VISIBLE. Do not speculate about causes.

Respond with ONLY this JSON object:
{{
  "channels_coherent": "yes" | "no" | "unclear",
  "likely_sensor_artifact": "yes" | "no" | "unclear",
  "confidence_real_anomaly": 1 | 2 | 3,
  "visible_evidence": "<one short clause describing only what is visible, e.g. 'all three channels drop together', NOT a causal explanation>"
}}

Definitions:
- channels_coherent: do the channels move together in a physically consistent way
  during the shaded region (a real system event affects several channels)?
- likely_sensor_artifact: does only ONE measured channel deviate while the others
  stay normal, suggesting a single faulty sensor rather than a system event?
- confidence_real_anomaly: 1 = low, 2 = medium, 3 = high.

FACTUAL SUMMARY:
{grounding_text}
"""


def build_prompt(grounding_text: str) -> str:
    return PROMPT_TEMPLATE.format(grounding_text=grounding_text)
