"""Defensive parsing of the arbiter's JSON answer.

Whatever comes back (prose around the JSON, code fences, a trailing comma, a
truncated object, values outside the allowed set), the result is always a
dict with exactly the four fields and valid values. Anything unusable falls
back to "unclear" / confidence 1, which the re-tiering rules never act on.
"""

from __future__ import annotations

import json
import math
import re

SAFE_DEFAULT = {
    "channels_coherent": "unclear",
    "likely_sensor_artifact": "unclear",
    "confidence_real_anomaly": 1,
    "visible_evidence": "parse_error",
}
_YES_NO_UNCLEAR = {"yes", "no", "unclear"}
MAX_EVIDENCE_CHARS = 240
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def safe_default(reason: str) -> dict:
    return {**SAFE_DEFAULT, "visible_evidence": reason[:MAX_EVIDENCE_CHARS]}


def _extract_json_text(raw: str) -> str:
    text = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*\n?(.*?)(?:```|$)", text, flags=re.S)
    if fence and fence.group(1).strip():
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    elif start != -1:
        text = text[start:]
    return text


def normalize(obj) -> dict:
    """Coerce any parsed object to the four fields with valid values."""
    out = dict(SAFE_DEFAULT)
    if not isinstance(obj, dict):
        return out
    for key in ("channels_coherent", "likely_sensor_artifact"):
        val = str(obj.get(key, "unclear")).strip().lower()
        out[key] = val if val in _YES_NO_UNCLEAR else "unclear"
    try:
        # accepts 3, "3", 3.0 and "3.0"; a non-integer is rounded down, never up
        conf = math.floor(float(obj.get("confidence_real_anomaly", 1)))
    except (TypeError, ValueError, OverflowError):
        conf = 1
    out["confidence_real_anomaly"] = max(1, min(3, conf))
    ev = obj.get("visible_evidence", "")
    ev = ev if isinstance(ev, str) else str(ev)
    out["visible_evidence"] = ev.strip()[:MAX_EVIDENCE_CHARS] or "no_evidence"
    return out


def parse_verdict(raw: str) -> dict:
    text = _extract_json_text(raw)
    candidates = [text]
    missing = text.count("{") - text.count("}")
    if missing > 0:  # a reply cut off mid-object: try closing it
        candidates.append(text + "}" * missing)
    for candidate in candidates:
        candidate = _TRAILING_COMMA.sub(r"\1", candidate)
        try:
            return normalize(json.loads(candidate))
        except json.JSONDecodeError:
            continue
    return dict(SAFE_DEFAULT)
