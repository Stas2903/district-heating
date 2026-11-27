import json

import numpy as np
import pandas as pd
import pytest

from heatnet.arbiter import consistency, gemini, mock, panels
from heatnet.arbiter.parse import SAFE_DEFAULT, normalize, parse_verdict
from heatnet.arbiter.retier import DEMOTED, PROMOTED, retier
from heatnet.arbiter.run import run_stage2, select_arbiter
from heatnet.pipeline import Stage1Result

GOOD = {"channels_coherent": "yes", "likely_sensor_artifact": "no", "confidence_real_anomaly": 3,
        "visible_evidence": "both drop"}


# ---------- parser ----------

def test_parse_plain_fenced_prose_and_trailing_comma():
    assert parse_verdict(json.dumps(GOOD)) == GOOD
    assert parse_verdict("```json\n" + json.dumps(GOOD) + "\n```") == GOOD
    assert parse_verdict("Sure! Here it is: " + json.dumps(GOOD) + " Hope that helps.") == GOOD
    assert parse_verdict('{"channels_coherent": "yes", "likely_sensor_artifact": "no", '
                         '"confidence_real_anomaly": 3, "visible_evidence": "both drop",}') == GOOD


def test_parse_truncated_object_is_repaired():
    raw = '{"channels_coherent": "YES ", "likely_sensor_artifact": "no", "confidence_real_anomaly": 2'
    v = parse_verdict(raw)
    assert v["channels_coherent"] == "yes" and v["confidence_real_anomaly"] == 2
    assert v["visible_evidence"] == "no_evidence"


@pytest.mark.parametrize("raw", ["", "   ", "not json at all", "[1, 2]", None, "{broken: json"])
def test_parse_garbage_gives_safe_default(raw):
    assert parse_verdict(raw) == SAFE_DEFAULT


def test_normalize_out_of_range_values():
    v = normalize({"channels_coherent": "maybe", "likely_sensor_artifact": True,
                   "confidence_real_anomaly": 9, "visible_evidence": "x" * 500})
    assert v["channels_coherent"] == "unclear" and v["likely_sensor_artifact"] == "unclear"
    assert v["confidence_real_anomaly"] == 3
    assert len(v["visible_evidence"]) == 240
    assert normalize({"confidence_real_anomaly": -4})["confidence_real_anomaly"] == 1
    assert normalize({"confidence_real_anomaly": "high"})["confidence_real_anomaly"] == 1
    assert set(normalize({"extra": 1})) == set(SAFE_DEFAULT)
    assert normalize({"extra": 1}) == {"channels_coherent": "unclear", "likely_sensor_artifact": "unclear",
                                       "confidence_real_anomaly": 1, "visible_evidence": "no_evidence"}


def test_missing_confidence_defaults_to_low_and_never_promotes():
    reply = {"channels_coherent": "yes", "likely_sensor_artifact": "no", "visible_evidence": "both drop"}
    assert normalize(reply) == {**reply, "confidence_real_anomaly": 1}
    assert parse_verdict(json.dumps(reply)) == {**reply, "confidence_real_anomaly": 1}
    assert retier(3, parse_verdict(json.dumps(reply))) == ("tier_3", "unchanged")
    # the same reply with an explicit medium confidence does promote: the default is what holds it back
    assert retier(3, parse_verdict(json.dumps({**reply, "confidence_real_anomaly": 2}))) == (PROMOTED, "promoted")


# ---------- re-tiering ----------

@pytest.mark.parametrize("coh, art, conf, expected", [
    ("yes", "no", 2, PROMOTED),
    ("yes", "no", 3, PROMOTED),
    ("yes", "no", 1, "tier_3"),
    ("unclear", "no", 3, "tier_3"),
    ("yes", "unclear", 3, "tier_3"),
    ("yes", "yes", 3, "tier_3"),
])
def test_tier3_promotion_rule(coh, art, conf, expected):
    label, _ = retier(3, {"channels_coherent": coh, "likely_sensor_artifact": art, "confidence_real_anomaly": conf})
    assert label == expected


@pytest.mark.parametrize("art, conf, expected", [
    ("yes", 1, DEMOTED), ("yes", 2, DEMOTED), ("yes", 3, "tier_2"), ("unclear", 1, "tier_2"), ("no", 1, "tier_2"),
])
def test_tier2_demotion_rule(art, conf, expected):
    label, _ = retier(2, {"channels_coherent": "no", "likely_sensor_artifact": art, "confidence_real_anomaly": conf})
    assert label == expected


def test_safe_default_never_changes_a_tier():
    assert retier(2, SAFE_DEFAULT) == ("tier_2", "unchanged")
    assert retier(3, SAFE_DEFAULT) == ("tier_3", "unchanged")


@pytest.mark.parametrize("tier", [0, 1, 4])
def test_tier1_and_others_cannot_be_retiered(tier):
    with pytest.raises(ValueError):
        retier(tier, GOOD)


# ---------- mock arbiter ----------

def _facts(feed_dev, ret_dev):
    def ch(dev):
        return {"min": 50.0, "max": 50.0 + dev, "mean": 50.0, "context_median": 50.0, "context_sigma": 1.0}
    return {"channels": {"temp_feed": ch(feed_dev), "temp_return": ch(ret_dev)}}


def test_mock_rules():
    both = mock.verdict_from_facts(_facts(7, 8))
    assert (both["channels_coherent"], both["likely_sensor_artifact"], both["confidence_real_anomaly"]) == ("yes", "no", 3)
    assert mock.verdict_from_facts(_facts(4, 8))["confidence_real_anomaly"] == 2
    one = mock.verdict_from_facts(_facts(0.5, 8))
    assert (one["channels_coherent"], one["likely_sensor_artifact"]) == ("no", "yes")
    assert "temp_return" in one["visible_evidence"]
    none = mock.verdict_from_facts(_facts(1, 2))
    assert none["channels_coherent"] == "unclear"
    # exactly at the threshold does not count as deviating
    assert mock.verdict_from_facts(_facts(3.0, 8))["likely_sensor_artifact"] == "yes"


def test_mock_sigma_floor_and_missing_context():
    f = _facts(0, 0)
    f["channels"]["temp_feed"].update(max=51.0, context_sigma=0.0)  # 1 degree / 0.5 floor = 2 sigma
    assert mock.deviation(f["channels"]["temp_feed"]) == pytest.approx(2.0)
    del f["channels"]["temp_return"]
    assert mock.verdict_from_facts(f)["visible_evidence"] == "not enough context to compare"


# ---------- provider selection and Gemini adapter (no network) ----------

def test_select_arbiter_defaults_to_mock():
    assert isinstance(select_arbiter({}), mock.MockArbiter)
    assert isinstance(select_arbiter({"ARBITER_PROVIDER": " MOCK "}), mock.MockArbiter)


def test_select_gemini_without_key_fails_fast():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        select_arbiter({"ARBITER_PROVIDER": "gemini", "GEMINI_API_KEY": "  "})


def test_select_unknown_provider():
    with pytest.raises(ValueError):
        select_arbiter({"ARBITER_PROVIDER": "other"})


class RateLimited(Exception):
    code = 429


class StubResponse:
    def __init__(self, text, tokens=10):
        self.text = text
        self.usage_metadata = type("U", (), {"total_token_count": tokens})()


class StubClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_gemini_retries_rate_limits_with_backoff_then_succeeds():
    client = StubClient([RateLimited("slow down"), Exception("429 RESOURCE_EXHAUSTED"), StubResponse(json.dumps(GOOD))])
    slept = []
    arb = gemini.GeminiArbiter("YOUR_API_KEY", client=client, sleep=slept.append)
    assert parse_verdict(arb.respond("prompt", b"png", {})) == GOOD
    assert slept == [30, 60]
    assert arb.total_tokens == 10
    model, contents, config = client.calls[0]
    assert model == gemini.DEFAULT_MODEL
    assert config["temperature"] == 0 and config["response_mime_type"] == "application/json"
    assert config["thinking_config"] == {"thinking_budget": 2048}
    assert contents[0]["parts"][1]["inline_data"] == {"mime_type": "image/png", "data": b"png"}


def test_gemini_gives_up_after_three_retries():
    client = StubClient([RateLimited()] * 4)
    slept = []
    arb = gemini.GeminiArbiter("YOUR_API_KEY", client=client, sleep=slept.append)
    with pytest.raises(RateLimited):
        arb.respond("p", b"", {})
    assert slept == [30, 60, 120] and len(client.calls) == 4


def test_gemini_other_errors_are_not_retried():
    client = StubClient([ValueError("bad request")])
    arb = gemini.GeminiArbiter("YOUR_API_KEY", client=client, sleep=lambda s: pytest.fail("slept"))
    with pytest.raises(ValueError):
        arb.respond("p", b"", {})


def test_gemini_requires_key():
    with pytest.raises(ValueError):
        gemini.GeminiArbiter("", client=StubClient([]))


def test_is_rate_limit():
    assert gemini.is_rate_limit(RateLimited())
    assert gemini.is_rate_limit(Exception("Quota exceeded"))
    assert not gemini.is_rate_limit(Exception("500 internal"))


def test_request_dicts_validate_against_sdk_types():
    types = pytest.importorskip("google.genai.types")
    contents, config = gemini.build_request("hello", b"\x89PNG")
    types.Content.model_validate(contents[0])
    cfg = types.GenerateContentConfig.model_validate(config)
    assert cfg.thinking_config.thinking_budget == 2048 and cfg.temperature == 0


# ---------- panels and the Stage 2 runner ----------

def _df(n=400):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"temp_return": 40 + rng.normal(0, 0.3, n), "temp_feed": 80 + rng.normal(0, 0.3, n)})
    df["temp_diff"] = df["temp_feed"] - df["temp_return"]
    return df


def test_context_window_clamped():
    assert panels.context_window([100, 109], 1000) == (52, 157)  # floor 48
    assert panels.context_window([100, 199], 1000) == (0, 299)  # margin = width = 100
    assert panels.context_window([500, 999], 2000) == (164, 1335)  # cap 336
    assert panels.context_window([0, 5], 20) == (0, 19)


def test_grounding_text_is_numbers_only():
    df = _df()
    facts = panels.interval_facts(df, [100, 123], physics_hours=5)
    text = panels.grounding_text(facts)
    assert text.splitlines()[0] == "Interval: hours 100-123 (duration: 24 h / 1.0 days)"
    assert text.splitlines()[-1] == "Physics violation in interval: YES (5 hours)"
    assert panels.grounding_text(panels.interval_facts(df, [100, 123], 0)).endswith("NO")


def _stage1(n):
    return Stage1Result(length=n, per_channel={}, agreed=[[50, 60], [200, 230]], physics=[[10, 20], [300, 320]],
                        final=[[10, 20], [50, 60], [200, 230], [300, 320]], tiers=[3, 2, 1, 3])


class CountingArbiter:
    name = "counting"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def respond(self, prompt, image_png, facts):
        self.prompts.append(prompt)
        assert image_png.startswith(b"\x89PNG")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_stage2_skips_tier1_retiers_and_survives_errors(tmp_path):
    df = _df()
    promote = json.dumps(GOOD)
    demote = json.dumps({**GOOD, "channels_coherent": "no", "likely_sensor_artifact": "yes", "confidence_real_anomaly": 1})
    arb = CountingArbiter([promote, demote, RuntimeError("boom"), promote, demote, promote])
    res = run_stage2(df, _stage1(len(df)), arb, str(tmp_path), stability_n=3)
    # 3 first-pass calls (tier 1 skipped) + 3 stability reruns
    assert len(arb.prompts) == 6
    assert all("200-230" not in p for p in arb.prompts)
    assert res.labels == [PROMOTED, DEMOTED, "tier_1", "tier_3"]
    assert res.records[2]["verdict"]["visible_evidence"] == "api_error: RuntimeError"  # no message text kept
    assert res.summary == {"tier_1_untouched": 1, "arbitrated": 3, "promoted": 1, "demoted": 1, "unchanged": 1,
                           "fallback_verdicts": 1, "tokens": None,
                           "final_labels": {PROMOTED: 1, DEMOTED: 1, "tier_1": 1, "tier_3": 1}}
    # reruns: same, same, and the third now answers where the first pass failed
    assert res.report["stability"] == {"n": 3, "same_coherent": 2, "same_confidence": 2, "fallbacks": 0}


def test_stage2_throttles_between_calls(tmp_path):
    df = _df()
    slept = []
    arb = CountingArbiter([json.dumps(GOOD)] * 3)
    run_stage2(df, _stage1(len(df)), arb, str(tmp_path), stability_n=0, delay_seconds=2.5, sleep=slept.append)
    assert slept == [2.5, 2.5]  # no pause before the first call


def test_consistency_rates_and_lift():
    def rec(tier, coh, art):
        return {"original_tier": tier, "verdict": {"channels_coherent": coh, "likely_sensor_artifact": art}}

    records = [rec(2, "yes", "no"), rec(2, "yes", "no"), rec(3, "yes", "no"), rec(3, "no", "yes"),
               rec(3, "no", "yes"), rec(3, "unclear", "unclear")]
    rep = consistency.analyze(records)
    assert rep["coherent_rate"] == {"tier2": 1.0, "tier3": 0.25}
    assert rep["coherence_lift_t2_over_t3"] == pytest.approx(4.0)
    assert rep["artifact_yes"] == {"tier2": 0, "tier3": 2}
    assert rep["artifact_rate"] == {"tier2": 0.0, "tier3": 0.5}  # 2 of the 4 tier-3 records
    assert (rep["n_tier2"], rep["n_tier3"], rep["coherent_yes"]) == (2, 4, {"tier2": 2, "tier3": 1})
    assert consistency.analyze([rec(2, "yes", "no")])["coherence_lift_t2_over_t3"] is None


# ---------- added after review: boundaries the first suite missed ----------

def test_mock_sees_drops_through_the_interval_minimum():
    def ch(low):
        return {"min": 50.0 - low, "max": 50.0, "mean": 49.0, "context_median": 50.0, "context_sigma": 1.0}

    v = mock.verdict_from_facts({"channels": {"temp_feed": ch(15), "temp_return": ch(8)}})
    assert (v["channels_coherent"], v["likely_sensor_artifact"], v["confidence_real_anomaly"]) == ("yes", "no", 3)


def test_mock_strong_confidence_needs_more_than_six_sigma():
    assert mock.verdict_from_facts(_facts(6.0, 9))["confidence_real_anomaly"] == 2
    assert mock.verdict_from_facts(_facts(6.01, 9))["confidence_real_anomaly"] == 3


def test_parse_ignores_braces_outside_the_code_fence():
    raw = "Note {draft}: see below\n```json\n" + json.dumps(GOOD) + "\n```\nThanks {end}"
    assert parse_verdict(raw) == GOOD


def test_parse_repairs_two_missing_closing_braces():
    raw = '{"channels_coherent": "yes", "likely_sensor_artifact": "no", "confidence_real_anomaly": 2, "extra": {"a": 1'
    v = parse_verdict(raw)
    assert v["channels_coherent"] == "yes" and v["confidence_real_anomaly"] == 2


@pytest.mark.parametrize("raw_conf, expected", [("3", 3), ("3.0", 3), (2.6, 2), (1.5, 1), ("1e9", 3), (True, 1)])
def test_confidence_accepts_numeric_strings(raw_conf, expected):
    assert normalize({"confidence_real_anomaly": raw_conf})["confidence_real_anomaly"] == expected


def test_is_rate_limit_variants():
    class StatusCode429(Exception):
        status_code = 429

    assert gemini.is_rate_limit(StatusCode429("too many"))
    assert gemini.is_rate_limit(Exception("Rate limit reached for model"))
    assert not gemini.is_rate_limit(Exception("400 invalid argument"))


def test_gemini_adds_up_tokens_across_calls():
    client = StubClient([StubResponse(json.dumps(GOOD), tokens=10), StubResponse(json.dumps(GOOD), tokens=5)])
    arb = gemini.GeminiArbiter("YOUR_API_KEY", client=client, sleep=lambda s: None)
    arb.respond("p", b"", {})
    arb.respond("p", b"", {})
    assert arb.total_tokens == 15


def test_interval_facts_context_excludes_the_interval():
    n = 400
    values = np.where(np.arange(n) % 2 == 0, 40.0, 42.0)
    values[200:224] = 60.0
    df = pd.DataFrame({"temp_return": values, "temp_feed": values, "temp_diff": values})
    facts = panels.interval_facts(df, [200, 223], physics_hours=0)
    st = facts["channels"]["temp_return"]
    assert (st["min"], st["max"], st["mean"]) == (60.0, 60.0, 60.0)
    # context = 48 h on each side: half 40s, half 42s -> median 41, MAD 1
    assert st["context_median"] == 41.0
    assert st["context_sigma"] == pytest.approx(1.4826)


def test_stage2_reports_physics_hours_and_counts_fallbacks(tmp_path):
    df = _df()
    arb = CountingArbiter([RateLimited("slow down"), json.dumps(GOOD), "not json"])
    res = run_stage2(df, _stage1(len(df)), arb, str(tmp_path), stability_n=0)
    assert [r["facts"]["physics_hours"] for r in res.records] == [11, 0, 21]
    assert res.records[0]["verdict"]["visible_evidence"] == "api_error: RateLimited (429)"
    assert res.records[2]["verdict"]["visible_evidence"] == "parse_error"
    assert res.summary["fallback_verdicts"] == 2
    assert res.labels == ["tier_3", "tier_2", "tier_1", "tier_3"]  # fallbacks never change a tier


def test_stability_counts_rerun_fallbacks(tmp_path):
    df = _df()
    arb = CountingArbiter([json.dumps(GOOD)] * 3 + [RateLimited(), json.dumps(GOOD), "garbage"])
    res = run_stage2(df, _stage1(len(df)), arb, str(tmp_path), stability_n=3)
    assert res.summary["fallback_verdicts"] == 0
    assert res.report["stability"] == {"n": 3, "same_coherent": 1, "same_confidence": 1, "fallbacks": 2}


def test_error_code_must_be_an_integer():
    class GrpcStyle(Exception):
        def code(self):
            return "secret detail"

    v = __import__("heatnet.arbiter.run", fromlist=["_ask"])._ask(CountingArbiter([GrpcStyle("x")]), "p", b"\x89PNG", {})
    assert v["visible_evidence"] == "api_error: GrpcStyle"
