"""Optional real arbiter: Google Gemini, enabled with ``ARBITER_PROVIDER=gemini``.

Settings that worked in practice: temperature 0, JSON response mode, and an
explicit thinking budget (without it, long reasoning could truncate the JSON
answer). Rate-limit errors are retried with 30 / 60 / 120 s backoff; any
other error is raised to the caller, which records a safe "unclear" verdict.
"""

from __future__ import annotations

import time
from collections.abc import Callable

DEFAULT_MODEL = "gemini-3-flash-preview"
BACKOFF_SECONDS = (30, 60, 120)


def is_rate_limit(exc: BaseException) -> bool:
    if getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429:
        return True
    text = str(exc).lower()
    return "429" in text or "resource_exhausted" in text or "rate limit" in text or "quota" in text


def build_request(prompt: str, image_png: bytes, max_output_tokens: int = 8192, thinking_budget: int = 2048) -> tuple[list, dict]:
    """Contents and config in the plain-dict form the google-genai SDK accepts."""
    contents = [{
        "role": "user",
        "parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": "image/png", "data": image_png}},
        ],
    }]
    config = {
        "temperature": 0,
        "max_output_tokens": max_output_tokens,
        "thinking_config": {"thinking_budget": thinking_budget},
        "response_mime_type": "application/json",
    }
    return contents, config


class GeminiArbiter:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, client=None,
                 sleep: Callable[[float], None] = time.sleep, backoff: tuple[float, ...] = BACKOFF_SECONDS):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is empty")
        if client is None:  # pragma: no cover - real network client
            try:
                from google import genai
            except ImportError as exc:
                raise ImportError("The Gemini arbiter needs the 'gemini' extra: pip install -e '.[gemini]'") from exc
            client = genai.Client(api_key=api_key)
        self.client = client
        self.model = model
        self.sleep = sleep
        self.backoff = tuple(backoff)
        self.name = f"gemini ({model})"
        self.total_tokens = 0

    def respond(self, prompt: str, image_png: bytes, facts: dict) -> str:
        contents, config = build_request(prompt, image_png)
        for attempt in range(len(self.backoff) + 1):
            try:
                response = self.client.models.generate_content(model=self.model, contents=contents, config=config)
            except Exception as exc:
                if is_rate_limit(exc) and attempt < len(self.backoff):
                    self.sleep(self.backoff[attempt])
                    continue
                raise
            usage = getattr(response, "usage_metadata", None)
            self.total_tokens += int(getattr(usage, "total_token_count", 0) or 0)
            return response.text or ""
        raise AssertionError("unreachable")  # pragma: no cover
