from __future__ import annotations

import time
from typing import Any

from harness.http_client import HttpClient, HttpResult

MODEL_PRICES_USD_PER_MILLION = {
    "gpt-6-luna": {"input": 0.10, "output": 0.50},
    "openai/gpt-oss-20b": {"input": 0.17, "output": 0.36},
    "openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
    "gemma-4-26b-a4b-it": {"input": 0.0, "output": 0.0},
}


def extract_usage(body: Any) -> dict[str, int | None] | None:
    """Read token counts from an OpenAI, Groq, or Gemini completion body."""

    payload = _unwrap_body(body)
    if payload is None:
        return None
    usage = payload.get("usage")
    if isinstance(usage, dict):
        parsed = _from_openai_usage(usage)
        if parsed is not None:
            return parsed
    metadata = payload.get("usageMetadata")
    if not isinstance(metadata, dict):
        metadata = payload.get("usage_metadata")
    if isinstance(metadata, dict):
        return _from_gemini_usage(metadata)
    return None


def aggregate_usage(events: list[dict[str, int | None] | None]) -> dict[str, int | None]:
    """Sum token counts across chat rounds. Missing usage yields None totals."""

    if not events or any(event is None for event in events):
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "reasoning_tokens": None,
            "total_tokens": None,
        }
    present = [event for event in events if event is not None]
    prompt = _sum_field(present, "prompt_tokens")
    completion = _sum_field(present, "completion_tokens")
    reasoning = _sum_optional(present, "reasoning_tokens")
    total = _sum_field(present, "total_tokens")
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
    }


def estimated_cost_usd(
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> float | None:
    """USD estimate from the static price table, or None when the model is unpriced."""

    prices = MODEL_PRICES_USD_PER_MILLION.get(model)
    if prices is None or prompt_tokens is None or completion_tokens is None:
        return None
    cost = (prompt_tokens * prices["input"] + completion_tokens * prices["output"]) / 1_000_000
    return round(cost, 10)


def empty_token_fields() -> dict[str, int | None]:
    """Token fields used when a trial made no recorded chat completions."""

    return {
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "total_tokens": None,
    }


class MeteredChatClient:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.reset()

    def reset(self) -> None:
        """Clear per-trial chat counters."""

        self.llm_calls = 0
        self.llm_latency_s = 0.0
        self.usage_events: list[dict[str, int | None] | None] = []

    def complete(self, messages: list[dict], model: str) -> str:
        """Forward one completion and record latency, calls, and usage."""

        started = time.perf_counter()
        try:
            return self.inner.complete(messages, model=model)
        finally:
            self.llm_latency_s += time.perf_counter() - started
            http_calls = getattr(self.inner, "last_http_calls", None)
            self.llm_calls += int(http_calls) if isinstance(http_calls, int) and http_calls > 0 else 1
            events = getattr(self.inner, "last_usage_events", None)
            if isinstance(events, list) and events:
                self.usage_events.extend(events)
            else:
                usage = getattr(self.inner, "last_usage", None)
                self.usage_events.append(usage if isinstance(usage, dict) else None)

    def snapshot(self) -> dict[str, Any]:
        """Token and LLM timing fields for the current trial."""

        tokens = aggregate_usage(self.usage_events)
        return {
            **tokens,
            "llm_calls": self.llm_calls,
            "llm_latency_s": round(self.llm_latency_s, 6),
        }


class MeteredHttpClient:
    def __init__(self, inner: HttpClient) -> None:
        self.inner = inner
        self.reset()

    def reset(self) -> None:
        """Clear per-trial FHIR counters."""

        self.fhir_calls = 0
        self.fhir_latency_s = 0.0

    def request(
        self,
        method: str,
        url: str,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> HttpResult:
        result = self.inner.request(method, url, body=body, headers=headers, timeout=timeout)
        self.fhir_calls += 1
        self.fhir_latency_s += float(result.elapsed_ms) / 1000.0
        return result


def _unwrap_body(body: Any) -> dict | None:
    if isinstance(body, list):
        for item in body:
            found = _unwrap_body(item)
            if found is not None:
                return found
        return None
    if isinstance(body, dict):
        return body
    return None


def _from_openai_usage(usage: dict) -> dict[str, int | None] | None:
    prompt = _as_int(usage.get("prompt_tokens", usage.get("input_tokens")))
    completion = _as_int(usage.get("completion_tokens", usage.get("output_tokens")))
    total = _as_int(usage.get("total_tokens"))
    reasoning = _reasoning_tokens(usage)
    if prompt is None and completion is None and total is None and reasoning is None:
        return None
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
    }


def _from_gemini_usage(usage: dict) -> dict[str, int | None] | None:
    prompt = _as_int(usage.get("promptTokenCount", usage.get("prompt_token_count")))
    candidates = _as_int(usage.get("candidatesTokenCount", usage.get("candidates_token_count")))
    thoughts = _as_int(usage.get("thoughtsTokenCount", usage.get("thoughts_token_count")))
    total = _as_int(usage.get("totalTokenCount", usage.get("total_token_count")))
    completion = candidates
    if thoughts is not None:
        completion = (candidates or 0) + thoughts
    if prompt is None and completion is None and total is None and thoughts is None:
        return None
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": thoughts,
        "total_tokens": total,
    }


def _reasoning_tokens(usage: dict) -> int | None:
    direct = _as_int(usage.get("reasoning_tokens"))
    if direct is not None:
        return direct
    for key in ("completion_tokens_details", "output_tokens_details"):
        details = usage.get(key)
        if isinstance(details, dict):
            found = _as_int(details.get("reasoning_tokens"))
            if found is not None:
                return found
    return None


def _sum_field(events: list[dict[str, int | None]], key: str) -> int | None:
    values = [event.get(key) for event in events]
    if any(value is None for value in values):
        return None
    return int(sum(int(value) for value in values))


def _sum_optional(events: list[dict[str, int | None]], key: str) -> int | None:
    values = [event.get(key) for event in events if event.get(key) is not None]
    if not values:
        return None
    return int(sum(int(value) for value in values))


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None
