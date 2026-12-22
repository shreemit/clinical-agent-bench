from harness.http_client import HttpResult
from harness.trial_metrics import (
    MeteredChatClient,
    MeteredHttpClient,
    aggregate_usage,
    estimated_cost_usd,
    extract_usage,
)
from runners.baseline import OpenAIChatClient


def test_extract_usage_from_openai_groq_and_gemini_shapes():
    openai = extract_usage(
        {
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
            }
        }
    )
    assert openai == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "reasoning_tokens": None,
        "total_tokens": 18,
    }
    groq = extract_usage(
        {
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 9,
                "total_tokens": 29,
                "completion_tokens_details": {"reasoning_tokens": 4},
            }
        }
    )
    assert groq["reasoning_tokens"] == 4
    gemini_openai = extract_usage(
        {
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 3,
                "total_tokens": 8,
                "completion_tokens_details": {"reasoning_tokens": 1},
            }
        }
    )
    assert gemini_openai["prompt_tokens"] == 5
    gemini_native = extract_usage(
        [
            {
                "usageMetadata": {
                    "promptTokenCount": 13,
                    "candidatesTokenCount": 6,
                    "thoughtsTokenCount": 2,
                    "totalTokenCount": 21,
                }
            }
        ]
    )
    assert gemini_native == {
        "prompt_tokens": 13,
        "completion_tokens": 8,
        "reasoning_tokens": 2,
        "total_tokens": 21,
    }
    assert extract_usage({"choices": []}) is None
    assert extract_usage("nope") is None


def test_aggregate_usage_sums_rounds_and_none_when_missing():
    totals = aggregate_usage(
        [
            {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "reasoning_tokens": 1,
                "total_tokens": 14,
            },
            {
                "prompt_tokens": 12,
                "completion_tokens": 6,
                "reasoning_tokens": 2,
                "total_tokens": 18,
            },
        ]
    )
    assert totals == {
        "prompt_tokens": 22,
        "completion_tokens": 10,
        "reasoning_tokens": 3,
        "total_tokens": 32,
    }
    missing = aggregate_usage(
        [
            {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "reasoning_tokens": None,
                "total_tokens": 14,
            },
            None,
        ]
    )
    assert missing["prompt_tokens"] is None
    assert missing["total_tokens"] is None
    none = aggregate_usage([None, None])
    assert none["completion_tokens"] is None
    no_reasoning = aggregate_usage(
        [
            {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "reasoning_tokens": None,
                "total_tokens": 2,
            }
        ]
    )
    assert no_reasoning["reasoning_tokens"] is None
    assert no_reasoning["total_tokens"] == 2


def test_estimated_cost_uses_static_prices_or_none():
    cost = estimated_cost_usd("gpt-6-luna", 1_000_000, 1_000_000)
    assert cost == 0.6
    groq = estimated_cost_usd("openai/gpt-oss-20b", 1_000_000, 0)
    assert groq == 0.17
    gemma = estimated_cost_usd("gemma-4-26b-a4b-it", 100, 50)
    assert gemma == 0.0
    assert estimated_cost_usd("unknown-model", 10, 10) is None
    assert estimated_cost_usd("gpt-6-luna", None, 10) is None


def test_chat_client_records_usage_across_rounds():
    bodies = [
        {
            "choices": [{"message": {"content": "GET http://fhir.test/Patient"}}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
        },
        {
            "choices": [{"message": {"content": "FINISH\n[]"}}],
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 3,
                "total_tokens": 12,
                "reasoning_tokens": 1,
            },
        },
    ]

    class FakeHttp:
        def __init__(self):
            self.calls = 0

        def request(self, method, url, body=None, headers=None, timeout=None):
            payload = bodies[self.calls]
            self.calls += 1
            return HttpResult(200, payload, {}, 5)

    client = OpenAIChatClient(api_key="test-key", http=FakeHttp())
    meter = MeteredChatClient(client)
    meter.complete([{"role": "user", "content": "hi"}], model="gpt-6-luna")
    meter.complete([{"role": "user", "content": "again"}], model="gpt-6-luna")
    snap = meter.snapshot()
    assert snap["llm_calls"] == 2
    assert snap["prompt_tokens"] == 17
    assert snap["completion_tokens"] == 5
    assert snap["reasoning_tokens"] == 1
    assert snap["total_tokens"] == 22
    assert snap["llm_latency_s"] >= 0


def test_missing_usage_on_chat_client_is_none():
    class FakeHttp:
        def request(self, method, url, body=None, headers=None, timeout=None):
            return HttpResult(200, {"choices": [{"message": {"content": "FINISH\n[]"}}]}, {}, 1)

    meter = MeteredChatClient(OpenAIChatClient(api_key="test-key", http=FakeHttp()))
    meter.complete([{"role": "user", "content": "hi"}], model="gpt-6-luna")
    snap = meter.snapshot()
    assert snap["llm_calls"] == 1
    assert snap["prompt_tokens"] is None
    assert estimated_cost_usd("gpt-6-luna", snap["prompt_tokens"], snap["completion_tokens"]) is None


def test_metered_http_counts_fhir_calls_and_latency():
    class Inner:
        def request(self, method, url, body=None, headers=None, timeout=None):
            return HttpResult(200, {"ok": True}, {}, 25)

    meter = MeteredHttpClient(Inner())
    meter.request("GET", "http://fhir.test/Patient")
    meter.request("POST", "http://fhir.test/Observation", body={})
    assert meter.fhir_calls == 2
    assert meter.fhir_latency_s == 0.05
    meter.reset()
    assert meter.fhir_calls == 0
    assert meter.fhir_latency_s == 0.0
