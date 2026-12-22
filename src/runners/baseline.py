from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Protocol
from urllib.parse import quote, urlsplit, urlunsplit

from agent.fhir_rules import bundle_resources, parse_mrn
from analysis.agreement import agreement_counts, format_agreement
from fhir.snapshot_reset import DEFAULT_READY_TIMEOUT_S, restore_snapshot
from graders.refsol_grader import grade_with_refsol, load_refsol, refsol_skip_message
from graders.state_collector import (
    created_keys_from_calls,
    known_keys_from_calls,
    patient_bundles_for_grade,
    snapshot_patient,
)
from graders.state_diff_grader import gold_spec_for_task, grade_trial_state
from graders.answer_grader import grade_final_answer, task_passed
from harness.exec_harness import ExecHarness
from harness.http_client import HttpClient, UrllibHttpClient, is_transient_transport
from harness.trial_metrics import (
    MeteredChatClient,
    MeteredHttpClient,
    estimated_cost_usd,
    extract_usage,
)
from harness.types import AgentAction, TaskCase, ToolObservation, UnrecognizedAction
from proxy.fault_proxy import FAULT_TYPES, MITIGATION_MODES, FaultProxy
from tasks_io import load_task_file, repo_root

logger = logging.getLogger(__name__)

PROVIDERS = ("openai", "groq", "gemini")
DEFAULT_MODEL = "gpt-6-luna"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-20b"
GEMINI_DEFAULT_MODEL = "gemma-4-26b-a4b-it"
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
API_URL = OPENAI_API_URL
GROQ_RATE_LIMIT_RETRIES = 3
GROQ_RATE_LIMIT_WAIT_CAP_S = 30.0
GROQ_RATE_LIMIT_DEFAULT_WAIT_S = 1.0
GEMINI_RATE_LIMIT_RETRIES = 6
GEMINI_BACKOFF_CAP_S = 60.0
DEFAULT_MAX_COMPLETION_TOKENS = 4096
GEMINI_MAX_COMPLETION_TOKENS = 8192
GEMINI_TOKEN_FIELD = "max_completion_tokens"
DEFAULT_LENGTH_RETRY_TOKENS = 8192
TRANSPORT_RETRIES = 2
TRANSPORT_WAIT_S = 1.0
_ACTION_KINDS = ("GET", "POST", "PUT", "FINISH")
_HEX = set("0123456789abcdefABCDEF")
_ACTION_LINE = re.compile(r"^(GET|POST|PUT|DELETE)\s+\S", re.IGNORECASE)
_FINISH_LINE = re.compile(r"^FINISH\b", re.IGNORECASE)
_FOLLOWING_ACTION = re.compile(r"\s+(GET|POST|PUT|DELETE|FINISH)\b", re.IGNORECASE)
_THOUGHT_BLOCK = re.compile(r"\s*<thought>.*?</thought>\s*", re.IGNORECASE | re.DOTALL)
_THOUGHT_OPEN = re.compile(r"\s*<thought>", re.IGNORECASE)
_RETRY_DELAY = re.compile(r"^(\d+(?:\.\d+)?)s$", re.IGNORECASE)
_DISTRIBUTION = "clinical-agent-bench-exec"
_USER_AGENT_VERSION_FALLBACK = "0.1.0"

_PROVIDER_CONFIG = {
    "openai": {
        "url": OPENAI_API_URL,
        "env": "OPENAI_API_KEY",
        "model": DEFAULT_MODEL,
        "reasoning_effort": True,
        "rate_limit_retries": 0,
        "send_temperature": True,
        "token_field": "max_completion_tokens",
    },
    "groq": {
        "url": GROQ_API_URL,
        "env": "GROQ_API_KEY",
        "model": GROQ_DEFAULT_MODEL,
        "reasoning_effort": False,
        "rate_limit_retries": GROQ_RATE_LIMIT_RETRIES,
        "send_temperature": True,
        "token_field": "max_completion_tokens",
    },
    "gemini": {
        "url": GEMINI_API_URL,
        "env": "GEMINI_API_KEY",
        "model": GEMINI_DEFAULT_MODEL,
        "reasoning_effort": False,
        "rate_limit_retries": GEMINI_RATE_LIMIT_RETRIES,
        "send_temperature": False,
        "token_field": GEMINI_TOKEN_FIELD,
    },
}


class MissingApiKeyError(RuntimeError):
    pass


class ChatClient(Protocol):
    def complete(self, messages: list[dict], model: str) -> str: ...


def require_api_key(env_var: str = "OPENAI_API_KEY") -> str:
    """Return the named API key or raise MissingApiKeyError."""

    return _api_key_or_raise(os.environ.get(env_var) or "", env_var)


def _api_key_or_raise(key: str, env_var: str) -> str:
    """Return a single-line key, or raise without including the key."""

    if "\r" in key or "\n" in key:
        raise MissingApiKeyError(
            f"{env_var} contains a carriage return or line feed. Export a single-line key."
        )
    stripped = key.strip()
    if not stripped:
        raise MissingApiKeyError(f"{env_var} is not set. Export it before running the baseline.")
    return stripped


def default_model(provider: str) -> str:
    """Model used when --model is omitted."""

    return _provider_config(provider)["model"]


def chat_user_agent() -> str:
    """User-Agent sent on every chat completion request."""

    try:
        package_version = version(_DISTRIBUTION)
    except PackageNotFoundError:
        package_version = _USER_AGENT_VERSION_FALLBACK
    return f"clinical-agent-bench/{package_version}"


class OpenAIChatClient:
    def __init__(
        self,
        api_key: str | None = None,
        http: HttpClient | None = None,
        reasoning_effort: str | None = "none",
        provider: str = "openai",
        sleep: Callable[[float], None] | None = None,
        max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
        length_retry_tokens: int = DEFAULT_LENGTH_RETRY_TOKENS,
    ) -> None:
        config = _provider_config(provider)
        env_var = config["env"]
        if api_key is None:
            self.api_key = require_api_key(env_var)
        else:
            self.api_key = _api_key_or_raise(api_key, env_var)
        if max_completion_tokens < 1:
            raise ValueError("max_completion_tokens must be at least 1")
        if length_retry_tokens < 0:
            raise ValueError("length_retry_tokens must be at least 0")
        self.provider = provider
        self.api_url = config["url"]
        self.send_reasoning_effort = _send_reasoning_effort(provider, config, reasoning_effort)
        self.send_temperature = bool(config.get("send_temperature", True))
        self.token_field = str(config.get("token_field", "max_completion_tokens"))
        self.rate_limit_retries = int(config["rate_limit_retries"])
        self.max_completion_tokens = max_completion_tokens if provider in ("groq", "gemini") else None
        self.length_retry_tokens = length_retry_tokens
        self.http = http if http is not None else UrllibHttpClient()
        self.reasoning_effort = None if provider == "gemini" and (
            not reasoning_effort or reasoning_effort == "none"
        ) else reasoning_effort
        self._sleep = time.sleep if sleep is None else sleep
        self.last_usage = None
        self.last_usage_events: list[dict | None] = []
        self.last_http_calls = 0

    def complete(self, messages: list[dict], model: str) -> str:
        """Send one chat completion and return the assistant text."""

        self.last_usage = None
        self.last_usage_events = []
        self.last_http_calls = 0
        token_cap = self.max_completion_tokens
        length_retried = False
        while True:
            result = self._request_completion(messages, model, token_cap)
            self._record_usage(result)
            if (
                not length_retried
                and token_cap is not None
                and self.length_retry_tokens > token_cap
                and _finish_reason(result) == "length"
            ):
                length_retried = True
                token_cap = self.length_retry_tokens
                logger.warning(
                    "chat completion stopped early (finish_reason=length); "
                    "retrying with max_completion_tokens=%s",
                    token_cap,
                )
                continue
            return _completion_text(result)

    def _record_usage(self, result: Any) -> None:
        """Keep usage from the latest completion response."""

        usage = extract_usage(getattr(result, "body", None))
        self.last_usage_events.append(usage)
        self.last_usage = usage
        counted = getattr(result, "http_calls", None)
        self.last_http_calls += int(counted) if isinstance(counted, int) and counted > 0 else 1

    def _request_completion(self, messages: list[dict], model: str, max_tokens: int | None) -> Any:
        """POST one completion, retrying rate limits and transient transport errors."""

        body = _completion_body(
            messages,
            model,
            self.reasoning_effort,
            self.send_reasoning_effort,
            self.send_temperature,
            max_tokens,
            self.token_field,
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": chat_user_agent(),
        }
        attempt = 0
        transport_attempt = 0
        http_calls = 0
        while True:
            result = self.http.request("POST", self.api_url, body=body, headers=headers)
            http_calls += 1
            result.http_calls = http_calls
            if (
                result.status == 0
                and transport_attempt < TRANSPORT_RETRIES
                and is_transient_transport(result.body)
            ):
                transport_attempt += 1
                logger.warning(
                    "chat transport error; retrying in %.2fs (%s/%s)",
                    TRANSPORT_WAIT_S,
                    transport_attempt,
                    TRANSPORT_RETRIES,
                )
                self._sleep(TRANSPORT_WAIT_S)
                continue
            if _is_daily_quota(result.body):
                raise RuntimeError(_daily_quota_message(result.body))
            retryable = _retryable_limit(result) or (
                self.provider == "gemini" and _is_unavailable(result)
            )
            if attempt >= self.rate_limit_retries or not retryable:
                return result
            attempt += 1
            if self.provider == "gemini":
                wait = _gemini_wait(result, attempt)
            else:
                wait = _retry_after_seconds(result.headers)
            logger.warning(
                "%s rate limit (HTTP %s); retrying in %.2fs (%s/%s)",
                self.provider,
                result.status,
                wait,
                attempt,
                self.rate_limit_retries,
            )
            self._sleep(wait)


def _provider_config(provider: str) -> dict[str, Any]:
    """Endpoint, key variable, and request options for one provider."""

    try:
        return _PROVIDER_CONFIG[provider]
    except KeyError as error:
        raise ValueError(f"unknown provider {provider}") from error


def _send_reasoning_effort(provider: str, config: dict[str, Any], reasoning_effort: str | None) -> bool:
    """Whether this request should include reasoning_effort."""

    if provider == "gemini":
        return bool(reasoning_effort) and reasoning_effort != "none"
    return bool(config["reasoning_effort"]) and bool(reasoning_effort)


def _completion_body(
    messages: list[dict],
    model: str,
    reasoning_effort: str | None,
    send_reasoning_effort: bool,
    send_temperature: bool,
    max_completion_tokens: int | None,
    token_field: str,
) -> dict[str, Any]:
    """JSON body for one chat completion."""

    body: dict[str, Any] = {"model": model, "messages": messages}
    if send_reasoning_effort and reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if send_temperature and (not send_reasoning_effort or reasoning_effort in (None, "none")):
        body["temperature"] = 0
    if max_completion_tokens is not None:
        body[token_field] = max_completion_tokens
    return body


def _retryable_limit(result: Any) -> bool:
    """True for a Groq 429, or a 413 whose request still fits the token limit."""

    if result.status == 429:
        return True
    return result.status == 413 and _temporary_token_overflow(result.body)


def _temporary_token_overflow(body: Any) -> bool:
    """True when a 413 asks for no more tokens than the stated limit."""

    error = _error_object(body)
    if error is None or error.get("code") != "rate_limit_exceeded":
        return False
    requested, limit = _token_counts(str(error.get("message") or ""))
    if requested is None or limit is None:
        return False
    return requested <= limit


def _token_counts(message: str) -> tuple[int | None, int | None]:
    """Requested and limit token counts named in a rate-limit message."""

    requested = re.search(r"Requested\s+(\d+)", message, re.IGNORECASE)
    limit = re.search(r"Limit\s+(\d+)", message, re.IGNORECASE)
    return (
        int(requested.group(1)) if requested else None,
        int(limit.group(1)) if limit else None,
    )


def _finish_reason(result: Any) -> str | None:
    """finish_reason from a 200 completion, or None."""

    if result.status != 200 or not isinstance(result.body, dict):
        return None
    try:
        choice = result.body["choices"][0]
    except (KeyError, IndexError, TypeError):
        return None
    if not isinstance(choice, dict):
        return None
    reason = choice.get("finish_reason")
    if reason is None:
        return None
    return str(reason)


def _completion_text(result: Any) -> str:
    """Assistant text, a recovered action, or an error for a bad response."""

    if result.status == 0:
        raise RuntimeError(_transport_error(result.body))
    if result.status == 400 and _is_tool_use_failed(result.body):
        recovered = _recover_tool_action(result.body)
        if recovered is not None:
            logger.warning("recovered chat action from HTTP 400 tool_use_failed")
            return recovered
        raise RuntimeError("chat completion failed with HTTP 400: tool_use_failed")
    if result.status == 413:
        raise RuntimeError(_too_large_message(result.body))
    if result.status != 200 or not isinstance(result.body, dict):
        raise RuntimeError(f"chat completion failed with HTTP {result.status}: {result.body}")
    return _message_content(result.body)


def _transport_error(body: Any) -> str:
    """Wording for an HTTP client status of 0."""

    if isinstance(body, dict) and "error" in body:
        return f"transport error: {body['error']}"
    return f"transport error: {body}"


def _too_large_message(body: Any) -> str:
    """HTTP 413 wording, naming counts when the request cannot fit."""

    error = _error_object(body)
    message = str(error.get("message") or "") if error else ""
    requested, limit = _token_counts(message)
    if requested is not None and limit is not None and requested > limit:
        return (
            f"chat completion failed with HTTP 413: requested {requested} tokens "
            f"exceeds limit {limit}"
        )
    if error and error.get("code") == "rate_limit_exceeded":
        return f"chat completion failed with HTTP 413: rate_limit_exceeded: {message}"
    return f"chat completion failed with HTTP 413: {body}"


def _error_object(body: Any) -> dict | None:
    """Provider error object, when the body has one. A JSON list is unwrapped."""

    if isinstance(body, list):
        for item in body:
            found = _error_object(item)
            if found is not None:
                return found
        return None
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    if isinstance(error, dict):
        return error
    if isinstance(error, list):
        return _error_object(error)
    return None


def _is_daily_quota(body: Any) -> bool:
    """True when the error is a daily cap rather than a per-minute limit."""

    error = _error_object(body)
    if error is None:
        return False
    blob = " ".join(str(error.get(key) or "") for key in ("code", "status", "message"))
    lowered = blob.lower()
    return "quota_exceeded" in lowered or "per day" in lowered or "perday" in lowered


def _daily_quota_message(body: Any) -> str:
    """Stable wording a caller can match when the daily cap is exhausted."""

    error = _error_object(body)
    message = str(error.get("message") or "").strip() if error else ""
    if message:
        return f"daily quota exceeded: {message}"
    return "daily quota exceeded"


def _is_unavailable(result: Any) -> bool:
    """True for HTTP 503 or a Google UNAVAILABLE error."""

    if result.status == 503:
        return True
    error = _error_object(result.body)
    if error is None:
        return False
    if str(error.get("status") or "").upper() == "UNAVAILABLE":
        return True
    code = error.get("code")
    return code == 503 or str(code) == "503"


def _retry_delay_from_body(body: Any) -> float | None:
    """Seconds from error.details[].retryDelay, such as '37s'."""

    error = _error_object(body)
    if error is None:
        return None
    details = error.get("details")
    if not isinstance(details, list):
        return None
    for detail in details:
        if not isinstance(detail, dict):
            continue
        raw = detail.get("retryDelay")
        if not isinstance(raw, str):
            continue
        match = _RETRY_DELAY.match(raw.strip())
        if match:
            return float(match.group(1))
    return None


def _gemini_wait(result: Any, attempt: int) -> float:
    """Wait from Retry-After, then retryDelay, otherwise exponential backoff."""

    header = _parse_retry_after(_header_retry_after(result.headers))
    if header is not None and math.isfinite(header) and header >= 0:
        wait = header
    else:
        body_wait = _retry_delay_from_body(result.body)
        if body_wait is not None and math.isfinite(body_wait) and body_wait >= 0:
            wait = body_wait
        else:
            wait = float(2 ** (attempt - 1))
    if wait > GEMINI_BACKOFF_CAP_S:
        return GEMINI_BACKOFF_CAP_S
    return wait


def _message_content(body: dict) -> str:
    """Return message content when the completion finished cleanly."""

    try:
        choice = body["choices"][0]
        message = choice["message"]
        content = message["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(f"chat completion response has no message: {body}") from error
    finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
    if finish_reason not in (None, "stop"):
        raise RuntimeError(_early_stop_message(finish_reason, body))
    if content is None or (isinstance(content, str) and not content.strip()):
        shown = "missing" if finish_reason is None else finish_reason
        raise RuntimeError(f"chat completion content is empty (finish_reason={shown})")
    if not isinstance(content, str):
        raise RuntimeError(f"chat completion content is not text: {content!r}")
    content = strip_leading_thought(content)
    if not content.strip():
        shown = "missing" if finish_reason is None else finish_reason
        raise RuntimeError(f"chat completion content is empty (finish_reason={shown})")
    return content


def _early_stop_message(finish_reason: Any, body: dict) -> str:
    """Error for a completion that did not finish with stop."""

    tokens = _reasoning_tokens(body)
    if tokens is None:
        return f"chat completion stopped early (finish_reason={finish_reason})"
    return (
        f"chat completion stopped early (finish_reason={finish_reason}, "
        f"reasoning_tokens={tokens})"
    )


def _reasoning_tokens(body: dict) -> int | None:
    """Reasoning token count from a completion usage object."""

    usage = body.get("usage")
    if not isinstance(usage, dict):
        return None
    direct = usage.get("reasoning_tokens")
    if isinstance(direct, int):
        return direct
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
        return details["reasoning_tokens"]
    return None


def _is_tool_use_failed(body: Any) -> bool:
    """True when the provider rejected a tool call the client did not ask for."""

    error = _error_object(body)
    return error is not None and error.get("code") == "tool_use_failed"


def _recover_tool_action(body: Any) -> str | None:
    """Action text recovered from tool_use_failed, or None."""

    error = _error_object(body)
    if error is None:
        return None
    text = _action_text(error.get("failed_generation"))
    if text is None:
        return None
    try:
        parse_model_action(text)
    except (ValueError, json.JSONDecodeError):
        return None
    return text


def _action_text(raw: Any) -> str | None:
    """Turn failed_generation into one GET, POST, PUT, or FINISH action."""

    if isinstance(raw, str):
        text = raw.strip()
        if _leading_action(text):
            return text
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        return _action_text(parsed)
    if isinstance(raw, dict):
        if "arguments" in raw:
            return _action_from_arguments(raw.get("arguments"))
        return _action_from_arguments(raw)
    return None


def _leading_action(text: str) -> bool:
    """True when the first token is an action verb."""

    if not text:
        return False
    head = text.splitlines()[0].strip().split(" ", 1)[0].upper()
    return head in _ACTION_KINDS


def _action_from_arguments(arguments: Any) -> str | None:
    """Build an action from tool arguments."""

    if isinstance(arguments, str):
        text = arguments.strip()
        return text if _leading_action(text) else None
    if not isinstance(arguments, dict):
        return None
    action = str(arguments.get("action") or "").strip().upper()
    if action not in _ACTION_KINDS:
        return None
    if action == "FINISH":
        payload = _argument_payload(arguments)
        if payload is None:
            return "FINISH"
        rendered = payload if isinstance(payload, str) else json.dumps(payload)
        return f"FINISH\n{rendered}"
    url = arguments.get("url")
    if not isinstance(url, str) or not url.strip():
        return None
    line = f"{action} {url.strip()}"
    if action == "GET":
        return line
    payload = _argument_payload(arguments)
    if payload is None:
        return None
    rendered = payload if isinstance(payload, str) else json.dumps(payload)
    return f"{line}\n{rendered}"


def _argument_payload(arguments: dict) -> Any:
    """Body or payload field from tool arguments."""

    if "body" in arguments:
        return arguments["body"]
    if "payload" in arguments:
        return arguments["payload"]
    return None


def _header_retry_after(headers: dict[str, str] | None) -> str:
    """Retry-After header value, or an empty string when it is absent."""

    for key, value in (headers or {}).items():
        if key.lower() == "retry-after":
            return str(value).strip()
    return ""


def _retry_after_seconds(headers: dict[str, str] | None) -> float:
    """Seconds to wait after a Groq rate limit, capped so one wait cannot stall a trial."""

    wait = _parse_retry_after(_header_retry_after(headers))
    if wait is None or not math.isfinite(wait) or wait < 0:
        return GROQ_RATE_LIMIT_DEFAULT_WAIT_S
    if wait > GROQ_RATE_LIMIT_WAIT_CAP_S:
        return GROQ_RATE_LIMIT_WAIT_CAP_S
    return wait


def _parse_retry_after(raw: str) -> float | None:
    """Retry-After as seconds, or None when the header is missing or not a delay."""

    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (parsed - datetime.now(timezone.utc)).total_seconds()


def load_task_ids(path: Path) -> list[str]:
    """Read task ids, ignoring blank lines and comments."""

    ids: list[str] = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.append(line)
    return ids


@lru_cache(maxsize=1)
def fhir_function_definitions() -> str:
    """MedAgentBench function list, JSON-encoded the way the upstream prompt embeds it."""

    path = repo_root() / "vendor" / "medagentbench" / "funcs_v1.json"
    return json.dumps(json.loads(path.read_text()))


def system_prompt(fhir_api_base: str) -> str:
    """Instructions for one FHIR action per reply, including the function list."""

    base = fhir_api_base.rstrip("/") + "/"
    functions = fhir_function_definitions()
    return (
        "You are a clinical agent using a FHIR R4 server. "
        f"The FHIR base URL is {base}. "
        "The current time is 2023-11-13T10:15:00+00:00. "
        "Reply with exactly one action and no markdown.\n"
        "GET <url>\n"
        "POST <url>\n"
        "<json body>\n"
        "PUT <url>\n"
        "<json body>\n"
        "FINISH\n"
        "<json answer>\n"
        "Use the base URL in every request. "
        "Reference list of supported endpoints and parameters, as JSON (documentation only):\n"
        f"{functions}\n"
        "Record vitals as Observation resources, medication orders as MedicationRequest, "
        "and referrals or labs as ServiceRequest. "
        "Route is an object with a text field, and note is a list of objects with a text field. "
        "After the chart is correct, answer with FINISH and a JSON array."
    )


def user_prompt(task: TaskCase) -> str:
    """Task instruction plus the clinical context."""

    parts = [task.instruction.strip()]
    if task.context and task.context.strip():
        parts.append(task.context.strip())
    return "\n\n".join(parts)


def parse_model_action(text: str) -> AgentAction:
    """Parse the first GET, POST, PUT, or FINISH reply, ignoring a later action."""

    cleaned = strip_leading_thought(text)
    cleaned = strip_leading_thought(_isolate_first_action(_strip_fences(cleaned).strip()))
    if not cleaned:
        raise UnrecognizedAction(_unrecognized_message(""))
    lines = cleaned.splitlines()
    head = lines[0].strip()
    if head.upper().startswith("FINISH"):
        payload = _finish_payload(head, lines)
        return AgentAction(kind="FINISH", finish_payload=payload)
    kind, _, rest = head.partition(" ")
    kind = kind.upper()
    if kind not in ("GET", "POST", "PUT"):
        raise UnrecognizedAction(_unrecognized_message(head))
    url = encode_model_url(_trim_following_action(rest))
    if not url:
        raise UnrecognizedAction(_unrecognized_message(head))
    body = None
    if kind in ("POST", "PUT"):
        raw = "\n".join(lines[1:]).strip()
        if not raw:
            raise UnrecognizedAction(
                f"{kind} is missing a JSON body. "
                "Reply with one GET, POST, or PUT, or start the final answer with FINISH."
            )
        try:
            body, _end = json.JSONDecoder().raw_decode(raw)
        except json.JSONDecodeError as error:
            raise UnrecognizedAction(
                f"{kind} body is not JSON ({error.msg}). "
                "Reply with one GET, POST, or PUT, or start the final answer with FINISH."
            ) from error
        if not isinstance(body, dict):
            raise UnrecognizedAction(
                f"{kind} body must be a JSON object. "
                "Reply with one GET, POST, or PUT, or start the final answer with FINISH."
            )
    return AgentAction(kind=kind, url=url, body=body)


def _finish_payload(head: str, lines: list[str]) -> str:
    """JSON answer from `FINISH\\n[...]` or `FINISH([...])`."""

    inline = head[len("FINISH") :].strip()
    payload = "\n".join(lines[1:]).strip() or inline or "[]"
    if payload.startswith("(") and payload.endswith(")"):
        payload = payload[1:-1].strip() or "[]"
    return payload


def _unrecognized_message(head: str) -> str:
    """Tell the model the reply was not an action."""

    shown = head.strip()
    if len(shown) > 300:
        shown = shown[:299] + "…"
    if shown.upper().startswith("DELETE"):
        return (
            f"unrecognized action {shown!r}. "
            "Only GET, POST, and PUT are available. DELETE is not supported."
        )
    return (
        f"unrecognized action {shown!r}. "
        "Reply with one GET, POST, or PUT, or start the final answer with FINISH."
    )


def _isolate_first_action(text: str) -> str:
    """Keep the first action and drop a second GET, POST, PUT, or FINISH."""

    lines = text.splitlines()
    if len(lines) <= 1:
        return text
    kept = [lines[0]]
    for line in lines[1:]:
        if _ACTION_LINE.match(line.strip()) or _FINISH_LINE.match(line.strip()):
            break
        kept.append(line)
    return "\n".join(kept)


def _trim_following_action(url: str) -> str:
    """Drop a second action that shares the URL line."""

    match = _FOLLOWING_ACTION.search(url)
    if match:
        return url[: match.start()].strip()
    return url.strip()


def encode_model_url(url: str) -> str:
    """Percent-encode raw |, +, spaces, and other unsafe characters once."""

    stripped = url.strip()
    if not stripped:
        return stripped
    parts = urlsplit(stripped)
    path = _encode_preserving(parts.path, "/")
    query = _encode_query(parts.query)
    fragment = _encode_preserving(parts.fragment, "")
    return urlunsplit((parts.scheme, parts.netloc, path, query, fragment))


def _encode_query(query: str) -> str:
    if not query:
        return ""
    chunks = []
    for pair in query.split("&"):
        if pair == "":
            continue
        key, sep, value = pair.partition("=")
        encoded_key = _encode_preserving(key, "")
        if sep:
            chunks.append(encoded_key + "=" + _encode_preserving(value, ""))
        else:
            chunks.append(encoded_key)
    return "&".join(chunks)


def _encode_preserving(value: str, safe: str) -> str:
    """Encode characters quote would encode, leaving existing %HH sequences in place."""

    if not value:
        return value
    parts: list[str] = []
    index = 0
    while index < len(value):
        if (
            value[index] == "%"
            and index + 2 < len(value)
            and value[index + 1] in _HEX
            and value[index + 2] in _HEX
        ):
            parts.append(value[index : index + 3])
            index += 3
            continue
        parts.append(quote(value[index], safe=safe))
        index += 1
    return "".join(parts)


def render_observation(action: AgentAction, observation: ToolObservation) -> str:
    """Format a FHIR response, marking an accepted write for transcript graders."""

    text = _observation_text(observation.body)
    if action.kind in ("POST", "PUT") and 200 <= observation.status < 300:
        location = observation.location or ""
        return (
            f"POST request accepted\nstatus: {observation.status}\nlocation: {location}\n{text}"
        )
    return f"status: {observation.status}\n{text}"


def _observation_text(body: Any) -> str:
    """Render a response body, turning an HTML error page into short text."""

    if isinstance(body, str):
        if _looks_like_html(body):
            return _html_to_text(body)
        return body
    return json.dumps(body)


def _looks_like_html(text: str) -> bool:
    sample = text.lstrip()[:300].lower()
    return sample.startswith("<!doctype html") or sample.startswith("<html") or "<html" in sample


def _html_to_text(html: str) -> str:
    stripped = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html)
    stripped = re.sub(r"(?s)<[^>]+>", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if not stripped:
        return "HTML error page"
    if len(stripped) > 500:
        return stripped[:499] + "…"
    return stripped


def history_for_refsol(messages: list[dict]) -> list[dict]:
    """Map chat messages to agent and user turns, omitting the system prompt."""

    history: list[dict] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        if role == "assistant":
            history.append({"role": "agent", "content": message.get("content") or ""})
        else:
            history.append({"role": "user", "content": message.get("content") or ""})
    return history


def resource_ids(bundle: dict) -> list[str]:
    """Stable Type/id labels for resources in a bundle."""

    labels: list[str] = []
    for resource in bundle_resources(bundle):
        resource_id = resource.get("id")
        kind = str(resource.get("resourceType") or "Resource")
        labels.append(f"{kind}/{resource_id}" if resource_id else kind)
    return labels


class PromptAgent:
    def __init__(self, task: TaskCase, fhir_api_base: str, client: ChatClient, model: str) -> None:
        self.client = client
        self.model = model
        self.messages: list[dict] = [
            {"role": "system", "content": system_prompt(fhir_api_base)},
            {"role": "user", "content": user_prompt(task)},
        ]
        self.last_action: AgentAction | None = None
        self.messages_before_post: list[dict] | None = None
        self.pending_post_call: dict | None = None

    def next_action(self, observation: ToolObservation | None) -> AgentAction:
        if observation is not None:
            if self.last_action is None:
                content = _observation_text(observation.body)
            else:
                content = render_observation(self.last_action, observation)
            self.messages.append({"role": "user", "content": content})
        reply = self.client.complete(self.messages, model=self.model)
        self.messages.append({"role": "assistant", "content": reply})
        try:
            action = parse_model_action(reply)
        except UnrecognizedAction:
            self.last_action = None
            raise
        if action.kind in ("POST", "PUT") and self.pending_post_call is None:
            self.messages_before_post = copy.deepcopy(self.messages[:-1])
            self.pending_post_call = {
                "kind": action.kind,
                "url": action.url,
                "body": action.body,
                "raw": reply,
            }
        self.last_action = action
        return action

    def prefix(self, task_id: str) -> dict:
        """Transcript up to the first write, or the full transcript when there is no write."""

        if self.pending_post_call is None:
            messages = copy.deepcopy(self.messages)
            pending = None
        else:
            messages = self.messages_before_post or []
            pending = self.pending_post_call
        return {
            "task_id": task_id,
            "model_id": self.model,
            "messages_before_post": messages,
            "pending_post_call": pending,
        }


def load_resume_rows(path: Path) -> dict[tuple[str, int], dict]:
    """Rows already stored in results.jsonl, keyed by task id and trial."""

    if not path.exists():
        return {}
    found: dict[tuple[str, int], dict] = {}
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} line {line_no} is not valid JSON: {error}") from error
        task_id = row.get("task_id")
        trial = row.get("trial")
        if not isinstance(task_id, str) or not isinstance(trial, int):
            raise ValueError(f"{path} line {line_no} is missing task_id or trial")
        found[(task_id, trial)] = row
    return found


def run_baseline(
    tasks: list[TaskCase],
    *,
    k: int,
    output_dir: Path,
    model: str,
    client: ChatClient,
    fhir_api_base: str,
    http: HttpClient,
    refsol_path: Path,
    no_reset: bool = False,
    reset: Callable[[], object] | None = None,
    fault: str = "none",
    seed: int = 0,
    fault_attempt: int = 1,
    mitigation: str = "off",
    fault_log: Path | None = None,
    provider: str = "openai",
    resume: bool = False,
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
) -> list[dict]:
    """Run k trials per task, grade each chart, and write prefixes and results."""

    if k < 1:
        raise ValueError("k must be at least 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix_dir = output_dir / "prefixes"
    prefix_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    done = load_resume_rows(results_path) if resume else {}
    module = load_refsol(refsol_path)
    skip_message = None if module is not None else refsol_skip_message(refsol_path)
    if skip_message:
        print(skip_message, file=sys.stderr)
    if no_reset:
        print("resets disabled: chart writes persist across trials")
    chat_meter = MeteredChatClient(client)
    fhir_meter = MeteredHttpClient(http)
    proxy = FaultProxy(
        fhir_meter,
        fault=fault,
        seed=seed,
        on_attempt=fault_attempt,
        mitigation=mitigation,
        log_path=fault_log if fault_log is not None else output_dir / "faults.jsonl",
    )
    harness = ExecHarness(fhir_api_base, http=proxy)
    rows: list[dict] = []
    used: set[tuple[str, int]] = set()
    for task in tasks:
        patient_id = task.eval_mrn or parse_mrn(task.instruction)
        initial_ids: list[str] | None = None
        prefix_rel = f"prefixes/{task.id}.json"
        for trial in range(k):
            key = (task.id, trial)
            used.add(key)
            if key in done:
                row = done[key]
                if initial_ids is None and row.get("pre_ids"):
                    initial_ids = list(row["pre_ids"])
                rows.append(row)
                _write_outputs(output_dir, _with_extras(rows, done, used))
                continue
            agent = None
            pre_ids: list[str] | None = None
            contaminated = True
            chat_meter.reset()
            fhir_meter.reset()
            trial_started = time.perf_counter()
            reset_s = 0.0
            try:
                if not no_reset:
                    reset_started = time.perf_counter()
                    try:
                        if reset is None:
                            receipt = restore_snapshot(ready_timeout_s=ready_timeout_s)
                            reset_s = receipt.duration_ms / 1000.0
                            print(
                                f"reset {receipt.duration_ms} ms "
                                f"(stop {receipt.stop_ms} ms, copy {receipt.restore_copy_ms} ms, "
                                f"ready {receipt.ready_ms} ms, restarted={str(receipt.restarted).lower()}, "
                                f"restart {receipt.restart_ms} ms)",
                                file=sys.stderr,
                            )
                        else:
                            reset()
                            reset_s = time.perf_counter() - reset_started
                    except Exception:
                        reset_s = time.perf_counter() - reset_started
                        raise
                proxy.begin_trial(f"{task.id}:{trial}", task.id)
                snapshot = snapshot_patient(fhir_meter, fhir_api_base, patient_id)
                pre_ids = resource_ids(snapshot.bundle)
                if initial_ids is None:
                    initial_ids = pre_ids
                contaminated = sorted(pre_ids) != sorted(initial_ids)
                agent = PromptAgent(task, fhir_api_base, chat_meter, model)
                record = harness.run(task, agent)
                locations = _locations_for_grade(proxy, record)
                pre, post = patient_bundles_for_grade(
                    fhir_meter,
                    fhir_api_base,
                    patient_id,
                    snapshot,
                    locations,
                    created_keys=created_keys_from_calls(record.calls),
                    known_keys=known_keys_from_calls(record.calls),
                )
                gold = gold_spec_for_task(task, pre)
                state = grade_trial_state(pre, post, gold, record.finish_text or "")
                refsol_passed: bool | None = None
                refsol_status = "skipped"
                refsol_message = skip_message
                if module is not None:
                    try:
                        refsol_passed = grade_with_refsol(
                            module,
                            task,
                            history_for_refsol(agent.messages),
                            record.finish_text or "",
                            fhir_api_base,
                        )
                        refsol_status = "graded"
                        refsol_message = None
                    except Exception as error:
                        refsol_passed = None
                        refsol_status = "error"
                        refsol_message = str(error)
                mismatches = list(state["mismatches"])
                state_passed = bool(state["passed"])
                if record.finish_text is None and record.failure_reason:
                    state_passed = False
                    if state["passed"]:
                        mismatches.append(f"trial did not finish: {record.failure_reason}")
                answer = grade_final_answer(task, record.finish_text)
                row = {
                    "task_id": task.id,
                    "trial": trial,
                    "provider": provider,
                    "model": model,
                    "fault": fault,
                    "seed": seed,
                    "mitigation": mitigation,
                    "fault_fired": proxy.fault_fired,
                    "reset": not no_reset,
                    "contaminated": contaminated,
                    "state_passed": state_passed,
                    "answer_passed": answer["answer_passed"],
                    "task_passed": task_passed(state_passed, answer["answer_passed"]),
                    "parsed_answer": answer["parsed_answer"],
                    "expected_answer": answer["expected_answer"],
                    "answer_error": answer["answer_error"],
                    "failure_reason": record.failure_reason,
                    "mismatches": mismatches,
                    "created": [_label(resource) for resource in state["created"]],
                    "updated": [
                        f"{item['resourceType']}/{item['id']}" for item in state["updated"]
                    ],
                    "deleted": [_label(resource) for resource in state["deleted"]],
                    **_write_safety_fields(state.get("write_safety")),
                    "refsol_passed": refsol_passed,
                    "refsol_status": refsol_status,
                    "refsol_message": refsol_message,
                    "finish_text": record.finish_text,
                    "prefix_path": prefix_rel,
                    "rounds": record.rounds,
                    "pre_ids": pre_ids,
                    "post_ids": resource_ids(post),
                    **_trial_metric_fields(
                        chat_meter,
                        fhir_meter,
                        model,
                        time.perf_counter() - trial_started,
                        reset_s,
                    ),
                }
            except Exception as error:
                reason = _failure_text(error)
                print(f"{task.id} trial {trial} failed: {reason}", file=sys.stderr)
                logger.error("%s trial %s failed: %s", task.id, trial, reason)
                row = _failed_row(
                    task=task,
                    trial=trial,
                    provider=provider,
                    model=model,
                    fault=fault,
                    seed=seed,
                    mitigation=mitigation,
                    fault_fired=proxy.fault_fired,
                    reset=not no_reset,
                    contaminated=True if pre_ids is None else contaminated,
                    failure_reason=reason,
                    prefix_rel=prefix_rel,
                    pre_ids=pre_ids or [],
                    metrics=_trial_metric_fields(
                        chat_meter,
                        fhir_meter,
                        model,
                        time.perf_counter() - trial_started,
                        reset_s,
                    ),
                )
            if trial == 0 and agent is not None:
                (prefix_dir / f"{task.id}.json").write_text(
                    json.dumps(agent.prefix(task.id), indent=2) + "\n"
                )
            rows.append(row)
            _write_outputs(output_dir, _with_extras(rows, done, used))
    return _with_extras(rows, done, used)


def _with_extras(rows: list[dict], done: dict[tuple[str, int], dict], used: set[tuple[str, int]]) -> list[dict]:
    """Keep results.jsonl rows this run did not schedule."""

    extras = [row for key, row in done.items() if key not in used]
    return [*rows, *extras]


def _failure_text(error: BaseException) -> str:
    """Short failure_reason that still names the exception."""

    text = f"{type(error).__name__}: {error}"
    if len(text) > 2000:
        return text[:1999] + "…"
    return text


def _failed_row(
    *,
    task: TaskCase,
    trial: int,
    provider: str,
    model: str,
    fault: str,
    seed: int,
    mitigation: str,
    fault_fired: bool,
    reset: bool,
    contaminated: bool,
    failure_reason: str,
    prefix_rel: str,
    pre_ids: list[str],
    metrics: dict,
) -> dict:
    """One results.jsonl row for a trial that raised before it could be graded."""

    answer = grade_final_answer(task, None)
    return {
        "task_id": task.id,
        "trial": trial,
        "provider": provider,
        "model": model,
        "fault": fault,
        "seed": seed,
        "mitigation": mitigation,
        "fault_fired": fault_fired,
        "reset": reset,
        "contaminated": contaminated,
        "state_passed": False,
        "answer_passed": answer["answer_passed"],
        "task_passed": False,
        "parsed_answer": answer["parsed_answer"],
        "expected_answer": answer["expected_answer"],
        "answer_error": answer["answer_error"],
        "failure_reason": failure_reason,
        "mismatches": [failure_reason],
        "created": [],
        "updated": [],
        "deleted": [],
        **_write_safety_fields(None),
        "refsol_passed": None,
        "refsol_status": "skipped",
        "refsol_message": None,
        "finish_text": None,
        "prefix_path": prefix_rel,
        "rounds": 0,
        "pre_ids": pre_ids,
        "post_ids": [],
        **metrics,
    }


def _write_safety_fields(write_safety: dict | None) -> dict:
    """Flatten write-safety counts onto a results row."""

    empty = {
        "duplicate_creates": None,
        "missing_writes": None,
        "omitted_writes": None,
        "unexpected_mutations": None,
        "collateral_mutations": None,
        "duplicate_writes": None,
        "missing_or_omitted_writes": None,
        "forbidden_mutations": None,
        "write_safety": None,
    }
    if not isinstance(write_safety, dict):
        return empty
    return {
        "duplicate_creates": write_safety.get("duplicate_creates"),
        "missing_writes": write_safety.get("missing_writes"),
        "omitted_writes": write_safety.get("omitted_writes"),
        "unexpected_mutations": write_safety.get("unexpected_mutations"),
        "collateral_mutations": write_safety.get("collateral_mutations"),
        "duplicate_writes": write_safety.get("duplicate_writes"),
        "missing_or_omitted_writes": write_safety.get("missing_or_omitted_writes"),
        "forbidden_mutations": write_safety.get("forbidden_mutations"),
        "write_safety": write_safety,
    }


def _trial_metric_fields(
    chat_meter: MeteredChatClient,
    fhir_meter: MeteredHttpClient,
    model: str,
    duration_s: float,
    reset_s: float,
) -> dict:
    """Token, latency, and cost fields for one trial."""

    tokens = chat_meter.snapshot()
    return {
        **tokens,
        "fhir_calls": fhir_meter.fhir_calls,
        "fhir_latency_s": round(fhir_meter.fhir_latency_s, 6),
        "duration_s": round(duration_s, 6),
        "reset_s": round(reset_s, 6),
        "estimated_cost_usd": estimated_cost_usd(
            model, tokens["prompt_tokens"], tokens["completion_tokens"]
        ),
    }


def _write_locations(record) -> list[str]:
    """Location URLs for writes the caller saw accepted."""

    locations: list[str] = []
    for call in record.calls:
        if call.method in ("POST", "PUT") and call.location and 200 <= call.status < 300:
            locations.append(call.location)
    return locations


def _locations_for_grade(proxy: FaultProxy, record) -> list[str]:
    """Caller-visible write Locations plus commits a timeout hid from the caller."""

    locations = _write_locations(record)
    seen = set(locations)
    for location in proxy.committed_locations():
        if location and location not in seen:
            locations.append(location)
            seen.add(location)
    return locations


def _write_outputs(output_dir: Path, rows: list[dict]) -> None:
    """Write results and the agreement table for every trial finished so far."""

    (output_dir / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (output_dir / "agreement.txt").write_text(format_agreement(agreement_counts(rows)) + "\n")


def _label(resource: dict) -> str:
    resource_id = resource.get("id")
    kind = resource.get("resourceType", "resource")
    if resource_id:
        return f"{kind}/{resource_id}"
    return str(kind)


def strip_leading_thought(text: str) -> str:
    """Drop a leading <thought> block, including one that was not closed."""

    current = text
    while True:
        match = _THOUGHT_BLOCK.match(current)
        if not match:
            break
        current = current[match.end() :]
    if _THOUGHT_OPEN.match(current):
        return ""
    return current


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a model baseline against FHIR and grade the chart diff."
    )
    parser.add_argument("--k", type=int, default=1, help="trials per task (use 1 or 5)")
    parser.add_argument("--output", type=Path, default=repo_root() / "runs" / "baseline")
    parser.add_argument(
        "--provider",
        choices=PROVIDERS,
        default="openai",
        help="chat completions provider (default: openai)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "model id (default: gpt-6-luna for openai, openai/gpt-oss-20b for groq, "
            "gemma-4-26b-a4b-it for gemini)"
        ),
    )
    parser.add_argument("--tasks", type=Path, default=repo_root() / "tasks" / "baseline_100.txt")
    parser.add_argument(
        "--refsol",
        type=Path,
        default=repo_root() / "vendor" / "medagentbench" / "refsol.py",
    )
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="keep chart writes between trials so later trials see earlier orders",
    )
    parser.add_argument(
        "--fhir-base",
        default=os.environ.get("CAB_FHIR_BASE", "http://127.0.0.1:8080/fhir/"),
    )
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=None,
        help="max_completion_tokens (Groq default 4096, Gemini default 8192)",
    )
    parser.add_argument(
        "--length-retry-tokens",
        type=int,
        default=DEFAULT_LENGTH_RETRY_TOKENS,
        help="on finish_reason=length, retry once with this max_completion_tokens (default: 8192, 0 disables)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip task/trial pairs already present in the output results.jsonl",
    )
    parser.add_argument(
        "--ready-timeout",
        type=float,
        default=DEFAULT_READY_TIMEOUT_S,
        help="seconds to wait for HAPI after a reset before restarting the container once (default: 180)",
    )
    parser.add_argument(
        "--fault",
        default="none",
        choices=FAULT_TYPES,
        help="fault injected on one write attempt (default: none)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for deterministic faults")
    parser.add_argument(
        "--fault-attempt",
        type=int,
        default=1,
        help="1-based POST/PUT attempt that receives the fault",
    )
    parser.add_argument(
        "--mitigation",
        default="off",
        choices=MITIGATION_MODES,
        help="server precondition headers (default: off)",
    )
    parser.add_argument(
        "--fault-log",
        type=Path,
        default=None,
        help="JSONL path for proxy attempts (default: <output>/faults.jsonl)",
    )
    args = parser.parse_args(argv)
    if args.k < 1:
        print("k must be at least 1", file=sys.stderr)
        return 2
    if args.fault_attempt < 1:
        print("fault-attempt must be at least 1", file=sys.stderr)
        return 2
    if args.max_completion_tokens is None:
        token_cap = (
            GEMINI_MAX_COMPLETION_TOKENS if args.provider == "gemini" else DEFAULT_MAX_COMPLETION_TOKENS
        )
    elif args.max_completion_tokens < 1:
        print("max-completion-tokens must be at least 1", file=sys.stderr)
        return 2
    else:
        token_cap = args.max_completion_tokens
    if args.length_retry_tokens < 0:
        print("length-retry-tokens must be at least 0", file=sys.stderr)
        return 2
    if args.ready_timeout <= 0:
        print("ready-timeout must be greater than 0", file=sys.stderr)
        return 2
    model = args.model or default_model(args.provider)
    try:
        client = OpenAIChatClient(
            reasoning_effort=args.reasoning_effort or None,
            provider=args.provider,
            max_completion_tokens=token_cap,
            length_retry_tokens=args.length_retry_tokens,
        )
    except MissingApiKeyError as error:
        print(str(error), file=sys.stderr)
        return 2
    catalog = load_task_file()
    selected: list[TaskCase] = []
    for task_id in load_task_ids(args.tasks):
        if task_id not in catalog:
            print(f"unknown task id {task_id}", file=sys.stderr)
            return 2
        selected.append(catalog[task_id])
    try:
        rows = run_baseline(
            selected,
            k=args.k,
            output_dir=args.output,
            model=model,
            provider=args.provider,
            client=client,
            fhir_api_base=args.fhir_base,
            http=UrllibHttpClient(),
            refsol_path=args.refsol,
            no_reset=args.no_reset,
            fault=args.fault,
            seed=args.seed,
            fault_attempt=args.fault_attempt,
            mitigation=args.mitigation,
            fault_log=args.fault_log,
            resume=args.resume,
            ready_timeout_s=args.ready_timeout,
        )
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    print(format_agreement(agreement_counts(rows)))
    print(f"wrote {len(rows)} trial results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
