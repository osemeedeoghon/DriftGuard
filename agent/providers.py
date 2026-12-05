"""Cloud language-model providers for the optional AI assistant.

This is the ONLY module in DriftGuard that opens a network connection
(ADR-0010). Everything else -- the analysis core in ``driftguard/`` and the
dashboard in ``ui/`` -- stays offline, and a test fails if that changes.

Design notes
------------
* Standard library only (``urllib``). No vendor SDK is added to the pinned
  requirements, so the assistant costs nothing to install and the
  "no network client is a declared dependency" test still holds.
* Two providers, one interface. A :class:`ChatSession` hides each vendor's
  message format; the agent loop above it never sees provider JSON.
* The model's own turn is appended to the history exactly as returned. Gemini
  attaches thought signatures to function-call parts and rejects a follow-up
  request that drops them, so re-serialising turns would break tool use.
* API keys travel in headers, never in URLs, so an error message or log line
  quoting the URL cannot leak a key.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

PROVIDER_LABELS: dict[str, str] = {
    "anthropic": "Claude (Anthropic)",
    "gemini": "Gemini (Google)",
}

#: Defaults are editable in the dashboard. ``gemini-flash-latest`` is Google's
#: moving alias for its current Flash model, so it does not go stale.
DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-haiku-5-5",
    "gemini": "gemini-flash-latest",
}

#: Environment variables checked for a key, in order.
KEY_ENV_VARS: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}

#: Statuses worth retrying: rate limits, overload and transient server errors.
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})


class ProviderError(RuntimeError):
    """A model call failed. The message is safe to show to the user."""


@dataclass(frozen=True)
class ToolSpec:
    """A function the model may call. ``parameters`` is a JSON-schema object.

    Schemas used with both providers must stay inside the subset Gemini
    accepts: no ``additionalProperties``, no union types, no ``$ref``.
    """

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """One function call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """What a tool returned, sent back to the model."""

    call: ToolCall
    content: Any
    is_error: bool = False


@dataclass(frozen=True)
class ModelTurn:
    """The model's reply, normalised across providers."""

    text: str
    tool_calls: tuple[ToolCall, ...]
    stop_reason: str


#: ``transport(url, headers, body) -> parsed JSON``. Injected in tests so no
#: test ever touches the network.
Transport = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


class ChatSession(Protocol):  # pragma: no cover - structural type only
    def send(self, text: str) -> ModelTurn: ...

    def send_tool_results(self, results: list[ToolResult]) -> ModelTurn: ...


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
def _error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        payload = json.loads(exc.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001 - any unreadable body gets a generic message
        return exc.reason if isinstance(exc.reason, str) else "request failed"
    error = payload.get("error", payload) if isinstance(payload, dict) else payload
    if isinstance(error, dict):
        return str(error.get("message") or error.get("status") or error)[:400]
    return str(error)[:400]


def _retry_delay(exc: urllib.error.HTTPError | None, attempt: int) -> float:
    if exc is not None:
        header = exc.headers.get("retry-after") if exc.headers else None
        if header:
            try:
                return min(30.0, max(0.5, float(header)))
            except ValueError:
                pass
    return float(2 ** (attempt + 1))  # 2, 4, 8 seconds


def http_post_json(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    timeout: float = 120.0,
    retries: int = 3,
) -> dict[str, Any]:
    """POST JSON and parse the JSON reply, retrying transient failures."""
    data = json.dumps(body).encode("utf-8")
    request_headers = {"content-type": "application/json", **headers}
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, data=data, headers=request_headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in RETRYABLE_STATUSES and attempt < retries:
                time.sleep(_retry_delay(exc, attempt))
                continue
            hint = {
                400: "The request was rejected. Check the model name.",
                401: "The API key was rejected. Check that it is correct and active.",
                403: "The API key is not allowed to use this model.",
                404: "Model not found. Check the model name.",
                429: "Rate limit or quota exceeded. Wait a minute and try again.",
            }.get(exc.code, "")
            raise ProviderError(f"HTTP {exc.code}: {_error_detail(exc)} {hint}".strip()) from None
        except urllib.error.URLError as exc:
            if attempt < retries:
                time.sleep(_retry_delay(None, attempt))
                continue
            raise ProviderError(
                f"Could not reach the model API ({exc.reason}). Check your internet connection."
            ) from None
        except TimeoutError:
            if attempt < retries:
                continue
            raise ProviderError("The model API did not respond in time.") from None
        except json.JSONDecodeError:
            raise ProviderError("The model API returned a reply that is not JSON.") from None
    raise ProviderError("The model call failed after several retries.")  # pragma: no cover


def _as_text(content: Any) -> str:
    return content if isinstance(content, str) else json.dumps(content, default=str)


# --------------------------------------------------------------------------
# Claude (Anthropic Messages API)
# --------------------------------------------------------------------------
@dataclass
class AnthropicProvider:
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODELS["anthropic"]
    max_tokens: int = 8000
    transport: Transport = http_post_json

    name = "anthropic"

    @property
    def label(self) -> str:
        return f"{PROVIDER_LABELS[self.name]} · {self.model}"

    def session(
        self,
        *,
        system: str,
        tools: list[ToolSpec] | None = None,
        force_tool: str | None = None,
    ) -> "AnthropicSession":
        return AnthropicSession(self, system, list(tools or []), force_tool)


class AnthropicSession:
    def __init__(self, provider: AnthropicProvider, system: str, tools: list[ToolSpec], force_tool: str | None) -> None:
        self.provider = provider
        self.system = system
        self.tools = tools
        self.force_tool = force_tool
        self.messages: list[dict[str, Any]] = []

    def _body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.provider.model,
            "max_tokens": self.provider.max_tokens,
            "system": self.system,
            "messages": self.messages,
        }
        if self.tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in self.tools
            ]
        if self.force_tool:
            body["tool_choice"] = {"type": "tool", "name": self.force_tool}
        return body

    def _call(self) -> ModelTurn:
        headers = {"x-api-key": self.provider.api_key, "anthropic-version": ANTHROPIC_VERSION}
        response = self.provider.transport(ANTHROPIC_URL, headers, self._body())
        content = response.get("content") or []
        stop = str(response.get("stop_reason") or "")
        if stop == "refusal":
            raise ProviderError("The model declined to answer this request.")
        # The assistant turn goes back verbatim: tool_use ids must match.
        self.messages.append({"role": "assistant", "content": content})
        text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
        calls = tuple(
            ToolCall(id=str(b.get("id", "")), name=str(b.get("name", "")), arguments=dict(b.get("input") or {}))
            for b in content
            if b.get("type") == "tool_use"
        )
        if not text and not calls:
            raise ProviderError(f"The model returned an empty reply (stop reason: {stop or 'unknown'}).")
        return ModelTurn(text=text, tool_calls=calls, stop_reason=stop)

    def send(self, text: str) -> ModelTurn:
        self.messages.append({"role": "user", "content": [{"type": "text", "text": text}]})
        return self._call()

    def send_tool_results(self, results: list[ToolResult]) -> ModelTurn:
        # tool_result blocks must come first in the user turn, one per call.
        blocks = []
        for result in results:
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": result.call.id,
                "content": _as_text(result.content),
            }
            if result.is_error:
                block["is_error"] = True
            blocks.append(block)
        self.messages.append({"role": "user", "content": blocks})
        return self._call()


# --------------------------------------------------------------------------
# Gemini (Google Gemini API, generateContent)
# --------------------------------------------------------------------------
_GEMINI_UNSUPPORTED_SCHEMA_KEYS = frozenset({"additionalProperties", "$schema", "$ref", "default"})


def gemini_schema(schema: Any) -> Any:
    """Drop JSON-schema keys the Gemini function-declaration schema rejects."""
    if isinstance(schema, dict):
        return {k: gemini_schema(v) for k, v in schema.items() if k not in _GEMINI_UNSUPPORTED_SCHEMA_KEYS}
    if isinstance(schema, list):
        return [gemini_schema(v) for v in schema]
    return schema


@dataclass
class GeminiProvider:
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODELS["gemini"]
    transport: Transport = http_post_json

    name = "gemini"

    @property
    def label(self) -> str:
        return f"{PROVIDER_LABELS[self.name]} · {self.model}"

    def session(
        self,
        *,
        system: str,
        tools: list[ToolSpec] | None = None,
        force_tool: str | None = None,
    ) -> "GeminiSession":
        return GeminiSession(self, system, list(tools or []), force_tool)


class GeminiSession:
    def __init__(self, provider: GeminiProvider, system: str, tools: list[ToolSpec], force_tool: str | None) -> None:
        self.provider = provider
        self.system = system
        self.tools = tools
        self.force_tool = force_tool
        self.contents: list[dict[str, Any]] = []

    def _body(self) -> dict[str, Any]:
        # Temperature is left at the model default: Google advises against
        # lowering it for its current reasoning models.
        body: dict[str, Any] = {"contents": self.contents}
        if self.system:
            body["systemInstruction"] = {"parts": [{"text": self.system}]}
        if self.tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": t.name, "description": t.description, "parameters": gemini_schema(t.parameters)}
                        for t in self.tools
                    ]
                }
            ]
        if self.force_tool:
            body["toolConfig"] = {
                "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [self.force_tool]}
            }
        return body

    def _call(self) -> ModelTurn:
        url = GEMINI_URL.format(model=urllib.parse.quote(self.provider.model.strip(), safe="-._"))
        response = self.provider.transport(url, {"x-goog-api-key": self.provider.api_key}, self._body())
        candidates = response.get("candidates") or []
        if not candidates:
            reason = (response.get("promptFeedback") or {}).get("blockReason")
            raise ProviderError(
                "Gemini returned no answer" + (f" (blocked: {reason})." if reason else ".")
            )
        candidate = candidates[0]
        content = candidate.get("content") or {}
        parts = content.get("parts") or []
        finish = str(candidate.get("finishReason") or "")
        if not parts:
            raise ProviderError(f"Gemini returned an empty reply (finish reason: {finish or 'unknown'}).")
        # Verbatim, so thought signatures on function-call parts survive.
        self.contents.append({"role": content.get("role") or "model", "parts": parts})
        text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
        calls = tuple(
            ToolCall(
                id=str(p["functionCall"].get("id") or ""),
                name=str(p["functionCall"].get("name") or ""),
                arguments=dict(p["functionCall"].get("args") or {}),
            )
            for p in parts
            if isinstance(p.get("functionCall"), dict)
        )
        return ModelTurn(text=text, tool_calls=calls, stop_reason=finish)

    def send(self, text: str) -> ModelTurn:
        self.contents.append({"role": "user", "parts": [{"text": text}]})
        return self._call()

    def send_tool_results(self, results: list[ToolResult]) -> ModelTurn:
        parts = []
        for result in results:
            payload = {"error": result.content} if result.is_error else {"result": result.content}
            response: dict[str, Any] = {"name": result.call.name, "response": json.loads(_as_text(payload))}
            if result.call.id:
                response["id"] = result.call.id
            parts.append({"functionResponse": response})
        self.contents.append({"role": "user", "parts": parts})
        return self._call()


# --------------------------------------------------------------------------
# Usage cap
# --------------------------------------------------------------------------
class RequestBudget:
    """A rolling one-hour cap on model requests, shared by every session.

    With the key held server-side, everyone who can open the dashboard spends
    from the same account. One budget object per server process (the
    dashboard caches it) bounds that spend. Thread-safe: Streamlit serves
    sessions on separate threads.
    """

    WINDOW_SECONDS = 3600.0

    def __init__(self, per_hour: int, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.per_hour = max(1, int(per_hour))
        self._clock = clock
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def _trim(self, now: float) -> None:
        while self._stamps and now - self._stamps[0] >= self.WINDOW_SECONDS:
            self._stamps.popleft()

    def remaining(self) -> int:
        with self._lock:
            self._trim(self._clock())
            return self.per_hour - len(self._stamps)

    def take(self) -> None:
        with self._lock:
            now = self._clock()
            self._trim(now)
            if len(self._stamps) >= self.per_hour:
                wait = max(1, int((self.WINDOW_SECONDS - (now - self._stamps[0])) / 60) + 1)
                raise ProviderError(
                    f"The AI assistant has reached its limit of {self.per_hour} requests per hour. "
                    f"Try again in about {wait} minute(s)."
                )
            self._stamps.append(now)


def with_budget(transport: Transport, budget: RequestBudget) -> Transport:
    """Wrap a transport so every request first takes from the budget."""

    def budgeted(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        budget.take()
        return transport(url, headers, body)

    return budgeted


# --------------------------------------------------------------------------
# Factory and key discovery
# --------------------------------------------------------------------------
Provider = AnthropicProvider | GeminiProvider


def make_provider(
    name: str,
    *,
    api_key: str,
    model: str | None = None,
    transport: Transport | None = None,
    budget: RequestBudget | None = None,
) -> Provider:
    """Build a provider by short name (``anthropic`` or ``gemini``)."""
    if not api_key or not api_key.strip():
        raise ProviderError("No API key was supplied.")
    kwargs: dict[str, Any] = {"api_key": api_key.strip(), "model": (model or DEFAULT_MODELS.get(name, "")).strip()}
    chosen = transport or http_post_json
    if budget is not None:
        chosen = with_budget(chosen, budget)
    if transport is not None or budget is not None:
        kwargs["transport"] = chosen
    if name == "anthropic":
        return AnthropicProvider(**kwargs)
    if name == "gemini":
        return GeminiProvider(**kwargs)
    raise ProviderError(f"Unknown provider {name!r}. Expected one of: {', '.join(PROVIDER_LABELS)}.")


def key_from_environment(name: str) -> tuple[str, str]:
    """Return ``(key, variable_name)`` from the environment, or ``("", "")``."""
    for variable in KEY_ENV_VARS.get(name, ()):
        value = os.environ.get(variable, "").strip()
        if value:
            return value, variable
    return "", ""
