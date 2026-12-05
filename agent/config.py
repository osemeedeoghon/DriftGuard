"""Server-side configuration for the AI assistant.

Users never see or enter a key. Whoever runs DriftGuard configures it once:

* ``.streamlit/secrets.toml`` (git-ignored; also how Streamlit Community
  Cloud supplies secrets)::

      [ai]
      provider = "gemini"            # or "anthropic"
      api_key = "..."
      # model = "gemini-flash-latest"   optional
      # max_requests_per_hour = 100     optional

* or environment variables: ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY`` or
  ``ANTHROPIC_API_KEY``, plus optional ``DRIFTGUARD_AI_PROVIDER``,
  ``DRIFTGUARD_AI_MODEL`` and ``DRIFTGUARD_AI_MAX_REQUESTS_PER_HOUR``.

Secrets take precedence over the environment. This module is pure: it is
handed the two mappings, so it is tested without Streamlit or real keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .providers import DEFAULT_MODELS, KEY_ENV_VARS, PROVIDER_LABELS

#: A shared key is a shared bill. The cap bounds what any one hour can cost,
#: however many people open the dashboard. A full ticket review of the sample
#: is 3 requests, a what-if 2-3, a memo 1.
DEFAULT_REQUESTS_PER_HOUR = 100

#: Fragments that mark an unedited template value rather than a real key.
_PLACEHOLDER_MARKERS = ("paste", "your-key", "your_key", "xxxx", "<", "changeme", "replace")

#: Short display names for the one line of attribution on the page.
VENDOR_NAMES = {"anthropic": "Claude (Anthropic)", "gemini": "Gemini (Google)"}
DATA_RECIPIENTS = {"anthropic": "Anthropic", "gemini": "Google"}


@dataclass(frozen=True)
class AIConfig:
    provider: str
    api_key: str = field(repr=False)
    model: str
    max_requests_per_hour: int = DEFAULT_REQUESTS_PER_HOUR
    source: str = "secrets"

    @property
    def vendor(self) -> str:
        return VENDOR_NAMES[self.provider]

    @property
    def data_recipient(self) -> str:
        return DATA_RECIPIENTS[self.provider]


def looks_like_placeholder(key: str) -> bool:
    lowered = key.strip().lower()
    return not lowered or any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def infer_provider(key: str) -> str:
    """Recognise a key by its documented prefix; ``""`` when unrecognised."""
    key = key.strip()
    if key.startswith("sk-ant-"):
        return "anthropic"
    if key.startswith("AIza"):
        return "gemini"
    return ""


def _first_key(provider: str, environ: Mapping[str, str]) -> str:
    for variable in KEY_ENV_VARS.get(provider, ()):
        value = str(environ.get(variable, "") or "").strip()
        if value:
            return value
    return ""


def _limit(value: Any) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        return DEFAULT_REQUESTS_PER_HOUR
    return limit if limit > 0 else DEFAULT_REQUESTS_PER_HOUR


def resolve_config(secrets: Mapping[str, Any] | None, environ: Mapping[str, str]) -> AIConfig | None:
    """The configured provider, or ``None`` when the assistant is not set up.

    ``secrets`` is the ``[ai]`` table of ``secrets.toml`` (or ``None``).
    An unknown provider name or a template placeholder counts as not set up,
    so a half-edited file never produces a confusing authentication error.
    """
    section = dict(secrets or {})
    provider = str(section.get("provider") or environ.get("DRIFTGUARD_AI_PROVIDER") or "").strip().lower()
    key = str(section.get("api_key") or "").strip()
    source = "secrets" if key else "environment"

    if not provider:
        # Not named: recognise the key's format, else use whichever
        # provider has a key in the environment.
        if key:
            provider = infer_provider(key)
        else:
            provider = next((name for name in PROVIDER_LABELS if _first_key(name, environ)), "")
    if provider not in PROVIDER_LABELS:
        return None

    key = key or _first_key(provider, environ)
    if looks_like_placeholder(key):
        return None

    model = str(section.get("model") or environ.get("DRIFTGUARD_AI_MODEL") or DEFAULT_MODELS[provider]).strip()
    limit = _limit(section.get("max_requests_per_hour") or environ.get("DRIFTGUARD_AI_MAX_REQUESTS_PER_HOUR"))
    return AIConfig(provider=provider, api_key=key, model=model, max_requests_per_hour=limit, source=source)
