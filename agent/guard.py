"""Guardrails around model input and output.

Three jobs, all deterministic and offline:

* :func:`redact` masks emails and phone numbers before text leaves the
  machine. Ticket exports routinely carry reporter contact details.
* :func:`sanitize_markdown` strips images and links from model output before
  it is rendered. Ticket text is untrusted, so a planted instruction could ask
  the model to emit an image whose URL carries project data; the browser
  would fetch it on render. Removing images and links closes that path.
* :func:`unverified_figures` checks every figure in a model's answer against
  the numbers DriftGuard's own tools returned. A figure with no match is
  flagged, never silently trusted: it is either the model's own arithmetic or
  a mistake, and the reader is told which figures those are.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

# --------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(
    r"(?<![\w-])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?![\w-])"
)


def redact(text: Any) -> str:
    """Mask emails and phone numbers. Everything else passes through."""
    value = "" if text is None else str(text)
    value = _EMAIL.sub("[email]", value)
    return _PHONE.sub("[phone]", value)


# --------------------------------------------------------------------------
# Output sanitising
# --------------------------------------------------------------------------
_IMAGE = re.compile(r"!\[([^\]]*)\]\s*(?:\([^)]*\)|\[[^\]]*\])")
_LINK = re.compile(r"\[([^\]]+)\]\s*\([^)]*\)")
_REFERENCE_DEFINITION = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*\S+.*$", re.MULTILINE)
_AUTOLINK = re.compile(r"<((?:https?|ftp|mailto):[^>\s]+)>", re.IGNORECASE)
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")


def escape_dollars(text: str) -> str:
    """Escape ``$`` so Markdown renderers do not read money as LaTeX maths.

    Streamlit (and GitHub) treat ``$...$`` as an inline formula, so "$346k to
    $841k" would render as garbled maths. Idempotent: an already escaped
    ``\\$`` is left alone.
    """
    return _UNESCAPED_DOLLAR.sub(r"\\$", text or "")


def sanitize_markdown(text: Any) -> str:
    """Make model output safe to render as Markdown.

    Images are removed (rendering fetches them), links keep their visible text
    but lose their target, raw HTML tags are stripped and ``$`` is escaped so
    amounts are not rendered as maths. Idempotent. Streamlit already
    escapes HTML when ``unsafe_allow_html`` is off; stripping is belt and
    braces for anywhere else the text ends up, such as a downloaded file.
    """
    value = "" if text is None else str(text)
    value = _IMAGE.sub(lambda m: f"[image removed{': ' + m.group(1) if m.group(1) else ''}]", value)
    value = _LINK.sub(r"\1", value)
    value = _REFERENCE_DEFINITION.sub("", value)
    value = _AUTOLINK.sub(r"\1", value)
    value = _HTML_TAG.sub("", value)
    return escape_dollars(value.strip())


# --------------------------------------------------------------------------
# Figure verification
# --------------------------------------------------------------------------
#: A figure as written in prose: optional sign or currency, digits with
#: optional thousands separators and decimals, optional percent or k/M/bn
#: scale. The lookbehind skips identifiers such as T-304, R-07 and Q3.
_FIGURE = re.compile(
    r"(?<![\w.\-/])[-+±\u2212]?[$€£]?\s?"
    r"(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<dec>\d+))?"
    r"(?:\s?(?P<suffix>%|k\b|K\b|m\b|M\b|bn\b|million\b|thousand\b))?"
    r"(?![\w-])"
)

_SCALE = {"k": 1e3, "K": 1e3, "thousand": 1e3, "m": 1e6, "M": 1e6, "million": 1e6, "bn": 1e9}


def _figures(text: str) -> list[tuple[str, float, float]]:
    """``(as_written, value, tolerance)`` for every figure in ``text``."""
    found = []
    for match in _FIGURE.finditer(text or ""):
        integer = match.group("int").replace(",", "")
        decimals = match.group("dec") or ""
        suffix = match.group("suffix") or ""
        value = float(f"{integer}.{decimals}" if decimals else integer)
        scale = _SCALE.get(suffix, 1.0)
        # Rounding tolerance implied by how the figure was written:
        # "84" covers 83.5-84.5, "84.1" covers 84.05-84.15, "$841k" covers
        # 840,500-841,500.
        tolerance = 0.5 * 10 ** (-len(decimals)) * scale
        found.append((match.group(0).strip(), value * scale, tolerance))
    return found


def _is_exempt(written: str, value: float) -> bool:
    plain = written.lstrip("-+±\u2212$€£ ")
    is_bare_integer = plain.replace(",", "").isdigit()
    if is_bare_integer and value <= 10:
        return True  # counts and list positions: "3 tickets", "top 5"
    if is_bare_integer and 1900 <= value <= 2100 and "," not in plain:
        return True  # calendar years
    return False


def known_numbers(sources: Iterable[Any]) -> list[float]:
    """Every number appearing in the given sources (JSON-serialised first)."""
    numbers: list[float] = []
    for source in sources:
        text = source if isinstance(source, str) else json.dumps(source, default=str)
        numbers.extend(abs(value) for _, value, _ in _figures(text))
        # Raw JSON numbers, including negatives and long decimals, as well.
        numbers.extend(abs(float(n)) for n in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text))
    return numbers


def unverified_figures(answer: str, sources: Iterable[Any]) -> list[str]:
    """Figures in ``answer`` that match no number in ``sources``.

    Matching allows for the rounding the figure itself implies, so "75.8%",
    "76%" and "+75.8 percent" all verify against 75.79. Small bare integers
    and years are exempt. Returns the figures as written, de-duplicated, in
    order of appearance.
    """
    reference = known_numbers(sources)
    flagged: list[str] = []
    for written, value, tolerance in _figures(answer):
        if _is_exempt(written, value):
            continue
        slack = tolerance + 1e-9 * max(1.0, value)
        if any(abs(value - known) <= slack for known in reference):
            continue
        if written not in flagged:
            flagged.append(written)
    return flagged
