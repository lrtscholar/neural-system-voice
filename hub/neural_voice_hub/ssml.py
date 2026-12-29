"""SSML stripping and natural-speech text normalization.

Mirrors the KokoroVoice macOS Audio Unit SSML processor so macOS, Windows,
Linux, Android, and iPadOS bridges produce consistent pronunciation across
all neural TTS backends.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_XML_TAG_RE = re.compile(r"<[^>]+>")
_PROSODY_TAG_RE = re.compile(r"<prosody\b([^>]*)>", re.IGNORECASE)
_RATE_ATTR_RE = re.compile(r'rate\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^\s)]+\)")
_BARE_URL_RE = re.compile(r"https?://(?:www\.)?([a-zA-Z0-9.-]+)(?:/\S*)?")
_APPROX_NUM_RE = re.compile(r"~\s*(?=\d)")
_RANGE_NUM_RE = re.compile(r"(?<=\d)\s*[–—-]\s*(?=\d)")
_PCT_NUM_RE = re.compile(r"(?<=\d)\s*%")
_DEG_NUM_RE = re.compile(r"(?<=\d)\s*°")
_DASH_BETWEEN_WORDS_RE = re.compile(r"[ \t]*[—–][ \t]*")
_SPACE_BEFORE_COMMA_RE = re.compile(r"[ \t]+,")
_REPEATED_COMMA_RE = re.compile(r"(,[ \t]*){2,}")
_MULTI_WS_RE = re.compile(r"[ \t]+")
_TRAILING_SOFT_PUNCT_RE = re.compile(r"[,;:]+$")

_XML_ENTITIES: tuple[tuple[str, str], ...] = (
    ("&amp;", "&"),
    ("&lt;", "<"),
    ("&gt;", ">"),
    ("&quot;", '"'),
    ("&apos;", "'"),
    ("&#39;", "'"),
)

_LITERAL_SYMBOLS: tuple[tuple[str, str], ...] = (
    ("-->", " to "),
    ("->", " to "),
    ("=>", " to "),
    ("→", " to "),
    ("⇒", " to "),
    ("←", " from "),
    ("&", " and "),
    ("%", " percent"),
    ("@", " at "),
    ("×", " times "),
    ("÷", " divided by "),
    ("±", " plus or minus "),
    ("°", " degrees "),
    ("=", " equals "),
    ("≈", " approximately "),
    ("•", ", "),
    ("·", " "),
    ("~", " "),
    ("*", " "),
    ("`", " "),
    ("|", " "),
)

_NAMED_RATES: dict[str, float] = {
    "x-slow": 0.65,
    "slow": 0.80,
    "medium": 1.00,
    "fast": 1.20,
    "x-fast": 1.40,
}

_TERMINAL_PUNCTUATION = frozenset({".", "!", "?", "…"})


@dataclass(frozen=True)
class NormalizedSpeech:
    """Result of normalizing raw text or SSML for synthesis."""

    text: str
    speed_multiplier: float


def speed_multiplier_from_ssml(ssml: str) -> float:
    """Extract `<prosody rate="...">` multiplier clamped to [0.65, 1.40]."""
    match = _PROSODY_TAG_RE.search(ssml)
    if not match:
        return 1.0
    attrs = match.group(1)
    rate_match = _RATE_ATTR_RE.search(attrs)
    if not rate_match:
        return 1.0

    raw = rate_match.group(1).strip().lower()
    if raw in _NAMED_RATES:
        return _NAMED_RATES[raw]

    # Support "+20%" / "-15%" relative SSML rates as well as "120%" or "120".
    if raw.startswith(("+", "-")):
        sign = 1.0 if raw.startswith("+") else -1.0
        digits = "".join(ch for ch in raw[1:] if ch.isdigit() or ch == ".")
        try:
            delta = float(digits)
        except ValueError:
            return 1.0
        mult = 1.0 + sign * (delta / 100.0)
        return max(0.65, min(1.40, mult))

    digits = "".join(ch for ch in raw if ch.isdigit() or ch == ".")
    if not digits:
        return 1.0
    try:
        value = float(digits)
    except ValueError:
        return 1.0

    # Values <= 3.0 without '%' are treated as direct multipliers (e.g. "1.15");
    # larger values or values ending in '%' are treated as percentages (e.g. "115%").
    if "%" in raw or value > 3.0:
        mult = value / 100.0
    else:
        mult = value
    return max(0.65, min(1.40, mult))


def normalize_symbols(text: str) -> str:
    """Convert symbols, ranges, arrows, and brackets into speakable text."""
    text = _APPROX_NUM_RE.sub("approximately ", text)
    text = _RANGE_NUM_RE.sub(" to ", text)
    text = _PCT_NUM_RE.sub(" percent", text)
    text = _DEG_NUM_RE.sub(" degrees", text)
    text = _DASH_BETWEEN_WORDS_RE.sub(", ", text)

    for src, dst in _LITERAL_SYMBOLS:
        text = text.replace(src, dst)

    for bracket in ("(", ")", "[", "]", "{", "}"):
        text = text.replace(bracket, ", ")

    text = _SPACE_BEFORE_COMMA_RE.sub(",", text)
    text = _REPEATED_COMMA_RE.sub(", ", text)
    return text


def _normalize_line_breaks(block: str) -> str:
    lines: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line[-1] in _TERMINAL_PUNCTUATION:
            lines.append(line)
        else:
            trimmed = _TRAILING_SOFT_PUNCT_RE.sub("", line).rstrip()
            if trimmed:
                lines.append(trimmed + ".")
    return " ".join(lines)


def plain_text_from_ssml(ssml: str) -> str:
    """Strip SSML markup, simplify markdown/URLs, normalize symbols, preserve paragraphs."""
    if not ssml:
        return ""

    text = _XML_TAG_RE.sub(" ", ssml)
    for entity, ch in _XML_ENTITIES:
        text = text.replace(entity, ch)

    text = _MD_LINK_RE.sub(r"\1", text)
    text = _BARE_URL_RE.sub(r"\1", text)
    text = normalize_symbols(text)

    paragraphs: list[str] = []
    current_lines: list[str] = []

    def flush() -> None:
        if not current_lines:
            return
        joined = "\n".join(current_lines)
        normalized = _MULTI_WS_RE.sub(" ", _normalize_line_breaks(joined)).strip()
        if normalized:
            paragraphs.append(normalized)
        current_lines.clear()

    for raw_line in text.splitlines():
        trimmed = raw_line.strip()
        if not trimmed:
            flush()
        else:
            current_lines.append(trimmed)
    flush()

    return "\n\n".join(paragraphs)


def normalize_input(raw_text: str) -> NormalizedSpeech:
    """Normalize text or SSML and extract any prosody speed multiplier."""
    speed = speed_multiplier_from_ssml(raw_text)
    cleaned = plain_text_from_ssml(raw_text)
    return NormalizedSpeech(text=cleaned, speed_multiplier=speed)
