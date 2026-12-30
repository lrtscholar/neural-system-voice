"""SSML stripping and accuracy-first natural-speech text normalization.

Supports configurable technical accuracy rules (currency, version strings,
units like kHz/ms/GB/GB/s, tech acronyms, optional snake_case/camelCase code
splitting, URL simplification, and custom pronunciation lexicon overrides)
while keeping `plain_text_from_ssml(ssml)` and `normalize_input(raw_text)`
100% backward compatible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_XML_TAG_RE = re.compile(r"<[^>]+>")
_PROSODY_TAG_RE = re.compile(r"<prosody\b([^>]*)>", re.IGNORECASE)
_RATE_ATTR_RE = re.compile(r'rate\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^\s)]+\)")
_BARE_URL_RE = re.compile(r"https?://(?:www\.)?([a-zA-Z0-9.-]+)(?:/\S*)?")

# Currency rules (applied before general symbol rules)
_CURRENCY_SCALED_RE = re.compile(r"\$\s*(\d+(?:\.\d+)?)\s*([kKmMbB])\b")
_CURRENCY_CENTS_RE = re.compile(r"\$\s*(\d+)\.(\d{2})\b")
_CURRENCY_WHOLE_RE = re.compile(r"\$\s*(\d{1,3}(?:,\d{3})+|\d+)\b")

# Version strings: v2.2.0 -> version 2 point 2 point 0
_VERSION_RE = re.compile(r"\bv(\d+)\.(\d+)(?:\.(\d+))?\b")

# Technical units (number-attached)
_UNIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<=\d)\s*GB/s\b"), " gigabytes per second"),
    (re.compile(r"(?<=\d)\s*MB/s\b"), " megabytes per second"),
    (re.compile(r"(?<=\d)\s*kHz\b", re.IGNORECASE), " kilohertz"),
    (re.compile(r"(?<=\d)\s*MHz\b", re.IGNORECASE), " megahertz"),
    (re.compile(r"(?<=\d)\s*GHz\b", re.IGNORECASE), " gigahertz"),
    (re.compile(r"(?<=\d)\s*kbps\b", re.IGNORECASE), " kilobits per second"),
    (re.compile(r"(?<=\d)\s*ms\b"), " milliseconds"),
    (re.compile(r"(?<=\d)\s*TB\b"), " terabytes"),
    (re.compile(r"(?<=\d)\s*GB\b"), " gigabytes"),
    (re.compile(r"(?<=\d)\s*MB\b"), " megabytes"),
)

# Common technical terms & acronyms (whole-word matching)
_ACRONYM_MAP: tuple[tuple[str, str], ...] = (
    ("macOS", "Mac O S"),
    ("iPadOS", "iPad O S"),
    ("iOS", "I O S"),
    ("Wi-Fi", "Why-Fye"),
    ("VRAM", "V RAM"),
    ("CUDA", "Coo-da"),
    ("SQL", "sequel"),
    ("JSON", "Jason"),
    ("ONNX", "on-icks"),
    ("MLX", "M L X"),
    ("API", "A P I"),
    ("CLI", "C L I"),
    ("TTS", "T T S"),
    ("STT", "S T T"),
    ("ASR", "A S R"),
    ("CPU", "C P U"),
    ("GPU", "G P U"),
    ("URL", "U R L"),
    ("PDF", "P D F"),
)
_ACRONYM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"(?<!\w){re.escape(term)}(?!\w)"), spoken)
    for term, spoken in _ACRONYM_MAP
)

# Code identifier splitting (opt-in)
_SNAKE_CASE_RE = re.compile(r"\b([a-zA-Z0-9]+(?:_[a-zA-Z0-9]+)+)\b")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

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
class AccuracyOptions:
    """Configurable text-normalization rules for accurate technical TTS."""

    expand_units: bool = True
    expand_currency: bool = True
    expand_versions: bool = True
    expand_acronyms: bool = True
    split_code_identifiers: bool = False
    normalize_urls: bool = True
    pronunciation_overrides: dict[str, str] | None = None

    @classmethod
    def from_settings(
        cls,
        settings: dict[str, Any] | None,
        pronunciation_overrides: dict[str, str] | None = None,
    ) -> AccuracyOptions:
        s = settings or {}
        return cls(
            expand_units=bool(s.get("expand_units", True)),
            expand_currency=bool(s.get("expand_currency", True)),
            expand_versions=bool(s.get("expand_versions", True)),
            expand_acronyms=bool(s.get("expand_acronyms", True)),
            split_code_identifiers=bool(s.get("split_code_identifiers", False)),
            normalize_urls=bool(s.get("normalize_urls", True)),
            pronunciation_overrides=pronunciation_overrides,
        )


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

    if "%" in raw or value > 3.0:
        mult = value / 100.0
    else:
        mult = value
    return max(0.65, min(1.40, mult))


def _expand_currency(text: str) -> str:
    scale_words = {"k": "thousand", "m": "million", "b": "billion"}

    def _scaled(m: re.Match[str]) -> str:
        word = scale_words[m.group(2).lower()]
        return f"{m.group(1)} {word} dollars"

    def _cents(m: re.Match[str]) -> str:
        dollars = int(m.group(1))
        cents = int(m.group(2))
        d_word = "dollar" if dollars == 1 else "dollars"
        if cents == 0:
            return f"{dollars} {d_word}"
        c_word = "cent" if cents == 1 else "cents"
        return f"{dollars} {d_word} and {cents} {c_word}"

    def _whole(m: re.Match[str]) -> str:
        raw_num = m.group(1).replace(",", "")
        word = "dollar" if raw_num == "1" else "dollars"
        return f"{m.group(1)} {word}"

    text = _CURRENCY_SCALED_RE.sub(_scaled, text)
    text = _CURRENCY_CENTS_RE.sub(_cents, text)
    text = _CURRENCY_WHOLE_RE.sub(_whole, text)
    return text


def _expand_versions(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        parts = [m.group(1), m.group(2)]
        if m.group(3) is not None:
            parts.append(m.group(3))
        return "version " + " point ".join(parts)

    return _VERSION_RE.sub(_repl, text)


def _expand_units(text: str) -> str:
    for pattern, spoken in _UNIT_PATTERNS:
        text = pattern.sub(spoken, text)
    return text


def _expand_acronyms(text: str) -> str:
    for pattern, spoken in _ACRONYM_PATTERNS:
        text = pattern.sub(spoken, text)
    return text


def _apply_pronunciation_overrides(text: str, overrides: dict[str, str]) -> str:
    if not overrides:
        return text
    # Longer keys first so multi-word phrases override substrings cleanly.
    for term in sorted(overrides.keys(), key=len, reverse=True):
        clean_term = term.strip()
        spoken = str(overrides[term]).strip()
        if not clean_term or not spoken:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(clean_term)}(?!\w)")
        text = pattern.sub(lambda _m, s=spoken: s, text)
    return text


def _split_code_identifiers(text: str) -> str:
    text = _SNAKE_CASE_RE.sub(lambda m: m.group(1).replace("_", " "), text)
    text = _CAMEL_BOUNDARY_RE.sub(" ", text)
    return text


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


def plain_text_from_ssml(ssml: str, accuracy: AccuracyOptions | None = None) -> str:
    """Strip SSML markup, apply accuracy rules, normalize symbols, preserve paragraphs."""
    if not ssml:
        return ""

    text = _XML_TAG_RE.sub(" ", ssml)
    for entity, ch in _XML_ENTITIES:
        text = text.replace(entity, ch)

    if accuracy is None or accuracy.normalize_urls:
        text = _MD_LINK_RE.sub(r"\1", text)
        text = _BARE_URL_RE.sub(r"\1", text)

    if accuracy is not None:
        if accuracy.pronunciation_overrides:
            text = _apply_pronunciation_overrides(text, accuracy.pronunciation_overrides)
        if accuracy.expand_currency:
            text = _expand_currency(text)
        if accuracy.expand_versions:
            text = _expand_versions(text)
        if accuracy.expand_units:
            text = _expand_units(text)
        if accuracy.expand_acronyms:
            text = _expand_acronyms(text)
        if accuracy.split_code_identifiers:
            text = _split_code_identifiers(text)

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


def normalize_input(
    raw_text: str,
    accuracy: AccuracyOptions | None = None,
) -> NormalizedSpeech:
    """Normalize text or SSML and extract any prosody speed multiplier."""
    speed = speed_multiplier_from_ssml(raw_text)
    cleaned = plain_text_from_ssml(raw_text, accuracy=accuracy)
    return NormalizedSpeech(text=cleaned, speed_multiplier=speed)
