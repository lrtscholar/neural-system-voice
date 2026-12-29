"""Tests for SSML stripping, prosody rate extraction, and text normalization."""

from __future__ import annotations

import pytest

from neural_voice_hub.ssml import (
    normalize_input,
    plain_text_from_ssml,
    speed_multiplier_from_ssml,
)


def test_strips_ssml_tags_and_decodes_entities() -> None:
    ssml = '<speak><prosody rate="110%">Tom &amp; Jerry &lt;3&gt;</prosody></speak>'
    text = plain_text_from_ssml(ssml)
    assert "<speak>" not in text
    assert "Tom and Jerry" in text


def test_simplifies_markdown_links_and_bare_urls() -> None:
    raw = "See [Kokoro Docs](https://example.com/docs/v1?ref=1) and https://www.github.com/org/repo/issues/42."
    cleaned = plain_text_from_ssml(raw)
    assert "Kokoro Docs" in cleaned
    assert "example.com" not in cleaned
    assert "github.com" in cleaned
    assert "/issues/42" not in cleaned


def test_normalizes_symbols_numbers_and_ranges() -> None:
    raw = "Latency dropped ~400ms (90% faster, 3–5x) A -> B at 20°."
    cleaned = plain_text_from_ssml(raw)
    assert "approximately 400ms" in cleaned
    assert "90 percent" in cleaned
    assert "3 to 5x" in cleaned
    assert "A to B" in cleaned
    assert "20 degrees" in cleaned


def test_preserves_paragraphs_and_normalizes_single_line_breaks() -> None:
    raw = "First heading\nSecond line without period\n\nNew paragraph starts here!"
    cleaned = plain_text_from_ssml(raw)
    paragraphs = cleaned.split("\n\n")
    assert len(paragraphs) == 2
    assert paragraphs[0] == "First heading. Second line without period."
    assert paragraphs[1] == "New paragraph starts here!"


@pytest.mark.parametrize(
    ("ssml", "expected"),
    [
        ("<speak>Plain</speak>", 1.0),
        ('<speak><prosody rate="120%">Fast</prosody></speak>', 1.2),
        ('<speak><prosody rate="85">Slower</prosody></speak>', 0.85),
        ('<speak><prosody rate="+25%">Boost</prosody></speak>', 1.25),
        ('<speak><prosody rate="-20%">Calm</prosody></speak>', 0.80),
        ('<speak><prosody rate="fast">Named</prosody></speak>', 1.20),
        ('<speak><prosody rate="300%">ClampedHigh</prosody></speak>', 1.40),
        ('<speak><prosody rate="20%">ClampedLow</prosody></speak>', 0.65),
    ],
)
def test_speed_multiplier_from_ssml(ssml: str, expected: float) -> None:
    assert speed_multiplier_from_ssml(ssml) == pytest.approx(expected, abs=1e-4)


def test_normalize_input_combined() -> None:
    res = normalize_input('<speak><prosody rate="115%">CPU RTF is ~0.18 &amp; steady.</prosody></speak>')
    assert res.speed_multiplier == pytest.approx(1.15, abs=1e-4)
    assert "approximately 0.18 and steady." in res.text
