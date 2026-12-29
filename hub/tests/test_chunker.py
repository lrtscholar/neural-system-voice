"""Tests for dual-budget streaming text chunker."""

from __future__ import annotations

from neural_voice_hub.chunker import ChunkBudget, chunk_text, split_too_long


def test_opening_clause_split_for_low_ttfa() -> None:
    text = (
        "When running neural text-to-speech on a standard laptop CPU, "
        "splitting the very first long sentence at an early clause boundary "
        "delivers audio in under two hundred milliseconds. "
        "Follow-on sentences can then pack together for natural prosody."
    )
    budget = ChunkBudget(first_chunk_chars=90, max_chunk_chars=240)
    chunks = chunk_text(text, budget)

    assert len(chunks) >= 2
    assert chunks[0].is_opening is True
    assert chunks[0].text.endswith(",")
    assert len(chunks[0].text) <= budget.first_chunk_chars
    assert chunks[0].trailing_cap_ms == budget.clause_trailing_ms


def test_follow_on_sentences_pack_up_to_max_budget() -> None:
    text = "Short intro. Sentence two is brief. Sentence three is also brief. Sentence four fits too."
    budget = ChunkBudget(first_chunk_chars=90, max_chunk_chars=240)
    chunks = chunk_text(text, budget)

    # First sentence is chunk 0; remaining 3 short sentences pack into 1 follow-on chunk
    assert len(chunks) == 2
    assert chunks[0].text == "Short intro."
    assert "Sentence two" in chunks[1].text
    assert "Sentence four" in chunks[1].text


def test_paragraph_boundaries_receive_longer_trailing_pause() -> None:
    text = "Paragraph one ends here.\n\nParagraph two begins now."
    budget = ChunkBudget(sentence_trailing_ms=180, paragraph_trailing_ms=420)
    chunks = chunk_text(text, budget)

    assert len(chunks) == 2
    assert chunks[0].is_paragraph_end is True
    assert chunks[0].trailing_cap_ms == 420
    assert chunks[1].is_paragraph_end is False
    assert chunks[1].trailing_cap_ms == 180


def test_ultra_low_produces_smaller_opening_chunk_than_studio() -> None:
    text = (
        "In this cross-platform audio benchmark, we compare low-latency clause streaming, "
        "balanced daily narration, and long-context studio prosody across multiple CPU models."
    )
    ultra = chunk_text(text, ChunkBudget(first_chunk_chars=48, max_chunk_chars=160))
    studio = chunk_text(text, ChunkBudget(first_chunk_chars=180, max_chunk_chars=420))

    assert len(ultra[0].text) < len(studio[0].text)
    assert len(ultra) >= len(studio)


def test_split_too_long_respects_max_chars() -> None:
    long_sentence = " ".join(["articulation"] * 50)
    pieces = split_too_long(long_sentence, max_chars=120)
    assert len(pieces) >= 4
    assert all(len(p) <= 120 for p in pieces)
