"""Dual-budget streaming text chunker tuned for low TTFA and natural prosody.

Chunking strategy:
  1. Split into paragraphs on blank lines (`\\n\\n`) so paragraph boundaries get
     longer natural pauses (`paragraph_trailing_ms`).
  2. For the VERY FIRST sentence of the utterance, if it exceeds
     `first_chunk_chars`, split at an early natural clause boundary (comma,
     semicolon, colon, dash) so first audio arrives immediately (low TTFA).
  3. Pack follow-on sentences up to `max_chunk_chars` to preserve cross-sentence
     prosody while respecting neural model token limits.
  4. Hard-split any single over-long sentence cleanly near the middle at clause
     or whitespace boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[^\s])")
_CLAUSE_BREAKS = frozenset({",", ";", ":", "—", "–"})
_SPLIT_PUNCT = frozenset({";", ":", ",", "—", "–", ")", "("})


@dataclass(frozen=True)
class ChunkBudget:
    """Latency-profile chunking and silence timing parameters."""

    first_chunk_chars: int = 95
    first_clause_min_chars: int = 30
    max_chunk_chars: int = 320
    leading_silence_ms: int = 35
    clause_trailing_ms: int = 110
    sentence_trailing_ms: int = 240
    paragraph_trailing_ms: int = 420
    seam_fade_ms: float = 5.0


@dataclass(frozen=True)
class SpeechChunk:
    """A single synthesis chunk with its trailing pause cap."""

    text: str
    trailing_cap_ms: int
    is_opening: bool = False
    is_paragraph_end: bool = False


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into trimmed sentences while keeping punctuation."""
    stripped = paragraph.strip()
    if not stripped:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
    return parts if parts else [stripped]


def split_opening_clause(
    sentence: str,
    first_chunk_chars: int,
    min_index: int = 30,
) -> tuple[str, str] | None:
    """Split a long opening sentence at an early clause or word boundary."""
    if len(sentence) <= first_chunk_chars:
        return None

    upper = min(first_chunk_chars, len(sentence) - 1)
    effective_min = min(min_index, max(12, first_chunk_chars // 3))
    if effective_min < upper:
        for idx in range(effective_min, upper + 1):
            if sentence[idx] in _CLAUSE_BREAKS:
                head = sentence[: idx + 1].strip()
                tail = sentence[idx + 1 :].strip()
                if head and tail:
                    return head, tail

    # If the sentence is very long (> 1.4x budget) with no clause punctuation,
    # fall back to a word boundary before first_chunk_chars so TTFA stays bounded.
    if len(sentence) > int(first_chunk_chars * 1.4):
        space_idx = sentence.rfind(" ", effective_min, upper + 1)
        if space_idx > 0:
            head = sentence[:space_idx].strip()
            tail = sentence[space_idx + 1 :].strip()
            if head and tail:
                return head, tail

    return None


def split_too_long(text: str, max_chars: int) -> list[str]:
    """Recursively split a chunk exceeding `max_chars` near its midpoint."""
    trimmed = text.strip()
    if len(trimmed) <= max_chars or len(trimmed) <= 2:
        return [trimmed] if trimmed else []

    mid = len(trimmed) // 2

    def nearest_break(predicate) -> int | None:
        for radius in range(len(trimmed)):
            for candidate in (mid - radius, mid + radius):
                if 0 < candidate < len(trimmed) - 1 and predicate(trimmed[candidate]):
                    return candidate + 1
        return None

    cut = (
        nearest_break(lambda ch: ch in _SPLIT_PUNCT)
        or nearest_break(lambda ch: ch == " ")
        or mid
    )
    first = trimmed[:cut].strip()
    second = trimmed[cut:].strip()
    pieces: list[str] = []
    if first:
        pieces.extend(split_too_long(first, max_chars))
    if second:
        pieces.extend(split_too_long(second, max_chars))
    return pieces


def chunk_text(text: str, budget: ChunkBudget | None = None) -> list[SpeechChunk]:
    """Split normalized text into dual-budget streaming SpeechChunks."""
    cfg = budget or ChunkBudget()
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    result: list[SpeechChunk] = []

    for p_idx, paragraph in enumerate(paragraphs):
        is_last_paragraph = p_idx == len(paragraphs) - 1
        sentences = split_sentences(paragraph)
        if not sentences:
            continue

        para_chunks: list[SpeechChunk] = []
        buffer = ""

        def flush_buffer(trailing_ms: int = cfg.sentence_trailing_ms) -> None:
            nonlocal buffer
            if not buffer:
                return
            for idx, piece in enumerate(split_too_long(buffer, cfg.max_chunk_chars)):
                is_last = idx == len(split_too_long(buffer, cfg.max_chunk_chars)) - 1
                para_chunks.append(
                    SpeechChunk(
                        text=piece,
                        trailing_cap_ms=trailing_ms if is_last else cfg.clause_trailing_ms,
                    )
                )
            buffer = ""

        for s_idx, sentence in enumerate(sentences):
            if p_idx == 0 and s_idx == 0:
                split = split_opening_clause(
                    sentence,
                    first_chunk_chars=cfg.first_chunk_chars,
                    min_index=cfg.first_clause_min_chars,
                )
                if split is not None:
                    head, tail = split
                    para_chunks.append(
                        SpeechChunk(
                            text=head,
                            trailing_cap_ms=cfg.clause_trailing_ms,
                            is_opening=True,
                        )
                    )
                    buffer = tail
                else:
                    pieces = split_too_long(sentence, cfg.max_chunk_chars)
                    for i, piece in enumerate(pieces):
                        para_chunks.append(
                            SpeechChunk(
                                text=piece,
                                trailing_cap_ms=(
                                    cfg.sentence_trailing_ms
                                    if i == len(pieces) - 1
                                    else cfg.clause_trailing_ms
                                ),
                                is_opening=(i == 0),
                            )
                        )
            elif not buffer:
                buffer = sentence
            elif len(buffer) + 1 + len(sentence) <= cfg.max_chunk_chars:
                buffer = f"{buffer} {sentence}"
            else:
                flush_buffer(cfg.sentence_trailing_ms)
                buffer = sentence

        flush_buffer(cfg.sentence_trailing_ms)

        if not is_last_paragraph and para_chunks:
            last = para_chunks[-1]
            para_chunks[-1] = SpeechChunk(
                text=last.text,
                trailing_cap_ms=cfg.paragraph_trailing_ms,
                is_opening=last.is_opening,
                is_paragraph_end=True,
            )

        result.extend(para_chunks)

    return result
