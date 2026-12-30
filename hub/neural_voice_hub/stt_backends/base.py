"""Shared interfaces, dataclasses, and SRT/VTT formatters for STT backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class WordTimestamp:
    word: str
    start: float
    end: float
    probability: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TranscriptionSegment:
    id: int
    start: float
    end: float
    text: str
    words: list[WordTimestamp] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
        }


@dataclass(frozen=True)
class STTResult:
    """Unified transcription response across faster-whisper, mlx-whisper, and mock."""

    text: str
    segments: list[TranscriptionSegment]
    language: str
    language_probability: float
    duration_s: float
    transcribe_ms: float
    rtf: float
    model_id: str
    engine_mode: str
    settings_used: dict[str, Any] = field(default_factory=dict)

    @property
    def words(self) -> list[WordTimestamp]:
        all_words: list[WordTimestamp] = []
        for seg in self.segments:
            all_words.extend(seg.words)
        return all_words

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "language_probability": round(self.language_probability, 4),
            "duration_s": round(self.duration_s, 3),
            "transcribe_ms": round(self.transcribe_ms, 2),
            "rtf": round(self.rtf, 4),
            "model_id": self.model_id,
            "engine_mode": self.engine_mode,
            "settings_used": self.settings_used,
            "segments": [s.to_dict() for s in self.segments],
            "words": [w.to_dict() for w in self.words],
        }


@dataclass(frozen=True)
class STTBackendStatus:
    engine_mode: str
    available: bool
    weights_cached: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fmt_ts_srt(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _fmt_ts_vtt(seconds: float) -> str:
    return _fmt_ts_srt(seconds).replace(",", ".")


def format_srt(segments: list[TranscriptionSegment]) -> str:
    lines: list[str] = []
    for idx, seg in enumerate(segments, 1):
        lines.append(str(idx))
        lines.append(f"{_fmt_ts_srt(seg.start)} --> {_fmt_ts_srt(seg.end)}")
        lines.append(seg.text.strip())
        lines.append("")
    return "\n".join(lines).strip() + ("\n" if lines else "")


def format_vtt(segments: list[TranscriptionSegment]) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        lines.append(f"{_fmt_ts_vtt(seg.start)} --> {_fmt_ts_vtt(seg.end)}")
        lines.append(seg.text.strip())
        lines.append("")
    return "\n".join(lines).strip() + "\n"


class STTBackend(ABC):
    """Abstract speech-to-text backend."""

    name: str

    @abstractmethod
    def status(self, model_id: str) -> STTBackendStatus:
        """Report runtime availability and cache readiness."""

    @abstractmethod
    def transcribe(
        self,
        audio_16k: np.ndarray,
        *,
        model_id: str,
        settings: dict[str, Any],
        reference_hint: str | None = None,
    ) -> STTResult:
        """Transcribe 16 kHz mono float32 waveform using model-specific settings."""
