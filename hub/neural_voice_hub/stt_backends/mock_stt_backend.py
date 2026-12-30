"""Deterministic zero-weight mock STT backend for unit tests & offline CI."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .base import (
    STTBackend,
    STTBackendStatus,
    STTResult,
    TranscriptionSegment,
    WordTimestamp,
)


class MockSTTBackend(STTBackend):
    """Zero-download STT fallback returning deterministic timestamps and text."""

    name = "mock-stt"

    def status(self, model_id: str) -> STTBackendStatus:
        return STTBackendStatus(
            engine_mode="mock-stt-preview",
            available=True,
            weights_cached=True,
            detail="Deterministic preview backend (install faster-whisper for real ASR).",
        )

    def transcribe(
        self,
        audio_16k: np.ndarray,
        *,
        model_id: str,
        settings: dict[str, Any],
        reference_hint: str | None = None,
    ) -> STTResult:
        t0 = time.perf_counter()
        audio = np.asarray(audio_16k, dtype=np.float32)
        duration_s = float(audio.size) / 16000.0
        text = (reference_hint or "Sample transcribed audio from preview engine.").strip()
        tokens = [tok for tok in text.split() if tok]
        word_ts = bool(settings.get("word_timestamps", False))

        words: list[WordTimestamp] = []
        if word_ts and tokens:
            step = duration_s / float(len(tokens)) if duration_s > 0 else 0.25
            for idx, tok in enumerate(tokens):
                words.append(
                    WordTimestamp(
                        word=tok,
                        start=round(idx * step, 3),
                        end=round((idx + 1) * step, 3),
                        probability=0.99,
                    )
                )

        seg = TranscriptionSegment(
            id=0,
            start=0.0,
            end=round(max(duration_s, 0.1), 3),
            text=text,
            words=words,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (elapsed_ms / 1000.0) / max(duration_s, 1e-4) if duration_s > 0 else 0.0
        lang_raw = str(settings.get("language", "en")).strip().lower()
        return STTResult(
            text=text,
            segments=[seg] if text else [],
            language="en" if lang_raw in ("", "auto") else lang_raw,
            language_probability=0.99,
            duration_s=duration_s,
            transcribe_ms=elapsed_ms,
            rtf=rtf,
            model_id=model_id,
            engine_mode="mock-stt-preview",
            settings_used=dict(settings),
        )
