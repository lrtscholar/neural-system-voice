"""Optional Apple Silicon MLX Whisper STT backend."""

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

_MLX_MODEL_MAP: dict[str, str] = {
    "whisper-large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "whisper-small": "mlx-community/whisper-small-mlx",
    "whisper-base-coreml": "mlx-community/whisper-base.en-mlx",
}


class MlxWhisperBackend(STTBackend):
    """Uses Apple Silicon MLX Metal acceleration when `mlx-whisper` is installed."""

    name = "mlx-whisper"

    @staticmethod
    def is_installed() -> bool:
        try:
            import mlx_whisper  # noqa: F401

            return True
        except Exception:
            return False

    def status(self, model_id: str) -> STTBackendStatus:
        installed = self.is_installed()
        repo = _MLX_MODEL_MAP.get(model_id, "mlx-community/whisper-large-v3-turbo")
        return STTBackendStatus(
            engine_mode="mlx-whisper",
            available=installed,
            weights_cached=False,
            detail=f"Ready ({repo})" if installed else "Install with: uv sync --extra mlx-whisper",
        )

    def transcribe(
        self,
        audio_16k: np.ndarray,
        *,
        model_id: str,
        settings: dict[str, Any],
        reference_hint: str | None = None,
    ) -> STTResult:
        import mlx_whisper

        t0 = time.perf_counter()
        audio = np.asarray(audio_16k, dtype=np.float32)
        duration_s = float(audio.size) / 16000.0
        repo = _MLX_MODEL_MAP.get(model_id, "mlx-community/whisper-large-v3-turbo")

        lang_raw = str(settings.get("language", "auto")).strip().lower()
        language = None if lang_raw in ("", "auto") else lang_raw
        word_ts = bool(settings.get("word_timestamps", False))

        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=repo,
            language=language,
            task=str(settings.get("task", "transcribe")),
            temperature=float(settings.get("temperature", 0.0)),
            word_timestamps=word_ts,
            initial_prompt=str(settings.get("initial_prompt", "")).strip() or None,
        )

        segments: list[TranscriptionSegment] = []
        for idx, seg in enumerate(result.get("segments", [])):
            words = [
                WordTimestamp(
                    word=str(w.get("word", "")).strip(),
                    start=round(float(w.get("start", 0.0)), 3),
                    end=round(float(w.get("end", 0.0)), 3),
                    probability=round(float(w.get("probability", 1.0)), 4),
                )
                for w in seg.get("words", [])
            ]
            segments.append(
                TranscriptionSegment(
                    id=idx,
                    start=float(seg.get("start", 0.0)),
                    end=float(seg.get("end", duration_s)),
                    text=str(seg.get("text", "")).strip(),
                    words=words,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (elapsed_ms / 1000.0) / max(duration_s, 1e-4) if duration_s > 0 else 0.0
        return STTResult(
            text=str(result.get("text", "")).strip(),
            segments=segments,
            language=str(result.get("language", language or "en")),
            language_probability=1.0,
            duration_s=duration_s,
            transcribe_ms=elapsed_ms,
            rtf=rtf,
            model_id=model_id,
            engine_mode=f"mlx-whisper ({repo})",
            settings_used=dict(settings),
        )
