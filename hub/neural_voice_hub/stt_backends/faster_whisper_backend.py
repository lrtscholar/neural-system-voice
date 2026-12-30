"""Real open-source Whisper backend powered by `faster-whisper` (CTranslate2)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .base import (
    STTBackend,
    STTBackendStatus,
    STTResult,
    TranscriptionSegment,
    WordTimestamp,
)

# Map catalog STT IDs to official faster-whisper / CTranslate2 model names.
_MODEL_NAME_MAP: dict[str, str] = {
    "whisper-large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "whisper-small": "small",
    "whisper-base-coreml": "base.en",
    "whisper-base": "base",
    "whisper-tiny": "tiny.en",
}


class FasterWhisperBackend(STTBackend):
    """Runs Whisper locally on CPU/GPU via CTranslate2 with full decoding controls."""

    name = "faster-whisper"

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir / "whisper"
        self._lock = threading.Lock()
        self._models: dict[tuple[str, str], Any] = {}

    @staticmethod
    def is_installed() -> bool:
        try:
            import faster_whisper  # noqa: F401

            return True
        except Exception:
            return False

    @staticmethod
    def resolve_model_name(model_id: str) -> str:
        return _MODEL_NAME_MAP.get(model_id, "base.en")

    def status(self, model_id: str) -> STTBackendStatus:
        installed = self.is_installed()
        repo = self.resolve_model_name(model_id)
        cached = self.cache_dir.is_dir() and any(
            repo.split("/")[-1].lower() in p.name.lower()
            for p in self.cache_dir.iterdir()
        )
        if not installed:
            return STTBackendStatus(
                engine_mode="faster-whisper",
                available=False,
                weights_cached=False,
                detail="Install with: uv sync --extra whisper",
            )
        return STTBackendStatus(
            engine_mode="faster-whisper",
            available=True,
            weights_cached=cached,
            detail=f"Ready ({repo}, cache={self.cache_dir})",
        )

    def _get_model(self, model_id: str, compute_type: str) -> Any:
        repo = self.resolve_model_name(model_id)
        # On macOS CPU, float16 is unsupported by CTranslate2 CPU kernels -> fallback to int8.
        eff_compute = compute_type if compute_type in ("int8", "float32", "int8_float32") else "int8"
        key = (repo, eff_compute)
        with self._lock:
            if key in self._models:
                return self._models[key]
            from faster_whisper import WhisperModel

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            model = WhisperModel(
                repo,
                device="cpu",
                compute_type=eff_compute,
                download_root=str(self.cache_dir),
            )
            self._models[key] = model
            return model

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

        compute_type = str(settings.get("compute_type", "int8"))
        beam_size = max(1, min(8, int(settings.get("beam_size", 5))))
        best_of = max(1, min(8, int(settings.get("best_of", 5))))
        temperature = float(settings.get("temperature", 0.0))
        vad_filter = bool(settings.get("vad_filter", True))
        vad_threshold = float(settings.get("vad_threshold", 0.5))
        min_silence_ms = int(settings.get("min_silence_duration_ms", 500))
        word_timestamps = bool(settings.get("word_timestamps", False))
        condition_prev = bool(settings.get("condition_on_previous_text", True))
        language_raw = str(settings.get("language", "auto")).strip().lower()
        language = None if language_raw in ("", "auto") else language_raw
        task = str(settings.get("task", "transcribe")).strip().lower()
        if task not in ("transcribe", "translate"):
            task = "transcribe"
        initial_prompt = str(settings.get("initial_prompt", "")).strip() or None

        model = self._get_model(model_id, compute_type)
        temp_arg: float | list[float] = (
            [0.0, 0.2, 0.4] if temperature > 0 else 0.0
        )
        segments_iter, info = model.transcribe(
            audio,
            language=language,
            task=task,
            beam_size=beam_size,
            best_of=best_of,
            temperature=temp_arg,
            vad_filter=vad_filter,
            vad_parameters={
                "threshold": vad_threshold,
                "min_silence_duration_ms": min_silence_ms,
            }
            if vad_filter
            else None,
            word_timestamps=word_timestamps,
            condition_on_previous_text=condition_prev,
            initial_prompt=initial_prompt,
        )

        segments: list[TranscriptionSegment] = []
        full_parts: list[str] = []
        for idx, seg in enumerate(segments_iter):
            words: list[WordTimestamp] = []
            if word_timestamps and getattr(seg, "words", None):
                for w in seg.words:
                    words.append(
                        WordTimestamp(
                            word=w.word.strip(),
                            start=round(float(w.start), 3),
                            end=round(float(w.end), 3),
                            probability=round(float(getattr(w, "probability", 1.0)), 4),
                        )
                    )
            seg_text = seg.text.strip()
            if seg_text:
                full_parts.append(seg_text)
            segments.append(
                TranscriptionSegment(
                    id=idx,
                    start=float(seg.start),
                    end=float(seg.end),
                    text=seg_text,
                    words=words,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (elapsed_ms / 1000.0) / max(duration_s, 1e-4) if duration_s > 0 else 0.0
        return STTResult(
            text=" ".join(full_parts).strip(),
            segments=segments,
            language=str(getattr(info, "language", language or "en")),
            language_probability=float(getattr(info, "language_probability", 1.0)),
            duration_s=duration_s,
            transcribe_ms=elapsed_ms,
            rtf=rtf,
            model_id=model_id,
            engine_mode=f"faster-whisper ({self.resolve_model_name(model_id)})",
            settings_used={
                "language": language or "auto",
                "task": task,
                "beam_size": beam_size,
                "best_of": best_of,
                "temperature": temperature,
                "vad_filter": vad_filter,
                "word_timestamps": word_timestamps,
                "compute_type": compute_type,
                "initial_prompt": initial_prompt or "",
            },
        )
