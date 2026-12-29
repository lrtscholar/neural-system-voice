"""Piper VITS ONNX CPU backend (`piper-tts` + `onnxruntime`).

Ultra-fast CPU TTS designed for low-power laptops, older desktops, Raspberry Pi,
and screen-reader low-latency workflows (~0.05–0.08 RTF on CPU).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from ..audio_dsp import VoiceComponent
from ..catalog import ModelSpec
from .base import BackendStatus, SynthesisOutput, TTSBackend


class PiperOnnxBackend(TTSBackend):
    """ONNX CPU backend for Piper VITS voice models."""

    backend_name = "piper-onnx"

    def __init__(self, model: ModelSpec, cache_dir: Path) -> None:
        super().__init__(model, cache_dir)
        self._loaded_voices: dict[str, Any] = {}

    @property
    def model_dir(self) -> Path:
        return self.cache_dir / "piper"

    def _find_onnx_for_voice(self, voice_id: str) -> Path | None:
        if not self.model_dir.is_dir():
            return None
        exact = self.model_dir / f"{voice_id}.onnx"
        if exact.is_file():
            return exact
        onnx_files = sorted(self.model_dir.glob("*.onnx"))
        return onnx_files[0] if onnx_files else None

    def _runtime_installed(self) -> bool:
        return importlib.util.find_spec("piper") is not None

    def _weights_present(self) -> bool:
        default_voice = self.model.default_voices[0] if self.model.default_voices else "en_US-lessac-medium"
        return self._find_onnx_for_voice(default_voice) is not None

    def status(self) -> BackendStatus:
        rt = self._runtime_installed()
        wp = self._weights_present()
        ready = rt and wp
        if ready:
            details = f"Piper ONNX CPU ready ({self.model_dir})."
        elif not rt:
            details = "Install `piper-tts` (`uv sync --extra piper`) for ultra-fast VITS CPU inference."
        else:
            details = f"Place a Piper `.onnx` + `.onnx.json` voice model in {self.model_dir}."
        return BackendStatus(
            backend_name=self.backend_name,
            runtime_installed=rt,
            weights_present=wp,
            ready=ready,
            engine_mode="onnx-cpu" if ready else "unavailable",
            install_command="uv sync --extra piper",
            weights_dir=str(self.model_dir),
            details=details,
        )

    def synthesize_chunk(
        self,
        text: str,
        voices: list[VoiceComponent],
        speed: float = 1.0,
    ) -> SynthesisOutput:
        from piper.voice import PiperVoice  # type: ignore[import-not-found]

        voice_id = voices[0].voice_id if voices else (
            self.model.default_voices[0] if self.model.default_voices else "en_US-lessac-medium"
        )
        onnx_path = self._find_onnx_for_voice(voice_id)
        if onnx_path is None:
            raise FileNotFoundError(f"No Piper ONNX model found in {self.model_dir}")

        key = str(onnx_path)
        if key not in self._loaded_voices:
            self._loaded_voices[key] = PiperVoice.load(key)
        voice = self._loaded_voices[key]

        length_scale = 1.0 / max(0.5, min(2.0, float(speed)))
        chunks: list[np.ndarray] = []
        sample_rate = int(getattr(voice.config, "sample_rate", self.model.sample_rate_hz or 22050))

        # Support both piper-tts v1.2 (synthesize_stream_raw) and v1.3+ (synthesize)
        if hasattr(voice, "synthesize_stream_raw"):
            for raw_bytes in voice.synthesize_stream_raw(text, length_scale=length_scale):
                pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                chunks.append(pcm)
        else:
            for audio_chunk in voice.synthesize(text):
                arr = getattr(audio_chunk, "audio_float_array", None)
                if arr is not None:
                    chunks.append(np.asarray(arr, dtype=np.float32))

        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return SynthesisOutput(audio=audio, sample_rate=sample_rate, engine_mode="onnx-cpu")
