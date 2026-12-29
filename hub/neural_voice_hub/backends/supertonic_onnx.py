"""Generic lightweight ONNX / Sherpa-ONNX CPU backend.

Covers ultra-fast 2025–2026 ONNX CPU models such as Supertonic ONNX,
KittenTTS Nano, PocketTTS, and Sherpa-ONNX VITS/Matcha/Kokoro bundles.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from ..audio_dsp import VoiceComponent
from ..catalog import ModelSpec
from .base import BackendStatus, SynthesisOutput, TTSBackend


class SupertonicOnnxBackend(TTSBackend):
    """ONNX / Sherpa-ONNX CPU backend for Supertonic, KittenTTS, and lightweight CPU models."""

    backend_name = "supertonic-onnx"

    def __init__(self, model: ModelSpec, cache_dir: Path) -> None:
        super().__init__(model, cache_dir)
        self._tts: Any = None

    @property
    def model_dir(self) -> Path:
        return self.cache_dir / self.model.id

    def _runtime_installed(self) -> bool:
        return (
            importlib.util.find_spec("sherpa_onnx") is not None
            or importlib.util.find_spec("onnxruntime") is not None
        )

    def _weights_present(self) -> bool:
        if not self.model_dir.is_dir():
            return False
        return any(self.model_dir.glob("*.onnx"))

    def status(self) -> BackendStatus:
        rt = self._runtime_installed()
        wp = self._weights_present()
        sherpa_ok = importlib.util.find_spec("sherpa_onnx") is not None
        ready = sherpa_ok and wp and (self.model_dir / "tokens.txt").is_file()
        if ready:
            details = f"Sherpa-ONNX CPU model ready in {self.model_dir}."
        elif not rt:
            details = "Install `sherpa-onnx` (`uv sync --extra sherpa`) to run lightweight ONNX CPU models."
        else:
            details = f"Place ONNX model + tokens.txt in {self.model_dir} (or use preview synth)."
        return BackendStatus(
            backend_name=self.backend_name,
            runtime_installed=rt,
            weights_present=wp,
            ready=ready,
            engine_mode="onnx-cpu" if ready else "unavailable",
            install_command="uv sync --extra sherpa",
            weights_dir=str(self.model_dir),
            details=details,
        )

    def _ensure_loaded(self) -> None:
        if self._tts is not None:
            return
        import sherpa_onnx  # type: ignore[import-not-found]

        onnx_files = sorted(self.model_dir.glob("*.onnx"))
        if not onnx_files:
            raise FileNotFoundError(f"No .onnx model found in {self.model_dir}")

        model_file = str(onnx_files[0])
        tokens_file = str(self.model_dir / "tokens.txt")
        voices_file = self.model_dir / "voices.bin"

        if "kokoro" in self.model.id.lower() and voices_file.is_file():
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                        model=model_file,
                        voices=str(voices_file),
                        tokens=tokens_file,
                    ),
                    num_threads=4,
                    provider="cpu",
                )
            )
        else:
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=model_file,
                        tokens=tokens_file,
                    ),
                    num_threads=4,
                    provider="cpu",
                )
            )
        self._tts = sherpa_onnx.OfflineTts(cfg)

    def synthesize_chunk(
        self,
        text: str,
        voices: list[VoiceComponent],
        speed: float = 1.0,
    ) -> SynthesisOutput:
        self._ensure_loaded()
        sid = 0
        if voices and voices[0].voice_id in self.model.default_voices:
            sid = self.model.default_voices.index(voices[0].voice_id)
        audio_obj = self._tts.generate(text, sid=sid, speed=float(speed))
        return SynthesisOutput(
            audio=np.asarray(audio_obj.samples, dtype=np.float32).reshape(-1),
            sample_rate=int(audio_obj.sample_rate),
            engine_mode="onnx-cpu",
        )
