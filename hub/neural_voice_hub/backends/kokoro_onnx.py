"""Real Kokoro-82M ONNX CPU backend (`kokoro-onnx` + `onnxruntime`).

Supports:
  - Full-precision (`kokoro-v1.0.onnx`) and INT8 quantized (`kokoro-v1.0.int8.onnx`) CPU inference
  - Native weighted multi-voice style embedding blending (e.g. `0.72 * af_heart + 0.28 * af_bella`)
  - Automatic language detection (`en-gb` for `b*` voices, `en-us` for `a*` voices)
  - Optional on-demand weight download helper to `~/.cache/neural-system-voice/models/kokoro/`
"""

from __future__ import annotations

import importlib.util
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from ..audio_dsp import VoiceComponent, blend_embeddings
from ..catalog import ModelSpec
from .base import BackendStatus, SynthesisOutput, TTSBackend

DEFAULT_KOKORO_URLS = {
    "int8": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
    "fp32": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}


class KokoroOnnxBackend(TTSBackend):
    """ONNX Runtime CPU backend for Kokoro-82M v1.0 (FP32 / INT8)."""

    backend_name = "kokoro-onnx"

    def __init__(self, model: ModelSpec, cache_dir: Path) -> None:
        super().__init__(model, cache_dir)
        self._kokoro: Any = None
        self._voices_cache: dict[str, np.ndarray] | None = None

    @property
    def _is_int8(self) -> bool:
        mid = self.model.id.lower()
        return "int8" in mid or "q8" in mid or "q4" in mid or "quant" in mid

    @property
    def model_dir(self) -> Path:
        return self.cache_dir / "kokoro"

    @property
    def model_path(self) -> Path:
        filename = "kokoro-v1.0.int8.onnx" if self._is_int8 else "kokoro-v1.0.onnx"
        primary = self.model_dir / filename
        if primary.is_file():
            return primary
        # Fall back to whichever Kokoro ONNX variant is already downloaded
        alt = self.model_dir / ("kokoro-v1.0.onnx" if self._is_int8 else "kokoro-v1.0.int8.onnx")
        if alt.is_file():
            return alt
        return primary

    @property
    def voices_path(self) -> Path:
        for name in ("voices-v1.0.bin", "voices.bin", "voices.npz"):
            candidate = self.model_dir / name
            if candidate.is_file():
                return candidate
        return self.model_dir / "voices-v1.0.bin"

    def _runtime_installed(self) -> bool:
        return importlib.util.find_spec("kokoro_onnx") is not None

    def _weights_present(self) -> bool:
        return self.model_path.is_file() and self.voices_path.is_file()

    def status(self) -> BackendStatus:
        rt = self._runtime_installed()
        wp = self._weights_present()
        ready = rt and wp
        if ready:
            details = f"Loaded Kokoro ONNX CPU weights ({self.model_path.name})."
        elif not rt:
            details = "Install `kokoro-onnx` (`uv sync --extra kokoro`) to enable native CPU neural synthesis."
        else:
            details = f"Weights not yet downloaded to {self.model_dir}. Call POST /api/install-default or click Download Weights."
        return BackendStatus(
            backend_name=self.backend_name,
            runtime_installed=rt,
            weights_present=wp,
            ready=ready,
            engine_mode="onnx-cpu" if ready else "unavailable",
            install_command="uv sync --extra kokoro",
            weights_dir=str(self.model_dir),
            details=details,
        )

    def supports_voice_blending(self) -> bool:
        return True

    def download_weights(self) -> dict[str, str]:
        """Download Kokoro ONNX model + voices archive into cache_dir."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        model_url = str(
            self.model.download_sources.get("model_url")
            or (DEFAULT_KOKORO_URLS["int8"] if self._is_int8 else DEFAULT_KOKORO_URLS["fp32"])
        )
        voices_url = str(
            self.model.download_sources.get("voices_url") or DEFAULT_KOKORO_URLS["voices"]
        )
        m_path = self.model_dir / ("kokoro-v1.0.int8.onnx" if self._is_int8 else "kokoro-v1.0.onnx")
        v_path = self.model_dir / "voices-v1.0.bin"

        if not m_path.is_file():
            urllib.request.urlretrieve(model_url, m_path)
        if not v_path.is_file():
            urllib.request.urlretrieve(voices_url, v_path)

        return {"model_path": str(m_path), "voices_path": str(v_path)}

    def _ensure_loaded(self) -> None:
        if self._kokoro is not None:
            return
        from kokoro_onnx import Kokoro  # type: ignore[import-not-found]

        self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))

    def _resolve_voice_style(self, voices: list[VoiceComponent]) -> Any:
        self._ensure_loaded()
        available: list[str] = list(self._kokoro.get_voices()) if hasattr(self._kokoro, "get_voices") else []

        # Single voice fast path
        if len(voices) == 1:
            vid = voices[0].voice_id
            if not available or vid in available:
                return vid
            return available[0]

        # Multi-voice weighted embedding blend using kokoro_onnx.get_voice_style()
        if hasattr(self._kokoro, "get_voice_style"):
            table: dict[str, np.ndarray] = {}
            for comp in voices:
                target = comp.voice_id
                if available and target not in available:
                    continue
                table[comp.voice_id] = np.asarray(
                    self._kokoro.get_voice_style(target), dtype=np.float32
                )
            if table:
                return blend_embeddings(table, voices)

        return voices[0].voice_id if (not available or voices[0].voice_id in available) else available[0]

    def list_voices(self) -> list[str]:
        if self._kokoro is not None and hasattr(self._kokoro, "get_voices"):
            try:
                return sorted(list(self._kokoro.get_voices()))
            except Exception:
                pass
        return list(self.model.default_voices)

    def warm_up(self) -> float:
        t0 = time.perf_counter()
        self._ensure_loaded()
        default_v = self.model.default_voices[0] if self.model.default_voices else "af_heart"
        self.synthesize_chunk("Hi.", [VoiceComponent(default_v, 1.0)], speed=1.0)
        return (time.perf_counter() - t0) * 1000.0

    def synthesize_chunk(
        self,
        text: str,
        voices: list[VoiceComponent],
        speed: float = 1.0,
    ) -> SynthesisOutput:
        self._ensure_loaded()
        primary_id = voices[0].voice_id if voices else "af_heart"
        lang = "en-gb" if primary_id.startswith("b") else "en-us"
        voice_arg = self._resolve_voice_style(voices)
        samples, sr = self._kokoro.create(
            text,
            voice=voice_arg,
            speed=float(speed),
            lang=lang,
        )
        return SynthesisOutput(
            audio=np.asarray(samples, dtype=np.float32).reshape(-1),
            sample_rate=int(sr),
            engine_mode="onnx-cpu",
        )
