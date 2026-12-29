"""Abstract pluggable TTS backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..audio_dsp import VoiceComponent
from ..catalog import ModelSpec


@dataclass(frozen=True)
class BackendStatus:
    """Runtime readiness metadata surfaced in `/api/models` and the Web UI."""

    backend_name: str
    runtime_installed: bool
    weights_present: bool
    ready: bool
    engine_mode: str  # "onnx-cpu" | "preview-synth" | "unavailable"
    install_command: str
    weights_dir: str
    details: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SynthesisOutput:
    """Raw mono float32 waveform produced for one text chunk."""

    audio: np.ndarray
    sample_rate: int
    engine_mode: str  # "onnx-cpu" | "preview-synth"


class TTSBackend(ABC):
    """Base class for all CPU / ONNX / fallback TTS backends."""

    backend_name: str = "base"

    def __init__(self, model: ModelSpec, cache_dir: Path) -> None:
        self.model = model
        self.cache_dir = cache_dir

    @abstractmethod
    def status(self) -> BackendStatus:
        """Report whether runtime dependencies and model weights are ready."""

    @abstractmethod
    def synthesize_chunk(
        self,
        text: str,
        voices: list[VoiceComponent],
        speed: float = 1.0,
    ) -> SynthesisOutput:
        """Synthesize a single normalized text chunk into mono float32 samples."""

    def list_voices(self) -> list[str]:
        return list(self.model.default_voices)

    def supports_voice_blending(self) -> bool:
        return False

    def warm_up(self) -> float:
        """Optional warm-up hook returning warm-up elapsed milliseconds."""
        return 0.0
