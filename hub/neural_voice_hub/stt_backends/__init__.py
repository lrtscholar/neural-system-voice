"""STT backend registry resolving faster-whisper → mlx-whisper → mock-stt."""

from __future__ import annotations

from pathlib import Path

from ..catalog import STTModelSpec
from .base import STTBackend, STTBackendStatus, STTResult
from .faster_whisper_backend import FasterWhisperBackend
from .mlx_whisper_backend import MlxWhisperBackend
from .mock_stt_backend import MockSTTBackend

__all__ = [
    "FasterWhisperBackend",
    "MlxWhisperBackend",
    "MockSTTBackend",
    "STTBackend",
    "STTBackendRegistry",
    "STTBackendStatus",
    "STTResult",
]


class STTBackendRegistry:
    """Chooses the best runnable local STT backend for a catalog model."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.faster_whisper = FasterWhisperBackend(cache_dir)
        self.mlx_whisper = MlxWhisperBackend()
        self.mock = MockSTTBackend()

    def status(self, model: STTModelSpec) -> STTBackendStatus:
        if "faster-whisper" in model.runtimes and self.faster_whisper.is_installed():
            return self.faster_whisper.status(model.id)
        if "mlx-whisper" in model.runtimes and self.mlx_whisper.is_installed():
            return self.mlx_whisper.status(model.id)
        if self.faster_whisper.is_installed() and "whisper" in model.id.lower():
            return self.faster_whisper.status(model.id)
        return self.mock.status(model.id)

    def resolve_runnable(
        self,
        model: STTModelSpec,
        *,
        force_preview: bool = False,
    ) -> STTBackend:
        if force_preview:
            return self.mock
        if "whisper" in model.id.lower():
            if self.faster_whisper.is_installed():
                return self.faster_whisper
            if self.mlx_whisper.is_installed():
                return self.mlx_whisper
        if "mlx-whisper" in model.runtimes and self.mlx_whisper.is_installed():
            return self.mlx_whisper
        return self.mock
