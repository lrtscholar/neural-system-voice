"""Backend registry & automatic CPU fallback resolution."""

from __future__ import annotations

from pathlib import Path

from ..catalog import ModelSpec
from .base import BackendStatus, TTSBackend
from .kokoro_onnx import KokoroOnnxBackend
from .mock_backend import MockPreviewBackend
from .piper_onnx import PiperOnnxBackend
from .supertonic_onnx import SupertonicOnnxBackend

__all__ = [
    "BackendStatus",
    "TTSBackend",
    "KokoroOnnxBackend",
    "PiperOnnxBackend",
    "SupertonicOnnxBackend",
    "MockPreviewBackend",
    "create_primary_backend",
    "BackendRegistry",
]


def create_primary_backend(model: ModelSpec, cache_dir: Path) -> TTSBackend:
    """Instantiate the primary native backend matching a catalog model."""
    family = (model.backend_family or "").lower()
    if family == "kokoro-onnx":
        return KokoroOnnxBackend(model, cache_dir)
    if family == "piper-onnx":
        return PiperOnnxBackend(model, cache_dir)
    if family == "supertonic-onnx":
        return SupertonicOnnxBackend(model, cache_dir)
    return MockPreviewBackend(model, cache_dir)


class BackendRegistry:
    """Caches instantiated backends per model_id with graceful preview fallback."""

    def __init__(self, cache_dir: Path, allow_preview_fallback: bool = True) -> None:
        self.cache_dir = cache_dir
        self.allow_preview_fallback = allow_preview_fallback
        self._primaries: dict[str, TTSBackend] = {}
        self._previews: dict[str, MockPreviewBackend] = {}

    def get_primary(self, model: ModelSpec) -> TTSBackend:
        if model.id not in self._primaries:
            self._primaries[model.id] = create_primary_backend(model, self.cache_dir)
        return self._primaries[model.id]

    def get_preview(self, model: ModelSpec) -> MockPreviewBackend:
        if model.id not in self._previews:
            self._previews[model.id] = MockPreviewBackend(model, self.cache_dir)
        return self._previews[model.id]

    def status_for(self, model: ModelSpec) -> BackendStatus:
        primary = self.get_primary(model)
        st = primary.status()
        if st.ready:
            return st
        if self.allow_preview_fallback:
            return BackendStatus(
                backend_name=st.backend_name,
                runtime_installed=st.runtime_installed,
                weights_present=st.weights_present,
                ready=False,
                engine_mode="preview-synth",
                install_command=st.install_command,
                weights_dir=st.weights_dir,
                details=f"{st.details} (Active fallback: CPU preview synth)",
            )
        return st

    def resolve_runnable(self, model: ModelSpec, *, force_preview: bool = False) -> TTSBackend:
        if force_preview:
            return self.get_preview(model)
        primary = self.get_primary(model)
        if primary.status().ready:
            return primary
        if self.allow_preview_fallback:
            return self.get_preview(model)
        raise RuntimeError(
            f"Backend '{primary.backend_name}' for model '{model.id}' is not ready: "
            f"{primary.status().details}"
        )
