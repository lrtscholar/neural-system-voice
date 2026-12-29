"""Tests for pluggable backends and registry fallback behavior."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neural_voice_hub.audio_dsp import VoiceComponent
from neural_voice_hub.backends import (
    BackendRegistry,
    KokoroOnnxBackend,
    MockPreviewBackend,
    PiperOnnxBackend,
    SupertonicOnnxBackend,
    create_primary_backend,
)
from neural_voice_hub.catalog import load_catalog


def test_backend_family_routing(tmp_path: Path) -> None:
    catalog = load_catalog()
    kokoro = catalog.get_model("kokoro-82m-onnx-int8")
    piper = catalog.get_model("piper-vits-en-medium")
    supertonic = catalog.get_model("supertonic-3-onnx")

    assert kokoro is not None and isinstance(create_primary_backend(kokoro, tmp_path), KokoroOnnxBackend)
    assert piper is not None and isinstance(create_primary_backend(piper, tmp_path), PiperOnnxBackend)
    assert supertonic is not None and isinstance(create_primary_backend(supertonic, tmp_path), SupertonicOnnxBackend)


def test_registry_falls_back_to_preview_when_weights_absent(tmp_path: Path) -> None:
    catalog = load_catalog()
    model = catalog.get_model("kokoro-82m-onnx-int8")
    assert model is not None

    registry = BackendRegistry(cache_dir=tmp_path, allow_preview_fallback=True)
    status = registry.status_for(model)
    assert status.weights_present is False
    assert status.engine_mode == "preview-synth"

    backend = registry.resolve_runnable(model)
    assert isinstance(backend, MockPreviewBackend)
    out = backend.synthesize_chunk(
        "Hello world.",
        voices=[VoiceComponent("af_heart", 0.72), VoiceComponent("af_bella", 0.28)],
        speed=1.0,
    )
    assert out.sample_rate == model.sample_rate_hz
    assert out.audio.size > 1000
    assert float(np.max(np.abs(out.audio))) > 0.05
    assert float(np.max(np.abs(out.audio))) <= 1.0
