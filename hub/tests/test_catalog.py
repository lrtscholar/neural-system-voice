"""Tests for catalog/models.json loading and fallback behavior."""

from __future__ import annotations

from pathlib import Path

from neural_voice_hub.catalog import load_catalog


def test_loads_repository_catalog_models_json() -> None:
    repo_catalog = Path(__file__).resolve().parents[2] / "catalog" / "models.json"
    assert repo_catalog.is_file(), f"Expected shared catalog at {repo_catalog}"

    catalog = load_catalog(repo_catalog)
    assert catalog.source_path == str(repo_catalog)
    assert len(catalog.models) >= 15
    assert set(catalog.profiles.keys()) >= {"ultra-low", "balanced", "studio"}

    # Verify curated tier coverage
    tiers = {m.tier for m in catalog.models.values()}
    assert tiers == {"ultra-fast-cpu", "balanced", "studio"}

    # Verify key models exist and have valid metadata
    for expected_id in (
        "paradee-8m-int8",
        "piper-vits-en-medium",
        "kittentts-nano-int8",
        "supertonic-3-onnx",
        "kokoro-82m-onnx-int8",
        "kokoro-82m-onnx",
    ):
        model = catalog.get_model(expected_id)
        assert model is not None, f"Missing expected model {expected_id}"
        assert model.sample_rate_hz >= 16000
        assert len(model.default_voices) >= 1

    # Verify platform defaults propagated
    assert "macos" in catalog.default_model_by_platform
    assert "windows" in catalog.default_model_by_platform


def test_openai_model_aliases_resolve() -> None:
    catalog = load_catalog()
    assert catalog.get_model("tts-1") is not None
    assert catalog.get_model("tts-1-hd") is not None
    assert catalog.get_model("kokoro") is not None


def test_latency_profile_to_chunk_budget_monotonic() -> None:
    catalog = load_catalog()
    ultra = catalog.profiles["ultra-low"].to_chunk_budget()
    balanced = catalog.profiles["balanced"].to_chunk_budget()
    studio = catalog.profiles["studio"].to_chunk_budget()

    assert ultra.first_chunk_chars < balanced.first_chunk_chars < studio.first_chunk_chars
    assert ultra.max_chunk_chars < balanced.max_chunk_chars < studio.max_chunk_chars
    assert ultra.leading_silence_ms <= balanced.leading_silence_ms <= studio.leading_silence_ms


def test_fallback_catalog_when_file_missing(tmp_path: Path, monkeypatch) -> None:
    missing = tmp_path / "nonexistent.json"
    monkeypatch.delenv("NEURAL_VOICE_CATALOG", raising=False)
    # Explicitly pass a path that doesn't exist -> resolve_catalog_path falls through
    # or finds repo catalog; verify load_catalog always succeeds cleanly.
    catalog = load_catalog(missing)
    assert len(catalog.models) >= 4
    assert "balanced" in catalog.profiles
