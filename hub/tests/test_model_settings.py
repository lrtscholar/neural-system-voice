"""Tests for per-model settings schemas, presets, independent persistence, and accuracy normalization."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from neural_voice_hub.catalog import load_catalog
from neural_voice_hub.config import HubStateStore
from neural_voice_hub.model_settings import (
    get_model_settings_profile,
    validate_model_settings,
)
from neural_voice_hub.server import create_app
from neural_voice_hub.ssml import AccuracyOptions, normalize_input


def test_every_catalog_model_has_settings_and_presets() -> None:
    cat = load_catalog()
    for spec in cat.models.values():
        prof = get_model_settings_profile(spec)
        assert prof.modality == "tts"
        assert len(prof.fields) >= 5
        assert len(prof.presets) >= 3
        assert prof.get_preset(prof.default_preset_id) is not None

    for spec in cat.stt_models.values():
        prof = get_model_settings_profile(spec)
        assert prof.modality == "stt"
        assert len(prof.fields) >= 8
        assert len(prof.presets) >= 4
        assert prof.get_preset(prof.default_preset_id) is not None


def test_validate_model_settings_clamps_and_filters() -> None:
    cat = load_catalog()
    prof = get_model_settings_profile(cat.models["kokoro-82m-onnx-int8"])
    cleaned = validate_model_settings(
        prof,
        {
            "speed": 9.9,
            "first_chunk_chars": 5,
            "expand_units": "true",
            "unknown_field": "drop_me",
        },
    )
    assert cleaned["speed"] == 1.4
    assert cleaned["first_chunk_chars"] == 30
    assert cleaned["expand_units"] is True
    assert "unknown_field" not in cleaned


def test_per_model_settings_persist_independently(tmp_path: Path) -> None:
    cat = load_catalog()
    state_file = tmp_path / "hub_state.json"
    store = HubStateStore(cat, state_path=state_file, persist=True)

    store.update_model_settings("kokoro-82m-onnx-int8", {"speed": 0.91, "split_code_identifiers": True})
    store.update_model_settings("piper-vits-en-medium", {"noise_scale": 0.77}, preset_id="expressive-prosody")
    store.update_stt_selection("whisper-large-v3-turbo", preset_id="technical-jargon-prompted")

    # Reload from disk and verify each model kept its own independent settings
    reloaded = HubStateStore(cat, state_path=state_file, persist=True)
    kokoro_eff = reloaded.get_effective_settings("kokoro-82m-onnx-int8")
    piper_eff = reloaded.get_effective_settings("piper-vits-en-medium")
    whisper_eff = reloaded.get_effective_settings("whisper-large-v3-turbo")

    assert kokoro_eff["speed"] == 0.91
    assert kokoro_eff["split_code_identifiers"] is True
    assert piper_eff["noise_scale"] == 0.77
    assert reloaded.get_active_preset_id("piper-vits-en-medium") == "expressive-prosody"
    assert reloaded.selection.stt_model_id == "whisper-large-v3-turbo"
    assert "Kokoro" in whisper_eff["initial_prompt"]


def test_accuracy_normalization_rules() -> None:
    acc = AccuracyOptions(
        expand_units=True,
        expand_currency=True,
        expand_versions=True,
        expand_acronyms=True,
        split_code_identifiers=True,
        normalize_urls=True,
        pronunciation_overrides={"Kokoro": "Koh-koh-roh"},
    )
    raw = "macOS v2.2.0 runs Kokoro at 24 kHz with 48 GB VRAM, 896 GB/s, 90 ms latency, costs $19.99 or $1.2B, and calls snake_case / camelCase."
    out = normalize_input(raw, accuracy=acc).text
    assert "Mac O S" in out
    assert "version 2 point 2 point 0" in out
    assert "Koh-koh-roh" in out
    assert "24 kilohertz" in out
    assert "48 gigabytes" in out
    assert "V RAM" in out
    assert "896 gigabytes per second" in out
    assert "90 milliseconds" in out
    assert "19 dollars and 99 cents" in out
    assert "1.2 billion dollars" in out
    assert "snake case" in out
    assert "camel Case" in out


def test_settings_and_pronunciation_api_roundtrip(tmp_path: Path) -> None:
    app = create_app(state_path=tmp_path / "state.json", persist_state=True)
    client = TestClient(app)

    r_get = client.get("/api/models/kokoro-82m-onnx-int8/settings")
    assert r_get.status_code == 200
    body = r_get.json()
    assert len(body["presets"]) >= 4

    r_post = client.post(
        "/api/models/kokoro-82m-onnx-int8/settings",
        json={"preset_id": "technical-docs-accurate"},
    )
    assert r_post.status_code == 200
    assert r_post.json()["active_preset_id"] == "technical-docs-accurate"
    assert r_post.json()["values"]["split_code_identifiers"] is True

    r_lex = client.post("/api/pronunciation", json={"overrides": {"CUDA": "Coo-da"}})
    assert r_lex.status_code == 200
    assert r_lex.json()["overrides"]["CUDA"] == "Coo-da"

    r_prev = client.post(
        "/api/pronunciation/preview",
        json={"text": "CUDA v2.2.0 costs $19.99 at 24 kHz."},
    )
    assert r_prev.status_code == 200
    norm = r_prev.json()["normalized"]
    assert "Coo-da" in norm
    assert "version 2 point 2 point 0" in norm
    assert "19 dollars and 99 cents" in norm
    assert "24 kilohertz" in norm
