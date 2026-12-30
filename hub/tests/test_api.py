"""End-to-end API tests for Click-to-Switch Hub and OpenAI-compatible speech endpoint."""

from __future__ import annotations

import base64
import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neural_voice_hub.server import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(
        cache_dir=tmp_path / "models_cache",
        state_path=tmp_path / "hub_state.json",
        persist_state=True,
        allow_preview_fallback=True,
    )
    return TestClient(app)


def test_ui_and_health_endpoints(client: TestClient) -> None:
    ui = client.get("/")
    assert ui.status_code == 200
    assert "Neural System Voice Hub" in ui.text

    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok"
    assert data["model_count"] >= 6
    assert data["profile_count"] == 3


def test_models_and_profiles_endpoints(client: TestClient) -> None:
    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    models_data = models_res.json()
    assert models_data["active_model_id"]
    assert any(m["active"] for m in models_data["models"])

    profiles_res = client.get("/api/profiles")
    assert profiles_res.status_code == 200
    profiles_data = profiles_res.json()
    ids = {p["id"] for p in profiles_data["profiles"]}
    assert ids == {"ultra-low", "balanced", "studio"}


def test_click_to_switch_model_profile_voice_blend_and_overrides(client: TestClient) -> None:
    # Switch to ultra-fast model + ultra-low profile
    res = client.post(
        "/api/select",
        json={
            "model_id": "piper-vits-en-medium",
            "profile_id": "ultra-low",
            "speed": 1.12,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["selection"]["model_id"] == "piper-vits-en-medium"
    assert body["selection"]["profile_id"] == "ultra-low"
    assert body["selection"]["speed"] == pytest.approx(1.12)

    # Switch back to Kokoro + voice blend + custom DSP override
    res2 = client.post(
        "/api/select",
        json={
            "model_id": "kokoro-82m-onnx-int8",
            "profile_id": "balanced",
            "primary_voice": "af_heart",
            "secondary_voice": "af_bella",
            "blend_weight": 0.28,
            "first_chunk_chars": 72,
            "leading_silence_ms": 12,
        },
    )
    assert res2.status_code == 200
    b2 = res2.json()
    assert b2["selection"]["voice_spec"] == "af_heart*0.72+af_bella*0.28"
    assert b2["effective_budget"]["first_chunk_chars"] == 72
    assert b2["effective_budget"]["leading_silence_ms"] == 12

    # Reset overrides restores profile defaults
    res3 = client.post("/api/select", json={"reset_overrides": True})
    assert res3.status_code == 200
    assert res3.json()["selection"]["first_chunk_chars"] is None

    # Invalid model returns 400
    bad = client.post("/api/select", json={"model_id": "does-not-exist"})
    assert bad.status_code == 400


def test_live_cpu_benchmark_endpoint(client: TestClient) -> None:
    res = client.post(
        "/api/benchmark",
        json={
            "text": "Benchmarking low latency neural voice synthesis on CPU, with clean clause splitting.",
            "model_ids": ["kokoro-82m-onnx-int8"],
            "profile_ids": ["ultra-low", "balanced", "studio"],
            "include_audio": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["results"]) == 3
    for item in data["results"]:
        assert item["ttfa_ms"] >= 0.0
        assert item["total_synth_ms"] >= item["ttfa_ms"]
        assert item["audio_duration_s"] > 0.5
        assert item["rtf"] >= 0.0
        assert item["peak_amplitude"] <= 1.0
        wav_bytes = base64.b64decode(item["audio_wav_base64"])
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            assert wf.getnframes() > 0


def test_openai_compatible_speech_endpoint_wav_pcm_and_stream(client: TestClient) -> None:
    # 1. Standard WAV synthesis
    res = client.post(
        "/v1/audio/speech",
        json={
            "model": "kokoro-82m-onnx-int8",
            "input": "Hello from the cross-platform Neural Voice Hub!",
            "voice": "af_heart*0.72+af_bella*0.28",
            "speed": 1.0,
            "response_format": "wav",
        },
    )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("audio/wav")
    assert float(res.headers["X-TTFA-Ms"]) >= 0.0
    assert float(res.headers["X-Audio-Duration-S"]) > 0.5

    with wave.open(io.BytesIO(res.content), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getnframes() > 1000

    # 2. Raw PCM16 output
    res_pcm = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts-1",
            "input": "Raw PCM streaming test.",
            "response_format": "pcm",
        },
    )
    assert res_pcm.status_code == 200
    assert len(res_pcm.content) > 1000
    assert len(res_pcm.content) % 2 == 0

    # 3. Streaming WAV output
    res_stream = client.post(
        "/v1/audio/speech",
        json={
            "model": "kokoro-82m-onnx-int8",
            "input": "First streaming clause, followed by a second sentence for chunked transfer.",
            "response_format": "wav",
            "stream": True,
        },
    )
    assert res_stream.status_code == 200
    assert res_stream.content[:4] == b"RIFF"
    assert res_stream.content[8:12] == b"WAVE"
    assert len(res_stream.content) > 4000


def test_install_default_and_v1_models(client: TestClient) -> None:
    res = client.post(
        "/api/install-default",
        json={"model_id": "kokoro-82m-onnx-int8", "download_weights": False, "target_os": "windows"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["default_model_id"] == "kokoro-82m-onnx-int8"
    assert data["os_guide"]["platform"] == "windows"

    v1_models = client.get("/v1/models")
    assert v1_models.status_code == 200
    assert v1_models.json()["object"] == "list"
    assert len(v1_models.json()["data"]) >= 6


def test_fleet_stt_and_advisor_endpoints(client: TestClient) -> None:
    fleet = client.get("/api/fleet")
    assert fleet.status_code == 200
    fleet_data = fleet.json()
    assert fleet_data["count"] == 5
    device_ids = {d["id"] for d in fleet_data["devices"]}
    assert device_ids == {
        "mac-m5-max",
        "laptop-rtx5090-mobile",
        "ipad-pro-m5",
        "galaxy-s25-ultra",
        "iphone-12",
    }

    stt = client.get("/api/stt-models")
    assert stt.status_code == 200
    assert stt.json()["count"] >= 10

    eval_res = client.post(
        "/api/advisor/evaluate",
        json={
            "device_id": "iphone-12",
            "modality": "tts",
            "use_case": "commercial",
            "workload_mode": "live-agent",
        },
    )
    assert eval_res.status_code == 200
    eval_data = eval_res.json()
    assert eval_data["recommended"] is not None
    assert eval_data["recommended"]["peak_ram_mb"] <= 512

    bad_eval = client.post("/api/advisor/evaluate", json={"device_id": "unknown-phone"})
    assert bad_eval.status_code == 400

    topo = client.post(
        "/api/advisor/topology",
        json={"use_case": "commercial", "workload_mode": "daily-system", "mac_memory_gb": 128},
    )
    assert topo.status_code == 200
    assert "pattern_a_local_hub" in topo.json()["patterns"]


def test_openai_speech_mobile_secondary_voice_blend_and_windows_bridge_payload(client: TestClient) -> None:
    # Mobile clients (iPadOS / Android) may send voice + secondary_voice + blend_ratio
    res = client.post(
        "/v1/audio/speech",
        json={
            "model": "kokoro-82m-onnx-int8",
            "input": "Testing mobile LAN Hub voice blend compatibility.",
            "voice": "af_heart",
            "secondary_voice": "af_bella",
            "blend_ratio": 0.72,
            "response_format": "wav",
        },
    )
    assert res.status_code == 200
    assert res.headers["X-Voice-Spec"] == "af_heart*0.72+af_bella*0.28"

    # Verify real windows_bridge.sync_hub_selection payload works end-to-end against Hub /api/select
    import importlib.util
    import json
    from unittest.mock import patch

    bridge_path = (
        Path(__file__).resolve().parents[2]
        / "platforms"
        / "windows"
        / "sapi5_bridge"
        / "windows_bridge.py"
    )
    spec = importlib.util.spec_from_file_location("windows_bridge", bridge_path)
    assert spec is not None and spec.loader is not None
    bridge_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge_mod)

    captured: dict[str, bytes] = {}

    class _DummyResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=2.0):
        captured["body"] = req.data
        return _DummyResp()

    with patch.object(bridge_mod.urllib.request, "urlopen", side_effect=_fake_urlopen):
        ok = bridge_mod.sync_hub_selection(
            {
                "hubUrl": "http://127.0.0.1:8765",
                "activeModelId": "kokoro-82m-onnx-int8",
                "latencyProfile": "ultra-low",
                "primaryVoice": "af_heart",
                "secondaryVoice": "af_bella",
                "blendRatio": 0.72,
                "speakingRate": 1.05,
            }
        )
    assert ok is True
    sent_payload = json.loads(captured["body"].decode("utf-8"))
    win_res = client.post("/api/select", json=sent_payload)
    assert win_res.status_code == 200
    sel = win_res.json()["selection"]
    assert sel["profile_id"] == "ultra-low"
    assert sel["voice_spec"] == "af_heart*0.72+af_bella*0.28"


def test_streaming_pcm_uses_model_sample_rate_header(client: TestClient) -> None:
    for model_id, expected_sr in (
        ("soprano-1.1-80m", 32000),
        ("supertonic-3-onnx", 44100),
        ("voxcpm2-2b", 48000),
        ("piper-vits-en-medium", 22050),
    ):
        res = client.post(
            "/v1/audio/speech",
            json={
                "model": model_id,
                "input": "Testing streaming sample rate header.",
                "response_format": "pcm",
                "stream": True,
            },
        )
        assert res.status_code == 200
        assert res.headers["content-type"] == f"audio/L16; rate={expected_sr}; channels=1"
        assert res.headers["X-Sample-Rate"] == str(expected_sr)


def test_windows_bridge_model_switch_resets_stale_voices(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import json
    from unittest.mock import patch

    bridge_path = (
        Path(__file__).resolve().parents[2]
        / "platforms"
        / "windows"
        / "sapi5_bridge"
        / "windows_bridge.py"
    )
    spec = importlib.util.spec_from_file_location("windows_bridge_switch", bridge_path)
    assert spec is not None and spec.loader is not None
    bridge_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge_mod)

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    captured: list[dict] = []

    class _DummyResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=2.0):
        captured.append(json.loads(req.data.decode("utf-8")))
        return _DummyResp()

    with patch.object(bridge_mod.urllib.request, "urlopen", side_effect=_fake_urlopen):
        assert bridge_mod.main(["select", "--model", "kokoro-82m-onnx-int8", "--profile", "balanced"]) == 0
        assert bridge_mod.main(["select", "--model", "piper-vits-en-medium", "--profile", "ultra-low"]) == 0

    cfg = bridge_mod.load_config()
    assert cfg["activeModelId"] == "piper-vits-en-medium"
    assert cfg["sampleRateHz"] == 22050
    assert cfg["primaryVoice"] == "en_US-lessac-medium"
    assert cfg["secondaryVoice"] == ""
    assert cfg["blendRatio"] == pytest.approx(1.0)

    # Verify the payload pushed to Hub /api/select cleanly switches Piper without stale Kokoro voices
    res = client.post("/api/select", json=captured[-1])
    assert res.status_code == 200
    sel = res.json()["selection"]
    assert sel["model_id"] == "piper-vits-en-medium"
    assert sel["primary_voice"] == "en_US-lessac-medium"
    assert sel["secondary_voice"] is None
    assert sel["voice_spec"] == "en_US-lessac-medium"

    # Switching back to Kokoro restores default Heart Natural blend; switching to Piper with explicit --voice still clears stale secondary
    with patch.object(bridge_mod.urllib.request, "urlopen", side_effect=_fake_urlopen):
        assert bridge_mod.main(["select", "--model", "kokoro-82m-onnx-int8", "--profile", "balanced"]) == 0
        cfg_kokoro = bridge_mod.load_config()
        assert cfg_kokoro["primaryVoice"] == "af_heart"
        assert cfg_kokoro["secondaryVoice"] == "af_bella"
        assert cfg_kokoro["blendRatio"] == pytest.approx(0.72)

        assert bridge_mod.main(["select", "--model", "piper-vits-en-medium", "--voice", "en_US-amy-medium"]) == 0
        cfg_amy = bridge_mod.load_config()
        assert cfg_amy["primaryVoice"] == "en_US-amy-medium"
        assert cfg_amy["secondaryVoice"] == ""
        assert cfg_amy["blendRatio"] == pytest.approx(1.0)
