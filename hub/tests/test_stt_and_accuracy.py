"""Tests for STT backends, WER/CER math, SRT/VTT formatting, /v1/audio/transcriptions, and /api/accuracy/verify."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from neural_voice_hub.accuracy import compute_wer_cer
from neural_voice_hub.server import create_app
from neural_voice_hub.stt_backends.base import (
    TranscriptionSegment,
    format_srt,
    format_vtt,
)


def _make_wav_bytes(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    n = int(duration_s * sample_rate)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 0.25 * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_wer_cer_exact_dp_math() -> None:
    perfect = compute_wer_cer("Hello world!", "hello world")
    assert perfect.wer_pct == 0.0
    assert perfect.cer_pct == 0.0
    assert perfect.accuracy_pct == 100.0
    assert perfect.word_diffs == []

    one_sub = compute_wer_cer("the quick brown fox", "the fast brown fox")
    assert one_sub.substitutions == 1
    assert one_sub.deletions == 0
    assert one_sub.insertions == 0
    assert one_sub.wer_pct == 25.0
    assert one_sub.accuracy_pct == 75.0
    assert one_sub.word_diffs == [{"op": "sub", "expected": "quick", "heard": "fast"}]

    del_ins = compute_wer_cer("one two three four", "one three four five")
    assert del_ins.deletions == 1
    assert del_ins.insertions == 1
    assert del_ins.wer_pct == 50.0


def test_srt_and_vtt_formatting() -> None:
    segs = [
        TranscriptionSegment(id=0, start=0.0, end=1.25, text="Hello Kokoro."),
        TranscriptionSegment(id=1, start=1.5, end=3.75, text="Accuracy check."),
    ]
    srt = format_srt(segs)
    assert "00:00:00,000 --> 00:00:01,250" in srt
    assert "1\n00:00:00,000" in srt
    assert "2\n00:00:01,500" in srt

    vtt = format_vtt(segs)
    assert vtt.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:01.250" in vtt


def test_stt_api_and_transcriptions_formats(tmp_path: Path) -> None:
    app = create_app(state_path=tmp_path / "state.json", persist_state=True)
    # Use deterministic mock STT so unit tests never touch HuggingFace network
    app.state.stt_registry.faster_whisper.is_installed = lambda: False  # type: ignore[method-assign]
    app.state.stt_registry.mlx_whisper.is_installed = lambda: False  # type: ignore[method-assign]
    client = TestClient(app)

    r_sel = client.post(
        "/api/stt/select",
        json={"model_id": "whisper-large-v3-turbo", "preset_id": "word-level-subtitles"},
    )
    assert r_sel.status_code == 200
    assert r_sel.json()["stt_model_id"] == "whisper-large-v3-turbo"
    assert r_sel.json()["settings"]["word_timestamps"] is True

    wav_bytes = _make_wav_bytes()

    for fmt in ("json", "verbose_json", "text", "srt", "vtt"):
        resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
            data={"model": "whisper-large-v3-turbo", "response_format": fmt},
        )
        assert resp.status_code == 200, f"failed format={fmt}: {resp.text}"
        if fmt == "json":
            assert "text" in resp.json()
        elif fmt == "verbose_json":
            data = resp.json()
            assert "segments" in data and "words" in data
            assert len(data["words"]) > 0
        elif fmt == "srt":
            assert "-->" in resp.text and "," in resp.text
        elif fmt == "vtt":
            assert resp.text.startswith("WEBVTT")
        else:
            assert len(resp.text.strip()) > 0


def test_accuracy_verify_endpoint(tmp_path: Path) -> None:
    app = create_app(state_path=tmp_path / "state.json", persist_state=True)
    client = TestClient(app)

    resp = client.post(
        "/api/accuracy/verify",
        json={
            "text": "Hello from Neural System Voice.",
            "tts_model_id": "kokoro-82m-onnx-int8",
            "stt_model_id": "whisper-large-v3-turbo",
            "force_preview": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["accuracy_pct"] == 100.0
    assert data["wer_pct"] == 0.0
    assert data["tts_metrics"]["sample_rate_hz"] == 24000
    assert "audio_wav_base64" in data
