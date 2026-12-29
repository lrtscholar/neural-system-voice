"""Tests for voice blending math, edge silence capping, raised-cosine fades, and soft-clipping."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from neural_voice_hub.audio_dsp import (
    VoiceComponent,
    blend_embeddings,
    cap_edge_silence,
    encode_wav_pcm16,
    format_voice_blend,
    parse_voice_blend,
    soft_clip,
)


def test_parse_voice_blend_normalizes_weights() -> None:
    comps = parse_voice_blend("af_heart*0.72+af_bella*0.28")
    assert len(comps) == 2
    assert comps[0].voice_id == "af_heart"
    assert comps[0].weight == pytest.approx(0.72, abs=1e-4)
    assert comps[1].voice_id == "af_bella"
    assert comps[1].weight == pytest.approx(0.28, abs=1e-4)

    # Arbitrary unnormalized weights normalize to sum=1.0
    unnorm = parse_voice_blend("am_michael:3,am_fenrir:1")
    assert sum(c.weight for c in unnorm) == pytest.approx(1.0)
    assert unnorm[0].weight == pytest.approx(0.75)
    assert unnorm[1].weight == pytest.approx(0.25)

    equal = parse_voice_blend("af_heart+af_bella")
    assert equal[0].weight == pytest.approx(0.5)
    assert equal[1].weight == pytest.approx(0.5)


def test_format_voice_blend() -> None:
    assert format_voice_blend("af_heart", None, 0.0) == "af_heart"
    assert format_voice_blend("af_heart", "af_bella", 0.28) == "af_heart*0.72+af_bella*0.28"
    assert format_voice_blend("af_heart", "af_bella", 1.0) == "af_bella"


def test_blend_embeddings_math() -> None:
    table = {
        "af_heart": np.array([1.0, 0.0, 2.0], dtype=np.float32),
        "af_bella.npy": np.array([0.0, 1.0, 4.0], dtype=np.float32),
    }
    blended = blend_embeddings(
        table,
        [VoiceComponent("af_heart", 0.72), VoiceComponent("af_bella", 0.28)],
    )
    expected = np.array([0.72, 0.28, 0.72 * 2.0 + 0.28 * 4.0], dtype=np.float32)
    np.testing.assert_allclose(blended, expected, rtol=1e-5, atol=1e-5)


def test_cap_edge_silence_trims_and_applies_raised_cosine_fade() -> None:
    sr = 24000
    # 500 ms leading silence + 200 ms tone + 800 ms trailing silence
    lead = np.zeros(int(0.5 * sr), dtype=np.float32)
    tone = np.full(int(0.2 * sr), 0.5, dtype=np.float32)
    trail = np.zeros(int(0.8 * sr), dtype=np.float32)
    raw = np.concatenate([lead, tone, trail])

    trimmed, removed = cap_edge_silence(
        raw,
        sample_rate=sr,
        leading_cap_ms=20,
        trailing_cap_ms=50,
        fade_ms=5.0,
    )
    assert removed > 0
    assert trimmed.size < raw.size
    # Expected duration ~ 20ms + 200ms + 50ms = 270ms
    assert trimmed.size == pytest.approx(int(0.27 * sr), abs=10)
    # Edges fade cleanly to 0.0
    assert abs(float(trimmed[0])) == pytest.approx(0.0, abs=1e-6)
    assert abs(float(trimmed[-1])) == pytest.approx(0.0, abs=1e-6)


def test_soft_clip_bounds_peaks_and_preserves_clean_signal() -> None:
    clean = np.array([-0.8, -0.2, 0.0, 0.5, 0.94], dtype=np.float32)
    np.testing.assert_allclose(soft_clip(clean), clean, atol=1e-6)

    hot = np.array([-3.0, -1.2, 0.95, 1.1, 5.0], dtype=np.float32)
    clipped = soft_clip(hot, knee=0.95)
    assert float(np.max(np.abs(clipped))) <= 1.0
    assert clipped[0] < -0.95
    assert clipped[-1] > 0.95


def test_encode_wav_pcm16_produces_valid_wav() -> None:
    sr = 24000
    t = np.linspace(0, 0.1, int(0.1 * sr), endpoint=False, dtype=np.float32)
    samples = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    wav_bytes = encode_wav_pcm16(samples, sr)

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == sr
        assert wf.getnframes() == samples.size
