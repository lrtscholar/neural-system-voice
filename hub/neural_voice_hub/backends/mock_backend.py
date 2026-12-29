"""Deterministic CPU harmonic/formant preview backend.

Used automatically when:
  - running unit tests or CI without downloading multi-hundred-MB weights, or
  - a user previews latency profiles, chunking, voice blending, and UI controls
    before downloading ONNX weights for a specific model.

Generates pleasant, syllable-paced formant-modulated speech-like tones with
realistic duration proportional to character count and speaking speed, so
TTFA, RTF, silence trimming, seam fades, and soft-clipping can be benchmarked
end-to-end with zero external dependencies.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..audio_dsp import VoiceComponent
from ..catalog import ModelSpec
from .base import BackendStatus, SynthesisOutput, TTSBackend

# Characteristic fundamental frequencies (Hz) for recognizable voice presets
_VOICE_PITCH_HZ: dict[str, float] = {
    "af_heart": 212.0,
    "af_bella": 236.0,
    "af_nicole": 196.0,
    "af_sarah": 224.0,
    "af_sky": 244.0,
    "am_michael": 122.0,
    "am_fenrir": 108.0,
    "am_adam": 116.0,
    "bf_emma": 218.0,
    "bm_george": 118.0,
    "en_US-lessac-medium": 205.0,
    "en_US-amy-medium": 228.0,
    "en_GB-alba-medium": 214.0,
    "M1": 125.0,
    "M2": 112.0,
    "F1": 220.0,
    "F2": 238.0,
}


def _voice_f0(voice_id: str) -> float:
    if voice_id in _VOICE_PITCH_HZ:
        return _VOICE_PITCH_HZ[voice_id]
    digest = hashlib.sha256(voice_id.encode("utf-8")).digest()
    # Deterministic pitch in [115, 245] Hz
    return 115.0 + (digest[0] / 255.0) * 130.0


class MockPreviewBackend(TTSBackend):
    """Lightweight deterministic NumPy preview synthesizer (always available)."""

    backend_name = "mock-preview"

    def __init__(self, model: ModelSpec, cache_dir: Path) -> None:
        super().__init__(model, cache_dir)

    def status(self) -> BackendStatus:
        return BackendStatus(
            backend_name=self.backend_name,
            runtime_installed=True,
            weights_present=True,
            ready=True,
            engine_mode="preview-synth",
            install_command="uv sync --extra kokoro",
            weights_dir=str(self.cache_dir),
            details="Built-in CPU formant preview synthesizer (install ONNX weights for neural voice output).",
        )

    def supports_voice_blending(self) -> bool:
        return True

    def synthesize_chunk(
        self,
        text: str,
        voices: list[VoiceComponent],
        speed: float = 1.0,
    ) -> SynthesisOutput:
        sr = int(self.model.sample_rate_hz or 24000)
        cleaned = text.strip()
        if not cleaned:
            return SynthesisOutput(
                audio=np.zeros(int(0.05 * sr), dtype=np.float32),
                sample_rate=sr,
                engine_mode="preview-synth",
            )

        # Weighted blended fundamental pitch across voice components
        total_w = sum(c.weight for c in voices) or 1.0
        base_f0 = sum(_voice_f0(c.voice_id) * (c.weight / total_w) for c in voices)

        # Realistic speech duration (~14.5 chars/sec at 1.0x)
        eff_speed = max(0.5, min(2.0, float(speed)))
        speech_sec = max(0.18, min(12.0, len(cleaned) / (14.5 * eff_speed)))
        lead_sil = int(0.045 * sr)
        trail_sil = int(0.08 * sr)
        n_speech = max(64, int(round(speech_sec * sr)))

        t = np.linspace(0.0, speech_sec, n_speech, endpoint=False, dtype=np.float32)

        # Gentle prosodic pitch contour + syllable amplitude envelope
        words = max(1, len(cleaned.split()))
        syllable_rate = max(2.5, min(6.5, (words * 1.4) / speech_sec))
        contour = 1.0 + 0.06 * np.sin(2.0 * np.pi * 0.85 * t) - 0.08 * (t / max(speech_sec, 0.01))
        inst_freq = base_f0 * contour
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)

        # Harmonic vowel-like timbre (F0 + 2nd/3rd/4th formants)
        wave = (
            0.52 * np.sin(phase)
            + 0.28 * np.sin(2.0 * phase + 0.3)
            + 0.14 * np.sin(3.0 * phase + 0.7)
            + 0.06 * np.sin(4.0 * phase + 1.1)
        )

        # Syllable articulation envelope
        syllable_env = 0.55 + 0.45 * np.maximum(0.0, np.sin(np.pi * syllable_rate * t))
        # Smooth onset/offset ramps
        ramp = min(int(0.025 * sr), n_speech // 4)
        env = np.ones(n_speech, dtype=np.float32)
        if ramp > 1:
            env[:ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            env[-ramp:] = np.linspace(1.0, 0.0, ramp, dtype=np.float32)

        voiced = (wave * syllable_env * env * 0.45).astype(np.float32)
        audio = np.concatenate(
            [
                np.zeros(lead_sil, dtype=np.float32),
                voiced,
                np.zeros(trail_sil, dtype=np.float32),
            ]
        )
        return SynthesisOutput(
            audio=audio,
            sample_rate=sr,
            engine_mode="preview-synth",
        )
