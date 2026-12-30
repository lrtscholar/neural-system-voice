"""Streaming CPU TTS engine and live TTFA/RTF benchmark runner."""

from __future__ import annotations

import base64
import time
from dataclasses import asdict, dataclass
from typing import Any, Iterator

import numpy as np

from .audio_dsp import (
    cap_edge_silence,
    encode_raw_pcm16,
    encode_wav_header_streaming,
    encode_wav_pcm16,
    parse_voice_blend,
    soft_clip,
)
from .backends import BackendRegistry
from .catalog import LatencyProfile, ModelSpec
from .chunker import ChunkBudget, chunk_text
from .ssml import AccuracyOptions, normalize_input


@dataclass(frozen=True)
class SynthesisMetrics:
    """Measured CPU synthesis latency & signal quality metrics."""

    model_id: str
    model_name: str
    profile_id: str
    voice_spec: str
    engine_mode: str
    sample_rate_hz: int
    chunk_count: int
    first_chunk_chars: int
    ttfa_ms: float
    total_synth_ms: float
    audio_duration_s: float
    rtf: float
    peak_amplitude: float
    rms_dbfs: float
    text_chars: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SynthesisResult:
    """Complete synthesis output with PCM float waveform and telemetry."""

    audio: np.ndarray
    sample_rate: int
    metrics: SynthesisMetrics

    def to_wav_bytes(self) -> bytes:
        return encode_wav_pcm16(self.audio, self.sample_rate)

    def to_pcm16_bytes(self) -> bytes:
        return encode_raw_pcm16(self.audio)

    def to_wav_base64(self) -> str:
        return base64.b64encode(self.to_wav_bytes()).decode("ascii")


class NeuralVoiceEngine:
    """Coordinates SSML normalization, dual-budget chunking, backends, and DSP."""

    def __init__(self, registry: BackendRegistry) -> None:
        self.registry = registry

    def synthesize(
        self,
        text: str,
        *,
        model: ModelSpec,
        profile: LatencyProfile,
        voice_spec: str,
        speed: float = 1.0,
        budget: ChunkBudget | None = None,
        accuracy: AccuracyOptions | None = None,
        force_preview: bool = False,
    ) -> SynthesisResult:
        """Synthesize full utterance while recording exact chunk-1 TTFA and total RTF."""
        t0 = time.perf_counter()
        normalized = normalize_input(text, accuracy=accuracy)
        eff_speed = max(0.65, min(1.40, float(speed) * normalized.speed_multiplier))
        eff_budget = budget or profile.to_chunk_budget()

        chunks = chunk_text(normalized.text, eff_budget)
        voices = parse_voice_blend(voice_spec)
        backend = self.registry.resolve_runnable(model, force_preview=force_preview)

        if not chunks:
            empty = np.zeros(0, dtype=np.float32)
            sr = int(model.sample_rate_hz or 24000)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SynthesisResult(
                audio=empty,
                sample_rate=sr,
                metrics=SynthesisMetrics(
                    model_id=model.id,
                    model_name=model.name,
                    profile_id=profile.id,
                    voice_spec=voice_spec,
                    engine_mode=backend.status().engine_mode,
                    sample_rate_hz=sr,
                    chunk_count=0,
                    first_chunk_chars=0,
                    ttfa_ms=round(elapsed_ms, 2),
                    total_synth_ms=round(elapsed_ms, 2),
                    audio_duration_s=0.0,
                    rtf=0.0,
                    peak_amplitude=0.0,
                    rms_dbfs=-120.0,
                    text_chars=0,
                ),
            )

        pieces: list[np.ndarray] = []
        sample_rate = int(model.sample_rate_hz or 24000)
        engine_mode = backend.status().engine_mode
        ttfa_ms: float | None = None

        for chunk in chunks:
            out = backend.synthesize_chunk(chunk.text, voices=voices, speed=eff_speed)
            sample_rate = out.sample_rate
            engine_mode = out.engine_mode

            trimmed, _ = cap_edge_silence(
                out.audio,
                sample_rate=sample_rate,
                leading_cap_ms=eff_budget.leading_silence_ms,
                trailing_cap_ms=chunk.trailing_cap_ms,
                fade_ms=eff_budget.seam_fade_ms,
            )
            polished = soft_clip(trimmed)
            if ttfa_ms is None and polished.size > 0:
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
            if polished.size > 0:
                pieces.append(polished)

        full_audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        total_synth_s = time.perf_counter() - t0
        audio_duration_s = float(full_audio.size) / float(max(sample_rate, 1))
        rtf = total_synth_s / max(audio_duration_s, 1e-4) if audio_duration_s > 0 else 0.0
        peak = float(np.max(np.abs(full_audio))) if full_audio.size > 0 else 0.0
        rms = float(np.sqrt(np.mean(np.square(full_audio)))) if full_audio.size > 0 else 0.0
        rms_dbfs = 20.0 * float(np.log10(max(rms, 1e-6)))

        metrics = SynthesisMetrics(
            model_id=model.id,
            model_name=model.name,
            profile_id=profile.id,
            voice_spec=voice_spec,
            engine_mode=engine_mode,
            sample_rate_hz=sample_rate,
            chunk_count=len(chunks),
            first_chunk_chars=len(chunks[0].text),
            ttfa_ms=round(ttfa_ms if ttfa_ms is not None else total_synth_s * 1000.0, 2),
            total_synth_ms=round(total_synth_s * 1000.0, 2),
            audio_duration_s=round(audio_duration_s, 3),
            rtf=round(rtf, 4),
            peak_amplitude=round(peak, 4),
            rms_dbfs=round(rms_dbfs, 2),
            text_chars=len(normalized.text),
        )
        return SynthesisResult(audio=full_audio, sample_rate=sample_rate, metrics=metrics)

    def stream_pcm_chunks(
        self,
        text: str,
        *,
        model: ModelSpec,
        profile: LatencyProfile,
        voice_spec: str,
        speed: float = 1.0,
        budget: ChunkBudget | None = None,
        accuracy: AccuracyOptions | None = None,
        response_format: str = "wav",
        force_preview: bool = False,
    ) -> Iterator[bytes]:
        """Yield low-TTFA streaming WAV or raw PCM16 chunks as each clause finishes."""
        normalized = normalize_input(text, accuracy=accuracy)
        eff_speed = max(0.65, min(1.40, float(speed) * normalized.speed_multiplier))
        eff_budget = budget or profile.to_chunk_budget()
        chunks = chunk_text(normalized.text, eff_budget)
        voices = parse_voice_blend(voice_spec)
        backend = self.registry.resolve_runnable(model, force_preview=force_preview)

        header_emitted = False
        is_wav = response_format.lower() == "wav"

        for chunk in chunks:
            out = backend.synthesize_chunk(chunk.text, voices=voices, speed=eff_speed)
            trimmed, _ = cap_edge_silence(
                out.audio,
                sample_rate=out.sample_rate,
                leading_cap_ms=eff_budget.leading_silence_ms,
                trailing_cap_ms=chunk.trailing_cap_ms,
                fade_ms=eff_budget.seam_fade_ms,
            )
            polished = soft_clip(trimmed)
            if is_wav and not header_emitted:
                yield encode_wav_header_streaming(out.sample_rate)
                header_emitted = True
            if polished.size > 0:
                yield encode_raw_pcm16(polished)

        if is_wav and not header_emitted:
            yield encode_wav_header_streaming(int(model.sample_rate_hz or 24000), data_size=0)
