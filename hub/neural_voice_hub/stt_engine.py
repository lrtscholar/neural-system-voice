"""High-level STT / Whisper engine supporting WAV/audio bytes and float32 arrays."""

from __future__ import annotations

import io
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import STTModelSpec
from .stt_backends import STTBackendRegistry, STTResult


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int = 16000) -> np.ndarray:
    """Fast, dependency-free linear resampler to 16 kHz mono float32."""
    if src_sr == dst_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    dst_len = max(1, int(round(audio.size * (float(dst_sr) / float(src_sr)))))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=True)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=True)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def decode_audio_bytes_to_16k(audio_bytes: bytes, filename: str = "audio.wav") -> np.ndarray:
    """Decode WAV (stdlib) or MP3/M4A/FLAC/OGG (via PyAV) into 16 kHz mono float32."""
    if not audio_bytes:
        return np.zeros(0, dtype=np.float32)

    # Fast stdlib path for standard RIFF WAV PCM16
    if audio_bytes[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                sr = wf.getframerate()
                n_channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sample_width == 2:
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if n_channels > 1:
                    pcm = pcm.reshape(-1, n_channels).mean(axis=1)
                return _resample_linear(pcm, sr, 16000)
        except Exception:
            pass

    # Fallback via PyAV (installed with faster-whisper) for MP3, M4A, OGG, FLAC, WebM
    suffix = Path(filename).suffix or ".wav"
    try:
        import av

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            container = av.open(tmp.name)
            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=16000)
            chunks: list[np.ndarray] = []
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray().reshape(-1))
            for rf in resampler.resample(None):
                chunks.append(rf.to_ndarray().reshape(-1))
            container.close()
            if chunks:
                return np.concatenate(chunks).astype(np.float32)
            return np.zeros(0, dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Unsupported or unreadable audio input ({filename}): {exc}") from exc


class NeuralSTTEngine:
    """Unified STT engine wrapping faster-whisper, mlx-whisper, and preview mock."""

    def __init__(self, registry: STTBackendRegistry) -> None:
        self.registry = registry

    def transcribe_array(
        self,
        audio: np.ndarray,
        *,
        sample_rate: int,
        model: STTModelSpec,
        settings: dict[str, Any] | None = None,
        reference_hint: str | None = None,
        force_preview: bool = False,
    ) -> STTResult:
        audio_16k = _resample_linear(np.asarray(audio, dtype=np.float32), sample_rate, 16000)
        backend = self.registry.resolve_runnable(model, force_preview=force_preview)
        return backend.transcribe(
            audio_16k,
            model_id=model.id,
            settings=settings or {},
            reference_hint=reference_hint,
        )

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.wav",
        model: STTModelSpec,
        settings: dict[str, Any] | None = None,
        reference_hint: str | None = None,
        force_preview: bool = False,
    ) -> STTResult:
        audio_16k = decode_audio_bytes_to_16k(audio_bytes, filename=filename)
        backend = self.registry.resolve_runnable(model, force_preview=force_preview)
        return backend.transcribe(
            audio_16k,
            model_id=model.id,
            settings=settings or {},
            reference_hint=reference_hint,
        )
