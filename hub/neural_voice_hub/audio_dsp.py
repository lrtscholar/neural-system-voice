"""Audio post-processing DSP & voice embedding blending.

Implements:
  - Edge silence trimming with configurable leading/trailing caps
  - Raised-cosine seam fades (eliminates chunk-boundary clicks/pops)
  - Smooth tanh soft-clipper above 0.95 knee (guaranteed peak <= 1.0)
  - Normalized weighted voice embedding blending + blend expression parser
  - Zero-dependency WAV (16-bit PCM & 32-bit float) and raw PCM encoding
"""

from __future__ import annotations

import io
import math
import struct
import wave
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VoiceComponent:
    """One weighted voice inside a single or blended voice specification."""

    voice_id: str
    weight: float


def parse_voice_blend(voice_spec: str) -> list[VoiceComponent]:
    """Parse single or weighted-blend voice strings.

    Supported formats:
      - `"af_heart"` -> `[VoiceComponent("af_heart", 1.0)]`
      - `"af_heart*0.72+af_bella*0.28"` -> normalized weights
      - `"af_heart:0.72,af_bella:0.28"` -> normalized weights
      - `"af_heart+af_bella"` -> equal 50/50 blend
    """
    spec = (voice_spec or "").strip()
    if not spec:
        return [VoiceComponent("af_heart", 1.0)]

    # Split on '+' or ','
    raw_parts = [p.strip() for p in spec.replace(",", "+").split("+") if p.strip()]
    parsed: list[tuple[str, float]] = []
    for part in raw_parts:
        if "*" in part:
            name, raw_w = part.split("*", 1)
            weight = _parse_positive_weight(raw_w)
        elif ":" in part:
            name, raw_w = part.split(":", 1)
            weight = _parse_positive_weight(raw_w)
        else:
            name, weight = part, 1.0
        name = name.strip()
        if name and weight > 0:
            parsed.append((name, weight))

    if not parsed:
        return [VoiceComponent("af_heart", 1.0)]

    total = sum(w for _, w in parsed)
    return [VoiceComponent(name, w / total) for name, w in parsed]


def _parse_positive_weight(raw: str) -> float:
    try:
        val = float(raw.strip())
        return val if math.isfinite(val) and val > 0 else 0.0
    except ValueError:
        return 0.0


def format_voice_blend(
    primary: str,
    secondary: str | None = None,
    secondary_weight: float = 0.0,
) -> str:
    """Format a primary + optional secondary blend into canonical spec string."""
    primary = (primary or "af_heart").strip()
    w2 = max(0.0, min(1.0, float(secondary_weight)))
    if not secondary or not secondary.strip() or secondary.strip() == primary or w2 <= 0.001:
        return primary
    if w2 >= 0.999:
        return secondary.strip()
    w1 = 1.0 - w2
    return f"{primary}*{w1:.2f}+{secondary.strip()}*{w2:.2f}"


def blend_embeddings(
    embeddings: dict[str, np.ndarray],
    components: list[VoiceComponent],
) -> np.ndarray:
    """Compute a normalized weighted linear combination of voice embeddings."""
    valid: list[tuple[np.ndarray, float]] = []
    for comp in components:
        if comp.weight <= 0:
            continue
        arr = embeddings.get(comp.voice_id)
        if arr is None and not comp.voice_id.endswith(".npy"):
            arr = embeddings.get(f"{comp.voice_id}.npy")
        if arr is not None:
            valid.append((np.asarray(arr, dtype=np.float32), float(comp.weight)))

    if not valid:
        raise KeyError(
            f"None of the requested voices {[c.voice_id for c in components]} "
            f"were found in embedding table ({len(embeddings)} entries)"
        )

    total_w = sum(w for _, w in valid)
    blended = np.zeros_like(valid[0][0], dtype=np.float32)
    for arr, weight in valid:
        blended += arr * (weight / total_w)
    return blended


def cap_edge_silence(
    audio: np.ndarray,
    sample_rate: int,
    leading_cap_ms: int = 35,
    trailing_cap_ms: int = 240,
    fade_ms: float = 5.0,
    threshold: float = 0.01,
) -> tuple[np.ndarray, int]:
    """Trim excessive leading/trailing silence and apply raised-cosine seam fades.

    Returns `(processed_audio, leading_samples_removed)`.
    """
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = samples.shape[0]
    if n == 0:
        return samples.copy(), 0

    voiced = np.flatnonzero(np.abs(samples) >= threshold)
    if voiced.size == 0:
        return samples.copy(), 0

    first_voice = int(voiced[0])
    last_voice = int(voiced[-1])

    leading_cap = max(0, int(round(leading_cap_ms * sample_rate / 1000.0)))
    trailing_cap = max(0, int(round(trailing_cap_ms * sample_rate / 1000.0)))

    start = max(0, first_voice - leading_cap)
    end = min(n - 1, last_voice + trailing_cap)
    out = samples[start : end + 1].copy()

    m = out.shape[0]
    fade_samples = min(int(round(fade_ms * sample_rate / 1000.0)), m // 2)
    if fade_samples > 1:
        idx = np.arange(fade_samples, dtype=np.float32)
        window = 0.5 * (1.0 - np.cos(np.pi * idx / float(fade_samples - 1)))
        if start > 0:
            out[:fade_samples] *= window
        if end < n - 1:
            out[-fade_samples:] *= window[::-1]

    return out, start


def soft_clip(audio: np.ndarray, knee: float = 0.95) -> np.ndarray:
    """Smooth tanh soft-clipper above `knee`, guaranteeing |sample| <= 1.0."""
    samples = np.asarray(audio, dtype=np.float32)
    if samples.size == 0:
        return samples.copy()

    out = samples.copy()
    headroom = max(1e-6, 1.0 - knee)
    abs_vals = np.abs(out)
    mask = abs_vals > knee
    if np.any(mask):
        signs = np.sign(out[mask])
        excess = (abs_vals[mask] - knee) / headroom
        out[mask] = signs * (knee + headroom * np.tanh(excess))
    return out


def encode_wav_pcm16(audio: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float32 audio [-1, 1] into a standard 16-bit PCM WAV byte buffer."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def encode_raw_pcm16(audio: np.ndarray) -> bytes:
    """Encode mono float32 audio [-1, 1] into little-endian signed 16-bit PCM bytes."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def encode_wav_header_streaming(sample_rate: int, data_size: int = 0x7FFFFFFF) -> bytes:
    """Build a 44-byte streaming WAV header for chunked HTTP audio responses."""
    channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    riff_size = min(0xFFFFFFFF, data_size + 36)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
