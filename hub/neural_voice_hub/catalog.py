"""Catalog loader for `catalog/models.json` with resilient schema adaptation.

Loads the shared repository model catalog (`../catalog/models.json` relative to
`hub/`) so macOS, Windows, Android, iPadOS, iOS, and the Hub all agree on TTS
and STT model IDs, license compliance gates, 5-device hardware fleet budgets,
resource tiers, latency profiles, and voice presets. Falls back to an embedded
curated catalog if `catalog/models.json` is not yet present on disk.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .chunker import ChunkBudget


@dataclass(frozen=True)
class LatencyProfile:
    """User-selectable latency vs. prosody profile."""

    id: str
    name: str
    description: str
    first_chunk_chars: int
    max_chunk_chars: int
    leading_silence_ms: int
    trailing_silence_ms: int
    target_ttfa_ms: int
    clause_trailing_ms: int = 110
    paragraph_trailing_ms: int = 420
    seam_fade_ms: float = 5.0

    def to_chunk_budget(
        self,
        *,
        first_chunk_chars: int | None = None,
        max_chunk_chars: int | None = None,
        leading_silence_ms: int | None = None,
        trailing_silence_ms: int | None = None,
    ) -> ChunkBudget:
        fc = first_chunk_chars if first_chunk_chars is not None else self.first_chunk_chars
        mc = max_chunk_chars if max_chunk_chars is not None else self.max_chunk_chars
        ls = leading_silence_ms if leading_silence_ms is not None else self.leading_silence_ms
        ts = trailing_silence_ms if trailing_silence_ms is not None else self.trailing_silence_ms
        return ChunkBudget(
            first_chunk_chars=max(25, int(fc)),
            first_clause_min_chars=max(16, min(35, int(fc) // 2)),
            max_chunk_chars=max(60, int(mc)),
            leading_silence_ms=max(0, int(ls)),
            clause_trailing_ms=min(int(ts), self.clause_trailing_ms),
            sentence_trailing_ms=max(20, int(ts)),
            paragraph_trailing_ms=max(int(ts) + 80, self.paragraph_trailing_ms),
            seam_fade_ms=self.seam_fade_ms,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DeviceProfile:
    """Target hardware device profile with usable app memory / Jetsam limits."""

    id: str
    name: str
    platform: str
    silicon: str
    memory_tiers_gb: list[int] = field(default_factory=lambda: [16])
    default_memory_gb: int = 16
    bandwidth_gb_s: float = 100.0
    usable_memory_ratio: float = 0.70
    safe_ram_mb: int = 8192
    hard_ram_mb: int = 10240
    prefer_ram_mb: int = 4096
    max_audio_llm_params_m: float = 8000.0
    supports_background_metal: bool = False
    can_host_lan_hub: bool = False
    primary_runtimes: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    def effective_budgets(self, memory_gb: int | None = None) -> tuple[int, int, int]:
        """Return (prefer_ram_mb, safe_ram_mb, hard_ram_mb) for a chosen RAM tier."""
        if memory_gb is None or memory_gb == self.default_memory_gb:
            return (self.prefer_ram_mb, self.safe_ram_mb, self.hard_ram_mb)

        mem = max(1, int(memory_gb))
        if self.id == "mac-m5-max":
            total_mb = mem * 1024
            return (int(total_mb * 0.50), int(total_mb * 0.70), int(total_mb * 0.88))
        if self.id == "ipad-pro-m5":
            if mem >= 16:
                return (5120, 11776, 12288)
            return (4096, 8704, 9216)
        if self.id == "galaxy-s25-ultra":
            if mem >= 16:
                return (4608, 9216, 12288)
            return (3500, 6144, 8192)
        if self.id == "laptop-rtx5090-mobile":
            return (16384, 20480, 21504)
        if self.id == "iphone-12":
            return (512, 1536, 1843)

        scale = mem / float(max(self.default_memory_gb, 1))
        return (
            int(self.prefer_ram_mb * scale),
            int(self.safe_ram_mb * scale),
            int(self.hard_ram_mb * scale),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelSpec:
    """Curated neural TTS model metadata from `catalog/models.json`."""

    id: str
    name: str
    tier: str  # "ultra-fast-cpu" | "balanced" | "studio"
    params_m: float
    disk_mb: float
    ram_mb: float
    cpu_rtf_est: float
    apple_silicon_rtf_est: float
    license: str
    sample_rate_hz: int
    runtimes: list[str] = field(default_factory=list)
    platforms: list[str] = field(default_factory=list)
    default_voices: list[str] = field(default_factory=list)
    download_sources: dict[str, Any] = field(default_factory=dict)
    recommended_profile: str = "balanced"
    description: str = ""
    architecture: str = ""
    architecture_category: str = "non-llm"  # "non-llm" | "hybrid-ar-flow" | "speech-llm" | "omni-llm"
    status: str = "active"  # "active" | "retired"
    streaming_mode: str = "chunked-streaming"  # "causal-streaming" | "chunked-streaming" | "batch"
    peak_ram_mb: float = 0.0
    ttfa_ms_est: float | None = None
    code_license: str = ""
    weight_license: str = ""
    commercial_safe: bool = True
    license_caveats: str = ""
    revenue_cap_usd: int | None = None
    forbids_hosted_api: bool = False
    languages: list[str] = field(default_factory=lambda: ["en"])
    supports_voice_cloning: bool = False
    supports_voice_blending: bool = False
    supports_multi_speaker: bool = False
    utmos_est: float | None = None
    wer_pct_est: float | None = None
    backend_family: str = "kokoro-onnx"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def worst_case_ram_mb(self) -> float:
        return self.peak_ram_mb if self.peak_ram_mb > 0 else self.ram_mb

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not data["extra"]:
            data.pop("extra", None)
        return data


@dataclass(frozen=True)
class STTModelSpec:
    """Curated neural STT / ASR model metadata from `catalog/models.json`."""

    id: str
    name: str
    tier: str
    params_m: float
    disk_mb: float
    ram_mb: float
    peak_ram_mb: float
    license: str
    wer_pct_est: float | None = None
    latency_ms_est: float | None = None
    architecture_category: str = "non-llm"
    status: str = "active"
    streaming_mode: str = "batch"
    code_license: str = ""
    weight_license: str = ""
    commercial_safe: bool = True
    license_caveats: str = ""
    revenue_cap_usd: int | None = None
    forbids_hosted_api: bool = False
    runtimes: list[str] = field(default_factory=list)
    platforms: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=lambda: ["en"])
    supports_diarization: bool = False
    supports_keyword_biasing: bool = False
    supports_translation: bool = False
    download_sources: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def worst_case_ram_mb(self) -> float:
        return self.peak_ram_mb if self.peak_ram_mb > 0 else self.ram_mb

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not data["extra"]:
            data.pop("extra", None)
        return data


@dataclass
class ModelCatalog:
    """Parsed catalog of latency profiles, TTS models, STT models, and hardware fleet."""

    source_path: str
    profiles: dict[str, LatencyProfile]
    models: dict[str, ModelSpec]
    schema_version: str = "2.0.0"
    default_model_by_platform: dict[str, str] = field(default_factory=dict)
    default_ultra_fast_by_platform: dict[str, str] = field(default_factory=dict)
    stt_models: dict[str, STTModelSpec] = field(default_factory=dict)
    hardware_fleet: dict[str, DeviceProfile] = field(default_factory=dict)

    def get_model(self, model_id: str) -> ModelSpec | None:
        if model_id in self.models:
            return self.models[model_id]
        # Tolerate OpenAI alias names like "tts-1", "tts-1-hd", "kokoro"
        alias_map = {
            "tts-1": self.default_model_id(),
            "tts-1-hd": self.default_model_id(),
            "kokoro": self.default_model_id(),
        }
        mapped = alias_map.get(model_id.lower())
        return self.models.get(mapped) if mapped else None

    def get_stt_model(self, model_id: str) -> STTModelSpec | None:
        return self.stt_models.get(model_id)

    def get_device(self, device_id: str) -> DeviceProfile | None:
        return self.hardware_fleet.get(device_id)

    def get_profile(self, profile_id: str) -> LatencyProfile | None:
        return self.profiles.get(profile_id)

    def default_model_id(self) -> str:
        # Prefer Kokoro ONNX CPU / balanced model if present, else first model
        for preferred in (
            "kokoro-82m-onnx-int8",
            "kokoro-82m-onnx",
            "kokoro-82m-v1",
            "kokoro-82m",
        ):
            if preferred in self.models:
                return preferred
        for mid, spec in self.models.items():
            if "kokoro" in mid.lower() and any("onnx" in r.lower() for r in spec.runtimes):
                return mid
        for mid, spec in self.models.items():
            if "kokoro" in mid.lower():
                return mid
        return next(iter(self.models))

    def default_profile_id(self) -> str:
        return "balanced" if "balanced" in self.profiles else next(iter(self.profiles))


DEFAULT_CATALOG_DATA: dict[str, Any] = {
    "schema_version": "2.0.0",
    "hardware_fleet": {
        "mac-m5-max": {
            "id": "mac-m5-max",
            "name": "Mac with Apple M5 Max",
            "platform": "macos",
            "silicon": "Apple M5 Max",
            "memory_tiers_gb": [36, 48, 64, 128],
            "default_memory_gb": 64,
            "bandwidth_gb_s": 614,
            "usable_memory_ratio": 0.70,
            "safe_ram_mb": 45875,
            "hard_ram_mb": 58368,
            "prefer_ram_mb": 32768,
            "max_audio_llm_params_m": 65000,
            "supports_background_metal": True,
            "can_host_lan_hub": True,
            "primary_runtimes": ["mlx", "mlx-audio", "mlx-audio-swift", "coreml", "fluidaudio-coreml", "whisper-cpp-coreml", "llama-cpp-cpu", "gguf-cpu", "xn-ptts", "sherpa-onnx", "onnx-cpu"],
            "caveats": ["Only fleet device able to host BF16 24B-31B Audio-LLMs and 4-bit ZONOS3-Small (128 GB)."],
        },
        "laptop-rtx5090-mobile": {
            "id": "laptop-rtx5090-mobile",
            "name": "Laptop with NVIDIA RTX 5090 Mobile (24 GB)",
            "platform": "windows",
            "silicon": "Blackwell GB203 (sm_120)",
            "memory_tiers_gb": [24],
            "default_memory_gb": 24,
            "bandwidth_gb_s": 896,
            "usable_memory_ratio": 0.85,
            "safe_ram_mb": 20480,
            "hard_ram_mb": 21504,
            "prefer_ram_mb": 16384,
            "max_audio_llm_params_m": 35000,
            "supports_background_metal": False,
            "can_host_lan_hub": True,
            "primary_runtimes": ["vllm", "vllm-omni", "sglang-omni", "pytorch-cuda", "onnx-cpu", "sherpa-onnx", "llama-cpp-cpu", "gguf-cpu", "xn-ptts", "faster-whisper"],
            "caveats": ["24 GB GDDR7 (NOT 32 GB desktop); no native upstream FlashAttention-4 on sm_120."],
        },
        "ipad-pro-m5": {
            "id": "ipad-pro-m5",
            "name": "iPad Pro (Apple M5)",
            "platform": "ipados",
            "silicon": "Apple M5",
            "memory_tiers_gb": [12, 16],
            "default_memory_gb": 12,
            "bandwidth_gb_s": 153.6,
            "usable_memory_ratio": 0.72,
            "safe_ram_mb": 8704,
            "hard_ram_mb": 9216,
            "prefer_ram_mb": 4096,
            "max_audio_llm_params_m": 4500,
            "supports_background_metal": False,
            "can_host_lan_hub": False,
            "primary_runtimes": ["mlx-audio-swift", "mlx", "fluidaudio-coreml", "sherpa-onnx", "onnx-cpu", "xn-ptts"],
            "caveats": ["Requires increased-memory-limit entitlement + MLX.Memory.cacheLimit; Metal invalidates on lock screen."],
        },
        "galaxy-s25-ultra": {
            "id": "galaxy-s25-ultra",
            "name": "Samsung Galaxy S25 Ultra",
            "platform": "android",
            "silicon": "Snapdragon 8 Elite (SM8750)",
            "memory_tiers_gb": [12, 16],
            "default_memory_gb": 12,
            "bandwidth_gb_s": 76.8,
            "usable_memory_ratio": 0.50,
            "safe_ram_mb": 6144,
            "hard_ram_mb": 8192,
            "prefer_ram_mb": 3500,
            "max_audio_llm_params_m": 4000,
            "supports_background_metal": False,
            "can_host_lan_hub": False,
            "primary_runtimes": ["sherpa-onnx", "onnx-cpu", "litert-qnn", "executorch", "xn-ptts"],
            "caveats": ["QNN HTP NPU requires static fixed-shape .bin binaries + upstream VAD."],
        },
        "iphone-12": {
            "id": "iphone-12",
            "name": "iPhone 12 (Regular, 4 GB RAM)",
            "platform": "ios",
            "silicon": "Apple A14 Bionic",
            "memory_tiers_gb": [4],
            "default_memory_gb": 4,
            "bandwidth_gb_s": 34.1,
            "usable_memory_ratio": 0.38,
            "safe_ram_mb": 1536,
            "hard_ram_mb": 1843,
            "prefer_ram_mb": 512,
            "max_audio_llm_params_m": 100,
            "supports_background_metal": False,
            "can_host_lan_hub": False,
            "primary_runtimes": ["sherpa-onnx", "onnx-cpu", "xn-ptts", "fluidaudio-coreml", "whisper-cpp-coreml"],
            "caveats": ["Strict iOS Jetsam ~1.8-2.2 GB hard cap; no Audio-LLMs >100M; avoid Metal for lock-screen TTS."],
        },
    },
    "latency_profiles": {
        "ultra-low": {
            "name": "Ultra-Low Latency",
            "description": "Fastest time-to-first-audio for screen readers, slow CPUs, and interactive chat.",
            "first_chunk_chars": 48,
            "max_chunk_chars": 160,
            "leading_silence_ms": 8,
            "trailing_silence_ms": 20,
            "target_ttfa_ms": 120,
        },
        "balanced": {
            "name": "Balanced (Recommended)",
            "description": "Snappy opening clause split with rich multi-sentence follow-on chunks for natural prosody.",
            "first_chunk_chars": 90,
            "max_chunk_chars": 240,
            "leading_silence_ms": 15,
            "trailing_silence_ms": 45,
            "target_ttfa_ms": 220,
        },
        "studio": {
            "name": "Studio Prosody",
            "description": "Longer phrase context and breathing pauses for audiobooks, articles, and long-form narration.",
            "first_chunk_chars": 180,
            "max_chunk_chars": 420,
            "leading_silence_ms": 30,
            "trailing_silence_ms": 90,
            "target_ttfa_ms": 500,
        },
    },
    "models": [
        {
            "id": "gradium-phonon-31m-en",
            "name": "Gradium Phonon 31M (EN)",
            "tier": "ultra-fast-cpu",
            "architecture_category": "hybrid-ar-flow",
            "streaming_mode": "causal-streaming",
            "params_m": 31.0,
            "disk_mb": 65.0,
            "ram_mb": 85.0,
            "peak_ram_mb": 140.0,
            "cpu_rtf_est": 0.12,
            "apple_silicon_rtf_est": 0.03,
            "ttfa_ms_est": 7.0,
            "license": "Apache-2.0",
            "code_license": "Apache-2.0",
            "weight_license": "Apache-2.0",
            "commercial_safe": True,
            "sample_rate_hz": 24000,
            "runtimes": ["xn-ptts", "gguf-cpu", "mlx-audio-swift"],
            "platforms": ["macos", "windows", "android", "ipados", "ios"],
            "default_voices": ["default_en"],
            "recommended_profile": "ultra-low",
            "description": "Ultra-low-latency (~7 ms TTFA) hybrid AR+Flow model in ~85 MB RAM; iPhone 12 Jetsam-safe.",
        },
        {
            "id": "piper-vits-en-medium",
            "name": "Piper VITS (English Medium ONNX)",
            "tier": "ultra-fast-cpu",
            "architecture_category": "non-llm",
            "streaming_mode": "chunked-streaming",
            "params_m": 20.0,
            "disk_mb": 75.0,
            "ram_mb": 140.0,
            "peak_ram_mb": 300.0,
            "cpu_rtf_est": 0.08,
            "apple_silicon_rtf_est": 0.03,
            "license": "GPL-3.0-or-later",
            "code_license": "GPL-3.0-or-later",
            "weight_license": "Per-voice",
            "commercial_safe": False,
            "sample_rate_hz": 22050,
            "runtimes": ["onnx-cpu", "sherpa-onnx"],
            "platforms": ["macos", "windows", "android", "ipados", "ios"],
            "default_voices": ["en_US-lessac-medium", "en_US-amy-medium", "en_GB-alba-medium"],
            "recommended_profile": "ultra-low",
            "description": "Ultra-lightweight VITS ONNX model for dual-core CPUs and edge devices.",
        },
        {
            "id": "kokoro-82m-onnx-int8",
            "name": "Kokoro-82M v1.0 (ONNX INT8 CPU)",
            "tier": "ultra-fast-cpu",
            "architecture_category": "non-llm",
            "streaming_mode": "chunked-streaming",
            "params_m": 82.0,
            "disk_mb": 142.0,
            "ram_mb": 320.0,
            "peak_ram_mb": 500.0,
            "cpu_rtf_est": 0.34,
            "apple_silicon_rtf_est": 0.07,
            "license": "Apache-2.0",
            "code_license": "Apache-2.0",
            "weight_license": "Apache-2.0",
            "commercial_safe": True,
            "sample_rate_hz": 24000,
            "runtimes": ["onnx-cpu", "sherpa-onnx", "litert-qnn"],
            "platforms": ["macos", "windows", "android", "ipados", "ios"],
            "default_voices": [
                "af_heart",
                "af_bella",
                "af_nicole",
                "am_michael",
                "am_fenrir",
                "bf_emma",
                "bm_george",
            ],
            "download_sources": {
                "model_url": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
                "voices_url": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
            },
            "recommended_profile": "balanced",
            "description": "Quantized INT8 Kokoro-82M with full multi-voice embedding blending (~300-500 MB RAM).",
        },
        {
            "id": "kokoro-82m-onnx",
            "name": "Kokoro-82M v1.0 (ONNX FP16/FP32)",
            "tier": "balanced",
            "architecture_category": "non-llm",
            "streaming_mode": "chunked-streaming",
            "params_m": 82.0,
            "disk_mb": 326.0,
            "ram_mb": 480.0,
            "peak_ram_mb": 720.0,
            "cpu_rtf_est": 0.51,
            "apple_silicon_rtf_est": 0.09,
            "license": "Apache-2.0",
            "code_license": "Apache-2.0",
            "weight_license": "Apache-2.0",
            "commercial_safe": True,
            "sample_rate_hz": 24000,
            "runtimes": ["onnx-cpu", "mlx", "coreml"],
            "platforms": ["macos", "windows", "android", "ipados"],
            "default_voices": [
                "af_heart",
                "af_bella",
                "af_nicole",
                "am_michael",
                "am_fenrir",
                "bf_emma",
                "bm_george",
            ],
            "download_sources": {
                "model_url": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
                "voices_url": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
            },
            "recommended_profile": "balanced",
            "description": "Full-precision Kokoro-82M v1.0 supporting weighted studio voice blends.",
        },
    ],
    "stt_models": [
        {
            "id": "moonshine-v2-small",
            "name": "Moonshine v2 Small Streaming (123M)",
            "tier": "ultra-fast-cpu",
            "architecture_category": "non-llm",
            "streaming_mode": "causal-streaming",
            "params_m": 123.0,
            "disk_mb": 150.0,
            "ram_mb": 280.0,
            "peak_ram_mb": 450.0,
            "wer_pct_est": 7.84,
            "latency_ms_est": 120.0,
            "license": "MIT",
            "code_license": "MIT",
            "weight_license": "MIT",
            "commercial_safe": True,
            "runtimes": ["onnx-cpu", "sherpa-onnx"],
            "platforms": ["macos", "windows", "android", "ipados", "ios"],
            "languages": ["en"],
            "notes": "Native streaming voice-agent STT (~120 ms chunk latency) safe on iPhone 12.",
        }
    ],
}


def resolve_catalog_path(explicit_path: str | Path | None = None) -> Path | None:
    """Find `catalog/models.json` via explicit path, env var, or repo relative path."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("NEURAL_VOICE_CATALOG")
    if env_path:
        candidates.append(Path(env_path))

    pkg_dir = Path(__file__).resolve().parent
    candidates.append(pkg_dir.parent.parent / "catalog" / "models.json")
    candidates.append(Path.cwd() / "catalog" / "models.json")
    candidates.append(Path.cwd().parent / "catalog" / "models.json")

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _infer_backend_family(model_id: str, runtimes: list[str]) -> str:
    lid = model_id.lower()
    if "kokoro" in lid and any("onnx" in r.lower() for r in runtimes):
        return "kokoro-onnx"
    if "piper" in lid or "vits" in lid:
        return "piper-onnx"
    if any(k in lid for k in ("supertonic", "kitten", "paradee", "pocket", "zipvoice")):
        return "supertonic-onnx"
    if any("onnx" in r.lower() for r in runtimes):
        return "supertonic-onnx"
    return "mock-preview"


def _infer_commercial_safe(license_str: str) -> bool:
    low = license_str.lower()
    if any(tok in low for tok in ("cc-by-nc", "non-commercial", "r&nc", "research", "gpl-3", "bilibili", "fish community")):
        return False
    return True


def _parse_profiles(raw_profiles: Any) -> dict[str, LatencyProfile]:
    profiles: dict[str, LatencyProfile] = {}

    if isinstance(raw_profiles, dict):
        items = list(raw_profiles.items())
    elif isinstance(raw_profiles, list):
        items = [(p.get("id", f"profile-{i}"), p) for i, p in enumerate(raw_profiles) if isinstance(p, dict)]
    else:
        items = []

    defaults = DEFAULT_CATALOG_DATA["latency_profiles"]
    for pid, pdata in items:
        if not isinstance(pdata, dict):
            continue
        fallback = defaults.get(pid, defaults["balanced"])
        trailing = int(pdata.get("trailing_silence_ms", fallback["trailing_silence_ms"]))
        seam = float(pdata.get("crossfade_ms", pdata.get("seam_fade_ms", 5.0)))
        profiles[pid] = LatencyProfile(
            id=str(pdata.get("id", pid)),
            name=str(pdata.get("name", pid.replace("-", " ").title())),
            description=str(pdata.get("description", fallback.get("description", ""))),
            first_chunk_chars=int(pdata.get("first_chunk_chars", fallback["first_chunk_chars"])),
            max_chunk_chars=int(pdata.get("max_chunk_chars", fallback["max_chunk_chars"])),
            leading_silence_ms=int(pdata.get("leading_silence_ms", fallback["leading_silence_ms"])),
            trailing_silence_ms=trailing,
            target_ttfa_ms=int(pdata.get("target_ttfa_ms", fallback["target_ttfa_ms"])),
            clause_trailing_ms=int(pdata.get("clause_trailing_ms", min(110, max(20, trailing)))),
            paragraph_trailing_ms=int(pdata.get("paragraph_trailing_ms", max(260, trailing + 160))),
            seam_fade_ms=seam,
        )

    if not profiles:
        return _parse_profiles(defaults)
    return profiles


def _parse_voices(raw_voices: Any) -> list[str]:
    if not isinstance(raw_voices, list):
        return ["af_heart"]
    voices: list[str] = []
    for entry in raw_voices:
        if isinstance(entry, str) and entry.strip():
            voices.append(entry.strip())
        elif isinstance(entry, dict):
            vid = entry.get("id") or entry.get("name")
            if vid:
                voices.append(str(vid).strip())
    return voices or ["af_heart"]


def _parse_fleet(raw_fleet: Any) -> dict[str, DeviceProfile]:
    fleet: dict[str, DeviceProfile] = {}
    if not isinstance(raw_fleet, dict):
        raw_fleet = DEFAULT_CATALOG_DATA["hardware_fleet"]
    for did, item in raw_fleet.items():
        if not isinstance(item, dict):
            continue
        fleet[did] = DeviceProfile(
            id=str(item.get("id", did)),
            name=str(item.get("name", did)),
            platform=str(item.get("platform", "linux")),
            silicon=str(item.get("silicon", "")),
            memory_tiers_gb=[int(x) for x in item.get("memory_tiers_gb", [16])],
            default_memory_gb=int(item.get("default_memory_gb", 16)),
            bandwidth_gb_s=float(item.get("bandwidth_gb_s", 100.0)),
            usable_memory_ratio=float(item.get("usable_memory_ratio", 0.70)),
            safe_ram_mb=int(item.get("safe_ram_mb", 8192)),
            hard_ram_mb=int(item.get("hard_ram_mb", 10240)),
            prefer_ram_mb=int(item.get("prefer_ram_mb", 4096)),
            max_audio_llm_params_m=float(item.get("max_audio_llm_params_m", 8000.0)),
            supports_background_metal=bool(item.get("supports_background_metal", False)),
            can_host_lan_hub=bool(item.get("can_host_lan_hub", False)),
            primary_runtimes=[str(r) for r in item.get("primary_runtimes", [])],
            caveats=[str(c) for c in item.get("caveats", [])],
        )
    return fleet


def _parse_models(raw_models: Any) -> dict[str, ModelSpec]:
    models: dict[str, ModelSpec] = {}
    if not isinstance(raw_models, list):
        return models

    known_keys = {
        "id",
        "name",
        "tier",
        "params_m",
        "disk_mb",
        "ram_mb",
        "peak_ram_mb",
        "cpu_rtf_est",
        "apple_silicon_rtf_est",
        "ttfa_ms_est",
        "license",
        "code_license",
        "weight_license",
        "commercial_safe",
        "license_caveats",
        "revenue_cap_usd",
        "forbids_hosted_api",
        "sample_rate_hz",
        "runtimes",
        "platforms",
        "default_voices",
        "download_sources",
        "recommended_profile",
        "description",
        "notes",
        "architecture",
        "architecture_category",
        "status",
        "streaming_mode",
        "languages",
        "supports_voice_cloning",
        "supports_voice_blending",
        "supports_multi_speaker",
        "utmos_est",
        "wer_pct_est",
        "backend_family",
    }

    for item in raw_models:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        mid = str(item["id"]).strip()
        runtimes = [str(r) for r in item.get("runtimes", ["onnx-cpu"])]
        platforms = [str(p) for p in item.get("platforms", ["macos", "windows", "linux"])]
        languages = [str(lang) for lang in item.get("languages", ["en"])]
        dl = item.get("download_sources", {})
        if not isinstance(dl, dict):
            dl = {"url": str(dl)}
        extra = {k: v for k, v in item.items() if k not in known_keys}
        utmos = item.get("utmos_est")
        wer = item.get("wer_pct_est")
        ttfa = item.get("ttfa_ms_est")
        ram_mb = float(item.get("ram_mb") or 0.0)
        peak_ram_mb = float(item.get("peak_ram_mb") or ram_mb)
        lic = str(item.get("license", "Apache-2.0"))
        commercial_safe = (
            bool(item["commercial_safe"])
            if "commercial_safe" in item
            else _infer_commercial_safe(lic)
        )
        rev_cap = item.get("revenue_cap_usd")
        spec = ModelSpec(
            id=mid,
            name=str(item.get("name", mid)),
            tier=str(item.get("tier", "balanced")),
            params_m=float(item.get("params_m") or 0.0),
            disk_mb=float(item.get("disk_mb") or 0.0),
            ram_mb=ram_mb,
            peak_ram_mb=peak_ram_mb,
            cpu_rtf_est=float(item.get("cpu_rtf_est") or 0.25),
            apple_silicon_rtf_est=float(item.get("apple_silicon_rtf_est") or 0.1),
            ttfa_ms_est=float(ttfa) if ttfa is not None else None,
            license=lic,
            code_license=str(item.get("code_license") or lic),
            weight_license=str(item.get("weight_license") or lic),
            commercial_safe=commercial_safe,
            license_caveats=str(item.get("license_caveats") or ""),
            revenue_cap_usd=int(rev_cap) if rev_cap is not None else None,
            forbids_hosted_api=bool(item.get("forbids_hosted_api", False)),
            sample_rate_hz=int(item.get("sample_rate_hz") or 24000),
            runtimes=runtimes,
            platforms=platforms,
            default_voices=_parse_voices(item.get("default_voices")),
            download_sources=dl,
            recommended_profile=str(item.get("recommended_profile", "balanced")),
            description=str(item.get("description") or item.get("notes") or ""),
            architecture=str(item.get("architecture") or ""),
            architecture_category=str(item.get("architecture_category") or "non-llm"),
            status=str(item.get("status") or "active"),
            streaming_mode=str(item.get("streaming_mode") or "chunked-streaming"),
            languages=languages,
            supports_voice_cloning=bool(item.get("supports_voice_cloning", False)),
            supports_voice_blending=bool(
                item.get("supports_voice_blending", "kokoro" in mid.lower())
            ),
            supports_multi_speaker=bool(item.get("supports_multi_speaker", False)),
            utmos_est=float(utmos) if utmos is not None else None,
            wer_pct_est=float(wer) if wer is not None else None,
            backend_family=str(item.get("backend_family") or _infer_backend_family(mid, runtimes)),
            extra=extra,
        )
        models[mid] = spec
    return models


def _parse_stt_models(raw_stt: Any) -> dict[str, STTModelSpec]:
    models: dict[str, STTModelSpec] = {}
    if not isinstance(raw_stt, list):
        return models

    known_keys = {
        "id",
        "name",
        "tier",
        "params_m",
        "disk_mb",
        "ram_mb",
        "peak_ram_mb",
        "wer_pct_est",
        "latency_ms_est",
        "license",
        "code_license",
        "weight_license",
        "commercial_safe",
        "license_caveats",
        "revenue_cap_usd",
        "forbids_hosted_api",
        "architecture_category",
        "status",
        "streaming_mode",
        "runtimes",
        "platforms",
        "languages",
        "supports_diarization",
        "supports_keyword_biasing",
        "supports_translation",
        "download_sources",
        "description",
        "notes",
    }

    for item in raw_stt:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        mid = str(item["id"]).strip()
        ram_mb = float(item.get("ram_mb") or 0.0)
        peak_ram_mb = float(item.get("peak_ram_mb") or ram_mb)
        lic = str(item.get("license", "Apache-2.0"))
        wer = item.get("wer_pct_est")
        lat = item.get("latency_ms_est")
        rev_cap = item.get("revenue_cap_usd")
        dl = item.get("download_sources", {})
        if not isinstance(dl, dict):
            dl = {"url": str(dl)}
        extra = {k: v for k, v in item.items() if k not in known_keys}
        models[mid] = STTModelSpec(
            id=mid,
            name=str(item.get("name", mid)),
            tier=str(item.get("tier", "balanced")),
            params_m=float(item.get("params_m") or 0.0),
            disk_mb=float(item.get("disk_mb") or 0.0),
            ram_mb=ram_mb,
            peak_ram_mb=peak_ram_mb,
            wer_pct_est=float(wer) if wer is not None else None,
            latency_ms_est=float(lat) if lat is not None else None,
            license=lic,
            code_license=str(item.get("code_license") or lic),
            weight_license=str(item.get("weight_license") or lic),
            commercial_safe=(
                bool(item["commercial_safe"])
                if "commercial_safe" in item
                else _infer_commercial_safe(lic)
            ),
            license_caveats=str(item.get("license_caveats") or ""),
            revenue_cap_usd=int(rev_cap) if rev_cap is not None else None,
            forbids_hosted_api=bool(item.get("forbids_hosted_api", False)),
            architecture_category=str(item.get("architecture_category") or "non-llm"),
            status=str(item.get("status") or "active"),
            streaming_mode=str(item.get("streaming_mode") or "batch"),
            runtimes=[str(r) for r in item.get("runtimes", ["onnx-cpu"])],
            platforms=[str(p) for p in item.get("platforms", ["macos", "windows"])],
            languages=[str(lang) for lang in item.get("languages", ["en"])],
            supports_diarization=bool(item.get("supports_diarization", False)),
            supports_keyword_biasing=bool(item.get("supports_keyword_biasing", False)),
            supports_translation=bool(item.get("supports_translation", False)),
            download_sources=dl,
            description=str(item.get("description") or item.get("notes") or ""),
            extra=extra,
        )
    return models


def load_catalog(catalog_path: str | Path | None = None) -> ModelCatalog:
    """Load `catalog/models.json` or fall back to built-in curated catalog."""
    resolved = resolve_catalog_path(catalog_path)
    if resolved is not None:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        source = str(resolved)
    else:
        raw = DEFAULT_CATALOG_DATA
        source = "builtin-fallback"

    profiles = _parse_profiles(raw.get("latency_profiles"))
    models = _parse_models(raw.get("models"))
    if not models:
        models = _parse_models(DEFAULT_CATALOG_DATA["models"])
    stt_models = _parse_stt_models(raw.get("stt_models"))
    if not stt_models:
        stt_models = _parse_stt_models(DEFAULT_CATALOG_DATA.get("stt_models"))
    fleet = _parse_fleet(raw.get("hardware_fleet"))

    return ModelCatalog(
        source_path=source,
        profiles=profiles,
        models=models,
        schema_version=str(raw.get("schema_version", "2.0.0")),
        default_model_by_platform=dict(raw.get("default_model_by_platform") or {}),
        default_ultra_fast_by_platform=dict(raw.get("default_ultra_fast_by_platform") or {}),
        stt_models=stt_models,
        hardware_fleet=fleet,
    )
