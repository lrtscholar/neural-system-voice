"""Catalog loader for `catalog/models.json` with resilient schema adaptation.

Loads the shared repository model catalog (`../catalog/models.json` relative to
`hub/`) so macOS, Windows, Android, iPadOS, and the Hub all agree on model IDs,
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
    languages: list[str] = field(default_factory=lambda: ["en"])
    supports_voice_cloning: bool = False
    supports_voice_blending: bool = False
    utmos_est: float | None = None
    wer_pct_est: float | None = None
    backend_family: str = "kokoro-onnx"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not data["extra"]:
            data.pop("extra", None)
        return data


@dataclass
class ModelCatalog:
    """Parsed catalog of latency profiles and TTS models."""

    source_path: str
    profiles: dict[str, LatencyProfile]
    models: dict[str, ModelSpec]
    schema_version: str = "1.0"
    default_model_by_platform: dict[str, str] = field(default_factory=dict)
    default_ultra_fast_by_platform: dict[str, str] = field(default_factory=dict)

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
    "schema_version": "1.0",
    "latency_profiles": {
        "ultra-low": {
            "name": "Ultra-Low Latency",
            "description": "Fastest time-to-first-audio for screen readers, slow CPUs, and interactive chat.",
            "first_chunk_chars": 60,
            "max_chunk_chars": 180,
            "leading_silence_ms": 20,
            "trailing_silence_ms": 140,
            "target_ttfa_ms": 95,
        },
        "balanced": {
            "name": "Balanced (Recommended)",
            "description": "Snappy opening clause split with rich multi-sentence follow-on chunks for natural prosody.",
            "first_chunk_chars": 95,
            "max_chunk_chars": 320,
            "leading_silence_ms": 35,
            "trailing_silence_ms": 240,
            "target_ttfa_ms": 160,
        },
        "studio": {
            "name": "Studio Prosody",
            "description": "Longer phrase context and breathing pauses for audiobooks, articles, and long-form narration.",
            "first_chunk_chars": 160,
            "max_chunk_chars": 460,
            "leading_silence_ms": 45,
            "trailing_silence_ms": 320,
            "target_ttfa_ms": 320,
        },
    },
    "models": [
        {
            "id": "piper-en-us-lessac-medium",
            "name": "Piper VITS (Lessac Medium)",
            "tier": "ultra-fast-cpu",
            "params_m": 15.0,
            "disk_mb": 63.0,
            "ram_mb": 140.0,
            "cpu_rtf_est": 0.06,
            "apple_silicon_rtf_est": 0.03,
            "license": "MIT",
            "sample_rate_hz": 22050,
            "runtimes": ["onnx-cpu", "sherpa-onnx"],
            "platforms": ["macos", "windows", "linux", "android"],
            "default_voices": ["en_US-lessac-medium", "en_US-amy-medium", "en_GB-alba-medium"],
            "download_sources": {
                "huggingface": "rhasspy/piper-voices",
            },
            "recommended_profile": "ultra-low",
            "description": "Ultra-lightweight VITS ONNX model that runs >15x faster than real time even on older dual-core laptops and Raspberry Pi.",
        },
        {
            "id": "kittentts-nano-0.1",
            "name": "KittenTTS Nano 15M (ONNX CPU)",
            "tier": "ultra-fast-cpu",
            "params_m": 15.0,
            "disk_mb": 25.0,
            "ram_mb": 90.0,
            "cpu_rtf_est": 0.08,
            "apple_silicon_rtf_est": 0.04,
            "license": "Apache-2.0",
            "sample_rate_hz": 24000,
            "runtimes": ["onnx-cpu"],
            "platforms": ["macos", "windows", "linux", "android", "ipados"],
            "default_voices": ["expr-voice-2-f", "expr-voice-2-m", "expr-voice-3-f", "expr-voice-3-m"],
            "download_sources": {
                "huggingface": "KittenML/kitten-tts-nano-0.1",
            },
            "recommended_profile": "ultra-low",
            "description": "Tiny 15M-parameter StyleTTS-family ONNX model (<25 MB) designed specifically for instant CPU synthesis without a GPU.",
        },
        {
            "id": "supertonic-onnx",
            "name": "Supertonic TTS (ONNX CPU)",
            "tier": "ultra-fast-cpu",
            "params_m": 66.0,
            "disk_mb": 140.0,
            "ram_mb": 260.0,
            "cpu_rtf_est": 0.07,
            "apple_silicon_rtf_est": 0.02,
            "license": "MIT",
            "sample_rate_hz": 24000,
            "runtimes": ["onnx-cpu", "webgpu"],
            "platforms": ["macos", "windows", "linux", "android"],
            "default_voices": ["M1", "M2", "F1", "F2"],
            "download_sources": {
                "huggingface": "Supertone/supertonic",
            },
            "recommended_profile": "ultra-low",
            "description": "Flow-matching on-device ONNX TTS engineered for extreme CPU throughput and low latency.",
        },
        {
            "id": "kokoro-82m-onnx-int8",
            "name": "Kokoro-82M v1.0 (ONNX INT8 CPU)",
            "tier": "balanced",
            "params_m": 82.0,
            "disk_mb": 92.0,
            "ram_mb": 340.0,
            "cpu_rtf_est": 0.19,
            "apple_silicon_rtf_est": 0.09,
            "license": "Apache-2.0",
            "sample_rate_hz": 24000,
            "runtimes": ["onnx-cpu", "sherpa-onnx"],
            "platforms": ["macos", "windows", "linux", "android", "ipados"],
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
            "description": "Quantized INT8 Kokoro-82M with full multi-voice embedding blending (~92 MB). Best realism-to-CPU-speed ratio across Windows, Linux, and older Macs.",
        },
        {
            "id": "kokoro-82m-onnx",
            "name": "Kokoro-82M v1.0 (ONNX FP32 / MLX)",
            "tier": "balanced",
            "params_m": 82.0,
            "disk_mb": 310.0,
            "ram_mb": 650.0,
            "cpu_rtf_est": 0.34,
            "apple_silicon_rtf_est": 0.07,
            "license": "Apache-2.0",
            "sample_rate_hz": 24000,
            "runtimes": ["onnx-cpu", "mlx", "coreml"],
            "platforms": ["macos", "windows", "linux", "ipados"],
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
            "description": "Full-precision Kokoro-82M v1.0 supporting weighted studio voice blends (e.g., 72% af_heart + 28% af_bella) and natural 24 kHz prosody.",
        },
        {
            "id": "chatterbox-turbo",
            "name": "Chatterbox-Turbo (Expressive Studio)",
            "tier": "studio",
            "params_m": 350.0,
            "disk_mb": 1400.0,
            "ram_mb": 2200.0,
            "cpu_rtf_est": 1.15,
            "apple_silicon_rtf_est": 0.22,
            "license": "MIT",
            "sample_rate_hz": 24000,
            "runtimes": ["pytorch", "mlx", "onnx-cpu"],
            "platforms": ["macos", "windows", "linux"],
            "default_voices": ["studio_warm_f", "studio_narrator_m", "conversational_f"],
            "download_sources": {
                "huggingface": "ResembleAI/chatterbox-turbo",
            },
            "recommended_profile": "studio",
            "description": "Expressive paralinguistic studio model with voice cloning and rich emotional prosody for Apple Silicon / GPU / high-core workstations.",
        },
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

    # Relative to hub/neural_voice_hub/catalog.py -> ../../.. -> repo root/catalog/models.json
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
        "cpu_rtf_est",
        "apple_silicon_rtf_est",
        "license",
        "sample_rate_hz",
        "runtimes",
        "platforms",
        "default_voices",
        "download_sources",
        "recommended_profile",
        "description",
        "notes",
        "architecture",
        "languages",
        "supports_voice_cloning",
        "supports_voice_blending",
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
        spec = ModelSpec(
            id=mid,
            name=str(item.get("name", mid)),
            tier=str(item.get("tier", "balanced")),
            params_m=float(item.get("params_m") or 0.0),
            disk_mb=float(item.get("disk_mb") or 0.0),
            ram_mb=float(item.get("ram_mb") or 0.0),
            cpu_rtf_est=float(item.get("cpu_rtf_est") or 0.25),
            apple_silicon_rtf_est=float(item.get("apple_silicon_rtf_est") or 0.1),
            license=str(item.get("license", "Apache-2.0")),
            sample_rate_hz=int(item.get("sample_rate_hz") or 24000),
            runtimes=runtimes,
            platforms=platforms,
            default_voices=_parse_voices(item.get("default_voices")),
            download_sources=dl,
            recommended_profile=str(item.get("recommended_profile", "balanced")),
            description=str(item.get("description") or item.get("notes") or ""),
            architecture=str(item.get("architecture") or ""),
            languages=languages,
            supports_voice_cloning=bool(item.get("supports_voice_cloning", False)),
            supports_voice_blending=bool(
                item.get("supports_voice_blending", "kokoro" in mid.lower())
            ),
            utmos_est=float(utmos) if utmos is not None else None,
            wer_pct_est=float(wer) if wer is not None else None,
            backend_family=str(item.get("backend_family") or _infer_backend_family(mid, runtimes)),
            extra=extra,
        )
        models[mid] = spec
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

    return ModelCatalog(
        source_path=source,
        profiles=profiles,
        models=models,
        schema_version=str(raw.get("schema_version", "1.0")),
        default_model_by_platform=dict(raw.get("default_model_by_platform") or {}),
        default_ultra_fast_by_platform=dict(raw.get("default_ultra_fast_by_platform") or {}),
    )
