"""Runtime configuration & persistent state for the Neural Voice Hub."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .audio_dsp import format_voice_blend
from .catalog import LatencyProfile, ModelCatalog, ModelSpec, STTModelSpec
from .chunker import ChunkBudget
from .model_settings import get_model_settings_profile, validate_model_settings

DEFAULT_PRONUNCIATION_OVERRIDES: dict[str, str] = {
    "Kokoro": "Koh-koh-roh",
    "MLX": "M L X",
    "ONNX": "on-icks",
    "macOS": "Mac O S",
    "iPadOS": "iPad O S",
}


def default_cache_dir() -> Path:
    env_dir = os.environ.get("NEURAL_VOICE_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "neural-system-voice" / "models"


def default_state_path() -> Path:
    env_path = os.environ.get("NEURAL_VOICE_STATE_PATH")
    if env_path:
        return Path(env_path).expanduser()
    return Path.home() / ".config" / "neural-system-voice" / "hub_state.json"


@dataclass
class HubSelection:
    """Active user selection persisted across restarts and shared with OS bridges."""

    model_id: str
    profile_id: str
    primary_voice: str
    secondary_voice: str | None = None
    blend_weight: float = 0.0  # Weight of secondary voice [0.0, 1.0]
    speed: float = 1.0
    # Optional fine-grained DSP/chunking overrides (None = inherit from profile)
    first_chunk_chars: int | None = None
    max_chunk_chars: int | None = None
    leading_silence_ms: int | None = None
    trailing_silence_ms: int | None = None
    # Per-model settings, active presets, STT selection, and pronunciation lexicon
    stt_model_id: str = "whisper-large-v3-turbo"
    stt_preset_id: str = "max-accuracy"
    active_presets: dict[str, str] = field(default_factory=dict)
    per_model_settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    pronunciation_overrides: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_PRONUNCIATION_OVERRIDES)
    )

    @property
    def voice_spec(self) -> str:
        return format_voice_blend(self.primary_voice, self.secondary_voice, self.blend_weight)

    def chunk_budget(self, profile: LatencyProfile) -> ChunkBudget:
        return profile.to_chunk_budget(
            first_chunk_chars=self.first_chunk_chars,
            max_chunk_chars=self.max_chunk_chars,
            leading_silence_ms=self.leading_silence_ms,
            trailing_silence_ms=self.trailing_silence_ms,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["voice_spec"] = self.voice_spec
        return data


class HubStateStore:
    """Manages active model/profile/voice & per-model settings with JSON persistence."""

    def __init__(
        self,
        catalog: ModelCatalog,
        state_path: Path | None = None,
        persist: bool = True,
    ) -> None:
        self.catalog = catalog
        self.state_path = state_path or default_state_path()
        self.persist = persist
        self.selection = self._load_or_default()

    def _default_stt_model_id(self) -> str:
        for candidate in ("whisper-large-v3-turbo", "whisper-small", "whisper-base-coreml"):
            if candidate in self.catalog.stt_models:
                return candidate
        return next(iter(self.catalog.stt_models), "whisper-base-coreml")

    def _default_selection(self) -> HubSelection:
        model_id = self.catalog.default_model_id()
        model = self.catalog.models[model_id]
        profile_id = (
            model.recommended_profile
            if model.recommended_profile in self.catalog.profiles
            else self.catalog.default_profile_id()
        )
        voices = model.default_voices or ["af_heart"]
        primary = voices[0]
        secondary = voices[1] if len(voices) > 1 and "kokoro" in model_id.lower() else None
        blend = 0.28 if (primary == "af_heart" and secondary == "af_bella") else 0.0
        stt_id = self._default_stt_model_id()
        return HubSelection(
            model_id=model_id,
            profile_id=profile_id,
            primary_voice=primary,
            secondary_voice=secondary,
            blend_weight=blend,
            speed=0.98 if blend > 0 else 1.0,
            stt_model_id=stt_id,
            stt_preset_id="max-accuracy",
            active_presets={},
            per_model_settings={},
            pronunciation_overrides=dict(DEFAULT_PRONUNCIATION_OVERRIDES),
        )

    def _load_or_default(self) -> HubSelection:
        default_sel = self._default_selection()
        if not self.persist or not self.state_path.is_file():
            return default_sel
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return default_sel

        model_id = raw.get("model_id", default_sel.model_id)
        if model_id not in self.catalog.models:
            model_id = default_sel.model_id

        profile_id = raw.get("profile_id", default_sel.profile_id)
        if profile_id not in self.catalog.profiles:
            profile_id = default_sel.profile_id

        stt_model_id = raw.get("stt_model_id", default_sel.stt_model_id)
        if stt_model_id not in self.catalog.stt_models:
            stt_model_id = default_sel.stt_model_id

        raw_presets = raw.get("active_presets")
        active_presets = dict(raw_presets) if isinstance(raw_presets, dict) else {}

        raw_pms = raw.get("per_model_settings")
        per_model_settings = (
            {str(k): dict(v) for k, v in raw_pms.items() if isinstance(v, dict)}
            if isinstance(raw_pms, dict)
            else {}
        )

        raw_lex = raw.get("pronunciation_overrides")
        if isinstance(raw_lex, dict):
            pronunciation = {str(k): str(v) for k, v in raw_lex.items() if str(k).strip()}
        else:
            pronunciation = dict(DEFAULT_PRONUNCIATION_OVERRIDES)

        return HubSelection(
            model_id=model_id,
            profile_id=profile_id,
            primary_voice=str(raw.get("primary_voice") or default_sel.primary_voice),
            secondary_voice=raw.get("secondary_voice"),
            blend_weight=max(0.0, min(1.0, float(raw.get("blend_weight", 0.0)))),
            speed=max(0.5, min(2.0, float(raw.get("speed", 1.0)))),
            first_chunk_chars=raw.get("first_chunk_chars"),
            max_chunk_chars=raw.get("max_chunk_chars"),
            leading_silence_ms=raw.get("leading_silence_ms"),
            trailing_silence_ms=raw.get("trailing_silence_ms"),
            stt_model_id=stt_model_id,
            stt_preset_id=str(raw.get("stt_preset_id") or "max-accuracy"),
            active_presets=active_presets,
            per_model_settings=per_model_settings,
            pronunciation_overrides=pronunciation,
        )

    def save(self) -> None:
        if not self.persist:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(self.selection.to_dict(), indent=2),
            encoding="utf-8",
        )

    def resolve_any_model(self, model_id: str) -> ModelSpec | STTModelSpec | None:
        return self.catalog.get_model(model_id) or self.catalog.get_stt_model(model_id)

    def active_model(self) -> ModelSpec:
        return self.catalog.models[self.selection.model_id]

    def active_stt_model(self) -> STTModelSpec:
        return self.catalog.stt_models[self.selection.stt_model_id]

    def active_profile(self) -> LatencyProfile:
        return self.catalog.profiles[self.selection.profile_id]

    def get_active_preset_id(self, model_id: str) -> str:
        spec = self.resolve_any_model(model_id)
        if spec is None:
            raise ValueError(f"Unknown model_id: {model_id!r}")
        profile = get_model_settings_profile(spec)
        stored = self.selection.active_presets.get(spec.id)
        if stored and profile.get_preset(stored) is not None:
            return stored
        return profile.default_preset_id

    def get_effective_settings(self, model_id: str) -> dict[str, Any]:
        """Merge schema defaults + active preset + saved per-model overrides."""
        spec = self.resolve_any_model(model_id)
        if spec is None:
            raise ValueError(f"Unknown model_id: {model_id!r}")
        profile = get_model_settings_profile(spec)
        values = profile.default_values()
        preset_id = self.get_active_preset_id(spec.id)
        preset = profile.get_preset(preset_id)
        if preset:
            values.update(validate_model_settings(profile, preset.values))
        overrides = self.selection.per_model_settings.get(spec.id)
        if overrides:
            values.update(validate_model_settings(profile, overrides))
        return values

    def apply_preset(self, model_id: str, preset_id: str) -> dict[str, Any]:
        spec = self.resolve_any_model(model_id)
        if spec is None:
            raise ValueError(f"Unknown model_id: {model_id!r}")
        profile = get_model_settings_profile(spec)
        preset = profile.get_preset(preset_id)
        if preset is None:
            raise ValueError(f"Unknown preset_id {preset_id!r} for model {spec.id!r}")
        self.selection.active_presets[spec.id] = preset.id
        # Reset custom overrides when explicitly selecting a preset so the preset applies cleanly.
        self.selection.per_model_settings[spec.id] = {}
        if isinstance(spec, STTModelSpec) and spec.id == self.selection.stt_model_id:
            self.selection.stt_preset_id = preset.id
        self.save()
        return self.get_effective_settings(spec.id)

    def update_model_settings(
        self,
        model_id: str,
        updates: dict[str, Any] | None = None,
        *,
        preset_id: str | None = None,
        reset: bool = False,
    ) -> dict[str, Any]:
        spec = self.resolve_any_model(model_id)
        if spec is None:
            raise ValueError(f"Unknown model_id: {model_id!r}")
        profile = get_model_settings_profile(spec)

        if reset:
            self.selection.active_presets[spec.id] = profile.default_preset_id
            self.selection.per_model_settings.pop(spec.id, None)
            if isinstance(spec, STTModelSpec) and spec.id == self.selection.stt_model_id:
                self.selection.stt_preset_id = profile.default_preset_id

        if preset_id is not None:
            preset = profile.get_preset(preset_id)
            if preset is None:
                raise ValueError(f"Unknown preset_id {preset_id!r} for model {spec.id!r}")
            self.selection.active_presets[spec.id] = preset.id
            self.selection.per_model_settings[spec.id] = {}
            if isinstance(spec, STTModelSpec) and spec.id == self.selection.stt_model_id:
                self.selection.stt_preset_id = preset.id

        if updates:
            cleaned = validate_model_settings(profile, updates)
            current = dict(self.selection.per_model_settings.get(spec.id, {}))
            current.update(cleaned)
            self.selection.per_model_settings[spec.id] = current

        self.save()
        return self.get_effective_settings(spec.id)

    def update_stt_selection(
        self,
        model_id: str | None = None,
        *,
        preset_id: str | None = None,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        target_id = model_id if model_id is not None else self.selection.stt_model_id
        spec = self.catalog.get_stt_model(target_id)
        if spec is None:
            raise ValueError(f"Unknown STT model_id: {target_id!r}")
        self.selection.stt_model_id = spec.id
        if preset_id is not None or settings:
            self.update_model_settings(spec.id, settings, preset_id=preset_id)
        else:
            self.selection.stt_preset_id = self.get_active_preset_id(spec.id)
            self.save()
        return {
            "stt_model_id": spec.id,
            "stt_preset_id": self.get_active_preset_id(spec.id),
            "settings": self.get_effective_settings(spec.id),
        }

    def update_pronunciation(
        self,
        overrides: dict[str, str],
        *,
        replace: bool = False,
    ) -> dict[str, str]:
        cleaned = {
            str(k).strip(): str(v).strip()
            for k, v in overrides.items()
            if str(k).strip() and str(v).strip()
        }
        if replace:
            self.selection.pronunciation_overrides = cleaned
        else:
            updated = dict(self.selection.pronunciation_overrides)
            updated.update(cleaned)
            self.selection.pronunciation_overrides = updated
        self.save()
        return dict(self.selection.pronunciation_overrides)

    def update(
        self,
        *,
        model_id: str | None = None,
        profile_id: str | None = None,
        primary_voice: str | None = None,
        secondary_voice: str | None = ...,  # type: ignore[assignment]
        blend_weight: float | None = None,
        speed: float | None = None,
        first_chunk_chars: int | None = ...,  # type: ignore[assignment]
        max_chunk_chars: int | None = ...,  # type: ignore[assignment]
        leading_silence_ms: int | None = ...,  # type: ignore[assignment]
        trailing_silence_ms: int | None = ...,  # type: ignore[assignment]
        reset_overrides: bool = False,
    ) -> HubSelection:
        sel = self.selection
        new_model_id = sel.model_id
        new_primary = sel.primary_voice
        new_secondary = sel.secondary_voice
        new_blend = sel.blend_weight

        if model_id is not None:
            resolved = self.catalog.get_model(model_id)
            if resolved is None:
                raise ValueError(f"Unknown model_id: {model_id!r}")
            new_model_id = resolved.id
            if new_model_id != sel.model_id and primary_voice is None:
                if resolved.default_voices and new_primary not in resolved.default_voices:
                    new_primary = resolved.default_voices[0]
                    new_secondary = (
                        resolved.default_voices[1]
                        if len(resolved.default_voices) > 1 and "kokoro" in new_model_id.lower()
                        else None
                    )
                    new_blend = 0.28 if (new_primary == "af_heart" and new_secondary == "af_bella") else 0.0

        new_profile_id = sel.profile_id
        if profile_id is not None:
            if profile_id not in self.catalog.profiles:
                raise ValueError(f"Unknown profile_id: {profile_id!r}")
            new_profile_id = profile_id

        if primary_voice is not None and primary_voice.strip():
            new_primary = primary_voice.strip()
        if secondary_voice is not ...:
            new_secondary = (
                secondary_voice.strip()
                if isinstance(secondary_voice, str) and secondary_voice.strip()
                else None
            )
        if blend_weight is not None:
            new_blend = max(0.0, min(1.0, float(blend_weight)))

        new_speed = max(0.65, min(1.40, float(speed))) if speed is not None else sel.speed

        if reset_overrides:
            fc = mc = ls = ts = None
        else:
            fc = sel.first_chunk_chars if first_chunk_chars is ... else first_chunk_chars
            mc = sel.max_chunk_chars if max_chunk_chars is ... else max_chunk_chars
            ls = sel.leading_silence_ms if leading_silence_ms is ... else leading_silence_ms
            ts = sel.trailing_silence_ms if trailing_silence_ms is ... else trailing_silence_ms

        self.selection = HubSelection(
            model_id=new_model_id,
            profile_id=new_profile_id,
            primary_voice=new_primary,
            secondary_voice=new_secondary,
            blend_weight=new_blend,
            speed=new_speed,
            first_chunk_chars=fc,
            max_chunk_chars=mc,
            leading_silence_ms=ls,
            trailing_silence_ms=ts,
            stt_model_id=sel.stt_model_id,
            stt_preset_id=sel.stt_preset_id,
            active_presets=dict(sel.active_presets),
            per_model_settings={k: dict(v) for k, v in sel.per_model_settings.items()},
            pronunciation_overrides=dict(sel.pronunciation_overrides),
        )
        self.save()
        return self.selection
