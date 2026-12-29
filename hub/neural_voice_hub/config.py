"""Runtime configuration & persistent state for the Neural Voice Hub."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .audio_dsp import format_voice_blend
from .catalog import LatencyProfile, ModelCatalog, ModelSpec
from .chunker import ChunkBudget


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
    """Manages active model/profile/voice selection with optional JSON persistence."""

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
        return HubSelection(
            model_id=model_id,
            profile_id=profile_id,
            primary_voice=primary,
            secondary_voice=secondary,
            blend_weight=blend,
            speed=0.98 if blend > 0 else 1.0,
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
        )

    def save(self) -> None:
        if not self.persist:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(self.selection.to_dict(), indent=2),
            encoding="utf-8",
        )

    def active_model(self) -> ModelSpec:
        return self.catalog.models[self.selection.model_id]

    def active_profile(self) -> LatencyProfile:
        return self.catalog.profiles[self.selection.profile_id]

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
            # If switching to a different model and voice wasn't explicitly set,
            # ensure primary voice belongs to the new model's default voices.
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
            new_secondary = secondary_voice.strip() if isinstance(secondary_voice, str) and secondary_voice.strip() else None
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
        )
        self.save()
        return self.selection
