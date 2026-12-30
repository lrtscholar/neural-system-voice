"""FastAPI HTTP server for the Cross-Platform Neural TTS Hub.

Endpoints:
  - GET  /                    : Responsive Click-to-Switch Web UI
  - GET  /api/health          : System hardware, active config, runtime summary
  - GET  /api/models          : Curated models + local readiness + active flag
  - GET  /api/profiles        : Latency profiles (`ultra-low`, `balanced`, `studio`)
  - GET  /api/state           : Current persisted HubSelection + effective budget
  - POST /api/select          : Click-to-switch model, profile, voice/blend, speed, DSP
  - POST /api/benchmark       : Live CPU latency & quality benchmark (TTFA, RTF, WAV)
  - POST /api/install-default : OS default system-voice guidance & weight download helper
  - POST /v1/audio/speech     : OpenAI-compatible TTS endpoint (WAV / PCM, streaming)
  - GET  /v1/models           : OpenAI-compatible model list
"""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .accuracy import verify_tts_accuracy
from .advisor import EvaluationCriteria, evaluate_models, plan_fleet_topology
from .audio_dsp import format_voice_blend
from .backends import BackendRegistry, KokoroOnnxBackend
from .catalog import ModelCatalog, load_catalog
from .config import HubStateStore, default_cache_dir
from .engine import NeuralVoiceEngine
from .model_settings import get_model_settings_profile
from .ssml import AccuracyOptions, normalize_input
from .stt_backends import STTBackendRegistry
from .stt_backends.base import format_srt, format_vtt
from .stt_engine import NeuralSTTEngine

DEFAULT_BENCHMARK_TEXT = (
    "Welcome to the Neural System Voice Hub, where you can switch between ultra-fast "
    "CPU models and realistic Kokoro voice blends in a single click. "
    "Dual-budget chunking starts speaking within milliseconds while keeping natural "
    "multi-sentence prosody across every platform."
)


class SelectRequest(BaseModel):
    model_id: str | None = None
    profile_id: str | None = None
    primary_voice: str | None = None
    secondary_voice: str | None = None
    clear_secondary_voice: bool = False
    blend_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    speed: float | None = Field(default=None, ge=0.65, le=1.40)
    first_chunk_chars: int | None = Field(default=None, ge=25, le=400)
    max_chunk_chars: int | None = Field(default=None, ge=60, le=800)
    leading_silence_ms: int | None = Field(default=None, ge=0, le=200)
    trailing_silence_ms: int | None = Field(default=None, ge=20, le=800)
    reset_overrides: bool = False


class BenchmarkRequest(BaseModel):
    text: str = Field(default=DEFAULT_BENCHMARK_TEXT, min_length=1, max_length=4000)
    model_ids: list[str] | None = None
    profile_ids: list[str] | None = None
    voice: str | None = None
    speed: float | None = Field(default=None, ge=0.65, le=1.40)
    include_audio: bool = True
    force_preview: bool = False


class InstallDefaultRequest(BaseModel):
    model_id: str | None = None
    download_weights: bool = False
    target_os: str | None = None


class OpenAISpeechRequest(BaseModel):
    model: str = "kokoro-82m-onnx-int8"
    input: str = Field(..., min_length=1, max_length=16000)
    voice: str | None = None
    secondary_voice: str | None = None
    blend_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    response_format: Literal["wav", "pcm", "raw"] = "wav"
    speed: float | None = Field(default=None, ge=0.65, le=1.40)
    stream: bool = False
    profile: str | None = None


class AdvisorEvaluateRequest(BaseModel):
    device_id: str = "iphone-12"
    modality: Literal["tts", "stt"] = "tts"
    memory_gb: int | None = Field(default=None, ge=1, le=512)
    use_case: Literal["commercial", "hosted-api", "internal", "personal"] = "commercial"
    annual_revenue_usd: int | None = Field(default=None, ge=0)
    workload_mode: Literal["daily-system", "live-agent", "offline-batch"] = "daily-system"
    require_cloning: bool = False
    require_multi_speaker: bool = False
    require_diarization: bool = False
    require_keyword_biasing: bool = False
    require_background_safe: bool = False
    prefer_non_llm: bool = False
    include_retired: bool = False


class AdvisorTopologyRequest(BaseModel):
    use_case: Literal["commercial", "hosted-api", "internal", "personal"] = "commercial"
    annual_revenue_usd: int | None = Field(default=None, ge=0)
    workload_mode: Literal["daily-system", "live-agent", "offline-batch"] = "daily-system"
    mac_memory_gb: int = Field(default=64, ge=36, le=128)
    ipad_memory_gb: int = Field(default=12, ge=8, le=16)
    s25_memory_gb: int = Field(default=12, ge=8, le=16)


class ModelSettingsUpdateRequest(BaseModel):
    preset_id: str | None = None
    settings: dict[str, Any] | None = None
    reset: bool = False


class PronunciationUpdateRequest(BaseModel):
    overrides: dict[str, str] = Field(default_factory=dict)
    replace: bool = False


class PronunciationPreviewRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    model_id: str | None = None
    overrides: dict[str, str] | None = None


class STTSelectRequest(BaseModel):
    model_id: str | None = None
    preset_id: str | None = None
    settings: dict[str, Any] | None = None


class AccuracyVerifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    tts_model_id: str | None = None
    stt_model_id: str | None = None
    profile_id: str | None = None
    voice: str | None = None
    speed: float | None = Field(default=None, ge=0.65, le=1.40)
    expected_text: str | None = None
    force_preview: bool = False


def _static_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "static"


def _os_install_guide(target_os: str, base_url: str, model_id: str, voice_spec: str) -> dict[str, Any]:
    os_key = target_os.lower()
    if "darwin" in os_key or "mac" in os_key:
        return {
            "platform": "macos",
            "title": "macOS Native System Voice (AVSpeechSynthesisProviderAudioUnit)",
            "command": "bash platforms/macos/install-macos.sh",
            "steps": [
                "Run `bash platforms/macos/install-macos.sh` to build, install `/Applications/KokoroVoice.app`, and register the system Audio Unit extension.",
                "Open System Settings -> Accessibility -> Spoken Content -> System Voice -> select 'Kokoro Heart Natural'.",
                f"Optional: point any local tool or companion script to `{base_url}/v1/audio/speech` (model `{model_id}`, voice `{voice_spec}`).",
            ],
        }
    if "win" in os_key:
        return {
            "platform": "windows",
            "title": "Windows SAPI 5 / OneCore Neural System Voice",
            "command": "powershell -ExecutionPolicy Bypass -File platforms/windows/install-windows.ps1",
            "steps": [
                "Keep this Hub running locally (default `http://127.0.0.1:8765`).",
                "Run `platforms/windows/install-windows.ps1` to register the SAPI 5 neural voice token and set it as default Windows TTS voice.",
                "Click any model or latency profile in this Hub — Windows Narrator, Edge, and PowerShell System.Speech pick up changes immediately.",
            ],
        }
    if "android" in os_key:
        return {
            "platform": "android",
            "title": "Android System TTS Service (`platforms/android`)",
            "command": "cd platforms/android && ./gradlew installDebug",
            "steps": [
                "Build and install the Android TTS Engine APK from `platforms/android/`.",
                "Open Android Settings -> Accessibility -> Text-to-speech output -> select Neural System Voice.",
                f"Or connect over LAN to `{base_url}/v1/audio/speech` for remote synthesis.",
            ],
        }
    if "ipad" in os_key or "ios" in os_key:
        return {
            "platform": "ios" if "ios" in os_key and "ipad" not in os_key else "ipados",
            "title": "iPadOS / iOS Spoken Content Audio Unit (`platforms/ipados`)",
            "command": "cd platforms/ipados && xcodegen generate && open NeuralSystemVoicePad.xcodeproj",
            "steps": [
                "Generate and deploy the iPadOS/iOS host app + SpeechProviderExtension via Xcode (`com.apple.developer.kernel.increased-memory-limit` enabled for iPad Pro M5).",
                "Open Settings -> Accessibility -> Spoken Content -> Voices -> English -> select Neural System Voice.",
                f"On 4 GB iPhone 12, keep on-device fallback <=500 MB (e.g. `gradium-phonon-31m-en` or `kokoro-82m-onnx-int8`) and optionally point LAN Hub URL to `{base_url}` for studio models.",
            ],
        }
    return {
        "platform": "linux",
        "title": "Linux Local Speech Dispatcher / OpenAI Audio Endpoint",
        "command": f"curl -s {base_url}/v1/audio/speech -H 'Content-Type: application/json' -d '{{\"model\":\"{model_id}\",\"voice\":\"{voice_spec}\",\"input\":\"Hello from Linux.\"}}' -o test.wav && aplay test.wav",
        "steps": [
            "Keep `uv run neural-voice-hub` running as a user systemd service.",
            "Configure `speech-dispatcher` generic module or local apps to call `/v1/audio/speech` on `127.0.0.1:8765`.",
        ],
    }


def create_app(
    *,
    catalog_path: str | Path | None = None,
    cache_dir: Path | None = None,
    state_path: Path | None = None,
    persist_state: bool = True,
    allow_preview_fallback: bool = True,
) -> FastAPI:
    """Create and wire the FastAPI Neural Voice Hub application."""
    catalog: ModelCatalog = load_catalog(catalog_path)
    resolved_cache = cache_dir or default_cache_dir()
    store = HubStateStore(catalog=catalog, state_path=state_path, persist=persist_state)
    registry = BackendRegistry(
        cache_dir=resolved_cache,
        allow_preview_fallback=allow_preview_fallback,
    )
    engine = NeuralVoiceEngine(registry=registry)
    stt_registry = STTBackendRegistry(cache_dir=resolved_cache)
    stt_engine = NeuralSTTEngine(registry=stt_registry)

    app = FastAPI(
        title="Neural System Voice Hub",
        version=__version__,
        description="Cross-platform Click-to-Switch Neural TTS Hub & CPU Inference Engine",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Model-Id",
            "X-Profile-Id",
            "X-Voice-Spec",
            "X-Engine-Mode",
            "X-TTFA-Ms",
            "X-Synth-Ms",
            "X-Audio-Duration-S",
            "X-RTF",
            "X-Chunk-Count",
            "X-Sample-Rate",
        ],
    )

    # Expose internals on app.state for tests and plugins
    app.state.catalog = catalog
    app.state.store = store
    app.state.registry = registry
    app.state.engine = engine
    app.state.stt_registry = stt_registry
    app.state.stt_engine = stt_engine

    def _accuracy_options_for(model_id: str) -> AccuracyOptions:
        try:
            eff = store.get_effective_settings(model_id)
        except ValueError:
            eff = {}
        return AccuracyOptions.from_settings(eff, store.selection.pronunciation_overrides)

    def _enriched_stt_model(model_id: str) -> dict[str, Any]:
        spec = catalog.stt_models[model_id]
        status = stt_registry.status(spec)
        data = spec.to_dict()
        data["active"] = model_id == store.selection.stt_model_id
        data["active_preset_id"] = store.get_active_preset_id(model_id)
        data["backend"] = status.to_dict()
        return data

    def _enriched_model(model_id: str) -> dict[str, Any]:
        spec = catalog.models[model_id]
        backend = registry.get_primary(spec)
        status = registry.status_for(spec)
        data = spec.to_dict()
        data["active"] = model_id == store.selection.model_id
        data["supports_voice_blending"] = spec.supports_voice_blending or backend.supports_voice_blending()
        data["voices"] = backend.list_voices() if status.ready else list(spec.default_voices)
        data["backend"] = {
            "name": status.backend_name,
            "runtime_installed": status.runtime_installed,
            "weights_present": status.weights_present,
            "ready": status.ready,
            "engine_mode": status.engine_mode,
            "install_command": status.install_command,
            "weights_dir": status.weights_dir,
            "details": status.details,
        }
        return data

    def _state_payload() -> dict[str, Any]:
        model = store.active_model()
        profile = store.active_profile()
        budget = store.selection.chunk_budget(profile)
        return {
            "selection": store.selection.to_dict(),
            "active_model": _enriched_model(model.id),
            "active_profile": profile.to_dict(),
            "active_model_settings": store.get_effective_settings(model.id),
            "active_preset_id": store.get_active_preset_id(model.id),
            "active_stt_model": _enriched_stt_model(store.selection.stt_model_id),
            "stt_preset_id": store.get_active_preset_id(store.selection.stt_model_id),
            "stt_settings": store.get_effective_settings(store.selection.stt_model_id),
            "pronunciation_overrides": dict(store.selection.pronunciation_overrides),
            "effective_budget": {
                "first_chunk_chars": budget.first_chunk_chars,
                "max_chunk_chars": budget.max_chunk_chars,
                "leading_silence_ms": budget.leading_silence_ms,
                "clause_trailing_ms": budget.clause_trailing_ms,
                "sentence_trailing_ms": budget.sentence_trailing_ms,
                "paragraph_trailing_ms": budget.paragraph_trailing_ms,
                "seam_fade_ms": budget.seam_fade_ms,
            },
        }

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> Response:
        index_file = _static_dir() / "index.html"
        if index_file.is_file():
            return FileResponse(index_file, media_type="text/html; charset=utf-8")
        return HTMLResponse("<h1>Neural System Voice Hub</h1><p>UI file missing.</p>")

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        model = store.active_model()
        status = registry.status_for(model)
        return {
            "status": "ok",
            "version": __version__,
            "catalog_source": catalog.source_path,
            "model_count": len(catalog.models),
            "stt_model_count": len(catalog.stt_models),
            "fleet_device_count": len(catalog.hardware_fleet),
            "profile_count": len(catalog.profiles),
            "active_model_id": store.selection.model_id,
            "active_profile_id": store.selection.profile_id,
            "active_engine_mode": status.engine_mode,
            "host": {
                "os": platform.system(),
                "release": platform.release(),
                "arch": platform.machine(),
                "cpu_count": os.cpu_count() or 1,
                "python": platform.python_version(),
            },
        }

    @app.get("/api/models")
    def api_models() -> dict[str, Any]:
        models_out = [_enriched_model(mid) for mid in catalog.models]
        return {
            "catalog_source": catalog.source_path,
            "active_model_id": store.selection.model_id,
            "default_model_by_platform": catalog.default_model_by_platform,
            "default_ultra_fast_by_platform": catalog.default_ultra_fast_by_platform,
            "models": models_out,
        }

    @app.get("/api/profiles")
    def api_profiles() -> dict[str, Any]:
        profiles_out = []
        for pid, prof in catalog.profiles.items():
            d = prof.to_dict()
            d["active"] = pid == store.selection.profile_id
            profiles_out.append(d)
        return {
            "active_profile_id": store.selection.profile_id,
            "profiles": profiles_out,
        }

    @app.get("/api/stt-models")
    def api_stt_models() -> dict[str, Any]:
        return {
            "catalog_source": catalog.source_path,
            "active_stt_model_id": store.selection.stt_model_id,
            "count": len(catalog.stt_models),
            "models": [_enriched_stt_model(mid) for mid in catalog.stt_models],
        }

    @app.get("/api/models/{model_id}/settings")
    def api_get_model_settings(model_id: str) -> dict[str, Any]:
        spec = store.resolve_any_model(model_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
        profile = get_model_settings_profile(spec)
        return {
            **profile.to_dict(),
            "active_preset_id": store.get_active_preset_id(spec.id),
            "values": store.get_effective_settings(spec.id),
            "overrides": store.selection.per_model_settings.get(spec.id, {}),
        }

    @app.post("/api/models/{model_id}/settings")
    def api_update_model_settings(model_id: str, req: ModelSettingsUpdateRequest) -> dict[str, Any]:
        spec = store.resolve_any_model(model_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
        try:
            values = store.update_model_settings(
                spec.id,
                req.settings,
                preset_id=req.preset_id,
                reset=req.reset,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        profile = get_model_settings_profile(spec)
        return {
            **profile.to_dict(),
            "active_preset_id": store.get_active_preset_id(spec.id),
            "values": values,
            "overrides": store.selection.per_model_settings.get(spec.id, {}),
        }

    @app.get("/api/pronunciation")
    def api_get_pronunciation() -> dict[str, Any]:
        return {
            "count": len(store.selection.pronunciation_overrides),
            "overrides": dict(store.selection.pronunciation_overrides),
        }

    @app.post("/api/pronunciation")
    def api_update_pronunciation(req: PronunciationUpdateRequest) -> dict[str, Any]:
        updated = store.update_pronunciation(req.overrides, replace=req.replace)
        return {
            "count": len(updated),
            "overrides": updated,
        }

    @app.post("/api/pronunciation/preview")
    def api_preview_pronunciation(req: PronunciationPreviewRequest) -> dict[str, Any]:
        target_id = req.model_id or store.selection.model_id
        try:
            eff = store.get_effective_settings(target_id)
        except ValueError:
            eff = {}
        overrides = (
            req.overrides if req.overrides is not None else store.selection.pronunciation_overrides
        )
        accuracy = AccuracyOptions.from_settings(eff, overrides)
        raw_norm = normalize_input(req.text, accuracy=None)
        acc_norm = normalize_input(req.text, accuracy=accuracy)
        return {
            "original": req.text,
            "baseline_normalized": raw_norm.text,
            "normalized": acc_norm.text,
            "speed_multiplier": acc_norm.speed_multiplier,
            "options": {
                "expand_units": accuracy.expand_units,
                "expand_currency": accuracy.expand_currency,
                "expand_versions": accuracy.expand_versions,
                "expand_acronyms": accuracy.expand_acronyms,
                "split_code_identifiers": accuracy.split_code_identifiers,
                "normalize_urls": accuracy.normalize_urls,
            },
        }

    @app.get("/api/stt/state")
    def api_stt_state() -> dict[str, Any]:
        spec = store.active_stt_model()
        profile = get_model_settings_profile(spec)
        return {
            "stt_model_id": spec.id,
            "stt_model": _enriched_stt_model(spec.id),
            "active_preset_id": store.get_active_preset_id(spec.id),
            "settings": store.get_effective_settings(spec.id),
            "schema": profile.to_dict(),
        }

    @app.post("/api/stt/select")
    def api_stt_select(req: STTSelectRequest) -> dict[str, Any]:
        try:
            store.update_stt_selection(
                req.model_id,
                preset_id=req.preset_id,
                settings=req.settings,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return api_stt_state()

    @app.post("/v1/audio/transcriptions")
    async def openai_audio_transcriptions(
        file: UploadFile = File(...),
        model: str | None = Form(default=None),
        language: str | None = Form(default=None),
        prompt: str | None = Form(default=None),
        temperature: float | None = Form(default=None),
        response_format: str = Form(default="json"),
        beam_size: int | None = Form(default=None),
        vad_filter: bool | None = Form(default=None),
        word_timestamps: bool | None = Form(default=None),
    ) -> Response:
        model_id = model or store.selection.stt_model_id
        if model_id in ("whisper-1", "whisper"):
            model_id = store.selection.stt_model_id
        spec = catalog.get_stt_model(model_id)
        if spec is None:
            spec = store.active_stt_model()

        settings = dict(store.get_effective_settings(spec.id))
        if language is not None and language.strip():
            settings["language"] = language.strip()
        if prompt is not None:
            settings["initial_prompt"] = prompt
        if temperature is not None:
            settings["temperature"] = float(temperature)
        if beam_size is not None:
            settings["beam_size"] = int(beam_size)
        if vad_filter is not None:
            settings["vad_filter"] = bool(vad_filter)
        if word_timestamps is not None:
            settings["word_timestamps"] = bool(word_timestamps)
        if response_format in ("srt", "vtt") and word_timestamps is None:
            settings["word_timestamps"] = True

        audio_bytes = await file.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        try:
            result = stt_engine.transcribe_bytes(
                audio_bytes,
                filename=file.filename or "audio.wav",
                model=spec,
                settings=settings,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        fmt = response_format.lower()
        if fmt == "text":
            return PlainTextResponse(result.text)
        if fmt == "srt":
            return PlainTextResponse(format_srt(result.segments), media_type="text/plain; charset=utf-8")
        if fmt == "vtt":
            return PlainTextResponse(format_vtt(result.segments), media_type="text/vtt; charset=utf-8")
        if fmt == "verbose_json":
            import json as _json

            return Response(content=_json.dumps(result.to_dict()), media_type="application/json")
        import json as _json

        return Response(
            content=_json.dumps({"text": result.text, "model": result.model_id, "engine_mode": result.engine_mode}),
            media_type="application/json",
        )

    @app.post("/api/accuracy/verify")
    def api_accuracy_verify(req: AccuracyVerifyRequest) -> dict[str, Any]:
        tts_model = catalog.get_model(req.tts_model_id) if req.tts_model_id else store.active_model()
        if tts_model is None:
            raise HTTPException(status_code=400, detail=f"Unknown tts_model_id: {req.tts_model_id}")
        stt_model = catalog.get_stt_model(req.stt_model_id) if req.stt_model_id else store.active_stt_model()
        if stt_model is None:
            raise HTTPException(status_code=400, detail=f"Unknown stt_model_id: {req.stt_model_id}")
        profile = catalog.get_profile(req.profile_id) if req.profile_id else store.active_profile()
        if profile is None:
            raise HTTPException(status_code=400, detail=f"Unknown profile_id: {req.profile_id}")

        voice_spec = req.voice or (
            store.selection.voice_spec
            if tts_model.id == store.selection.model_id
            else (tts_model.default_voices[0] if tts_model.default_voices else "af_heart")
        )
        speed = req.speed if req.speed is not None else store.selection.speed
        budget = (
            store.selection.chunk_budget(profile)
            if tts_model.id == store.selection.model_id and profile.id == store.selection.profile_id
            else profile.to_chunk_budget()
        )
        return verify_tts_accuracy(
            req.text,
            tts_engine=engine,
            stt_engine=stt_engine,
            tts_model=tts_model,
            stt_model=stt_model,
            profile=profile,
            voice_spec=voice_spec,
            speed=speed,
            budget=budget,
            accuracy_options=_accuracy_options_for(tts_model.id),
            stt_settings=store.get_effective_settings(stt_model.id),
            expected_text=req.expected_text,
            force_preview=req.force_preview,
        )

    @app.get("/api/fleet")
    def api_fleet() -> dict[str, Any]:
        return {
            "catalog_source": catalog.source_path,
            "count": len(catalog.hardware_fleet),
            "devices": [d.to_dict() for d in catalog.hardware_fleet.values()],
        }

    @app.post("/api/advisor/evaluate")
    def api_advisor_evaluate(req: AdvisorEvaluateRequest) -> dict[str, Any]:
        try:
            return evaluate_models(
                catalog,
                EvaluationCriteria(
                    device_id=req.device_id,
                    modality=req.modality,
                    memory_gb=req.memory_gb,
                    use_case=req.use_case,
                    annual_revenue_usd=req.annual_revenue_usd,
                    workload_mode=req.workload_mode,
                    require_cloning=req.require_cloning,
                    require_multi_speaker=req.require_multi_speaker,
                    require_diarization=req.require_diarization,
                    require_keyword_biasing=req.require_keyword_biasing,
                    require_background_safe=req.require_background_safe,
                    prefer_non_llm=req.prefer_non_llm,
                    include_retired=req.include_retired,
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/advisor/topology")
    def api_advisor_topology(req: AdvisorTopologyRequest) -> dict[str, Any]:
        return plan_fleet_topology(
            catalog,
            use_case=req.use_case,
            annual_revenue_usd=req.annual_revenue_usd,
            workload_mode=req.workload_mode,
            mac_memory_gb=req.mac_memory_gb,
            ipad_memory_gb=req.ipad_memory_gb,
            s25_memory_gb=req.s25_memory_gb,
        )

    @app.get("/api/state")
    def api_state() -> dict[str, Any]:
        return _state_payload()

    @app.post("/api/select")
    def api_select(req: SelectRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model_id": req.model_id,
            "profile_id": req.profile_id,
            "primary_voice": req.primary_voice,
            "blend_weight": req.blend_weight,
            "speed": req.speed,
            "reset_overrides": req.reset_overrides,
        }
        if req.clear_secondary_voice:
            kwargs["secondary_voice"] = None
            if req.blend_weight is None:
                kwargs["blend_weight"] = 0.0
        elif req.secondary_voice is not None:
            kwargs["secondary_voice"] = req.secondary_voice

        if req.first_chunk_chars is not None:
            kwargs["first_chunk_chars"] = req.first_chunk_chars
        if req.max_chunk_chars is not None:
            kwargs["max_chunk_chars"] = req.max_chunk_chars
        if req.leading_silence_ms is not None:
            kwargs["leading_silence_ms"] = req.leading_silence_ms
        if req.trailing_silence_ms is not None:
            kwargs["trailing_silence_ms"] = req.trailing_silence_ms

        try:
            store.update(**kwargs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return _state_payload()

    @app.post("/api/benchmark")
    def api_benchmark(req: BenchmarkRequest) -> dict[str, Any]:
        target_model_ids = req.model_ids or [store.selection.model_id]
        target_profile_ids = req.profile_ids or [store.selection.profile_id]

        results: list[dict[str, Any]] = []
        for mid in target_model_ids:
            model = catalog.get_model(mid)
            if model is None:
                raise HTTPException(status_code=400, detail=f"Unknown model_id: {mid}")
            for pid in target_profile_ids:
                profile = catalog.get_profile(pid)
                if profile is None:
                    raise HTTPException(status_code=400, detail=f"Unknown profile_id: {pid}")

                use_custom_budget = (
                    model.id == store.selection.model_id
                    and profile.id == store.selection.profile_id
                )
                budget = (
                    store.selection.chunk_budget(profile)
                    if use_custom_budget
                    else profile.to_chunk_budget()
                )
                voice_spec = req.voice or (
                    store.selection.voice_spec
                    if model.id == store.selection.model_id
                    else (model.default_voices[0] if model.default_voices else "af_heart")
                )
                speed = req.speed if req.speed is not None else store.selection.speed

                synth = engine.synthesize(
                    req.text,
                    model=model,
                    profile=profile,
                    voice_spec=voice_spec,
                    speed=speed,
                    budget=budget,
                    accuracy=_accuracy_options_for(model.id),
                    force_preview=req.force_preview,
                )
                entry = synth.metrics.to_dict()
                entry["target_ttfa_ms"] = profile.target_ttfa_ms
                entry["catalog_cpu_rtf_est"] = model.cpu_rtf_est
                if req.include_audio:
                    entry["audio_wav_base64"] = synth.to_wav_base64()
                results.append(entry)

        return {
            "text_chars": len(req.text),
            "host_arch": platform.machine(),
            "cpu_count": os.cpu_count() or 1,
            "results": results,
        }

    @app.post("/api/install-default")
    def api_install_default(req: InstallDefaultRequest) -> dict[str, Any]:
        model_id = req.model_id or store.selection.model_id
        model = catalog.get_model(model_id)
        if model is None:
            raise HTTPException(status_code=400, detail=f"Unknown model_id: {model_id}")

        # Persist chosen model as the hub's default immediately
        store.update(model_id=model.id)
        backend = registry.get_primary(model)
        downloaded: dict[str, str] | None = None
        download_error: str | None = None

        if req.download_weights:
            if isinstance(backend, KokoroOnnxBackend):
                try:
                    downloaded = backend.download_weights()
                except Exception as exc:
                    download_error = str(exc)
            else:
                download_error = (
                    f"Automatic download is built-in for Kokoro ONNX models; for '{model.id}', "
                    f"fetch weights from {model.download_sources}."
                )

        target_os = req.target_os or platform.system()
        base_url = "http://127.0.0.1:8765"
        guide = _os_install_guide(target_os, base_url, model.id, store.selection.voice_spec)
        status = registry.status_for(model)

        return {
            "ok": download_error is None,
            "default_model_id": model.id,
            "default_profile_id": store.selection.profile_id,
            "default_voice_spec": store.selection.voice_spec,
            "backend_ready": status.ready,
            "engine_mode": status.engine_mode,
            "downloaded": downloaded,
            "download_error": download_error,
            "os_guide": guide,
        }

    @app.get("/v1/models")
    def openai_models() -> dict[str, Any]:
        data = [
            {
                "id": spec.id,
                "object": "model",
                "owned_by": spec.license,
                "tier": spec.tier,
            }
            for spec in catalog.models.values()
        ]
        return {"object": "list", "data": data}

    @app.post("/v1/audio/speech")
    def openai_audio_speech(req: OpenAISpeechRequest) -> Response:
        model = catalog.get_model(req.model)
        if model is None:
            model = store.active_model()

        profile_id = req.profile or store.selection.profile_id
        profile = catalog.get_profile(profile_id) or store.active_profile()
        if req.voice:
            if (
                req.secondary_voice
                and req.secondary_voice.strip()
                and "*" not in req.voice
                and "+" not in req.voice
            ):
                # Mobile clients pass blend_ratio as primary weight (e.g. 0.72);
                # format_voice_blend expects secondary weight (e.g. 0.28).
                primary_ratio = req.blend_ratio if req.blend_ratio is not None else 0.72
                secondary_weight = max(0.0, min(1.0, 1.0 - float(primary_ratio)))
                voice_spec = format_voice_blend(req.voice, req.secondary_voice, secondary_weight)
            else:
                voice_spec = req.voice
        else:
            voice_spec = store.selection.voice_spec
        speed = req.speed if req.speed is not None else store.selection.speed
        budget = (
            store.selection.chunk_budget(profile)
            if profile.id == store.selection.profile_id
            else profile.to_chunk_budget()
        )

        stream_sr = int(model.sample_rate_hz or 24000)
        media_type = "audio/wav" if req.response_format == "wav" else f"audio/L16; rate={stream_sr}; channels=1"

        if req.stream:
            stream_iter = engine.stream_pcm_chunks(
                req.input,
                model=model,
                profile=profile,
                voice_spec=voice_spec,
                speed=speed,
                budget=budget,
                accuracy=_accuracy_options_for(model.id),
                response_format=req.response_format,
            )
            return StreamingResponse(
                stream_iter,
                media_type=media_type,
                headers={
                    "X-Model-Id": model.id,
                    "X-Profile-Id": profile.id,
                    "X-Voice-Spec": voice_spec,
                    "X-Sample-Rate": str(stream_sr),
                },
            )

        result = engine.synthesize(
            req.input,
            model=model,
            profile=profile,
            voice_spec=voice_spec,
            speed=speed,
            budget=budget,
            accuracy=_accuracy_options_for(model.id),
        )
        payload = (
            result.to_wav_bytes()
            if req.response_format == "wav"
            else result.to_pcm16_bytes()
        )
        if req.response_format != "wav":
            media_type = f"audio/L16; rate={result.sample_rate}; channels=1"

        return Response(
            content=payload,
            media_type=media_type,
            headers={
                "X-Model-Id": result.metrics.model_id,
                "X-Profile-Id": result.metrics.profile_id,
                "X-Voice-Spec": result.metrics.voice_spec,
                "X-Engine-Mode": result.metrics.engine_mode,
                "X-TTFA-Ms": str(result.metrics.ttfa_ms),
                "X-Synth-Ms": str(result.metrics.total_synth_ms),
                "X-Audio-Duration-S": str(result.metrics.audio_duration_s),
                "X-RTF": str(result.metrics.rtf),
                "X-Chunk-Count": str(result.metrics.chunk_count),
                "X-Sample-Rate": str(result.sample_rate),
            },
        )

    return app


app = create_app()
