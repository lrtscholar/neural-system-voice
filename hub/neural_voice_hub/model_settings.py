"""Per-model tunable settings schemas, curated presets, and validation.

Gives every TTS and STT model family in `catalog/models.json` its own rich
set of user-adjustable parameters (chunking, DSP, precision, accuracy rules,
Whisper decoding/VAD/hotwords) and 3–5 curated presets that persist
independently per model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .catalog import ModelSpec, STTModelSpec

FieldType = Literal["slider", "select", "toggle", "text", "int"]


@dataclass(frozen=True)
class SettingField:
    """Single user-tunable setting belonging to a model family."""

    key: str
    label: str
    field_type: FieldType
    default: Any
    description: str = ""
    category: str = "general"
    min_val: float | None = None
    max_val: float | None = None
    step: float | None = None
    options: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelPreset:
    """Named bundle of tuned parameter values for a model family."""

    id: str
    name: str
    description: str
    values: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelSettingsProfile:
    """Full settings schema + presets bound to one catalog model."""

    model_id: str
    modality: Literal["tts", "stt"]
    fields: list[SettingField]
    presets: list[ModelPreset]
    default_preset_id: str

    def default_values(self) -> dict[str, Any]:
        base = {f.key: f.default for f in self.fields}
        preset = self.get_preset(self.default_preset_id)
        if preset:
            for k, v in preset.values.items():
                if k in base:
                    base[k] = v
        return base

    def get_preset(self, preset_id: str) -> ModelPreset | None:
        return next((p for p in self.presets if p.id == preset_id), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "modality": self.modality,
            "default_preset_id": self.default_preset_id,
            "defaults": self.default_values(),
            "fields": [f.to_dict() for f in self.fields],
            "presets": [p.to_dict() for p in self.presets],
        }


# ---------------------------------------------------------------------------
# Reusable accuracy normalization fields shared across TTS families
# ---------------------------------------------------------------------------

def _tts_accuracy_fields(
    *,
    expand_units: bool = True,
    expand_currency: bool = True,
    expand_versions: bool = True,
    expand_acronyms: bool = True,
    split_code_identifiers: bool = False,
    normalize_urls: bool = True,
) -> list[SettingField]:
    return [
        SettingField(
            key="expand_units",
            label="Expand Technical Units",
            field_type="toggle",
            default=expand_units,
            category="accuracy",
            description="Speak 24 kHz, 48 GB, 896 GB/s, and 90 ms in full words.",
        ),
        SettingField(
            key="expand_currency",
            label="Expand Currency",
            field_type="toggle",
            default=expand_currency,
            category="accuracy",
            description="Speak $19.99, $500k, and $1.2B naturally.",
        ),
        SettingField(
            key="expand_versions",
            label="Expand Version Numbers",
            field_type="toggle",
            default=expand_versions,
            category="accuracy",
            description="Speak v2.2.0 as 'version 2 point 2 point 0'.",
        ),
        SettingField(
            key="expand_acronyms",
            label="Expand Tech Acronyms",
            field_type="toggle",
            default=expand_acronyms,
            category="accuracy",
            description="Guide pronunciation of macOS, VRAM, CUDA, ONNX, MLX, API, etc.",
        ),
        SettingField(
            key="split_code_identifiers",
            label="Split Code Identifiers",
            field_type="toggle",
            default=split_code_identifiers,
            category="accuracy",
            description="Speak snake_case and camelCase identifiers as separate words.",
        ),
        SettingField(
            key="normalize_urls",
            label="Simplify URLs & Markdown Links",
            field_type="toggle",
            default=normalize_urls,
            category="accuracy",
            description="Speak link labels and bare domain names instead of full query strings.",
        ),
    ]


# ---------------------------------------------------------------------------
# TTS model-family builders
# ---------------------------------------------------------------------------

def _kokoro_profile(model_id: str) -> ModelSettingsProfile:
    fields = [
        SettingField("speed", "Speaking Speed", "slider", 0.98, "Base synthesis speed multiplier.", "prosody", 0.65, 1.40, 0.01),
        SettingField("blend_weight", "Secondary Blend Ratio", "slider", 0.28, "Weight of the secondary speaker embedding (0 = pure primary).", "voice", 0.0, 1.0, 0.01),
        SettingField("first_chunk_chars", "Opening Chunk Chars", "int", 90, "Early clause split threshold for snappy TTFA.", "latency", 30, 240, 5),
        SettingField("max_chunk_chars", "Max Packed Chunk Chars", "int", 280, "Context budget for follow-on sentences (<=510 phonemes).", "latency", 80, 480, 10),
        SettingField("leading_silence_ms", "Leading Silence Cap (ms)", "int", 20, "Trimmed leading silence before first phoneme.", "dsp", 0, 120, 5),
        SettingField("trailing_silence_ms", "Sentence Trailing Silence (ms)", "int", 240, "Pause length between sentences.", "dsp", 40, 600, 10),
        SettingField("seam_fade_ms", "Seam Crossfade (ms)", "slider", 6.0, "Raised-cosine edge fade preventing chunk clicks.", "dsp", 0.0, 25.0, 1.0),
        SettingField("soft_clip_knee", "Soft-Clipper Knee", "slider", 0.95, "Smooth tanh limiter knee protecting loud plosives.", "dsp", 0.70, 0.99, 0.01),
        *_tts_accuracy_fields(),
    ]
    presets = [
        ModelPreset(
            id="instant-voiceover",
            name="Instant VoiceOver",
            description="Sub-100 ms start for screen readers, UI alerts, and quick confirmations.",
            values={"speed": 1.08, "first_chunk_chars": 48, "max_chunk_chars": 160, "leading_silence_ms": 10, "trailing_silence_ms": 150, "seam_fade_ms": 5.0},
        ),
        ModelPreset(
            id="natural-daily",
            name="Natural Daily",
            description="Warm, balanced everyday macOS/desktop default (Heart + Bella blend).",
            values={"speed": 0.98, "blend_weight": 0.28, "first_chunk_chars": 90, "max_chunk_chars": 280, "leading_silence_ms": 20, "trailing_silence_ms": 240, "seam_fade_ms": 6.0},
        ),
        ModelPreset(
            id="warm-male-studio",
            name="Warm Male Studio",
            description="Measured, authoritative broadcast pacing suited to Michael / George blends.",
            values={"speed": 0.95, "blend_weight": 0.35, "first_chunk_chars": 120, "max_chunk_chars": 340, "leading_silence_ms": 25, "trailing_silence_ms": 280, "seam_fade_ms": 8.0},
        ),
        ModelPreset(
            id="technical-docs-accurate",
            name="Technical Docs (Max Accuracy)",
            description="Slightly slower clarity with full unit, version, acronym, and code-identifier expansion.",
            values={
                "speed": 0.94,
                "first_chunk_chars": 110,
                "max_chunk_chars": 300,
                "trailing_silence_ms": 260,
                "expand_units": True,
                "expand_currency": True,
                "expand_versions": True,
                "expand_acronyms": True,
                "split_code_identifiers": True,
                "normalize_urls": True,
            },
        ),
        ModelPreset(
            id="audiobook-narration",
            name="Audiobook Narration",
            description="Long multi-sentence context windows and unhurried breathing pauses.",
            values={"speed": 0.93, "first_chunk_chars": 180, "max_chunk_chars": 420, "leading_silence_ms": 35, "trailing_silence_ms": 340, "seam_fade_ms": 12.0},
        ),
    ]
    return ModelSettingsProfile(model_id=model_id, modality="tts", fields=fields, presets=presets, default_preset_id="natural-daily")


def _phonon_profile(model_id: str) -> ModelSettingsProfile:
    fields = [
        SettingField("speed", "Speaking Speed", "slider", 1.0, "Speaking pace multiplier.", "prosody", 0.70, 1.35, 0.01),
        SettingField("quantization", "Quantization", "select", "Q8_0", "GGUF weight precision for xn-ptts.", "runtime", options=[{"value": "Q8_0", "label": "Q8_0 (64 MB, Fastest)"}, {"value": "F16", "label": "F16 (Higher Precision)"}]),
        SettingField("frame_ms", "Streaming Frame (ms)", "select", "40", "Causal streaming emission cadence.", "latency", options=[{"value": "20", "label": "20 ms (Ultra-Low)"}, {"value": "40", "label": "40 ms (Balanced)"}, {"value": "80", "label": "80 ms (Battery Saver)"}]),
        SettingField("temperature", "Sampling Temperature", "slider", 0.65, "Lower = more deterministic pronunciation.", "prosody", 0.0, 1.2, 0.05),
        SettingField("cpu_threads", "CPU Threads", "int", 2, "Worker threads for edge CPU decoding.", "runtime", 1, 8, 1),
        *_tts_accuracy_fields(expand_currency=True, expand_versions=True),
    ]
    presets = [
        ModelPreset("live-voice-agent", "Live Voice Agent", "Lowest TTFA (~7 ms CPU) with 20 ms causal frames.", {"speed": 1.04, "quantization": "Q8_0", "frame_ms": "20", "temperature": 0.55, "cpu_threads": 4}),
        ModelPreset("battery-saver", "Battery Saver (iPhone 12)", "Single-core friendly 80 ms frames for minimal thermal draw.", {"speed": 1.0, "quantization": "Q8_0", "frame_ms": "80", "temperature": 0.60, "cpu_threads": 1}),
        ModelPreset("balanced-clean", "Balanced Clean", "Deterministic clarity with full unit/acronym expansion.", {"speed": 0.98, "quantization": "Q8_0", "frame_ms": "40", "temperature": 0.45, "cpu_threads": 2, "expand_units": True, "expand_acronyms": True}),
    ]
    return ModelSettingsProfile(model_id=model_id, modality="tts", fields=fields, presets=presets, default_preset_id="balanced-clean")


def _pocket_profile(model_id: str) -> ModelSettingsProfile:
    fields = [
        SettingField("speed", "Speaking Speed", "slider", 1.0, "Base speech speed multiplier.", "prosody", 0.70, 1.35, 0.01),
        SettingField("streaming_chunk_ms", "Streaming Chunk (ms)", "select", "80", "Mimi audio frame emission interval.", "latency", options=[{"value": "80", "label": "80 ms (Responsive)"}, {"value": "160", "label": "160 ms (Smoother)"}]),
        SettingField("flow_steps", "Flow-Matching Steps", "int", 8, "More steps improve timbre clarity at higher CPU cost.", "quality", 4, 16, 1),
        SettingField("cfg_scale", "CFG Guidance Scale", "slider", 1.5, "Higher values cling more closely to text/voice prompt.", "quality", 1.0, 3.0, 0.1),
        SettingField("temperature", "Sampling Temperature", "slider", 0.70, "Lower reduces acoustic artifacts.", "prosody", 0.0, 1.2, 0.05),
        SettingField("ref_audio_path", "Reference Voice WAV (Clone)", "text", "", "Optional 3–10 s clean WAV path for zero-shot cloning.", "voice"),
        *_tts_accuracy_fields(),
    ]
    presets = [
        ModelPreset("fast-80ms-stream", "Fast 80 ms Stream", "Low-latency interactive replies on CPU/mobile.", {"speed": 1.02, "streaming_chunk_ms": "80", "flow_steps": 4, "cfg_scale": 1.3, "temperature": 0.6}),
        ModelPreset("high-fidelity-clone", "High-Fidelity Clone", "16-step flow matching for cleanest zero-shot voice cloning.", {"speed": 0.98, "streaming_chunk_ms": "160", "flow_steps": 16, "cfg_scale": 1.8, "temperature": 0.5}),
        ModelPreset("ultra-light-distilled", "Ultra-Light Distilled", "Tuned for minimal RAM and sustained mobile battery life.", {"speed": 1.0, "streaming_chunk_ms": "160", "flow_steps": 4, "cfg_scale": 1.2, "temperature": 0.55}),
    ]
    return ModelSettingsProfile(model_id=model_id, modality="tts", fields=fields, presets=presets, default_preset_id="fast-80ms-stream")


def _supertonic_profile(model_id: str) -> ModelSettingsProfile:
    lang_opts = [
        {"value": "auto", "label": "Auto-Detect (na)"},
        {"value": "en", "label": "English (en)"},
        {"value": "es", "label": "Spanish (es)"},
        {"value": "fr", "label": "French (fr)"},
        {"value": "de", "label": "German (de)"},
        {"value": "it", "label": "Italian (it)"},
        {"value": "pt", "label": "Portuguese (pt)"},
        {"value": "ja", "label": "Japanese (ja)"},
        {"value": "ko", "label": "Korean (ko)"},
        {"value": "zh", "label": "Chinese (zh)"},
    ]
    style_opts = [{"value": s, "label": s} for s in ("F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3")]
    fields = [
        SettingField("speed", "Speaking Speed", "slider", 1.0, "Base speech speed multiplier.", "prosody", 0.70, 1.35, 0.01),
        SettingField("language", "Language", "select", "en", "Explicit ISO code or auto-detect (31 languages).", "voice", options=lang_opts),
        SettingField("voice_style", "Preset Voice Style", "select", "F1", "Built-in Supertonic 3 style ID.", "voice", options=style_opts),
        SettingField("diffusion_steps", "Flow / Diffusion Steps", "int", 5, "5 = fast default; 10–16 = smoother studio quality.", "quality", 4, 16, 1),
        SettingField("expressive_tags", "Enable <laugh>/<breath>/<sigh>", "toggle", True, "Allow inline Supertonic paralinguistic cues.", "prosody"),
        *_tts_accuracy_fields(),
    ]
    presets = [
        ModelPreset("fast-5-step", "Fast 5-Step", "Ultra-fast ONNX CPU throughput (1,000+ chars/s).", {"speed": 1.02, "diffusion_steps": 5, "expressive_tags": False}),
        ModelPreset("quality-10-step", "Quality 10-Step", "Cleaner articulation and prosody for long-form reading.", {"speed": 0.98, "diffusion_steps": 10, "expressive_tags": False, "expand_units": True}),
        ModelPreset("expressive-cues", "Expressive Cues", "Enables <laugh>, <breath>, and <sigh> cues with 12 steps.", {"speed": 0.97, "diffusion_steps": 12, "expressive_tags": True}),
    ]
    return ModelSettingsProfile(model_id=model_id, modality="tts", fields=fields, presets=presets, default_preset_id="fast-5-step")


def _piper_profile(model_id: str) -> ModelSettingsProfile:
    fields = [
        SettingField("length_scale", "Duration Scale (1/speed)", "slider", 1.0, "Lower = faster speech; higher = slower.", "prosody", 0.70, 1.40, 0.02),
        SettingField("noise_scale", "Acoustic Noise Scale", "slider", 0.667, "Controls pitch/expressiveness variation.", "quality", 0.33, 0.80, 0.01),
        SettingField("noise_w_scale", "Phoneme Width Noise", "slider", 0.80, "Controls cadence/timing variation.", "quality", 0.40, 1.00, 0.02),
        SettingField("sentence_silence_s", "Sentence Pause (s)", "slider", 0.22, "Silence inserted between sentences.", "dsp", 0.05, 0.60, 0.01),
        *_tts_accuracy_fields(),
    ]
    presets = [
        ModelPreset("single-core-turbo", "Single-Core Turbo", "Crisp, brisk pacing for older CPUs and screen readers.", {"length_scale": 0.90, "noise_scale": 0.50, "noise_w_scale": 0.65, "sentence_silence_s": 0.14}),
        ModelPreset("balanced-vits", "Balanced VITS", "Standard Piper defaults for clean intelligibility.", {"length_scale": 1.00, "noise_scale": 0.667, "noise_w_scale": 0.80, "sentence_silence_s": 0.22}),
        ModelPreset("expressive-prosody", "Expressive Prosody", "Slightly livelier intonation for articles & books.", {"length_scale": 1.03, "noise_scale": 0.76, "noise_w_scale": 0.92, "sentence_silence_s": 0.30}),
    ]
    return ModelSettingsProfile(model_id=model_id, modality="tts", fields=fields, presets=presets, default_preset_id="balanced-vits")


def _frontier_llm_tts_profile(model_id: str) -> ModelSettingsProfile:
    fields = [
        SettingField("precision", "Weight Precision", "select", "8-bit", "Match device RAM/VRAM budget (RTX 5090 Mobile = 24 GB!).", "runtime", options=[
            {"value": "BF16", "label": "BF16 (Full Fidelity)"},
            {"value": "FP8", "label": "FP8 (CUDA Hopper/Blackwell)"},
            {"value": "8-bit", "label": "8-bit / Q8_0 (Balanced)"},
            {"value": "4-bit", "label": "4-bit / INT4 (Low VRAM)"},
        ]),
        SettingField("speed", "Speaking Speed", "slider", 1.0, "Target speaking rate multiplier.", "prosody", 0.70, 1.35, 0.01),
        SettingField("temperature", "Sampling Temperature", "slider", 0.70, "Lower reduces mispronunciations & runaway hallucinations.", "quality", 0.0, 1.2, 0.05),
        SettingField("top_p", "Top-p Nucleus", "slider", 0.92, "Nucleus sampling cutoff.", "quality", 0.50, 1.0, 0.02),
        SettingField("repetition_penalty", "Repetition Penalty", "slider", 1.08, "Guards against AR token loops on long sentences.", "quality", 1.0, 1.35, 0.01),
        SettingField("style_prompt", "Natural-Language Style Prompt", "text", "", "e.g. 'Warm, calm, articulate narrator with clear pauses.'", "voice"),
        SettingField("ref_audio_path", "Reference Audio Path (3–15 s)", "text", "", "Optional clean WAV path for zero-shot voice cloning.", "voice"),
        SettingField("ref_transcript", "Reference Transcript", "text", "", "Exact transcript matching the reference audio clip.", "voice"),
        SettingField("streaming_chunk_frames", "Streaming Chunk Frames", "int", 12, "Smaller = lower TTFA; larger = smoother prosody.", "latency", 4, 48, 2),
        *_tts_accuracy_fields(),
    ]
    presets = [
        ModelPreset("low-latency-stream", "Low-Latency Stream", "Fast TTFA with conservative temperature for voice agents.", {"precision": "4-bit", "speed": 1.02, "temperature": 0.45, "top_p": 0.88, "repetition_penalty": 1.10, "streaming_chunk_frames": 6}),
        ModelPreset("zero-shot-clone", "Zero-Shot Voice Clone", "Stable timbre preservation with clean pronunciation.", {"precision": "8-bit", "speed": 0.98, "temperature": 0.55, "top_p": 0.90, "repetition_penalty": 1.08, "streaming_chunk_frames": 12}),
        ModelPreset("expressive-style-prompt", "Expressive Style Prompt", "Natural dynamic range for narration & dialogue.", {"precision": "8-bit", "speed": 0.96, "temperature": 0.80, "top_p": 0.95, "repetition_penalty": 1.06, "style_prompt": "Warm, clear, conversational narrator with natural breathing pauses.", "streaming_chunk_frames": 16}),
        ModelPreset("studio-master", "Studio Master (Max Accuracy)", "Full precision, low-hallucination decoding, full technical expansion.", {"precision": "BF16", "speed": 0.95, "temperature": 0.35, "top_p": 0.85, "repetition_penalty": 1.12, "streaming_chunk_frames": 24, "expand_units": True, "expand_currency": True, "expand_versions": True, "expand_acronyms": True, "split_code_identifiers": True}),
    ]
    return ModelSettingsProfile(model_id=model_id, modality="tts", fields=fields, presets=presets, default_preset_id="low-latency-stream")


# ---------------------------------------------------------------------------
# STT / Whisper model-family builders
# ---------------------------------------------------------------------------

def _stt_profile(model_id: str, model: STTModelSpec) -> ModelSettingsProfile:
    is_whisper = "whisper" in model_id.lower()
    lang_opts = [
        {"value": "auto", "label": "Auto-Detect"},
        {"value": "en", "label": "English (en)"},
        {"value": "es", "label": "Spanish (es)"},
        {"value": "fr", "label": "French (fr)"},
        {"value": "de", "label": "German (de)"},
        {"value": "it", "label": "Italian (it)"},
        {"value": "pt", "label": "Portuguese (pt)"},
        {"value": "ja", "label": "Japanese (ja)"},
        {"value": "ko", "label": "Korean (ko)"},
        {"value": "zh", "label": "Chinese (zh)"},
    ]
    default_lang = "en" if model_id == "whisper-base-coreml" else "auto"
    fields = [
        SettingField("language", "Language", "select", default_lang, "Force language for higher accuracy or auto-detect.", "accuracy", options=lang_opts),
        SettingField("task", "Task", "select", "transcribe", "Transcribe source language or translate speech to English.", "accuracy", options=[
            {"value": "transcribe", "label": "Transcribe (Same Language)"},
            {"value": "translate", "label": "Translate to English"},
        ]),
        SettingField("beam_size", "Beam Size", "int", 5 if is_whisper else 4, "Higher beam search improves WER at extra compute cost.", "accuracy", 1, 8, 1),
        SettingField("best_of", "Best-Of Candidates", "int", 5, "Number of sampled candidates when temperature > 0.", "accuracy", 1, 8, 1),
        SettingField("temperature", "Temperature", "slider", 0.0, "0.0 = deterministic greedy/beam; >0 enables fallback sampling.", "accuracy", 0.0, 0.8, 0.1),
        SettingField("vad_filter", "Silero VAD Filter", "toggle", True, "Skip silence to prevent hallucinations and speed up decoding.", "vad"),
        SettingField("vad_threshold", "VAD Speech Threshold", "slider", 0.50, "Higher suppresses more background noise.", "vad", 0.20, 0.85, 0.05),
        SettingField("min_silence_duration_ms", "VAD Min Silence (ms)", "int", 500, "Silence length before splitting a segment.", "vad", 150, 1500, 50),
        SettingField("word_timestamps", "Word-Level Timestamps", "toggle", False, "Emit exact start/end times per word (subtitles/alignment).", "output"),
        SettingField("condition_on_previous_text", "Condition on Previous Text", "toggle", True, "Keeps terminology consistent; turn off in noisy rooms.", "accuracy"),
        SettingField("compute_type", "Compute Precision", "select", "int8", "INT8 is fastest on CPU; float16/float32 suit GPU or max fidelity.", "runtime", options=[
            {"value": "int8", "label": "INT8 (Fastest CPU)"},
            {"value": "float16", "label": "FP16 (GPU / Apple Silicon)"},
            {"value": "float32", "label": "FP32 (Max Numerical Fidelity)"},
        ]),
        SettingField("initial_prompt", "Initial Prompt / Hotwords", "text", "", "Comma-separated jargon, names, or acronyms to bias recognition.", "accuracy"),
    ]
    presets = [
        ModelPreset(
            id="fast-live-dictation",
            name="Fast Live Dictation",
            description="Greedy beam 1 + Silero VAD for low-latency interactive dictation.",
            values={"beam_size": 1, "best_of": 1, "temperature": 0.0, "vad_filter": True, "vad_threshold": 0.50, "min_silence_duration_ms": 350, "word_timestamps": False, "condition_on_previous_text": False, "compute_type": "int8"},
        ),
        ModelPreset(
            id="max-accuracy",
            name="Max Accuracy (Beam 5 + VAD)",
            description="Best WER: beam 5, best_of 5, deterministic temperature 0, Silero VAD.",
            values={"beam_size": 5, "best_of": 5, "temperature": 0.0, "vad_filter": True, "vad_threshold": 0.45, "min_silence_duration_ms": 500, "word_timestamps": False, "condition_on_previous_text": True, "compute_type": "int8"},
        ),
        ModelPreset(
            id="noisy-room-farfield",
            name="Noisy Room / Far-Field",
            description="Strict VAD threshold and no previous-text conditioning to block hallucination loops.",
            values={"beam_size": 5, "best_of": 5, "temperature": 0.2, "vad_filter": True, "vad_threshold": 0.65, "min_silence_duration_ms": 400, "condition_on_previous_text": False, "compute_type": "int8"},
        ),
        ModelPreset(
            id="word-level-subtitles",
            name="Word-Level Subtitles (SRT/VTT)",
            description="Accurate word timestamps with balanced segmentation for captions.",
            values={"beam_size": 5, "best_of": 5, "temperature": 0.0, "vad_filter": True, "vad_threshold": 0.50, "min_silence_duration_ms": 300, "word_timestamps": True, "condition_on_previous_text": True, "compute_type": "int8"},
        ),
        ModelPreset(
            id="technical-jargon-prompted",
            name="Technical Jargon & Acronyms",
            description="Pre-seeded with speech/AI acronyms so Kokoro, MLX, ONNX, macOS, and VRAM transcribe cleanly.",
            values={
                "beam_size": 5,
                "best_of": 5,
                "temperature": 0.0,
                "vad_filter": True,
                "word_timestamps": True,
                "condition_on_previous_text": True,
                "initial_prompt": "Kokoro, MLX, ONNX, macOS, iPadOS, VRAM, CUDA, kHz, GB/s, ms, faster-whisper, API, CLI, TTS, STT, ASR.",
                "compute_type": "int8",
            },
        ),
    ]
    return ModelSettingsProfile(model_id=model_id, modality="stt", fields=fields, presets=presets, default_preset_id="max-accuracy")


# ---------------------------------------------------------------------------
# Public lookup & validation API
# ---------------------------------------------------------------------------

def get_model_settings_profile(model: ModelSpec | STTModelSpec) -> ModelSettingsProfile:
    """Return the settings schema and curated presets for any TTS or STT model."""
    if isinstance(model, STTModelSpec):
        return _stt_profile(model.id, model)

    mid = model.id.lower()
    if "kokoro" in mid:
        return _kokoro_profile(model.id)
    if "phonon" in mid:
        return _phonon_profile(model.id)
    if "pocket" in mid:
        return _pocket_profile(model.id)
    if "supertonic" in mid:
        return _supertonic_profile(model.id)
    if "piper" in mid:
        return _piper_profile(model.id)
    if model.architecture_category in ("speech-llm", "omni-llm", "hybrid-ar-flow") or model.tier == "studio":
        return _frontier_llm_tts_profile(model.id)
    # Compact edge models (Paradee-8M, KittenTTS, Soprano, ZipVoice, etc.)
    return _kokoro_profile(model.id)


def validate_model_settings(
    profile: ModelSettingsProfile,
    raw_values: dict[str, Any],
) -> dict[str, Any]:
    """Coerce and clamp user-supplied setting values against a model's schema."""
    field_map = {f.key: f for f in profile.fields}
    cleaned: dict[str, Any] = {}
    for key, raw in raw_values.items():
        spec = field_map.get(key)
        if spec is None:
            continue
        if spec.field_type == "toggle":
            if isinstance(raw, bool):
                cleaned[key] = raw
            elif isinstance(raw, str):
                cleaned[key] = raw.strip().lower() in ("1", "true", "yes", "on")
            else:
                cleaned[key] = bool(raw)
        elif spec.field_type == "int":
            try:
                val = int(round(float(raw)))
            except (TypeError, ValueError):
                continue
            if spec.min_val is not None:
                val = max(int(spec.min_val), val)
            if spec.max_val is not None:
                val = min(int(spec.max_val), val)
            cleaned[key] = val
        elif spec.field_type == "slider":
            try:
                val_f = float(raw)
            except (TypeError, ValueError):
                continue
            if spec.min_val is not None:
                val_f = max(float(spec.min_val), val_f)
            if spec.max_val is not None:
                val_f = min(float(spec.max_val), val_f)
            cleaned[key] = round(val_f, 4)
        elif spec.field_type == "select":
            allowed = {o["value"] for o in spec.options}
            s = str(raw)
            if not allowed or s in allowed:
                cleaned[key] = s
        else:
            cleaned[key] = str(raw)[:2000]
    return cleaned
