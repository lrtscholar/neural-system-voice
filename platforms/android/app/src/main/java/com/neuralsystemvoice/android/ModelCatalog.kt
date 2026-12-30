package com.neuralsystemvoice.android

import android.content.Context
import android.content.SharedPreferences

enum class LatencyProfile(
    val id: String,
    val label: String,
    val subtitle: String,
    val firstChunkChars: Int,
    val maxChunkChars: Int,
    val leadingSilenceMs: Int,
    val trailingSilenceMs: Int,
    val targetTtfaMs: Int
) {
    ULTRA_LOW(
        id = "ultra-low",
        label = "Ultra-Low",
        subtitle = "Fastest TalkBack & screen-reader response (~120 ms target TTFA)",
        firstChunkChars = 48,
        maxChunkChars = 160,
        leadingSilenceMs = 8,
        trailingSilenceMs = 20,
        targetTtfaMs = 120
    ),
    BALANCED(
        id = "balanced",
        label = "Balanced",
        subtitle = "Natural prosody + snappy streaming (~220 ms target TTFA)",
        firstChunkChars = 90,
        maxChunkChars = 240,
        leadingSilenceMs = 15,
        trailingSilenceMs = 45,
        targetTtfaMs = 220
    ),
    STUDIO(
        id = "studio",
        label = "Studio",
        subtitle = "Full-sentence phrasing for articles & audiobooks (~500 ms target TTFA)",
        firstChunkChars = 180,
        maxChunkChars = 420,
        leadingSilenceMs = 30,
        trailingSilenceMs = 90,
        targetTtfaMs = 500
    );

    companion object {
        fun fromId(id: String?): LatencyProfile =
            entries.firstOrNull { it.id == id } ?: BALANCED
    }
}

enum class ModelTier(val id: String, val displayLabel: String) {
    ULTRA_FAST_CPU("ultra-fast-cpu", "Ultra-Fast CPU (Budget / Low-RAM)"),
    BALANCED("balanced", "Balanced High-Realism"),
    STUDIO("studio", "Studio (LAN Hub / High-RAM)")
}

data class TtsModelSpec(
    val id: String,
    val name: String,
    val tier: ModelTier,
    val paramsM: Float,
    val diskMb: Int,
    val ramMb: Int,
    val sampleRateHz: Int,
    val license: String,
    val onnxFileName: String,
    val recommendedProfile: LatencyProfile,
    val summary: String
)

data class VoiceOption(
    val id: String,
    val displayName: String,
    val locale: String,
    val isFemale: Boolean
)

object ModelCatalog {
    val models: List<TtsModelSpec> = listOf(
        TtsModelSpec(
            id = "kokoro-82m-onnx-int8",
            name = "Kokoro-82M (INT8 ONNX)",
            tier = ModelTier.ULTRA_FAST_CPU,
            paramsM = 82f,
            diskMb = 142,
            ramMb = 500,
            sampleRateHz = 24000,
            license = "Apache-2.0",
            onnxFileName = "kokoro-v1.0.int8.onnx",
            recommendedProfile = LatencyProfile.BALANCED,
            summary = "Recommended Android default (<0.5 RTF on S25 Ultra via sherpa-onnx / LiteRT+QNN, UTMOS 4.38) with multi-voice blending."
        ),
        TtsModelSpec(
            id = "gradium-phonon-31m-en",
            name = "Gradium Phonon 31M (EN)",
            tier = ModelTier.ULTRA_FAST_CPU,
            paramsM = 31f,
            diskMb = 65,
            ramMb = 140,
            sampleRateHz = 24000,
            license = "Apache-2.0",
            onnxFileName = "phonon-31m-en.gguf",
            recommendedProfile = LatencyProfile.ULTRA_LOW,
            summary = "Ultra-low-latency hybrid AR+Flow+Mimi voice agent (~85-140 MB RAM); Apache-2.0 EN variant (avoid 40M CC-BY-NC)."
        ),
        TtsModelSpec(
            id = "soprano-1.1-80m",
            name = "Soprano-1.1 (80M AR LM, 32 kHz)",
            tier = ModelTier.ULTRA_FAST_CPU,
            paramsM = 80f,
            diskMb = 160,
            ramMb = 400,
            sampleRateHz = 32000,
            license = "Apache-2.0",
            onnxFileName = "soprano-1.1-80m.onnx",
            recommendedProfile = LatencyProfile.ULTRA_LOW,
            summary = "32 kHz causal AR LM running up to ~20x real-time with <250 ms CPU TTFA."
        ),
        TtsModelSpec(
            id = "kittentts-nano-int8",
            name = "KittenTTS Nano (INT8 ONNX)",
            tier = ModelTier.ULTRA_FAST_CPU,
            paramsM = 15f,
            diskMb = 24,
            ramMb = 110,
            sampleRateHz = 24000,
            license = "Apache-2.0",
            onnxFileName = "kitten_tts_nano_int8.onnx",
            recommendedProfile = LatencyProfile.ULTRA_LOW,
            summary = "Recommended ultra-fast Android default: 24 MB INT8, 8 built-in English voices."
        ),
        TtsModelSpec(
            id = "paradee-8m-int8",
            name = "Paradee-8M (INT8 ONNX)",
            tier = ModelTier.ULTRA_FAST_CPU,
            paramsM = 7.9f,
            diskMb = 9,
            ramMb = 64,
            sampleRateHz = 24000,
            license = "Apache-2.0",
            onnxFileName = "paradee-8m-int8.onnx",
            recommendedProfile = LatencyProfile.ULTRA_LOW,
            summary = "9 MB Kokoro-distilled voice running ~50-62x RT on CPU for budget Android devices."
        ),
        TtsModelSpec(
            id = "piper-vits-en-medium",
            name = "Piper VITS (English Medium ONNX)",
            tier = ModelTier.ULTRA_FAST_CPU,
            paramsM = 20f,
            diskMb = 63,
            ramMb = 140,
            sampleRateHz = 22050,
            license = "GPL-3.0 / CC0-MIT",
            onnxFileName = "en_US-lessac-medium.onnx",
            recommendedProfile = LatencyProfile.ULTRA_LOW,
            summary = "Battle-tested 35+ language VITS model with ultra-low battery & RAM usage."
        ),
        TtsModelSpec(
            id = "supertonic-3-onnx",
            name = "Supertonic 3 (ONNX Multilingual)",
            tier = ModelTier.ULTRA_FAST_CPU,
            paramsM = 99f,
            diskMb = 123,
            ramMb = 350,
            sampleRateHz = 44100,
            license = "OpenRAIL-M / MIT SDK",
            onnxFileName = "supertonic-3.onnx",
            recommendedProfile = LatencyProfile.ULTRA_LOW,
            summary = "31 languages + preset styles (M1-M3, F1-F5) & <laugh>/<breath> cues; smooth on S25 Ultra LiteRT+QNN (no native cloning)."
        ),
        TtsModelSpec(
            id = "pocket-tts-100m",
            name = "Kyutai Pocket TTS (100M / Distilled)",
            tier = ModelTier.BALANCED,
            paramsM = 100f,
            diskMb = 220,
            ramMb = 450,
            sampleRateHz = 24000,
            license = "MIT code / CC-BY-4.0 weights",
            onnxFileName = "pocket-tts-100m.onnx",
            recommendedProfile = LatencyProfile.BALANCED,
            summary = "Hybrid AR+Flow+Mimi (~200 ms TTFA, 80 ms chunks, zero-shot cloning; distilled variants down to 1.9M)."
        )
    )

    val voices: List<VoiceOption> = listOf(
        VoiceOption("af_heart", "Heart (US Female)", "en-US", true),
        VoiceOption("af_bella", "Bella (US Female)", "en-US", true),
        VoiceOption("af_nicole", "Nicole (US Female)", "en-US", true),
        VoiceOption("am_michael", "Michael (US Male)", "en-US", false),
        VoiceOption("am_fenrir", "Fenrir (US Male)", "en-US", false),
        VoiceOption("bf_emma", "Emma (UK Female)", "en-GB", true),
        VoiceOption("bm_george", "George (UK Male)", "en-GB", false)
    )

    fun byId(id: String): TtsModelSpec =
        models.firstOrNull { it.id == id } ?: models.first()
}

class EnginePreferences(context: Context) {
    private val prefs: SharedPreferences =
        context.getSharedPreferences("neural_system_voice_prefs", Context.MODE_PRIVATE)

    var activeModelId: String
        get() = prefs.getString(KEY_MODEL_ID, "kokoro-82m-onnx-int8") ?: "kokoro-82m-onnx-int8"
        set(value) = prefs.edit().putString(KEY_MODEL_ID, value).apply()

    var latencyProfile: LatencyProfile
        get() = LatencyProfile.fromId(prefs.getString(KEY_PROFILE, LatencyProfile.BALANCED.id))
        set(value) = prefs.edit().putString(KEY_PROFILE, value.id).apply()

    var primaryVoice: String
        get() = prefs.getString(KEY_PRIMARY_VOICE, "af_heart") ?: "af_heart"
        set(value) = prefs.edit().putString(KEY_PRIMARY_VOICE, value).apply()

    var secondaryVoice: String
        get() = prefs.getString(KEY_SECONDARY_VOICE, "af_bella") ?: "af_bella"
        set(value) = prefs.edit().putString(KEY_SECONDARY_VOICE, value).apply()

    var blendRatio: Float
        get() = prefs.getFloat(KEY_BLEND_RATIO, 0.72f).coerceIn(0f, 1f)
        set(value) = prefs.edit().putFloat(KEY_BLEND_RATIO, value.coerceIn(0f, 1f)).apply()

    var speakingRate: Float
        get() = prefs.getFloat(KEY_RATE, 1.0f).coerceIn(0.65f, 1.40f)
        set(value) = prefs.edit().putFloat(KEY_RATE, value.coerceIn(0.65f, 1.40f)).apply()

    var lanHubUrl: String
        get() = prefs.getString(KEY_LAN_HUB_URL, "") ?: ""
        set(value) = prefs.edit().putString(KEY_LAN_HUB_URL, value.trim()).apply()

    companion object {
        private const val KEY_MODEL_ID = "active_model_id"
        private const val KEY_PROFILE = "latency_profile"
        private const val KEY_PRIMARY_VOICE = "primary_voice"
        private const val KEY_SECONDARY_VOICE = "secondary_voice"
        private const val KEY_BLEND_RATIO = "blend_ratio"
        private const val KEY_RATE = "speaking_rate"
        private const val KEY_LAN_HUB_URL = "lan_hub_url"
    }
}
