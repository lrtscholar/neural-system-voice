package com.neuralsystemvoice.android

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.PI
import kotlin.math.sin

/**
 * Pluggable On-Device ONNX Runtime CPU / LAN Hub synthesis engine.
 *
 * Weight lookup directory: `<appExternalFilesDir>/models/<onnxFileName>`
 * (e.g. `kokoro-v1.0.int8.onnx`, `en_US-lessac-medium.onnx`, `kitten_tts_nano_int8.onnx`,
 * `supertonic-3.onnx`, `paradee-8m-int8.onnx`). Non-ONNX formats such as `.gguf`
 * (`phonon-31m-en.gguf`) require `xn-ptts` / `llama.cpp` or LAN Hub offload.
 *
 * If a LAN Hub URL is configured in preferences (e.g. `http://192.168.1.10:8765`),
 * streams PCM chunks from the Hub for studio-tier models.
 */
class OnnxTtsEngine(private val context: Context) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    @Volatile
    private var loadedModelId: String? = null
    @Volatile
    private var session: OrtSession? = null

    fun modelsDir(): File =
        File(context.getExternalFilesDir(null) ?: context.filesDir, "models").apply { mkdirs() }

    fun isModelDownloaded(spec: TtsModelSpec): Boolean =
        File(modelsDir(), spec.onnxFileName).exists()

    @Synchronized
    fun ensureLoaded(spec: TtsModelSpec): Boolean {
        if (loadedModelId == spec.id && session != null) return true

        if (!spec.onnxFileName.endsWith(".onnx", ignoreCase = true)) {
            Log.w(
                TAG,
                "Model ${spec.id} (${spec.onnxFileName}) is not an ONNX graph; " +
                    "run via xn-ptts/llama.cpp or configure a LAN Hub URL."
            )
            return false
        }

        val modelFile = File(modelsDir(), spec.onnxFileName)
        if (!modelFile.exists()) {
            Log.w(TAG, "Model weights not found at ${modelFile.absolutePath}")
            return false
        }

        releaseSession()
        return try {
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            session = env.createSession(modelFile.absolutePath, opts)
            loadedModelId = spec.id
            Log.i(TAG, "Loaded ONNX model ${spec.id} (${modelFile.length() / 1024 / 1024} MB)")
            true
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to create ONNX session for ${spec.id}: ${t.message}", t)
            releaseSession()
            false
        }
    }

    @Synchronized
    fun releaseSession() {
        try {
            session?.close()
        } catch (_: Throwable) {
        }
        session = null
        loadedModelId = null
    }

    fun synthesizeChunkPcm16(
        chunkText: String,
        spec: TtsModelSpec,
        profile: LatencyProfile,
        primaryVoice: String,
        secondaryVoice: String,
        blendRatio: Float,
        speakingRate: Float,
        lanHubUrl: String
    ): ByteArray {
        // 1. Optional LAN Hub streaming (for Studio-tier models or desktop offload)
        if (lanHubUrl.isNotBlank()) {
            val hubPcm = synthesizeViaLanHub(
                lanHubUrl = lanHubUrl,
                modelId = spec.id,
                text = chunkText,
                primaryVoice = primaryVoice,
                secondaryVoice = secondaryVoice,
                blendRatio = blendRatio,
                speakingRate = speakingRate,
                profile = profile
            )
            if (hubPcm != null && hubPcm.isNotEmpty()) return hubPcm
        }

        // 2. Local On-Device ONNX Runtime CPU synthesis
        if (ensureLoaded(spec)) {
            val floatAudio = runOnnxInference(
                activeSession = session!!,
                spec = spec,
                text = chunkText,
                speakingRate = speakingRate
            )
            if (floatAudio.isNotEmpty()) {
                return AudioPostProcessor.processAndEncodePcm16(floatAudio, spec.sampleRateHz, profile)
            }
        }

        // 3. Diagnostic chime fallback when weights are not yet downloaded
        val fallback = generateUninstalledNoticeTone(spec.sampleRateHz)
        return AudioPostProcessor.processAndEncodePcm16(fallback, spec.sampleRateHz, profile)
    }

    private fun runOnnxInference(
        activeSession: OrtSession,
        spec: TtsModelSpec,
        text: String,
        speakingRate: Float
    ): FloatArray {
        return try {
            val tokenIds = tokenizeBasicAsciiPhonemes(text)
            val inputNames = activeSession.inputNames
            val inputs = HashMap<String, OnnxTensor>()

            val tokensTensor = OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(tokenIds),
                longArrayOf(1L, tokenIds.size.toLong())
            )

            when {
                // Kokoro / Paradee ONNX signature: tokens, style [1,256], speed [1]
                inputNames.contains("tokens") && inputNames.contains("style") -> {
                    inputs["tokens"] = tokensTensor
                    val styleVec = FloatArray(256) { 0.0f }
                    inputs["style"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(styleVec), longArrayOf(1L, 256L))
                    if (inputNames.contains("speed")) {
                        inputs["speed"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(speakingRate)), longArrayOf(1L))
                    }
                }
                // Piper VITS ONNX signature: input, input_lengths, scales
                inputNames.contains("input") && inputNames.contains("input_lengths") -> {
                    inputs["input"] = tokensTensor
                    inputs["input_lengths"] = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(tokenIds.size.toLong())), longArrayOf(1L))
                    if (inputNames.contains("scales")) {
                        val lengthScale = (1.0f / speakingRate).coerceIn(0.6f, 1.6f)
                        inputs["scales"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(0.667f, lengthScale, 0.8f)), longArrayOf(3L))
                    }
                }
                else -> {
                    val firstInput = inputNames.firstOrNull() ?: return FloatArray(0)
                    inputs[firstInput] = tokensTensor
                }
            }

            activeSession.run(inputs).use { result ->
                inputs.values.forEach { it.close() }
                val raw = result[0].value
                flattenAudioOutput(raw)
            }
        } catch (t: Throwable) {
            Log.e(TAG, "ONNX inference failed for ${spec.id}: ${t.message}", t)
            FloatArray(0)
        }
    }

    private fun flattenAudioOutput(value: Any?): FloatArray = when (value) {
        is FloatArray -> value
        is Array<*> -> {
            val out = ArrayList<Float>()
            fun collect(node: Any?) {
                when (node) {
                    is FloatArray -> for (f in node) out.add(f)
                    is Array<*> -> for (child in node) collect(child)
                }
            }
            collect(value)
            FloatArray(out.size) { out[it] }
        }
        else -> FloatArray(0)
    }

    private fun tokenizeBasicAsciiPhonemes(text: String): LongArray {
        val ids = LongArray(text.length + 2)
        ids[0] = 0L
        for (i in text.indices) {
            ids[i + 1] = (text[i].code.coerceIn(1, 127)).toLong()
        }
        ids[ids.lastIndex] = 0L
        return ids
    }

    private fun synthesizeViaLanHub(
        lanHubUrl: String,
        modelId: String,
        text: String,
        primaryVoice: String,
        secondaryVoice: String,
        blendRatio: Float,
        speakingRate: Float,
        profile: LatencyProfile
    ): ByteArray? {
        return try {
            val endpoint = URL("${lanHubUrl.trimEnd('/')}/v1/audio/speech")
            val conn = (endpoint.openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 2500
                readTimeout = 10000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
            val clampedRatio = blendRatio.coerceIn(0f, 1f)
            val sec = secondaryVoice.trim()
            val voiceSpec = if (sec.isNotEmpty() && clampedRatio < 0.99f) {
                val secWeight = (1f - clampedRatio).coerceIn(0f, 1f)
                String.format(java.util.Locale.US, "%s*%.2f+%s*%.2f", primaryVoice, clampedRatio, sec, secWeight)
            } else {
                primaryVoice
            }
            val body = JSONObject().apply {
                put("model", modelId)
                put("input", text)
                put("voice", voiceSpec)
                put("secondary_voice", sec)
                put("blend_ratio", clampedRatio.toDouble())
                put("speed", speakingRate.toDouble())
                put("profile", profile.id)
                put("response_format", "pcm")
            }.toString()

            conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
            if (conn.responseCode in 200..299) {
                val raw = conn.inputStream.use { it.readBytes() }
                if (raw.size > 44 && raw[0] == 'R'.code.toByte() && raw[1] == 'I'.code.toByte()) {
                    raw.copyOfRange(44, raw.size)
                } else {
                    raw
                }
            } else {
                null
            }
        } catch (t: Throwable) {
            Log.w(TAG, "LAN Hub unreachable at $lanHubUrl: ${t.message}")
            null
        }
    }

    private fun generateUninstalledNoticeTone(sampleRateHz: Int): FloatArray {
        val durationSec = 0.25f
        val count = (sampleRateHz * durationSec).toInt()
        return FloatArray(count) { i ->
            val env = sin(PI * i / count).toFloat()
            0.12f * env * sin(2.0 * PI * 523.25 * i / sampleRateHz).toFloat()
        }
    }

    companion object {
        private const val TAG = "OnnxTtsEngine"
    }
}
