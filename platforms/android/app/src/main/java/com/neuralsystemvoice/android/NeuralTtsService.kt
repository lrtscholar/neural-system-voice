package com.neuralsystemvoice.android

import android.media.AudioFormat
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import android.speech.tts.Voice
import android.util.Log
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Android System TextToSpeechService for Neural System Voice.
 *
 * Exposes Neural System Voice system-wide to TalkBack, Select to Speak,
 * Chrome/Read Aloud, Kindle, Pocket, and any Android app using android.speech.tts.
 * Reads click-to-switch model, voice blend, and latency profile preferences live
 * on each synthesis request.
 */
class NeuralTtsService : TextToSpeechService() {

    private lateinit var prefs: EnginePreferences
    private lateinit var engine: OnnxTtsEngine
    private val cancelled = AtomicBoolean(false)

    override fun onCreate() {
        super.onCreate()
        prefs = EnginePreferences(applicationContext)
        engine = OnnxTtsEngine(applicationContext)
        Log.i(TAG, "NeuralTtsService created (activeModel=${prefs.activeModelId}, profile=${prefs.latencyProfile.id})")
    }

    override fun onDestroy() {
        engine.releaseSession()
        super.onDestroy()
    }

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int {
        val code = lang?.lowercase(Locale.ROOT) ?: return TextToSpeech.LANG_NOT_SUPPORTED
        return if (code == "eng" || code == "en") {
            val c = country?.uppercase(Locale.ROOT)
            if (c == "USA" || c == "US" || c == "GBR" || c == "GB") {
                TextToSpeech.LANG_COUNTRY_AVAILABLE
            } else {
                TextToSpeech.LANG_AVAILABLE
            }
        } else {
            TextToSpeech.LANG_NOT_SUPPORTED
        }
    }

    override fun onGetLanguage(): Array<String> = arrayOf("eng", "USA", "")

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        return onIsLanguageAvailable(lang, country, variant)
    }

    override fun onGetDefaultVoiceNameFor(lang: String?, country: String?, variant: String?): String {
        val c = country?.uppercase(Locale.ROOT)
        return if (c == "GBR" || c == "GB") "nsv-en-gb-emma" else "nsv-en-us-heart-natural"
    }

    override fun onGetVoices(): MutableList<Voice> {
        return mutableListOf(
            Voice("nsv-en-us-heart-natural", Locale.US, Voice.QUALITY_VERY_HIGH, Voice.LATENCY_VERY_LOW, false, emptySet()),
            Voice("nsv-en-us-michael-natural", Locale.US, Voice.QUALITY_VERY_HIGH, Voice.LATENCY_VERY_LOW, false, emptySet()),
            Voice("nsv-en-gb-emma", Locale.UK, Voice.QUALITY_VERY_HIGH, Voice.LATENCY_VERY_LOW, false, emptySet()),
            Voice("nsv-en-gb-george", Locale.UK, Voice.QUALITY_VERY_HIGH, Voice.LATENCY_VERY_LOW, false, emptySet())
        )
    }

    override fun onLoadVoice(voiceName: String?): Int = TextToSpeech.SUCCESS

    override fun onStop() {
        cancelled.set(true)
    }

    override fun onSynthesizeText(request: SynthesisRequest?, callback: SynthesisCallback?) {
        if (request == null || callback == null) return
        cancelled.set(false)

        val rawText = request.charSequenceText?.toString() ?: request.text ?: ""
        val spec = ModelCatalog.byId(prefs.activeModelId)
        val profile = prefs.latencyProfile
        val chunks = TextChunker.chunk(rawText, profile)

        if (chunks.isEmpty()) {
            callback.start(spec.sampleRateHz, AudioFormat.ENCODING_PCM_16BIT, 1)
            callback.done()
            return
        }

        // Android SynthesisRequest.speechRate is percentage (100 = 1.0x)
        val systemRate = (request.speechRate.coerceIn(50, 250)) / 100f
        val effectiveRate = (prefs.speakingRate * systemRate).coerceIn(0.65f, 1.40f)

        val startCode = callback.start(spec.sampleRateHz, AudioFormat.ENCODING_PCM_16BIT, 1)
        if (startCode != TextToSpeech.SUCCESS) {
            callback.error()
            return
        }

        val maxBuffer = callback.maxBufferSize.coerceAtLeast(4096)

        for (chunk in chunks) {
            if (cancelled.get()) {
                callback.done()
                return
            }

            val pcmBytes = engine.synthesizeChunkPcm16(
                chunkText = chunk,
                spec = spec,
                profile = profile,
                primaryVoice = prefs.primaryVoice,
                secondaryVoice = prefs.secondaryVoice,
                blendRatio = prefs.blendRatio,
                speakingRate = effectiveRate,
                lanHubUrl = prefs.lanHubUrl
            )

            var offset = 0
            while (offset < pcmBytes.size) {
                if (cancelled.get()) {
                    callback.done()
                    return
                }
                val sliceLen = minOf(maxBuffer, pcmBytes.size - offset)
                val written = callback.audioAvailable(pcmBytes, offset, sliceLen)
                if (written != TextToSpeech.SUCCESS) {
                    callback.error()
                    return
                }
                offset += sliceLen
            }
        }

        callback.done()
    }

    companion object {
        private const val TAG = "NeuralTtsService"
    }
}
