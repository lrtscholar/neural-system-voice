package com.neuralsystemvoice.android

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.speech.tts.TextToSpeech

/**
 * Responds to Android Settings `CHECK_TTS_DATA` intent so Neural System Voice
 * appears cleanly as an available system TTS engine with en-US & en-GB voices.
 */
class CheckVoiceDataActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val available = arrayListOf("eng-USA", "eng-GBR")
        val unavailable = arrayListOf<String>()

        val resultIntent = Intent().apply {
            putStringArrayListExtra(TextToSpeech.Engine.EXTRA_AVAILABLE_VOICES, available)
            putStringArrayListExtra(TextToSpeech.Engine.EXTRA_UNAVAILABLE_VOICES, unavailable)
        }
        setResult(TextToSpeech.Engine.CHECK_VOICE_DATA_PASS, resultIntent)
        finish()
    }
}

/**
 * Invoked by Android Settings when the user chooses "Install voice data".
 * Opens MainActivity where users can download or manage ONNX voice packs.
 */
class InstallVoiceDataActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        startActivity(Intent(this, MainActivity::class.java))
        finish()
    }
}
