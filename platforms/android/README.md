# Neural System Voice — Android System TTS Engine

A native Kotlin + Jetpack Compose **Android `TextToSpeechService`** powered by **ONNX Runtime Android (CPU/NNAPI)** so **TalkBack, Select to Speak, Chrome Read Aloud, Kindle, Pocket, and any Android app** can speak with Kokoro-82M INT8 or ultra-lightweight CPU models (Piper VITS, KittenTTS Nano, Supertonic, Paradee-8M).

## Features

- **System-Wide `TextToSpeechService`** (`NeuralTtsService.kt`) with streaming `SynthesisCallback.audioAvailable(...)` chunks and instant `onStop()` cancellation.
- **Dual-Budget Streaming Chunker** (`TextChunker.kt`) + **Raised-Cosine Seam Fades & Tanh Soft-Clipper** (`AudioPostProcessor.kt`).
- **Click-to-Switch Jetpack Compose UI** (`MainActivity.kt`):
  - Model Picker across resource tiers (Ultra-Fast CPU / Balanced / Studio LAN Hub)
  - Latency Profile Pills (`Ultra-Low` / `Balanced` / `Studio`)
  - Multi-Voice Embedding Blender & Speaking Rate slider
  - Live TTFA audio test button
  - One-tap shortcut to **Android System TTS Settings** (`com.android.settings.TTS_SETTINGS`)

## Build & Install

```bash
cd platforms/android
# Open in Android Studio Ladybug+ (JDK 17, Android SDK 35) OR build via Gradle:
gradle assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## Push On-Device ONNX Model Weights

Download your chosen model via the repo helper script and push it to the app's external files directory:

```bash
python3 ../../scripts/download_catalog_models.py --model kokoro-82m-onnx-int8 --dest ./downloaded_models
adb shell mkdir -p /sdcard/Android/data/com.neuralsystemvoice.android/files/models
adb push ./downloaded_models/*.onnx /sdcard/Android/data/com.neuralsystemvoice.android/files/models/
```

*(Alternatively, enter your desktop Hub URL such as `http://192.168.1.10:8765` inside the app to offload Studio models over LAN.)*

## Set as Default Android System Voice

1. Open **Neural System Voice** and tap **Set as Default Android TTS Engine (System Settings)**.
2. Or navigate manually: **Settings → System → Languages & input → Text-to-speech output → Preferred engine → Neural System Voice**.
3. Switch models or latency profiles anytime in the app — `NeuralTtsService` reads updated preferences on every utterance.
