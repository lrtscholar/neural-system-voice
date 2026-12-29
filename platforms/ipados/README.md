# Neural System Voice — iPadOS / iOS 16+ System Voice

A native **iPadOS / iOS 16+ `AVSpeechSynthesisProviderAudioUnit`** project generated with XcodeGen so **Spoken Content, Speak Selection, Speak Screen, VoiceOver, Safari Reader, and Apple Books** use Kokoro-82M or ultra-lightweight CPU/ANE models natively.

## Architecture

- **Host App (`NeuralSystemVoicePad`)**: Adaptive iPadOS SwiftUI app providing a Click-to-Switch Model Picker (with M-series vs A-series RAM guidance), Voice Blender, Latency Profile selector (`Ultra-Low` / `Balanced` / `Studio`), and live `AVSpeechSynthesizer` auditioning.
- **Audio Unit Extension (`SpeechProviderExtension`)**: `AVSpeechSynthesisProviderAudioUnit` (`type: ausp`, `subtype: nsvp`) that reads configuration live from the shared App Group (`group.com.neuralsystemvoice.shared`) — changes in the host app apply on the very next utterance without restarting iPadOS.
- **Memory-Safe Tiers**:
  - **M1–M5 iPad Pro / iPad Air**: `kokoro-82m-mlx` / `kokoro-82m-onnx-int8`
  - **A12–A16 iPads (tight AudioUnit extension RAM caps)**: `paradee-8m-int8` (9 MB, 64 MB RAM), `kittentts-nano-int8` (24 MB), or `piper-vits-en-medium`

## Build & Install via XcodeGen

```bash
cd platforms/ipados
xcodegen generate
open NeuralSystemVoicePad.xcodeproj
```

1. In Xcode, select both **NeuralSystemVoicePad** and **SpeechProviderExtension** targets → **Signing & Capabilities** → select your Apple Development Team and verify the App Group `group.com.neuralsystemvoice.shared` matches your team prefix.
2. Build and run **NeuralSystemVoicePad** on your iPad (iPadOS 16.0+).
3. On your iPad, open **Settings → Accessibility → Spoken Content → Voices → English** and select **Neural Heart Natural** (or **Neural Michael Natural**).
4. Enable **Speak Selection** and **Speak Screen** to use Neural System Voice across every app on iPadOS.
