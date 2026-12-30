# macOS Native System Voice (`KokoroVoice`)

Native Apple Silicon (`macOS 15+`) system speech synthesizer registered via `AVSpeechSynthesisProviderAudioUnit` (`ausp/kkro/Vicn`). Runs **Kokoro-82M** locally on Metal via **MLX** with lock-free real-time rendering, background pre-warming, dual-budget streaming chunking, raised-cosine seam fades, and smooth `tanh` soft-clipping.

## Features

- **8 Tuned Studio Voices & Blends**:
  - **Kokoro Heart Natural** (`0.72 af_heart + 0.28 af_bella`, `en-US` — default)
  - **Kokoro Heart** (`af_heart`, `en-US`)
  - **Kokoro Bella** (`af_bella`, `en-US`)
  - **Kokoro Michael Natural** (`0.65 am_michael + 0.35 am_fenrir`, `en-US`)
  - **Kokoro Michael** (`am_michael`, `en-US`)
  - **Kokoro Nicole** (`af_nicole`, `en-US`)
  - **Kokoro Emma (UK)** (`bf_emma`, `en-GB`)
  - **Kokoro George (UK)** (`bm_george`, `en-GB`)
- **Click-to-Switch Latency Profiles** (`Shared/TuningProfile.swift` aligned with `catalog/models.json`):
  - **Ultra-Low** (`ultra-low`): 48-char first clause / 160-char max chunk / 8 ms fade (≤120 ms target TTFA)
  - **Balanced** (`balanced`, default): 90-char first clause / 240-char max chunk / 12 ms fade (≤220 ms target TTFA)
  - **Studio** (`studio`): 180-char first clause / 420-char max chunk / 18 ms fade (full-sentence narration)
- **Model & Companion Hub Switcher**: Switch between the embedded **Kokoro-82M MLX** system AudioUnit and lightweight CPU/Studio models (`gradium-phonon-31m-en`, `paradee-8m-int8`, `kittentts-nano-int8`, `piper-vits-en-medium`, `kokoro-82m-onnx-int8`, `supertonic-3-onnx`, `pocket-tts-100m`, `qwen3-tts-12hz-0.6b`, `qwen3-tts-12hz-1.7b`, `ming-3.0-tts-tiny`) served by the local `hub/` server (`http://127.0.0.1:8765`).

## One-Click Install

```bash
cd platforms/macos
chmod +x install-macos.sh
./install-macos.sh
```

> **Note on Ad-Hoc Local Signing**: Local builds use ad-hoc signing (`CODE_SIGN_IDENTITY="-"`) with `ENABLE_HARDENED_RUNTIME=NO` so macOS Library Validation does not reject embedded ad-hoc dynamic frameworks (`KokoroSwift.framework`, `MLX.framework`). For Developer ID notarization, pass your Apple Developer Team and `ENABLE_HARDENED_RUNTIME=YES`.

## Measured Performance (Apple M5 Max, 48 GB, macOS 27.2.1)

Measured via live `AVSpeechSynthesizer.write` on `Kokoro Heart Natural` (10.31 s utterance, 24 kHz float32):

| Pass | TTFA | Wall Time | RTF | Peak | Sample Rate |
| --- | --- | --- | --- | --- | --- |
| Cold (first utterance) | 679 ms | 0.934 s | 0.091 | 0.51 | 24,000 Hz |
| Warm (run 2) | 160 ms | 0.381 s | 0.037 | 0.53 | 24,000 Hz |
| Warm (run 3) | **150 ms** | **0.371 s** | **0.036** (~28× RT) | 0.51 | 24,000 Hz |

## Troubleshooting

- **Extension not appearing in `pluginkit -m | grep -i kokoro`**: Ensure the app is installed in `/Applications/KokoroVoice.app` (not `DerivedData`), run `lsregister -f /Applications/KokoroVoice.app`, launch it once, and run `killall AXVisualSupportAgent MauiAUSP` (or `sudo killall coreaudiod`).
- **Selecting as macOS Spoken Content voice**: Open **System Settings → Accessibility → Spoken Content → System voice** and select **Kokoro Heart Natural**.
