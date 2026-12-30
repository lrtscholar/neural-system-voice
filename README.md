# Neural System Voice

**Local, privacy-first, human-like neural Text-to-Speech as your native default system voice across macOS, Windows, Android, and iPadOS — with one-click model & latency profile switching from ultra-fast 9 MB CPU voices to studio-grade expressiveness.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Catalog Schema](https://img.shields.io/badge/Catalog-26%20TTS%20%2B%2018%20STT%20Models-brightgreen.svg)](catalog/models.json)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-Dec%202026%20TTS%2FSTT%20Guide-orange.svg)](docs/TTS_MODEL_BENCHMARKS_2026.md)
[![Standalone macOS Edition](https://img.shields.io/badge/macOS%20Standalone-Swift%20%2B%20MLX%20v2.2-black.svg)](https://github.com/lrtscholar/neural-voice-macos)

> **Looking for the dedicated Apple Silicon macOS-only installation?**
> Each OS benefits from a specialized native build for maximum efficiency. For Mac users who want a **100% native Swift + MLX Metal edition** with **zero Python, zero background localhost server, Menu Bar controls, 28-speaker Custom Voice Blender, live sandboxed `config.json` IPC, and a turnkey `.dmg` / installer**, use the standalone repository: **[`lrtscholar/neural-voice-macos`](https://github.com/lrtscholar/neural-voice-macos)**.

---

## Why Neural System Voice?

Built-in OS voices sound robotic, while cloud TTS APIs require internet access, subscriptions, and send your private screen content to remote servers. **Neural System Voice** bridges modern 2025–2026 open-weight neural TTS models directly into each operating system's native accessibility & speech-synthesis layer:

- **100% Local & Offline**: Runs on CPU (even older laptops & budget phones), Apple Silicon Metal/ANE, or desktop GPUs.
- **Click-to-Switch Model Catalog (`catalog/models.json`, Schema 2.0)**: Switch instantly between **26 curated TTS models + 18 STT/ASR models** (including **Whisper Large-v3-Turbo / Small / Base**) across 3 tiers (`ultra-fast-cpu`, `balanced`, `studio`) with verified code-vs-weight license gates, **independent per-model settings & 3–5 curated presets per model**, and **5-device hardware fleet budgets** (Mac M5 Max, RTX 5090 Mobile 24 GB, iPad Pro M5, Samsung Galaxy S25 Ultra, iPhone 12).
- **Accurate TTS + Open-Source Whisper STT & Closed-Loop Verifier**: Configurable accuracy normalization (technical units, currency, versions, acronyms, code identifiers, editable pronunciation dictionary), real local `faster-whisper` transcription (`POST /v1/audio/transcriptions` with `json`/`verbose_json`/`text`/`srt`/`vtt`), and round-trip **TTS → Whisper WER/CER verification** (`POST /api/accuracy/verify`).
- **5-Gate Hardware & Topology Advisor (`/api/advisor/evaluate`, `/api/advisor/topology`)**: Automatically enforces License Compliance → Usable App RAM/VRAM & Jetsam Ceilings → Architecture Fit → Streaming Latency → Pattern A (Local-Hub + Thin-Client), Pattern B (Tiered On-Device), and Pattern C (Unified Minimal Cross-Platform).
- **Dual-Budget Streaming & Latency Profiles**: Pick **`ultra-low`** (120 ms target TTFA for VoiceOver/Narrator/TalkBack), **`balanced`** (220 ms target TTFA for daily reading), or **`studio`** (full-sentence cadence for audiobooks & articles).
- **Zero-Click Audio Hygiene**: Automatic edge-silence trimming, raised-cosine seam crossfades, `tanh` soft-clipping, SSML/Markdown/URL normalization, and studio multi-voice embedding blending (e.g. `Kokoro Heart Natural = 0.72 * af_heart + 0.28 * af_bella`).

---

## Cross-Platform Architecture

```mermaid
flowchart LR
    CAT["catalog/models.json<br/>26 TTS + 16 STT • 5 Devices • 3 Profiles"]

    subgraph HUB["Click-to-Switch Hub & CPU Engine (hub/)"]
        UI["Web UI (127.0.0.1:8765)<br/>Model Cards • Voice Blender • TTFA Benchmarks"]
        API["OpenAI /v1/audio/speech + /api/*<br/>Dual-Budget Chunker • DSP Post-Processor"]
        CPU["ONNX Runtime / Sherpa-ONNX / Kokoro CPU"]
        UI --> API --> CPU
    end

    CAT --> HUB
    CAT --> MAC
    CAT --> WIN
    CAT --> AND
    CAT --> IPAD

    subgraph OS["Native OS System Voice Integrations"]
        MAC["macOS (platforms/macos/)<br/>AVSpeechSynthesisProviderAudioUnit<br/>MLX Metal + Spoken Content / VoiceOver"]
        WIN["Windows (platforms/windows/)<br/>.NET 8 SAPI 5 / OneCore COM Engine<br/>Narrator • Edge • Office • NVDA"]
        AND["Android (platforms/android/)<br/>Kotlin TextToSpeechService + Compose<br/>ONNX Runtime • TalkBack • Read Aloud"]
        IPAD["iPadOS 16+ (platforms/ipados/)<br/>AVSpeechSynthesisProviderAudioUnit<br/>App Group SwiftUI Switcher • Spoken Content"]
    end

    HUB -. "Localhost PCM Stream" .-> WIN
    HUB -. "Optional LAN Studio Offload" .-> AND
    HUB -. "Optional LAN Studio Offload" .-> IPAD
    HUB -. "Companion CPU Switcher" .-> MAC
```

---

## 2025–2026 Model Comparison Summary

See [`docs/TTS_MODEL_BENCHMARKS_2026.md`](docs/TTS_MODEL_BENCHMARKS_2026.md) for the full leaderboard synthesis and [`catalog/models.json`](catalog/models.json) for all 26 TTS + 16 STT machine-readable model definitions.

| Tier | Catalog ID | Model | Params | Disk | RAM | x86 CPU RTF | Apple Silicon RTF | Sample Rate | UTMOS (est.) | License |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Ultra-Fast CPU** | `gradium-phonon-31m-en` | **Gradium Phonon 31M (EN)** | 31M | 65 MB | 140 MB | **0.12** (~7 ms TTFA) | **0.03** | 24 kHz | ~4.25 | Apache-2.0 *(40M = NC!)* |
| **Ultra-Fast CPU** | `soprano-1.1-80m` | **Soprano-1.1-80M (AR LM)** | 80M | 160 MB | 400 MB | **0.05** (~20× RT) | 0.03 | **32 kHz** | ~4.30 | Apache-2.0 |
| **Ultra-Fast CPU** | `paradee-8m-int8` | **Paradee-8M (INT8)** | 7.9M | 9 MB | 96 MB | **0.02** (~50× RT) | 0.01 | 24 kHz | ~4.05 | Apache-2.0 |
| **Ultra-Fast CPU** | `supertonic-3-onnx` | **Supertonic 3 (31 langs)** | 99M | 123 MB | 350 MB | **0.25** (~4× RT) | 0.08 | **44.1 kHz** | ~4.22 | OpenRAIL-M / MIT |
| **Ultra-Fast CPU** | `kokoro-82m-onnx-int8` | **Kokoro-82M (INT8 ONNX)** | 82M | 142 MB | 500 MB | **0.34** (~2.9× RT) | 0.07 | 24 kHz | **~4.38** | Apache-2.0 |
| **Balanced** | `kokoro-82m-mlx` | **Kokoro-82M (MLX Metal)** | 82M | 195 MB | 650 MB | — | **0.03–0.06** | 24 kHz | **~4.45** | Apache-2.0 |
| **Balanced** | `pocket-tts-100m` | **Kyutai Pocket TTS** | 100M | 220 MB | 450 MB | 0.35 | 0.16 | 24 kHz | ~4.30 | MIT / CC-BY-4.0 weights |
| **Balanced** | `neutts-air-q4` | **NeuTTS-Air (Q4 GGUF)** | 748M | 480 MB | 1.0 GB | 0.48 | 0.18 | 24 kHz | ~4.32 | Apache-2.0 *(Air/2E)* |
| **Studio** | `qwen3-tts-12hz-0.6b` | **Qwen3-TTS-12Hz (0.6B)** | 600M | 1.25 GB | 2.5 GB | 1.40 | **0.22** | 24 kHz | ~4.52 | Apache-2.0 |
| **Studio** | `qwen3-tts-12hz-1.7b` | **Qwen3-TTS-12Hz (1.7B)** | 1.7B | 3.5 GB | 14 GB BF16 | 3.80 | 0.25 | 24 kHz | **~4.60** | Apache-2.0 |
| **Studio** | `ming-3.0-tts-tiny` | **Ming-3.0-tts-tiny (MoE)** | 7.9B/1.3B | 10.5 GB | 19.5 GB BF16 | 5.00 | 0.28 | 24 kHz | **~4.64** | **MIT** |
| **Studio** | `voxcpm2-2b` | **VoxCPM2 (48 kHz)** | 2.0B | 4.2 GB | 8.7 GB | 3.50 | 0.25 | **48 kHz** | ~4.58 | Apache-2.0 |
| **Studio** | `moss-tts-8b-q8` | **MOSS-TTS v1.5 (8B Q8)** | 8.0B | 9.0 GB | 14.3 GB | 6.00 | 0.35 | 24 kHz | ~4.56 | Apache-2.0 |
| **Studio** | `zonos3-small-4bit` | **ZONOS3-Small (4-bit MoE)** | 61B/3.9B | 42 GB | 49 GB (M5 128G) | — | 0.42 | **44.1 kHz** | **~4.68** | Apache-2.0 |

### Latency Profiles (`catalog/models.json`)

| Profile | First Chunk | Subsequent Chunks | Leading / Trailing Trim | Crossfade | Target TTFA | Best For |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ultra-low`** | 48 chars | 160 chars | 8 ms / 20 ms | 8 ms | **120 ms** | Screen readers (VoiceOver, Narrator, TalkBack) & slow CPUs |
| **`balanced`** | 90 chars | 240 chars | 15 ms / 45 ms | 12 ms | **220 ms** | Daily OS system voice, browsing & assistant output |
| **`studio`** | 180 chars | 420 chars | 30 ms / 90 ms | 18 ms | **500 ms** | Long-form articles, audiobooks & expressive narration |

---

## Quick Install

### 1. Click-to-Switch Hub & CPU Engine (macOS / Windows / Linux)

Run the unified Web UI, live CPU TTFA/RTF benchmarker, and OpenAI-compatible `/v1/audio/speech` API:

```bash
cd hub
uv sync --extra kokoro --extra dev
uv run neural-voice-hub --host 127.0.0.1 --port 8765
```

Open **[http://127.0.0.1:8765](http://127.0.0.1:8765)** to click-to-switch models, toggle `Ultra-Low` / `Balanced` / `Studio`, blend voices, and run live CPU latency benchmarks.

### 2. macOS (Apple Silicon — Native `AVSpeechSynthesisProviderAudioUnit`)

> **Recommended for Mac-only users:** Install the dedicated, zero-Python standalone Swift + MLX edition **[`lrtscholar/neural-voice-macos`](https://github.com/lrtscholar/neural-voice-macos)** (v2.1: Menu Bar switcher, 9 system voices including live-tunable `Kokoro Custom`, 3 MLX GPU cache/latency profiles, offline sandbox, and `.dmg` packager):
> ```bash
> git clone https://github.com/lrtscholar/neural-voice-macos.git && cd neural-voice-macos && ./install.sh
> ```

Or build the bundled macOS companion target from this monorepo (recommended default: **`kokoro-82m-mlx`**; ultra-fast option: **`paradee-8m-int8`**):

```bash
cd platforms/macos
./install-macos.sh
```

Installs `/Applications/KokoroVoice.app`, registers the Audio Unit extension with `pluginkit`, and exposes **Kokoro Heart Natural** in **System Settings → Accessibility → Spoken Content → System Voice**. See [`platforms/macos/`](platforms/macos/) or the standalone **[`neural-voice-macos`](https://github.com/lrtscholar/neural-voice-macos)** repo.

### 3. Windows 10/11 (Native SAPI 5 / OneCore COM Bridge)

Recommended default: **`kokoro-82m-onnx-int8`** (ultra-fast option: **`piper-vits-en-medium`**).

```powershell
cd platforms\windows
# Per-user SAPI 5 install + Hub launch:
.\install-windows.ps1 -Model "kokoro-82m-onnx-int8" -Profile "balanced"

# System-wide Narrator & OneCore install (run PowerShell as Administrator):
.\install-windows.ps1 -MachineWide -Model "kokoro-82m-onnx-int8" -Profile "ultra-low"
```

See [`platforms/windows/README.md`](platforms/windows/README.md) for Narrator, Edge, NVDA, and troubleshooting details.

### 4. Android (Native `TextToSpeechService` + Jetpack Compose)

Recommended default: **`kokoro-82m-onnx-int8`** (ultra-fast option: **`kittentts-nano-int8`** or **`paradee-8m-int8`**).

```bash
cd platforms/android
gradle assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Open **Neural System Voice** on Android, pick your model + latency profile, and tap **Set as Default Android TTS Engine** to open Android System TTS Settings. See [`platforms/android/README.md`](platforms/android/README.md).

### 5. iPadOS 16+ (Native `AVSpeechSynthesisProviderAudioUnit` + App Group Switcher)

Recommended default: **`kokoro-82m-mlx`** on M-series iPads (`paradee-8m-int8` on older A-series iPads).

```bash
cd platforms/ipados
xcodegen generate
open NeuralSystemVoicePad.xcodeproj
```

Configure your Apple Team & App Group (`group.com.neuralsystemvoice.shared`) in Xcode, deploy to your iPad, then select **Neural Heart Natural** in **Settings → Accessibility → Spoken Content → Voices**. See [`platforms/ipados/README.md`](platforms/ipados/README.md).

---

## Managing Model Weights (Git Hygiene)

Large neural weights (`*.onnx`, `*.safetensors`, `*.npz`, `*.bin`, `*.gguf`) are strictly gitignored and never stored in this repository. Use the catalog helper to inspect or fetch models locally:

```bash
# List all 26 TTS + 18 STT models and 5-device resource budgets
python3 scripts/download_catalog_models.py --list --device mac-m5-max --commercial-only --safe-only

# Download Kokoro-82M INT8 ONNX into ./models/kokoro-82m-onnx-int8/
python3 scripts/download_catalog_models.py --model kokoro-82m-onnx-int8

# Run pre-commit hygiene & syntax checks
./scripts/check_repo_hygiene.sh
```

---

## Repository Structure

```text
neural-system-voice/
├── catalog/
│   └── models.json               # Single source of truth: Schema 2.0 (26 TTS + 18 STT, 5-device fleet)
├── docs/
│   ├── OPEN_SOURCE_TTS_STT_DECISION_GUIDE_DEC_2026.md  # Full Dec 2026 5-device TTS & STT research guide (LLM-ready)
│   ├── LLM_ENGINEERING_HANDOFF.md                      # Measured benchmarks, solved traps & roadmap for future LLMs
│   └── TTS_MODEL_BENCHMARKS_2026.md                    # 2025–2026 TTS leaderboards, RTF/UTMOS tables & matrix
├── hub/                          # Cross-platform Click-to-Switch Web UI + OpenAI CPU API
├── platforms/
│   ├── macos/                    # Native MLX Metal AVSpeechSynthesisProviderAudioUnit
│   ├── windows/                  # .NET 8 SAPI 5 / OneCore COM engine + PowerShell installer
│   ├── android/                  # Kotlin TextToSpeechService + ONNX Runtime + Compose UI
│   └── ipados/                   # iPadOS 16+ XcodeGen AVSpeechSynthesisProvider + App Group UI
├── scripts/
│   ├── download_catalog_models.py
│   └── check_repo_hygiene.sh
├── .gitignore
├── LICENSE
└── README.md
```

## License

MIT License — see [`LICENSE`](LICENSE). Individual model weights follow their respective upstream licenses listed in [`catalog/models.json`](catalog/models.json).
