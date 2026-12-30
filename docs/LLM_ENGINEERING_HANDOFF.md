# LLM Engineering Handoff — `neural-system-voice` (December 30, 2026)

This document captures **measured benchmarks, verified architectural invariants, solved platform traps, and concrete next steps** so any future LLM can immediately extend or optimize this repository without re-deriving hard-won findings.

Companion reference docs:
- [OPEN_SOURCE_TTS_STT_DECISION_GUIDE_DEC_2026.md](OPEN_SOURCE_TTS_STT_DECISION_GUIDE_DEC_2026.md) — full 5-device fleet hardware/license/model decision guide.
- [TTS_MODEL_BENCHMARKS_2026.md](TTS_MODEL_BENCHMARKS_2026.md) — concise 3-tier benchmark comparison aligned with `catalog/models.json`.
- [`../catalog/models.json`](../catalog/models.json) — Schema 2.0 catalog (**26 TTS + 18 STT + 5 fleet devices + 3 latency profiles**).
- Standalone Apple Silicon macOS-only edition: [`lrtscholar/neural-voice-macos`](https://github.com/lrtscholar/neural-voice-macos).

---

## 1. Current Verified State & Measured Benchmarks (Apple M5 Max, 48 GB, macOS 27.2.1)

### Automated Tests & Hygiene
- `hub/.venv/bin/pytest hub/tests`: **57 passed, 0 failed** (~0.95 s).
- `bash scripts/check_repo_hygiene.sh`: **PASS** (`26 TTS, 18 STT, 5 devices, 3 latency profiles`, Python compile across scripts/hub/backends/stt_backends/tests, `node --check` on `hub/static/index.html`, `swiftc -parse` on iPadOS & macOS Swift, zero files >10 MB).

### Measured Local CPU TTS (`kokoro-82m-onnx-int8` via `kokoro-onnx` / ONNX Runtime CPU)
Voice blend: `af_heart*0.72+af_bella*0.28`, `speed=0.98`, `24 kHz`:
| Profile | Warm TTFA | Synth Time | Audio Dur | RTF | Speed vs. RT |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ultra-low` | `207.3 ms` | `1,074.8 ms` | `13.58 s` | `0.0791` | `12.6× RT` |
| `balanced` | **`188.9 ms`** | `1,035.7 ms` | `14.24 s` | **`0.0728`** | **`13.7× RT`** |
| `studio` | `662.1 ms` | `1,056.4 ms` | `14.20 s` | `0.0744` | `13.4× RT` |

### Measured Native macOS MLX (`KokoroVoice` v2.1.0 / v2.2.0, `AVSpeechSynthesizer.write`, 24 kHz FP32)
| Text Shape | `ultra-low` TTFA / RTF | `balanced` TTFA / RTF | `studio` TTFA / RTF |
| :--- | :---: | :---: | :---: |
| Short alert (4 words) | `54.5 ms` / `0.0564` | **`46.0 ms`** / `0.0454` | `46.0 ms` / `0.0435` |
| Medium sentence (18 words) | **`95.5 ms`** / `0.0313` | **`99.9–118.6 ms`** / **`0.028–0.031`** | `201.9 ms` / `0.0259` |
| Long comma-less (30 words) | **`64.1 ms`** / `0.0276` | **`104.1 ms`** / `0.0273` | `218.1 ms` / **`0.0244`** |
| Multi-paragraph (~200 words, ~78 s) | **`82.2 ms`** / `0.0284` | **`138.5 ms`** / `0.0268` | **`209.7 ms`** / `0.0257` |

*(v2.2.0 live per-voice `technical-docs` preset confirmed via `OSLog`: `gen=6 profile=balanced preset=technical-docs speed=0.94 TTFA=98ms audio=6.85s synth=0.19s RTF=0.028`, `0` `retryFallbackVoice`.)*

### Measured Real Open-Source Whisper Round-Trip (`faster-whisper==1.2.1`, `base.en` INT8 CPU)
- **Clean prose (`kokoro-82m-onnx-int8` → `faster-whisper base.en`):** **`100.0%` Accuracy (`0.0%` WER, `0.0%` CER)**; warm Whisper `base.en` **`RTF = 0.0478–0.1060`** (~9–21× RT on CPU).
- **Technical text accuracy proof:** `"macOS v2.2.0 runs Kokoro at 24 kHz with 48 GB VRAM and costs $19.99."`
  - *Without normalization:* `'Mac OSV 2.2.0 runs Kakaro at 24KHC with 48 GB RAM and costs $19.99.'`
  - *With `AccuracyOptions`:* `'Mac OS version 2.2.0 runs co-co-ro at 24 kilohertz with 48 gigabytes VRAM and costs $19.99.'`
  - *From live native `/Applications/KokoroVoice.app` v2.2.0 AudioUnit:* `'Mac OS version 2.2.0 runs Co. Co. row at 4 kilohertz with 48GB VRAM, CUDA, and costs $19.99.'` *(Note: `"24"` was heard as `"4"` once on `base.en` — re-test with `whisper-large-v3-turbo` and verify whether chunk-seam padding clipped `"twenty"`.)*

---

## 2. Key Architectural Decisions & Solved Traps (Do Not Regress!)

1. **Code License ≠ Weight License (`advisor.py` Gate 1):**
   - `chatterbox-turbo-350m` is **retired** (Aug 2026); `f5-tts-v1` / `OmniVoice` / `Breeze-TTS-2` / `Voxtral-4B-TTS` / `Fish S2 Pro` are non-commercial weights; `fish-drama-3-int4` caps at `<$500k` rev and forbids hosted API resale; `piper-vits-en-medium` is `GPL-3.0-or-later`; `gradium-phonon-31m-en` is Apache-2.0 (whereas 40M multilingual variants are `CC-BY-NC-4.0`).
2. **RTX 5090 Mobile ≠ Desktop (`catalog/models.json`, `platforms/windows/`):**
   - Laptop GPU is **`GB203` (`sm_120`, 24 GB GDDR7, 896 GB/s)** — half the bandwidth and 8 GB less VRAM than desktop `GB202`. Keep safe budget at **20–21 GB**. Upstream **FlashAttention-4 does NOT run natively on `sm_120`**; use FA2-Triton / FlashInfer on CUDA 12.8+ with `TORCH_CUDA_ARCH_LIST="12.0"`.
3. **Hard Jetsam & Background Metal Traps (iPhone 12 / iPad Pro M5):**
   - 4 GB iPhone 12 has ~1.5–1.8 GB safe working budget (prefer ≤500 MB; default `gradium-phonon-31m-en`, **no** Metal/MLX or Audio-LLMs >100M).
   - iPad Pro M5 requires `com.apple.developer.kernel.increased-memory-limit` + `os_proc_available_memory()` gating.
   - Always resample non-24 kHz outputs (`AudioDSP.resample()`) before writing to the 24 kHz AudioUnit bus.
4. **Normalization Rule Ordering (`hub/neural_voice_hub/ssml.py` & `SSML.swift`):**
   - Run `expand_acronyms` **before** `split_code_identifiers`! Otherwise camelCase splitting breaks `macOS` → `mac OS` and `iPadOS` → `iPad OS` before acronym replacement fires.
5. **Closed-Loop Preview Forwarding (`hub/neural_voice_hub/accuracy.py`):**
   - Always forward `force_preview` to **both** `tts_engine.synthesize` and `stt_engine.transcribe_array` so unit tests never accidentally invoke real `faster-whisper` weights on mock sine waves.
6. **Hub Web UI XSS / Tag Escaping (`hub/static/index.html`):**
   - Catalog notes contain literal `<laugh>`, `<breath>`, `<sigh>`, `<whisper>` cues — **always** pass dynamic strings through `esc()` before `innerHTML` interpolation.
7. **Streaming PCM Headers (`hub/neural_voice_hub/server.py`):**
   - Always derive `audio/L16; rate=<sr>; channels=1` and `X-Sample-Rate` from the selected model's actual sample rate (22.05 / 24 / 32 / 44.1 / 48 kHz), never hardcode `24000`.
8. **Windows Bridge Model Switching & PS 5.1:**
   - `windows_bridge.py select --model <id>` must reset incompatible primary/secondary voices and blend ratios.
   - `install-windows.ps1` must keep `-HubUrl` ↔ `-Port` bidirectionally synced, use `-WorkingDirectory $HubDir` for `uv`, and check `$LASTEXITCODE` after native executables.

---

## 3. Prioritized Roadmap for Future LLMs

1. **P0 — Real Verification on Untested Toolchains:**
   - **Windows 11 / RTX 5090 Mobile:** Run `Parser::ParseFile` on `platforms/windows/install-windows.ps1`, compile `NeuralSystemVoice.Sapi5.csproj` (.NET 8), benchmark `Qwen3-TTS-1.7B` BF16, `MOSS-TTS` Q8_0, `VibeVoice-ASR` 4-bit, and `faster-whisper` CUDA (`float16`) with `TORCH_CUDA_ARCH_LIST="12.0"`.
   - **Android / Galaxy S25 Ultra:** Run `./gradlew assembleDebug` in `platforms/android/` (SDK/Gradle absent on the Mac authoring host), wire native `sherpa-onnx` QNN HTP static-shape `.bin` context binaries for `SenseVoiceSmall`/`Zipformer`, and add an `xn-ptts` / `llama.cpp` JNI path for `gradium-phonon-31m-en` (`.gguf`).
2. **P1 — Expand Real Live TTS & STT Backends in `hub/`:**
   - Implement real `PiperOnnxBackend` and `SupertonicOnnxBackend` weight downloaders & inference verification.
   - Add **`mlx-whisper`** and **`parakeet-tdt-0.6b-v3`** / **`moonshine-v2-small`** live STT backends in `hub/neural_voice_hub/stt_backends/`, plus a WebSocket `/v1/realtime` streaming transcription endpoint.
   - Test `whisper-large-v3-turbo` accuracy benchmark against `base.en` on technical/digit-heavy text (`"24 kHz"`, `"150 ms"`, `"$1,299.50"`), and investigate the single `"24"` → `"4"` misread seen on native AudioUnit chunk boundary (likely clause-boundary lead-trim).
3. **P1 — iPadOS / iOS Native Session Linking (`platforms/ipados/`):**
   - Link `Neywa-Labs/mlx-audio-swift` (`MLXAudioTTS` / `MLXAudioSTT`) or `sherpa-onnx` XCFramework directly into the app so on-device synthesis replaces the placeholder `.onnx` hook.
   - Note: `SpeechProviderExtension` has tighter OS Jetsam ceilings than the host app; keep heavy MLX models in the host app or LAN Hub.
4. **P2 — Real-Time Audio Quality & Benchmarking Harness:**
   - Add an automated regression script comparing **UTMOS**, **WER/CER** (via `whisper-large-v3-turbo`), **TTFA**, **RTF**, and **chunk-seam step discontinuity** across models and presets in CI or nightly local runs.
   - Add `httpx2` or update TestClient dependency once FastAPI/Starlette completes its deprecation transition.
