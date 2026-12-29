# Open-Source Text-to-Speech (TTS) Model Benchmarks & Architecture Guide (2025–2026)

> **Scope:** Evidence-based comparison of 2025–2026 local, open-weight Text-to-Speech models spanning ultra-fast CPU inference (older laptops, budget Android phones, embedded devices) through Apple Silicon / NPU balanced daily system voices up to expressive studio-grade zero-shot voice cloning models. All curated model IDs match [`catalog/models.json`](../catalog/models.json).

---

## 1. Evaluation Methodology & 2025–2026 Leaderboards

Modern open-source TTS evaluation combines **blind human-preference Elo arenas** with **reproducible automated speech metrics**:

| Benchmark / Leaderboard | Core Methodology | What It Measures |
| :--- | :--- | :--- |
| **Hugging Face Open TTS Leaderboard** (`hf-audio/open_tts_leaderboard`) | Automated standardized eval suite across English & multilingual prompts | **WER/CER** (via Qwen3-ASR / Whisper), **UTMOS** (naturalness 1–5), **SIM** (WavLM speaker similarity), **RTF** / **TTFA** |
| **Artificial Analysis Speech Arena (Open Weights Track)** | Blind A/B human listening tests (Bradley-Terry Elo ratings) | Human-perceived naturalness, prosody, pronunciation accuracy on tricky text (prices, acronyms, dates) |
| **TTS Arena v2** (`TTS-AGI/TTS-Arena-V2`) | Community crowdsourced pairwise Elo voting | Conversational vs. narration preference across open-weight and commercial models |

### Key Metric Definitions
- **RTF (Real-Time Factor):** $\text{Wall-clock synthesis time} / \text{Output audio duration}$. **Lower is faster.** An RTF of `0.50` generates audio at `2×` real-time; an RTF of `0.04` generates at `25×` real-time. System voices require **RTF < 0.50** (ideally `< 0.30`) for glitch-free streaming on target hardware.
- **TTFA (Time-to-First-Audio):** Milliseconds from receiving text until the first PCM audio frame begins playback. Screen readers and accessibility voices target **< 150–250 ms warm TTFA**.
- **UTMOS:** Neural proxy for human Mean Opinion Score (MOS, 1.0–5.0). Scores `> 4.30` indicate crisp, near-human prosody with minimal listening fatigue; `< 3.90` tends to sound noticeably synthetic over long reading sessions.
- **WER (Word Error Rate):** ASR transcription error rate on synthesized audio (lower is better; `< 2.5%` indicates clean intelligibility without dropped syllables or hallucinated phonemes).

### Leaderboard Context (2025–2026 Snapshot)
- **Top commercial APIs** (ElevenLabs v4, Qwen-Audio API, Fish Audio S3 Pro) sit in the **~1,340–1,370+ Elo** bracket on Artificial Analysis.
- **Top open-weights studio models** (**Qwen3-TTS 1.7B**, **Fish Audio Drama 3** at ~1,281 Elo, **Chatterbox-Turbo**, **IndexTTS-2**, **Orpheus-3B**) close nearly the entire perceptual gap locally on Apple Silicon or 4–8 GB GPUs.
- **Sub-100M efficiency king:** **Kokoro-82M** (~1,059 Elo in Artificial Analysis snapshots; #1 price/compute-to-quality ratio on TTS Arena) remains unmatched for CPU/on-device naturalness (`UTMOS ~4.45`) with zero diffusion overhead and crisp handling of abbreviations, numbers, and punctuation under **Apache-2.0**.

---

## 2. Tier 1 — Ultra-Fast & Low-Resource CPU Models (Slow / Legacy Machines & Budget Mobile)

Designed to run strictly on **CPU-only** hardware (dual/quad-core x86 laptops, Intel Celeron/i3, older Windows desktops, Raspberry Pi, budget Android phones, older iPads) with **< 550 MB RAM** and zero GPU dependency.

| Catalog ID | Model | Params | Disk (MB) | RAM (MB) | x86 4-Core CPU RTF | Apple Silicon RTF | Sample Rate | UTMOS (est.) | WER (est.) | License |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `paradee-8m-int8` | **Paradee-8M (v1.1–v1.3 INT8)** | 7.9M | 9 | 64 | **~0.016–0.02** (~50–62× RT) | ~0.01 | 24 kHz | ~4.05 | ~3.4% | Apache-2.0 |
| `piper-vits-en-medium` | **Piper VITS (Medium ONNX)** | ~20M | 63 | 140 | **~0.08** (~12× RT) | ~0.03 | 22.05 kHz | ~3.85 | ~3.2% | GPL-3.0 (engine) / CC0 & MIT (voices) |
| `kittentts-nano-int8` | **KittenTTS Nano (INT8 ONNX)** | 15M | 24 | 110 | **~0.12–0.15** (~7–8× RT) | ~0.04 | 24 kHz | ~3.95 | ~3.6% | Apache-2.0 |
| `supertonic-3-onnx` | **Supertonic 3 (5-Step Flow)** | 99M | 400 | 520 | **~0.31–0.32** (~3.2× RT) | ~0.08 | **44.1 kHz** | ~4.22 | ~2.6% | OpenRAIL-M (weights) / MIT (SDK) |
| `kokoro-82m-onnx-int8` | **Kokoro-82M (INT8 ONNX)** | 82M | 142* | 320 | **~0.34** (~2.9× RT) | ~0.07 | 24 kHz | **~4.38** | **~2.1%** | Apache-2.0 |

*\*Kokoro-82M INT8 disk size includes the ~114 MB INT8 ONNX graph plus ~28 MB `voices-v1.0.bin` multi-speaker embeddings (Q4 variants drop the graph further to ~86 MB with minor acoustic degradation).*

### Engineering Takeaways (Tier 1)
1. **Paradee-8M (`paradee-8m-int8`):** Distilled directly from Kokoro-82M (`af_heart` style) with upsampling loops stripped in v1.1+. At **~8.5–9 MB** and up to **62× real-time on a single CPU thread**, it is the fastest high-clarity English neural TTS in 2026. Trade-off: English single-voice only.
2. **KittenTTS Nano (`kittentts-nano-int8`):** Apache-2.0, **24 MB INT8 ONNX**, 8 expressive built-in English voices (`Bella`, `Jasper`, `Luna`, `Bruno`, `Rosie`, `Hugo`, `Kiki`, `Leo`; expanded to 115+ voices in KittenTTS 2). Faster than Kokoro on weak ARM/x86 CPUs, though prosody is flatter on long paragraphs.
3. **Piper VITS (`piper-vits-en-medium`):** The fallback reliability workhorse (`OHF-Voice/piper1-gpl`). Supports **35+ languages** via deterministic `espeak-ng` phonemization and runs smoothly on 10-year-old dual-core machines. Note: engine code is GPL-3.0 (important for closed-source distribution); voice checkpoints are mostly CC0/MIT.
4. **Supertonic 3 (`supertonic-3-onnx`):** By Supertone/HYBE. Unique in offering **native 44.1 kHz studio-rate output** and **31 languages** on CPU via a 4-stage Euler flow-matching ONNX graph (`F1`–`F5`, `M1`–`M5`, plus `<laugh>`, `<breath>`, `<sigh>` tags). **Critical tuning rule:** Use **5 steps** (`RTF ~0.31`, clear and natural); do **not** drop to 2 steps (`RTF ~0.18`), which introduces robotic slurring.
5. **Kokoro-82M INT8 (`kokoro-82m-onnx-int8`):** The **recommended default CPU voice** on Windows and Android. Retains nearly all of Kokoro FP32's human-like cadence while cutting disk/RAM by >55% and running ~3× real-time on mid-range x86 CPUs.

---

## 3. Tier 2 — Balanced High-Realism CPU & On-Device Models (Daily System Voices)

Designed for **modern laptops, Apple Silicon Macs/iPads, mid/high-end Windows PCs, and flagship Android phones** where natural long-form reading prosody (low listener fatigue) and optional local voice cloning matter alongside `< 250 ms` warm TTFA.

| Catalog ID | Model | Params | Disk (MB) | RAM (MB) | x86 4-Core CPU RTF | Apple Silicon RTF | Sample Rate | UTMOS (est.) | WER (est.) | Cloning / Blending | License |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `kokoro-82m-mlx` | **Kokoro-82M (MLX Metal)** | 82M | 195 | 420 | 0.78 (PyTorch fallback) | **~0.03–0.06** (15–36× RT) | 24 kHz | **4.45** | **1.9%** | Weighted Voice Blending | Apache-2.0 |
| `kokoro-82m-onnx` | **Kokoro-82M (FP16/FP32 ONNX)** | 82M | 192 (FP16) / 354 (FP32) | 480 | **~0.51–0.57** (~1.8–2× RT) | ~0.09 | 24 kHz | **4.45** | **1.9%** | Weighted Voice Blending | Apache-2.0 |
| `pocket-tts-100m` | **Kyutai Pocket TTS** | 100M | 220 | 450 | **~0.42** (~2.4× RT) | ~0.16 (~6× RT M4 CPU) | 24 kHz | ~4.30 | ~2.3% | Zero-Shot KV-Cache Clone | MIT |
| `neutts-air-q4` | **Neuphonic NeuTTS-Air (Q4 GGUF)** | 748M | 480 | 600 | **~0.48** (~2.1× RT) | ~0.18 | 24 kHz | ~4.32 | ~2.5% | 3s Zero-Shot Clone | Apache-2.0 |
| `zipvoice-distill-123m` | **k2-fsa ZipVoice-Distill (4-NFE)** | 123M | 158 (Q8 GGUF) | 970 | ~1.22 (CPU) / 0.012 (GPU) | ~0.19 | 24 kHz | ~4.34 | **~1.8%** | Zero-Shot Clone (+Dialog) | Apache-2.0 |

### Engineering Takeaways (Tier 2)
1. **Kokoro-82M MLX & ONNX (`kokoro-82m-mlx`, `kokoro-82m-onnx`):**
   - **ONNX vs. PyTorch on CPU:** Switching from PyTorch CPU (`RTF ~0.78–0.85`) to ONNX Runtime CPU (`RTF ~0.51–0.57`) delivers a ~35% wall-clock speedup with identical `UTMOS ~4.45`.
   - **Apple Silicon MLX:** Native Metal execution achieves **15× to 36× real-time** (`RTF ~0.03–0.06`), enabling warm TTFA well under **200 ms** inside macOS/iPadOS `AVSpeechSynthesisProviderAudioUnit`.
   - **Voice Blending:** Because Kokoro represents speakers as continuous 256-dim style tensors indexed by token length, interpolating embeddings (e.g., **Kokoro Heart Natural** = `0.72 * af_heart + 0.28 * af_bella`) produces warmer, bespoke system voices at zero extra compute cost.
2. **Kyutai Pocket TTS (`pocket-tts-100m`):** Released in 2026 under **MIT**. Pairs a 100M causal transformer with a 1-step Lagrangian Self-Distillation (LSD) flow head and a 12.5 Hz Mimi codec (1 frame every 80 ms). Achieves **~200 ms streaming TTFA** on 2 CPU cores and supports instant zero-shot cloning by precomputing speaker KV caches alongside 8 built-in presets (`alba`, `marius`, `javert`, `jean`, `fantine`, `cosette`, `eponine`, `azelma`).
3. **Neuphonic NeuTTS-Air (`neutts-air-q4`):** Built on Qwen2-0.5B + NeuCodec (`24 kHz`), packaged as `Q4_0`/`Q8_0` GGUF for `llama.cpp`. Uses only **400–600 MB RAM** in Q4 while delivering sub-0.5 RTF on Intel i5 / Raspberry Pi 5 with 3-second zero-shot cloning.
4. **k2-fsa ZipVoice-Distill (`zipvoice-distill-123m`):** Zipformer flow-matching architecture. In 4-NFE distilled mode, it hits **0.012 RTF on GPU** (~83× RT) and matches F5-TTS/CosyVoice intelligibility (`WER ~1.8%`) under **Apache-2.0**. On pure x86 CPU (`RTF ~1.22`), it is best suited for background narration or systems with MPS/CUDA/Apple Silicon acceleration rather than live screen-reader speech.

---

## 4. Tier 3 — High-Resource Studio & Expressive Local Models (Apple Silicon / GPU)

For **high-memory Apple Silicon Macs (16–48+ GB Unified Memory)** and **Windows/Linux PCs with NVIDIA CUDA GPUs (4–12 GB VRAM)** targeting audiobook narration, emotional dialogue, multilingual assistants, or studio voice cloning.

| Catalog ID | Model | Params | Disk (MB) | RAM / VRAM (MB) | x86 CPU RTF | Apple Silicon (MLX/MPS) RTF | Sample Rate | UTMOS (est.) | WER (est.) | Key Differentiator | License |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `chatterbox-turbo-350m` | **Chatterbox-Turbo (Resemble AI)** | 350M | 720 (FP16) | 2,400 | ~1.65 | **~0.15** | 24 kHz | 4.48 | 2.0% | 1-step distilled English cloner + 9 paralinguistic tags (`[laugh]`, `[sigh]`, `[chuckle]`) | **MIT** |
| `qwen3-tts-12hz-0.6b` | **Qwen3-TTS-12Hz (0.6B)** | 600M | 1,250 | 2,600 | ~1.90 | **~0.22** | 24 kHz | 4.52 | 1.6% | Sub-100 ms GPU streaming, 10 languages, natural-language style prompts | **Apache-2.0** |
| `qwen3-tts-12hz-1.7b` | **Qwen3-TTS-12Hz (1.7B)** | 1.7B | 3,500 | 4,800 | ~3.80 | ~0.35 | 24 kHz | **4.60** | **1.4%** | Flagship open-weights quality + `VoiceDesign` from text descriptions | **Apache-2.0** |
| `orpheus-3b-ft` | **Orpheus-3B (Canopy Labs)** | 3.0B | 2,200 (Q4) | 4,200 | ~4.50 | ~0.45 | 24 kHz | 4.52 | 1.9% | Conversational pacing + inline `<laugh>`, `<sigh>`, `<gasp>` tags | **Apache-2.0** |
| `indextts-2` | **IndexTTS-2 (IndexTeam)** | 800M | 3,200 | 5,500 | ~3.20 | ~0.42 | 22.05 kHz | 4.54 | 1.7% | Decoupled timbre + emotion reference audio; exact duration control | Bilibili Open Weights |
| `dia-1.6b` | **Dia-1.6B (Nari Labs)** | 1.6B | 3,400 | 5,200 | ~4.20 | ~0.55 | 24 kHz | 4.46 | 2.4% | Native single-pass `[S1]`/`[S2]` multi-speaker dialogue synthesis | **Apache-2.0** |
| `sesame-csm-1b` | **Sesame CSM-1B** | 1.0B | 2,400 | 4,000 | ~2.90 | ~0.38 | 24 kHz | 4.45 | 2.3% | Contextual multi-turn conversational audio-text modeling (Mimi codec) | **Apache-2.0** |
| `f5-tts-v1` | **F5-TTS v1 (SWivid)** | 335M | 1,350 | 3,200 | ~2.60 | ~0.28 | 24 kHz | 4.42 | 1.8% | Fast DiT flow-matching zero-shot cloning | CC-BY-NC-4.0 (weights) |

### Studio Selection Rules
- **Best overall permissive studio voice (multilingual + streaming):** **Qwen3-TTS-12Hz** (`qwen3-tts-12hz-0.6b` for snappy 4 GB setups; `qwen3-tts-12hz-1.7b` for maximum realism and `VoiceDesign`). Apache-2.0, 10 languages, natural-language emotion control.
- **Best lightweight English expressive cloner:** **Chatterbox-Turbo 350M** (`chatterbox-turbo-350m`, MIT). Runs at ~0.15 RTF in MLX FP16 on Apple Silicon and supports 9 inline paralinguistic cues.
- **Best multi-speaker podcast / script dialogue:** **Dia-1.6B** (`dia-1.6b`, Apache-2.0) or **Sesame CSM-1B** (`sesame-csm-1b`, Apache-2.0) for turn-taking agents.
- **Licensing caution:** Avoid **F5-TTS** (`CC-BY-NC-4.0` weights) and review **IndexTTS-2** (Bilibili license) before commercial redistribution; prefer **Apache-2.0 / MIT** models (`Kokoro-82M`, `Paradee-8M`, `KittenTTS`, `Pocket TTS`, `Qwen3-TTS`, `Chatterbox-Turbo`, `Orpheus-3B`, `ZipVoice`).

---

## 5. Latency Profiles & Dual-Budget Streaming Architecture

Raw model speed alone does not guarantee low system-voice latency. Neural TTS requires **dual-budget streaming chunking** + **audio seam post-processing** (raised-cosine crossfade + `tanh` soft-clipping) so the first clause begins playing immediately while subsequent clauses synthesize asynchronously:

| Profile ID | Target Use Case | `first_chunk_chars` | `max_chunk_chars` | `leading_silence_ms` | `trailing_silence_ms` | `target_ttfa_ms` | Recommended Models |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ultra-low`** | Screen readers (VoiceOver, Narrator, TalkBack), UI notifications, slow CPUs | 48 | 160 | 8 ms | 20 ms | **120 ms** | `paradee-8m-int8`, `piper-vits-en-medium`, `kittentts-nano-int8`, `kokoro-82m-onnx-int8`, `supertonic-3-onnx` |
| **`balanced`** | Daily system-wide OS voice, web reading, assistant replies | 90 | 240 | 15 ms | 45 ms | **220 ms** | `kokoro-82m-mlx`, `kokoro-82m-onnx`, `pocket-tts-100m`, `neutts-air-q4`, `zipvoice-distill-123m` |
| **`studio`** | Long-form articles, audiobooks, expressive narration, dialogue | 180 | 420 | 30 ms | 90 ms | **500 ms** | `qwen3-tts-12hz-0.6b`, `qwen3-tts-12hz-1.7b`, `chatterbox-turbo-350m`, `orpheus-3b-ft`, `indextts-2`, `dia-1.6b` |

### Why Dual-Budget Chunking Works
1. **First-clause fast path (`first_chunk_chars`):** Breaks at the earliest natural punctuation (`,`, `;`, `:`, `.`, `?`, `!`, or whitespace fallback) once past ~48–90 chars so `AVSpeechSynthesizer` / SAPI5 / Android `SynthesisCallback` receives audio in **< 120–220 ms** instead of waiting for a 400-character paragraph.
2. **Steady-state prosody budget (`max_chunk_chars`):** Once audio is actively playing from the ring buffer, subsequent chunks expand to 160–420 chars so full-sentence intonation curves remain natural.
3. **Seam hygiene:** Trimming model edge silence down to `leading_silence_ms`/`trailing_silence_ms` and applying an 8–18 ms raised-cosine fade eliminates inter-chunk pauses and click artifacts.

---

## 6. Platform-to-Model Deployment Matrix (macOS, Windows, Android, iPadOS)

| OS Target | Native System Integration | Default Daily Model (`balanced`) | Ultra-Fast / Older Device Model (`ultra-low`) | Studio / Pro Upgrade (`studio`) | Preferred Local Runtimes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **macOS** (Apple Silicon) | `AVSpeechSynthesisProviderAudioUnit` (`KokoroVoice.app`) + Companion Hub | **`kokoro-82m-mlx`** (`heart_natural` = 0.72 `af_heart` + 0.28 `af_bella`; <200 ms TTFA, RTF ~0.04) | **`paradee-8m-int8`** or **`kokoro-82m-onnx-int8`** (Intel Mac / battery saver) | **`qwen3-tts-12hz-0.6b`** / **`chatterbox-turbo-350m`** (MLX Metal) | MLX Metal, CoreML, ONNX CPU |
| **Windows** (x86_64 / ARM64) | SAPI 5 / OneCore `ISpTTSEngine` COM Bridge + Click-to-Switch Hub | **`kokoro-82m-onnx-int8`** (default CPU) or **`kokoro-82m-onnx`** (fast 8+ core CPU / DirectML) | **`piper-vits-en-medium`** or **`paradee-8m-int8`** (older dual/quad-core laptops) | **`qwen3-tts-12hz-0.6b`** / **`chatterbox-turbo-350m`** (CUDA / DirectML) | ONNX Runtime CPU, DirectML, Sherpa-ONNX, CUDA |
| **Android** (ARM64) | `android.speech.tts.TextToSpeechService` + Jetpack Compose Switcher | **`kokoro-82m-onnx-int8`** (Snapdragon 7/8-series, Pixel Tensor; ~142 MB) | **`kittentts-nano-int8`** (24 MB) or **`paradee-8m-int8`** (9 MB) for budget phones | **`pocket-tts-100m`** or LAN Hub offload to desktop `qwen3-tts-12hz-1.7b` | Sherpa-ONNX, ONNX Runtime Mobile / NNAPI |
| **iPadOS** (16+ / M-series & A-series) | `AVSpeechSynthesisProviderAudioUnit` + App Group SwiftUI Switcher | **`kokoro-82m-mlx`** (M1–M5 iPad Pro/Air) or **`kokoro-82m-onnx-int8`** (A-series iPad) | **`paradee-8m-int8`** (9 MB; fits tightly inside iPadOS Audio Unit RAM limits) | **`chatterbox-turbo-350m`** (16 GB M-series iPad) or LAN Hub offload | MLX, CoreML / ANE, ONNX Runtime |

> **iPadOS / Mobile Extension Memory Warning:** iPadOS `AVSpeechSynthesisProviderAudioUnit` extensions operate under strict OS memory limits (~150–400 MB depending on device RAM). Always default older A-series iPads to `paradee-8m-int8` (64 MB RAM) or `kokoro-82m-onnx-int8` (320 MB RAM), reserving FP16/BF16 MLX models for M-series iPads with 8–16 GB RAM.

---

## 7. Quick Decision Flowchart for Users

1. **Need <100 MB RAM or running on a slow/old CPU?** → Select **`paradee-8m-int8`** (fastest English), **`kittentts-nano-int8`** (8 English voices), or **`piper-vits-en-medium`** (35+ languages) with **`ultra-low`** profile.
2. **Need crisp 44.1 kHz multilingual speech on CPU?** → Select **`supertonic-3-onnx`** (5 steps) with **`ultra-low`** or **`balanced`** profile.
3. **Want the best daily system voice with natural prosody?** → Select **`kokoro-82m-mlx`** (macOS / M-series iPadOS) or **`kokoro-82m-onnx-int8` / `kokoro-82m-onnx`** (Windows / Android) with **`balanced`** profile.
4. **Need local CPU zero-shot voice cloning without a GPU?** → Select **`pocket-tts-100m`** (MIT, 200 ms streaming TTFA) or **`neutts-air-q4`** (Apache-2.0, GGUF Q4).
5. **Have Apple Silicon (16 GB+) or an NVIDIA GPU and want studio emotion/cloning?** → Select **`qwen3-tts-12hz-0.6b` / `1.7b`** (Apache-2.0 multilingual) or **`chatterbox-turbo-350m`** (MIT English paralinguistic tags) with **`studio`** profile.
