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
- **Top open-weights studio models** (**Qwen3-TTS 1.7B**, **Ming-3.0-tts-tiny** [MIT], **Fish Audio Drama 3** at ~1,272–1,281 Elo, **ZONOS3-Small** [Apache-2.0], **MOSS-TTS v1.5**, **VoxCPM2**) close nearly the entire perceptual gap locally on Apple M5 Max or RTX 5090 Mobile (24 GB). *(Note: Resemble AI's **Chatterbox** was retired/unmaintained as of mid/Aug 2026 — do not plan new deployments on it.)*
- **Sub-100M efficiency king:** **Kokoro-82M** (~1,059 Elo in Artificial Analysis snapshots; #1 price/compute-to-quality ratio on TTS Arena) remains unmatched for CPU/on-device naturalness (`UTMOS ~4.45`) with zero diffusion overhead and crisp handling of abbreviations, numbers, and punctuation under **Apache-2.0**.

---

## 2. Tier 1 — Ultra-Fast & Low-Resource CPU Models (Slow / Legacy Machines & Budget Mobile)

Designed to run strictly on **CPU-only** hardware (dual/quad-core x86 laptops, Intel Celeron/i3, older Windows desktops, Raspberry Pi, budget Android phones, older iPads) with **< 550 MB RAM** and zero GPU dependency.

| Catalog ID | Model | Params | Disk (MB) | RAM (MB) | x86 4-Core CPU RTF | Apple Silicon RTF | Sample Rate | UTMOS (est.) | WER (est.) | License |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `gradium-phonon-31m-en` | **Gradium Phonon 31M (EN)** | 31M | 65 | 140 (peak) | **~0.12** (single-core RT) | **~0.03** (~7 ms TTFA) | 24 kHz | ~4.25 | ~2.4% | Apache-2.0 *(40M multi = CC-BY-NC!)* |
| `soprano-1.1-80m` | **Soprano-1.1-80M (AR LM)** | 80M | 160 | 400 (peak) | **~0.05** (~20× RT) | ~0.03 | **32 kHz** | ~4.30 | ~2.2% | Apache-2.0 |
| `paradee-8m-int8` | **Paradee-8M (v1.1–v1.3 INT8)** | 7.9M | 9 | 96 (peak) | **~0.016–0.02** (~50–62× RT) | ~0.01 | 24 kHz | ~4.05 | ~3.4% | Apache-2.0 |
| `piper-vits-en-medium` | **Piper VITS (Medium ONNX)** | ~20M | 75 | 300 (peak) | **~0.08** (~12× RT) | ~0.03 | 22.05 kHz | ~3.85 | ~3.2% | GPL-3.0 (`piper1-gpl`) / per-voice |
| `kittentts-nano-int8` | **KittenTTS Nano (INT8 ONNX)** | 17M | 24 | 160 (peak) | **~0.12–0.15** (~7–8× RT) | ~0.04 | 24 kHz | ~3.95 | ~3.6% | Apache-2.0 *(check per ckpt)* |
| `supertonic-3-onnx` | **Supertonic 3 (ONNX Multilingual)** | 99M | 123 | 350 (INT8 peak) | **~0.25** (~4× RT) | ~0.08 | **44.1 kHz** | ~4.22 | ~2.6% | OpenRAIL-M (weights) / MIT (SDK) |
| `kokoro-82m-onnx-int8` | **Kokoro-82M (INT8 ONNX)** | 82M | 142* | 500 (peak) | **~0.34** (~2.9× RT) | ~0.07 | 24 kHz | **~4.38** | **~2.1%** | Apache-2.0 |

*\*Kokoro-82M INT8 disk size includes the ~114 MB INT8 ONNX graph plus ~28 MB `voices-v1.0.bin` multi-speaker embeddings (Q4 variants drop the graph further to ~86 MB with minor acoustic degradation).*

### Engineering Takeaways (Tier 1)
1. **Paradee-8M (`paradee-8m-int8`):** Distilled directly from Kokoro-82M (`af_heart` style) with upsampling loops stripped in v1.1+. At **~8.5–9 MB** and up to **62× real-time on a single CPU thread**, it is the fastest high-clarity English neural TTS in 2026. Trade-off: English single-voice only.
2. **KittenTTS Nano (`kittentts-nano-int8`):** Apache-2.0, **24 MB INT8 ONNX**, 8 expressive built-in English voices (`Bella`, `Jasper`, `Luna`, `Bruno`, `Rosie`, `Hugo`, `Kiki`, `Leo`; expanded to 115+ voices in KittenTTS 2). Faster than Kokoro on weak ARM/x86 CPUs, though prosody is flatter on long paragraphs.
3. **Piper VITS (`piper-vits-en-medium`):** The fallback reliability workhorse (`OHF-Voice/piper1-gpl`). Supports **35+ languages** via deterministic `espeak-ng` phonemization and runs smoothly on 10-year-old dual-core machines. Note: engine code is GPL-3.0 (important for closed-source distribution); voice checkpoints are mostly CC0/MIT.
4. **Supertonic 3 (`supertonic-3-onnx`):** By Supertone (`supertone-oss-archive`). Compact **~123 MB ONNX (~150–350 MB INT8 RAM)** across **31 languages** + `lang="na"`, preset styles (`M1–M3`, `F1–F5`), and `<laugh>`, `<breath>`, `<sigh>` cues (**no native voice cloning**). OpenRAIL-M includes responsible-AI use restrictions.
5. **Kokoro-82M INT8 (`kokoro-82m-onnx-int8`):** The **recommended unified Pattern C default** across all 5 devices (including 4 GB iPhone 12 via `sherpa-onnx` INT8 and `<0.5 RTF` on Samsung Galaxy S25 Ultra).
6. **Gradium Phonon 31M (`gradium-phonon-31m-en`) & Soprano-1.1-80M (`soprano-1.1-80m`):** Apache-2.0 low-footprint causal models safe on **4 GB iPhone 12** (`Phonon 31M` achieves ~7 ms TTFA on M-series CPU in ~85 MB RAM — strictly avoid the 40M multilingual variants which are `CC-BY-NC-4.0`).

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
4. **k2-fsa ZipVoice-Distill (`zipvoice-distill-123m`):** Zipformer flow-matching + Vocos architecture. In 4-NFE distilled mode, it hits **0.012 RTF on GPU** (~83× RT) and matches F5-TTS/CosyVoice intelligibility (`WER ~1.8%`). **License Trap:** Source code is **Apache-2.0** and **LibriTTS English weights are `CC-BY-4.0`** (commercial-safe), whereas **Emilia ZH/EN weights are `CC-BY-NC-4.0`** (non-commercial). On desktop/S25 Ultra CPU (`RTF ≤ 1.0`), it supports zero-shot cloning via 24 kHz reference audio + exact transcript; ODE spikes make 4 GB iPhone 12 borderline.

---

## 4. Tier 3 — High-Resource Studio & Expressive Local Models (Apple Silicon / GPU)

For **high-memory Apple Silicon Macs (16–48+ GB Unified Memory)** and **Windows/Linux PCs with NVIDIA CUDA GPUs (4–12 GB VRAM)** targeting audiobook narration, emotional dialogue, multilingual assistants, or studio voice cloning.

| Catalog ID | Model | Params | Disk (MB) | RAM / VRAM (MB) | x86 CPU RTF | Apple Silicon (MLX/MPS) RTF | Sample Rate | UTMOS (est.) | WER (est.) | Key Differentiator | License |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `chatterbox-turbo-350m` | **Chatterbox-Turbo (Resemble AI — RETIRED)** | 350M | 720 (FP16) | 2,400 | ~1.65 | **~0.15** | 24 kHz | 4.48 | 2.0% | Legacy 1-step cloner (**RETIRED / unmaintained mid-2026** — do not deploy) | **MIT (Retired)** |
| `qwen3-tts-12hz-0.6b` | **Qwen3-TTS-12Hz (0.6B)** | 600M | 1,250 | 2,500 | ~1.40 | **~0.22** | 24 kHz | 4.52 | 1.6% | Sub-100 ms streaming, 10 languages, 3s cloning, voice design | **Apache-2.0** |
| `qwen3-tts-12hz-1.7b` | **Qwen3-TTS-12Hz (1.7B)** | 1.7B | 3,500 | 14,000 (BF16) | ~3.80 | ~0.25 | 24 kHz | **4.60** | **1.4%** | Flagship open-weights quality (33–50 ms TTFA on RTX 5090) + `VoiceDesign` | **Apache-2.0** |
| `ming-3.0-tts-tiny` | **Ming-3.0-tts-tiny (Ant Group)** | 7.9B / 1.3B act | 10,500 | 19,500 (BF16) | ~5.00 | ~0.28 | 24 kHz | **4.64** | **1.3%** | Top permissive MoE quality, cloning, VoiceDesign, `[laughter]`/`[sigh]`, multi-speaker | **MIT** |
| `voxcpm2-2b` | **VoxCPM2 (OpenBMB)** | 2.0B | 4,200 | 8,704 | ~3.50 | ~0.25 | **48 kHz** | 4.58 | 1.5% | Tokenizer-free 48 kHz VoiceDesign + cloning (30 langs + 9 ZH dialects) | **Apache-2.0** |
| `moss-tts-8b-q8` | **MOSS-TTS / TTSD v1.5 (8B Q8_0)** | 8.0B | 9,000 | 14,336 | ~6.00 | ~0.35 | 24 kHz | 4.56 | 1.6% | 1–5 speakers up to 960s (`[S1]`/`[S2]`); **use Q8_0 on 24 GB RTX 5090 Mobile** | **Apache-2.0** |
| `vibevoice-1.5b` | **VibeVoice-1.5B (+0.5B RT)** | 1.5B | 3,200 | 7,800 | ~3.40 | ~0.25 | 24 kHz | 4.54 | 1.7% | Up to 4 speakers / 90 min podcast narration (+0.5B RT streaming) | **MIT** |
| `orpheus-3b-ft` | **Orpheus-3B (Canopy Labs, 2025 baseline)** | 3.0B | 2,200 (Q4) | 4,200 | ~4.50 | ~0.45 | 24 kHz | 4.52 | 1.9% | Conversational pacing + `<laugh>`, `<sigh>`, `<gasp>` (eclipsed by 2026 wave) | Apache-2.0 (*Llama 3.2 terms*) |
| `indextts-2` | **IndexTTS-2 (IndexTeam)** | 800M | 3,200 | 5,500 | ~3.20 | ~0.42 | 22.05 kHz | 4.54 | 1.7% | Decoupled timbre + emotion reference audio; exact duration control | Bilibili Open Weights |
| `dia-1.6b` | **Dia-1.6B (Nari Labs)** | 1.6B | 3,400 | 5,200 | ~4.20 | ~0.55 | 24 kHz | 4.46 | 2.4% | Native single-pass `[S1]`/`[S2]` multi-speaker dialogue synthesis | **Apache-2.0** |
| `sesame-csm-1b` | **Sesame CSM-1B** | 1.0B | 2,400 | 4,000 | ~2.90 | ~0.38 | 24 kHz | 4.45 | 2.3% | Contextual multi-turn conversational audio-text modeling (Mimi codec) | **Apache-2.0** |
| `f5-tts-v1` | **F5-TTS v1 (SWivid)** | 335M | 1,350 | 3,200 | ~2.60 | ~0.28 | 24 kHz | 4.42 | 1.8% | Fast DiT flow-matching zero-shot cloning | CC-BY-NC-4.0 (weights) |

### Studio Selection Rules (December 2026 Verified)
- **Best overall permissive studio voice (multilingual + ultra-low TTFA):** **Qwen3-TTS-12Hz** (`qwen3-tts-12hz-0.6b` for iPad Pro M5 & 4 GB+ setups; `qwen3-tts-12hz-1.7b` for 33–50 ms TTFA on RTX 5090 Mobile 24 GB & M5 Max) and **Ming-3.0-tts-tiny** (`ming-3.0-tts-tiny`, **MIT**, 7.9B/1.3B MoE).
- **Best high-sample-rate 48 kHz studio TTS:** **VoxCPM2** (`voxcpm2-2b`, Apache-2.0, ~8 GB VRAM, 30 langs + 9 ZH dialects).
- **Best multi-speaker dialogue / podcast:** **MOSS-TTS / TTSD v1.5** (`moss-tts-8b-q8`, Apache-2.0, 1–5 speakers up to 960s — use **Q8_0 ~13 GB** on RTX 5090 Mobile 24 GB, NOT BF16!) or **VibeVoice-1.5B** (`vibevoice-1.5b`, **MIT**, 4 speakers / 90 min). On Mac M5 Max 128 GB, **ZONOS3-Small 4-bit** (`zonos3-small-4bit`, Apache-2.0, 100+ speech langs) unlocks omni-scale synthesis.
- **Retired & License Trap Warnings (Code ≠ Weights!):**
  - **Retired:** Do **not** build new deployments on **Chatterbox** (`chatterbox-turbo-350m`, retired/unmaintained mid-2026).
  - **Non-Commercial Weight Traps:** **F5-TTS** (`CC-BY-NC-4.0`), **ZipVoice Emilia** (`CC-BY-NC-4.0` — use **LibriTTS `CC-BY-4.0`** weights only!), **Gradium Phonon 40M multilingual** (`CC-BY-NC-4.0` — use `phonon-31m-en` Apache-2.0!), **k2-fsa/OmniVoice** (`CC-BY-NC` weights), **Voxtral-4B-TTS-2603** (`CC-BY-NC-4.0`), **Fish Audio S2 Pro** (non-commercial research).
  - **Revenue / Scale Caps & Derivatives:** **Fish Audio Drama 3** (`<USD 500k` rev & **no hosted API resale**), **IndexTTS-2** (`<100M MAU / <1B CNY` rev), **Orpheus-3B** (inherits Llama 3.2 derivative terms), **Pocket TTS** (MIT code / `CC-BY-4.0` HF-gated weights).

---

## 4B. 5-Device Hardware Fleet & Companion STT/ASR Summary (December 2026)

`catalog/models.json` (Schema 2.0) and the Hub's 5-Gate Advisor (`/api/advisor/evaluate`, `/api/advisor/topology`) enforce **usable app memory ceilings** (not sticker RAM) across all five target devices:

| Fleet Device | Usable Working Budget | Hard Hardware / Runtime Traps | Top Commercial-Safe TTS | Top Commercial-Safe STT |
| :--- | :--- | :--- | :--- | :--- |
| **Mac (Apple M5 Max)** | 75% of 36 / 48 / 64 / 128 GB unified | Only single-node host for BF16 24B–31B Audio-LLMs & 4-bit `ZONOS3-Small` (128 GB tier) | `qwen3-tts-12hz-1.7b`, `ming-3.0-tts-tiny`, `zonos3-small-4bit` (128 GB) | `cohere-transcribe-2.0`, `granite-speech-5.0-2b`, `voxtral-small-24b`, `vibevoice-asr-4bit` |
| **Laptop (RTX 5090 Mobile)** | **≤20–21 GB** of 24 GB GDDR7 (896 GB/s) | **NOT** desktop 32 GB (1,792 GB/s)! `sm_120` lacks `sm_100` TMEM so **upstream FlashAttention-4 fails** — use FA2-Triton / FlashInfer (`TORCH_CUDA_ARCH_LIST="12.0"`). Quantize `MOSS-TTS` → Q8_0, `VibeVoice-ASR` → 4-bit. | `qwen3-tts-12hz-1.7b`, `voxcpm2-2b`, `ming-3.0-tts-tiny`, `moss-tts-8b-q8` | `cohere-transcribe-2.0`, `granite-speech-5.0-2b`, `voxtral-mini-4b-realtime`, `vibevoice-asr-4bit` |
| **iPad Pro (Apple M5)** | ~8–9 GB (12 GB) / ~11–12 GB (16 GB) | Requires `com.apple.developer.kernel.increased-memory-limit` + `MLX.Memory.cacheLimit` + `os_proc_available_memory()`. Lock screen invalidates Metal contexts; use canonical `Neywa-Labs/mlx-audio-swift`. | `kokoro-82m-mlx` (+ CPU fallback), `gradium-phonon-31m-en`, `pocket-tts-100m`, `qwen3-tts-12hz-0.6b` | `parakeet-tdt-0.6b-v3` (`FluidAudio` ANE >100× RTFx), `qwen3-asr-1.7b`, `cohere-transcribe-2-nano` |
| **Samsung Galaxy S25 Ultra** | ~4–8 GB (12 GB) / ~6–12 GB (16 GB) | Snapdragon 8 Elite `QNN HTP` Hexagon NPU requires **static fixed input shapes** (5s/10s `.bin` + upstream VAD). | `kokoro-82m-onnx-int8` (LiteRT+QNN), `gradium-phonon-31m-en`, `pocket-tts-100m` | `parakeet-tdt-0.6b-v3`, `qwen3-asr-1.7b` (verified ~0.45 RTF / 3.19 GB), `moonshine-v2-small`, `sensevoice-small-int8` (QNN HTP) |
| **iPhone 12 (Regular, 4 GB)** | **~1.5–1.8 GB Jetsam ceiling** (prefer ≤500 MB) | Strict `SIGKILL -9` Jetsam cap. **No Audio-LLMs >100M**, no Whisper `medium`/`large-v3-turbo`. Keep CPU (`sherpa-onnx`/`xn-ptts`) or CoreML/ANE for lock-screen reliability. | `gradium-phonon-31m-en`, `pocket-tts-100m`, `soprano-1.1-80m`, `kokoro-82m-onnx-int8` | `moonshine-v2-small`, `streaming-zipformer-int8`, `whisper-base-coreml` |

---

## 5. Latency Profiles & Dual-Budget Streaming Architecture

Raw model speed alone does not guarantee low system-voice latency. Neural TTS requires **dual-budget streaming chunking** + **audio seam post-processing** (raised-cosine crossfade + `tanh` soft-clipping) so the first clause begins playing immediately while subsequent clauses synthesize asynchronously:

| Profile ID | Target Use Case | `first_chunk_chars` | `max_chunk_chars` | `leading_silence_ms` | `trailing_silence_ms` | `target_ttfa_ms` | Recommended Models |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ultra-low`** | Screen readers (VoiceOver, Narrator, TalkBack), UI notifications, slow CPUs | 48 | 160 | 8 ms | 20 ms | **120 ms** | `paradee-8m-int8`, `piper-vits-en-medium`, `kittentts-nano-int8`, `kokoro-82m-onnx-int8`, `supertonic-3-onnx` |
| **`balanced`** | Daily system-wide OS voice, web reading, assistant replies | 90 | 240 | 15 ms | 45 ms | **220 ms** | `kokoro-82m-mlx`, `kokoro-82m-onnx`, `pocket-tts-100m`, `neutts-air-q4`, `zipvoice-distill-123m` |
| **`studio`** | Long-form articles, audiobooks, expressive narration, dialogue | 180 | 420 | 30 ms | 90 ms | **500 ms** | `qwen3-tts-12hz-0.6b`, `qwen3-tts-12hz-1.7b`, `ming-3.0-tts-tiny`, `voxcpm2-2b`, `moss-tts-8b-q8`, `vibevoice-1.5b` |

### Why Dual-Budget Chunking Works
1. **First-clause fast path (`first_chunk_chars`):** Breaks at the earliest natural punctuation (`,`, `;`, `:`, `.`, `?`, `!`, or whitespace fallback) once past ~48–90 chars so `AVSpeechSynthesizer` / SAPI5 / Android `SynthesisCallback` receives audio in **< 120–220 ms** instead of waiting for a 400-character paragraph.
2. **Steady-state prosody budget (`max_chunk_chars`):** Once audio is actively playing from the ring buffer, subsequent chunks expand to 160–420 chars so full-sentence intonation curves remain natural.
3. **Seam hygiene:** Trimming model edge silence down to `leading_silence_ms`/`trailing_silence_ms` and applying an 8–18 ms raised-cosine fade eliminates inter-chunk pauses and click artifacts.

---

## 6. Platform-to-Model Deployment Matrix (macOS, Windows, Android, iPadOS)

| OS Target | Native System Integration | Default Daily Model (`balanced`) | Ultra-Fast / Older Device Model (`ultra-low`) | Studio / Pro Upgrade (`studio`) | Preferred Local Runtimes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **macOS** (Apple Silicon) | `AVSpeechSynthesisProviderAudioUnit` (`KokoroVoice.app`) + Companion Hub | **`kokoro-82m-mlx`** (`heart_natural` = 0.72 `af_heart` + 0.28 `af_bella`; <200 ms TTFA, RTF ~0.04) | **`gradium-phonon-31m-en`** or **`paradee-8m-int8`** (Intel Mac / battery saver) | **`qwen3-tts-12hz-1.7b`** / **`ming-3.0-tts-tiny`** / **`zonos3-small-4bit`** (128 GB M5 Max) | MLX Metal (`mlx-audio`), CoreML, ONNX CPU |
| **Windows** (x86_64 / ARM64) | SAPI 5 / OneCore `ISpTTSEngine` COM Bridge + Click-to-Switch Hub | **`kokoro-82m-onnx-int8`** (default CPU) or **`kokoro-82m-onnx`** (fast 8+ core CPU / DirectML) | **`gradium-phonon-31m-en`** or **`paradee-8m-int8`** (older dual/quad-core laptops) | **`qwen3-tts-12hz-1.7b`** / **`voxcpm2-2b`** / **`moss-tts-8b-q8`** (RTX 5090 Mobile 24 GB) | `vLLM-Omni`, ONNX Runtime CPU, DirectML, Sherpa-ONNX |
| **Android** (ARM64) | `android.speech.tts.TextToSpeechService` + Jetpack Compose Switcher | **`kokoro-82m-onnx-int8`** (S25 Ultra <0.5 RTF via Sherpa-ONNX / LiteRT+QNN) | **`gradium-phonon-31m-en`** or **`kittentts-nano-int8`** (24 MB) for budget phones | **`pocket-tts-100m`** or LAN Hub offload to desktop `qwen3-tts-12hz-1.7b` | Sherpa-ONNX, LiteRT+QNN, ONNX Runtime Mobile |
| **iPadOS / iOS** (16+ / M5 & A14) | `AVSpeechSynthesisProviderAudioUnit` + App Group SwiftUI Switcher | **`kokoro-82m-mlx`** (M1–M5 iPad Pro foreground) or **`gradium-phonon-31m-en`** / **`kokoro-82m-onnx-int8`** (4 GB iPhone 12 & lock screen) | **`gradium-phonon-31m-en`** / **`paradee-8m-int8`** (Jetsam-safe <=500 MB) | **`qwen3-tts-12hz-0.6b`** (12/16 GB iPad Pro M5 w/ `increased-memory-limit`) or LAN Hub offload | `Neywa-Labs/mlx-audio-swift`, CoreML / ANE, Sherpa-ONNX, `xn-ptts` |

> **iPadOS / Mobile Extension Memory Warning:** iPadOS `AVSpeechSynthesisProviderAudioUnit` extensions operate under strict OS memory limits (~150–400 MB depending on device RAM). Always default older A-series iPads to `paradee-8m-int8` (64 MB RAM) or `kokoro-82m-onnx-int8` (320 MB RAM), reserving FP16/BF16 MLX models for M-series iPads with 8–16 GB RAM.

---

## 7. Quick Decision Flowchart for Users

1. **Need <100 MB RAM or running on a slow/old CPU?** → Select **`paradee-8m-int8`** (fastest English), **`kittentts-nano-int8`** (8 English voices), or **`piper-vits-en-medium`** (35+ languages) with **`ultra-low`** profile.
2. **Need crisp 44.1 kHz multilingual speech on CPU?** → Select **`supertonic-3-onnx`** (5 steps) with **`ultra-low`** or **`balanced`** profile.
3. **Want the best daily system voice with natural prosody?** → Select **`kokoro-82m-mlx`** (macOS / M-series iPadOS) or **`kokoro-82m-onnx-int8` / `kokoro-82m-onnx`** (Windows / Android) with **`balanced`** profile.
4. **Need local CPU zero-shot voice cloning without a GPU?** → Select **`pocket-tts-100m`** (MIT code / CC-BY-4.0 gated weights, 200 ms streaming TTFA) or **`neutts-air-q4`** (Apache-2.0, GGUF Q4) or **`zipvoice-distill-123m`** (LibriTTS CC-BY-4.0 weights only).
5. **Have Apple Silicon (M5 Max / 16 GB+ iPad Pro M5) or RTX 5090 Mobile (24 GB) and want studio emotion/cloning?** → Select **`qwen3-tts-12hz-0.6b` / `1.7b`** (Apache-2.0 multilingual) or **`ming-3.0-tts-tiny`** (MIT MoE) or **`voxcpm2-2b`** (48 kHz Apache-2.0) with **`studio`** profile (do not use retired `chatterbox-turbo-350m`).
