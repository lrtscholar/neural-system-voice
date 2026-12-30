# Neural System Voice Hub (`hub/`)

Cross-platform (macOS, Windows, Linux) **Click-to-Switch Neural TTS Hub & CPU Inference Engine**.

## Features

- **Click-to-Switch Models & Per-Model Settings Across Resource Tiers**: Reads `../catalog/models.json` (**26 TTS + 18 STT models**) and lets you switch in one click between models while each TTS & STT model remembers its own curated presets and tunable parameters.
- **Accuracy-First TTS Normalization & Pronunciation Lexicon**: Toggle technical unit, currency, version, acronym, URL, and `snake_case`/`camelCase` expansion plus editable whole-word `term → spoken` overrides with live preview.
- **Open-Source Whisper / Accurate STT Studio**: Built-in `faster-whisper` backend (`whisper-large-v3-turbo`, `whisper-small`, `whisper-base-coreml`) with per-model presets (*Fast Live Dictation*, *Max Accuracy Beam 5 + VAD*, *Noisy Room*, *Word-Level Subtitles*, *Technical Jargon*), OpenAI-compatible `POST /v1/audio/transcriptions` (`json` / `verbose_json` / `text` / `srt` / `vtt`), and closed-loop **TTS → Whisper WER/CER Accuracy Verifier** (`POST /api/accuracy/verify`).
- **Click-to-Switch Latency Profiles**: Instant toggle between `ultra-low`, `balanced`, and `studio` dual-budget streaming chunking & edge silence caps.
- **Studio Voice Blender**: Blend two voices with a live weight slider (e.g. `af_heart*0.72+af_bella*0.28`), tune speaking rate, and override silence/chunking thresholds.
- **Live CPU Latency & Quality Benchmarks**: Measure real TTFA (ms), total synth time, audio duration, RTF, and peak amplitude with visual bar charts and immediate browser audio playback.
- **OpenAI-Compatible Local API**: Drop-in `POST /v1/audio/speech` (WAV / PCM16 + chunked streaming) plus `/api/models`, `/api/profiles`, `/api/select`, `/api/benchmark`, and `/api/install-default` for Windows SAPI5, macOS companion tools, Android/iPadOS LAN clients, and Linux `speech-dispatcher`.

## Quick Start

```bash
cd hub
uv sync --extra dev
uv run neural-voice-hub --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in your browser.

### Enable Real Kokoro-82M ONNX CPU Synthesis

```bash
cd hub
uv sync --extra kokoro --extra whisper --extra dev
uv run neural-voice-hub
```

Then click **Download Weights / Set Default** in the UI (or `POST /api/install-default` with `{"download_weights": true}`) to cache `kokoro-v1.0.int8.onnx` (~92 MB) + `voices-v1.0.bin` in `~/.cache/neural-system-voice/models/kokoro/`.

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Responsive Click-to-Switch Web UI |
| `/api/health` | `GET` | Host CPU/OS telemetry & active engine status |
| `/api/models` | `GET` | Catalog TTS models enriched with local ONNX readiness |
| `/api/stt-models` | `GET` | Curated Schema 2.0 STT / ASR models (incl. Whisper Large-v3-Turbo / Small / Base) |
| `/api/models/{id}/settings` | `GET/POST` | Per-model tunable settings schemas, curated presets, and independent saved overrides |
| `/api/pronunciation` | `GET/POST` | Custom whole-word pronunciation lexicon (`term → spoken`) |
| `/api/pronunciation/preview` | `POST` | Live comparison of raw vs. accuracy-normalized speech text |
| `/api/stt/state` & `/api/stt/select` | `GET/POST` | Active Whisper / STT model, preset, and decoding/VAD settings |
| `/api/accuracy/verify` | `POST` | Closed-loop TTS → Whisper round-trip WER/CER accuracy verifier |
| `/v1/audio/transcriptions` | `POST` | OpenAI-compatible STT transcription (`json`, `verbose_json`, `text`, `srt`, `vtt`) |
| `/api/fleet` | `GET` | 5-device hardware fleet memory ceilings & runtime guardrails |
| `/api/advisor/evaluate` | `POST` | 5-Gate TTS/STT model evaluator for a target device & memory tier |
| `/api/advisor/topology` | `POST` | Pattern A / B / C multi-device fleet topology planner |
| `/api/profiles` | `GET` | Latency profiles (`ultra-low`, `balanced`, `studio`) |
| `/api/state` | `GET` | Current active model, profile, voice blend, and chunk budget |
| `/api/select` | `POST` | Switch model, latency profile, voice blend, speed, or DSP overrides |
| `/api/benchmark` | `POST` | Run live CPU TTFA & RTF benchmark across 1+ models/profiles |
| `/api/install-default` | `POST` | Persist default model, optionally download weights, return OS setup steps |
| `/v1/audio/speech` | `POST` | OpenAI-compatible TTS synthesis (`wav` / `pcm`, streaming supported) |
| `/v1/models` | `GET` | OpenAI-compatible model list |

## Running Tests

```bash
cd hub
uv run --extra dev pytest -v
```
