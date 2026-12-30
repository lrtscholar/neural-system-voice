# Neural System Voice — Windows (SAPI 5, OneCore & RTX 5090 Mobile Hub)

Run **Kokoro-82M** and ultra-fast CPU neural TTS models (Gradium Phonon 31M, Soprano-1.1-80M, Piper VITS, KittenTTS, Supertonic 3, Paradee-8M) as a **native default Windows system voice** across **Windows Narrator, Microsoft Edge Read Aloud, Word/Office, PowerShell `System.Speech`, NVDA, JAWS, and all SAPI 5 apps** — or run your Windows laptop with an **NVIDIA RTX 5090 Mobile (24 GB GDDR7)** as a **Pattern A LAN Studio Hub** for mobile thin clients.

## Architecture

```
Windows Narrator / Edge / Office / NVDA / System.Speech
                 │  (COM: ISpTTSEngine / ISpObjectWithToken)
                 ▼
  NeuralSystemVoice.Sapi5.comhost.dll (.NET 8 Native COM Host)
     • Dual-budget streaming chunker (48 / 90 / 180 char first clause)
     • Raised-cosine seam fades + tanh soft-clipper
     • Instant SPVACTIONS.Abort interruption
     • Reads %LOCALAPPDATA%\NeuralSystemVoice\config.json live
                 │  (Localhost PCM stream, <5 ms overhead)
                 ▼
   Neural System Voice Local Hub (http://127.0.0.1:8765 or 0.0.0.0:8765 LAN)
     • Click-to-Switch Model Picker (ONNX Runtime CPU / DirectML / CUDA Studio)
     • 5-Gate Hardware & Topology Advisor (Dec 2026 Fleet Budgets)
     • Latency Profile Pills: Ultra-Low | Balanced | Studio
     • Multi-Voice Embedding Blender (e.g. 0.72 af_heart + 0.28 af_bella)
```

## Prerequisites

- **Windows 10 (1903+) or Windows 11** (x64 or ARM64)
- **.NET 8 SDK**: `winget install Microsoft.DotNet.SDK.8`
- **Python 3.10+** (and optionally [`uv`](https://docs.astral.sh/uv/)): `winget install Python.Python.3.12`
- **Optional (RTX 5090 Mobile / Blackwell CUDA Studio workloads)**: CUDA Toolkit **12.8+** (or 12.9+ / PyTorch nightly with `cu128` wheels) and `TORCH_CUDA_ARCH_LIST="12.0"`

## Quick Install

Open PowerShell in this directory (`platforms\windows`):

```powershell
# Per-user install (no admin required for HKCU SAPI 5 + Hub)
.\install-windows.ps1 -Model "kokoro-82m-onnx-int8" -Profile "balanced"

# System-wide install (recommended for Windows Narrator & OneCore apps; run as Administrator)
.\install-windows.ps1 -MachineWide -Model "kokoro-82m-onnx-int8" -Profile "ultra-low"

# Pattern A LAN Hub + RTX 5090 Mobile (sm_120) environment setup
.\install-windows.ps1 -LanHub -BlackwellMobile -Model "kokoro-82m-onnx-int8" -Profile "balanced"
```

## Click-to-Switch Models & Latency Profiles

1. **Web UI**: Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and click any model card or latency profile pill (`Ultra-Low` / `Balanced` / `Studio`). The SAPI 5 COM engine reads `%LOCALAPPDATA%\NeuralSystemVoice\config.json` on every utterance — **no Windows restart required**.
2. **CLI**:
   ```powershell
   python .\sapi5_bridge\windows_bridge.py select --model piper-vits-en-medium --profile ultra-low
   python .\sapi5_bridge\windows_bridge.py select --model kokoro-82m-onnx-int8 --profile balanced --voice af_heart --secondary-voice af_bella --blend 0.72
   python .\sapi5_bridge\windows_bridge.py status
   ```
3. **Catalog Fleet Filter (RTX 5090 Mobile)**:
   ```powershell
   python ..\..\scripts\download_catalog_models.py --list --device laptop-rtx5090-mobile --commercial-only --safe-only
   ```

## NVIDIA RTX 5090 Mobile (24 GB GDDR7, `GB203`, `sm_120`) — December 2026 Constraints

> **Do not confuse the RTX 5090 Mobile with the desktop RTX 5090.** The desktop card ships with 32 GB GDDR7 at 1,792 GB/s (`GB202`), whereas the **RTX 5090 Mobile (`GB203`, `sm_120`)** has **24 GB GDDR7** at **896 GB/s** (95–175 W TGP). Always size models to the mobile card's actual ceiling.

### 1. Safe VRAM Budget (20–21 GB Ceiling)
- Reserve **2–4 GB** for Windows DWM/display compositor, KV cache, neural vocoder buffers, and CUDA graphs.
- Treat **20 GB (`20,480 MB`)** as the safe working ceiling and **21 GB (`21,504 MB`)** as the hard upper bound (enforced automatically by the Hub's 5-Gate Advisor for `laptop-rtx5090-mobile`).

### 2. Blackwell `sm_120` Attention & CUDA Kernel Trap
- Consumer/mobile Blackwell (`sm_120`) **lacks** datacenter Blackwell (`sm_100`) TMEM / `tcgen05` instructions, so **upstream FlashAttention-4 fails natively on `sm_120`**.
- Use **FlashAttention-2 via Triton**, **FlashInfer**, or source-built **vLLM / vLLM-Omni / SGLang-Omni** with **CUDA 12.8+** and:
  ```powershell
  $env:TORCH_CUDA_ARCH_LIST = "12.0"
  ```
- Passing `-BlackwellMobile` to `.\install-windows.ps1` sets `TORCH_CUDA_ARCH_LIST="12.0"` for the session (and detects RTX 5090 Laptop GPUs automatically via `nvidia-smi` when present).

### 3. Required Quantization & Model Picks on 24 GB Mobile VRAM
Keep daily OS SAPI 5 speech on ultra-low-latency CPU/ONNX (`kokoro-82m-onnx-int8` or `gradium-phonon-31m-en`) while hosting frontier Studio TTS / STT on the GPU:

| Role | Model (Catalog / Guide) | Required Precision on 24 GB Mobile | Working VRAM | License |
| :--- | :--- | :--- | :---: | :--- |
| **Daily SAPI 5 System Voice** | `kokoro-82m-onnx-int8` / `gradium-phonon-31m-en` | INT8 ONNX (CPU — leaves 100% VRAM free) | 0 GB VRAM (~140–500 MB RAM) | Apache-2.0 |
| **Frontier Streaming TTS** | `qwen3-tts-12hz-1.7b` | BF16 (~33–50 ms TTFA) | ~14 GB | Apache-2.0 |
| **Top Permissive MoE TTS** | `ming-3.0-tts-tiny` (7.9B / 1.3B act) | BF16 (tight — close other GPU apps) | ~19.5 GB | MIT |
| **48 kHz Studio TTS** | `voxcpm2-2b` | BF16 | ~8.7 GB | Apache-2.0 |
| **Multi-Speaker Dialogue TTS** | **`moss-tts-8b-q8`** (`MOSS-TTS` / TTSD v1.5) | **Use `Q8_0` (NOT BF16!)** | ~13–14.3 GB | Apache-2.0 |
| **Frontier ASR / Biasing** | `cohere-transcribe-2.0` / `granite-speech-5.0-2b` | BF16 | ~6 GB | Apache-2.0 |
| **60-Min Diarized ASR** | **`vibevoice-asr-4bit`** (`VibeVoice-ASR` 9B) | **Use 4-bit (NOT BF16!)** | ~6–12 GB | MIT |
| **High-Accuracy ASR** | **`MiMo-V2.5-ASR`** *(external vLLM/SGLang)* | **Use `FP8` (NOT BF16!)** | ~18 GB | Check weights |

> **Do not load BF16 24B–31B Omni/Audio-LLMs** (e.g., `voxtral-small-24b`, `qwen3-omni-30b-a3b`, or `zonos3-small-4bit` at ~45–49 GB) on the 24 GB RTX 5090 Mobile — host those on a 64–128 GB Apple M5 Max instead.

### 4. Pattern A LAN Hub Mode (Serving Mobile Thin Clients)
In **Pattern A (Local-Hub + Thin-Client)**, the Windows RTX 5090 Mobile laptop runs the OpenAI-compatible Hub on your private LAN while **iPhone 12 (4 GB)**, **iPad Pro M5**, and **Galaxy S25 Ultra** stay thin clients with lightweight on-device fallback (`gradium-phonon-31m-en` / `kokoro-82m-onnx-int8`):

```powershell
# Bind Hub to LAN (0.0.0.0:8765) while keeping local SAPI 5 pointed at 127.0.0.1:8765
.\install-windows.ps1 -LanHub -BlackwellMobile -SkipBuild -SkipVoiceTest
```

Or start the Hub directly on LAN:
```powershell
cd ..\..\hub
$env:TORCH_CUDA_ARCH_LIST = "12.0"
uv run neural-voice-hub --host 0.0.0.0 --port 8765
```

- **Windows Firewall**: Allow inbound TCP port `8765` on your **Private** network profile only (never expose an unauthenticated Hub to Public Wi-Fi or the open internet).
- **Thin-client endpoint**: Point mobile clients at `http://<laptop-lan-ip>:8765/v1/audio/speech` (OpenAI-compatible WAV/PCM streaming), inspect fleet budgets via `GET /api/fleet`, and request Pattern A/B/C blueprints via `POST /api/advisor/topology`.

## Setting as Default Windows System Voice

`install-windows.ps1` automatically writes `HKCU\SOFTWARE\Microsoft\Speech\Voices\DefaultTokenId` to `NeuralSystemVoice_HeartNatural`. You can also verify or switch voices in:

- **Classic Speech Properties**: Press `Win+R` → `control /name Microsoft.TextToSpeech` → select **Neural System Voice - Heart Natural**.
- **Windows 11 Settings (Narrator / OneCore)**: *Settings → Accessibility → Narrator → Voice* (requires `-MachineWide` install so `HKLM\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens` is populated).

## Troubleshooting

- **Voice doesn't appear in 32-bit apps**: Build with `-p:Platform=x86` and register with `%WINDIR%\SysWOW64\regsvr32.exe`, plus write tokens under `SOFTWARE\WOW6432Node\Microsoft\Speech\Voices\Tokens`.
- **Silent output**: Verify the local Hub is running (`python .\sapi5_bridge\windows_bridge.py status`) and that the selected model's weights are downloaded (`python ..\..\scripts\download_catalog_models.py --model kokoro-82m-onnx-int8`).
- **CUDA `sm_120` / FlashAttention error on RTX 5090 Mobile**: Confirm CUDA **12.8+**, set `$env:TORCH_CUDA_ARCH_LIST="12.0"`, and switch attention backend from FlashAttention-4 to **FA2-Triton** or **FlashInfer**.
- **Uninstall**: Run `.\uninstall-windows.ps1` (add `-MachineWide` if installed system-wide).
