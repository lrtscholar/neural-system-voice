# Neural System Voice — Windows (SAPI 5 & OneCore)

Run **Kokoro-82M** and ultra-fast CPU neural TTS models (Piper VITS, KittenTTS, Supertonic, Paradee-8M) as a **native default Windows system voice** across **Windows Narrator, Microsoft Edge Read Aloud, Word/Office, PowerShell `System.Speech`, NVDA, JAWS, and all SAPI 5 apps**.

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
   Neural System Voice Local Hub (http://127.0.0.1:8765)
     • Click-to-Switch Model Picker (ONNX Runtime CPU / DirectML)
     • Latency Profile Pills: Ultra-Low | Balanced | Studio
     • Multi-Voice Embedding Blender (e.g. 0.72 af_heart + 0.28 af_bella)
```

## Prerequisites

- **Windows 10 (1903+) or Windows 11** (x64 or ARM64)
- **.NET 8 SDK**: `winget install Microsoft.DotNet.SDK.8`
- **Python 3.10+** (and optionally [`uv`](https://docs.astral.sh/uv/)): `winget install Python.Python.3.12`

## Quick Install

Open PowerShell in this directory (`platforms\windows`):

```powershell
# Per-user install (no admin required for HKCU SAPI 5 + Hub)
.\install-windows.ps1 -Model "kokoro-82m-onnx-int8" -Profile "balanced"

# System-wide install (recommended for Windows Narrator & OneCore apps; run as Administrator)
.\install-windows.ps1 -MachineWide -Model "kokoro-82m-onnx-int8" -Profile "ultra-low"
```

## Click-to-Switch Models & Latency Profiles

1. **Web UI**: Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and click any model card or latency profile pill (`Ultra-Low` / `Balanced` / `Studio`). The SAPI 5 COM engine reads `%LOCALAPPDATA%\NeuralSystemVoice\config.json` on every utterance — **no Windows restart required**.
2. **CLI**:
   ```powershell
   python .\sapi5_bridge\windows_bridge.py select --model piper-vits-en-medium --profile ultra-low
   python .\sapi5_bridge\windows_bridge.py select --model kokoro-82m-onnx-int8 --profile balanced --voice af_heart --secondary-voice af_bella --blend 0.72
   python .\sapi5_bridge\windows_bridge.py status
   ```

## Setting as Default Windows System Voice

`install-windows.ps1` automatically writes `HKCU\SOFTWARE\Microsoft\Speech\Voices\DefaultTokenId` to `NeuralSystemVoice_HeartNatural`. You can also verify or switch voices in:

- **Classic Speech Properties**: Press `Win+R` → `control /name Microsoft.TextToSpeech` → select **Neural System Voice - Heart Natural**.
- **Windows 11 Settings (Narrator / OneCore)**: *Settings → Accessibility → Narrator → Voice* (requires `-MachineWide` install so `HKLM\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens` is populated).

## Troubleshooting

- **Voice doesn't appear in 32-bit apps**: Build with `-p:Platform=x86` and register with `%WINDIR%\SysWOW64\regsvr32.exe`, plus write tokens under `SOFTWARE\WOW6432Node\Microsoft\Speech\Voices\Tokens`.
- **Silent output**: Verify the local Hub is running (`python .\sapi5_bridge\windows_bridge.py status`) and that the selected model's weights are downloaded (`python ..\..\scripts\download_catalog_models.py --model kokoro-82m-onnx-int8`).
- **Uninstall**: Run `.\uninstall-windows.ps1` (add `-MachineWide` if installed system-wide).
