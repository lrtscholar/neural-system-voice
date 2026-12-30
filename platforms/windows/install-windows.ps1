<#
.SYNOPSIS
    Installs and registers Neural System Voice as the default Windows SAPI 5 / OneCore TTS voice.

.DESCRIPTION
    1. Checks prerequisites (.NET 8 SDK for native COM SAPI5 engine, Python 3.10+ / uv for local Hub).
    2. Builds NeuralSystemVoice.Sapi5 (.NET 8 COM host) and registers its COM server via regsvr32.
    3. Writes SAPI 5 and Speech_OneCore voice tokens into Windows Registry and sets
       "Neural System Voice - Heart Natural" as the default Windows System Voice.
    4. Configures %LOCALAPPDATA%\NeuralSystemVoice\config.json with the chosen model & latency profile.
    5. Launches the Click-to-Switch Hub (http://127.0.0.1:8765) and runs a live System.Speech smoke test.

.EXAMPLE
    .\install-windows.ps1 -Model "kokoro-82m-onnx-int8" -Profile "balanced"
.EXAMPLE
    .\install-windows.ps1 -MachineWide -SkipLaunch
.EXAMPLE
    .\install-windows.ps1 -LanHub -BlackwellMobile -Model "kokoro-82m-onnx-int8" -Profile "balanced"
#>

[CmdletBinding()]
param(
    [string]$Model = "kokoro-82m-onnx-int8",
    [ValidateSet("ultra-low", "balanced", "studio")]
    [string]$Profile = "balanced",
    [string]$HubUrl = "http://127.0.0.1:8765",
    [ValidateRange(1, 65535)]
    [int]$Port = 8765,
    [switch]$LanHub,
    [switch]$BlackwellMobile,
    [switch]$MachineWide,
    [switch]$SkipBuild,
    [switch]$SkipLaunch,
    [switch]$SkipVoiceTest
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Message) {
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Test-Administrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$BridgeDir = Join-Path $ScriptDir "sapi5_bridge"
$CsProj = Join-Path $BridgeDir "NeuralSystemVoice.Sapi5\NeuralSystemVoice.Sapi5.csproj"
$BridgePy = Join-Path $BridgeDir "windows_bridge.py"
$HubDir = Join-Path $RepoRoot "hub"

if (-not $PSBoundParameters.ContainsKey("HubUrl") -and $Port -ne 8765) {
    $HubUrl = "http://127.0.0.1:$Port"
} elseif ($PSBoundParameters.ContainsKey("HubUrl")) {
    try {
        $parsedHubUri = [uri]$HubUrl
        if ($parsedHubUri.Port -gt 0) {
            if (-not $PSBoundParameters.ContainsKey("Port")) {
                $Port = $parsedHubUri.Port
            } elseif ($parsedHubUri.Port -ne $Port) {
                Write-Warning "HubUrl port ($($parsedHubUri.Port)) differs from -Port ($Port); SAPI 5 config will target $HubUrl while local Hub binds to port $Port."
            }
        }
    } catch {
        Write-Warning "Could not parse -HubUrl '$HubUrl' as a URI; using -Port $Port."
    }
}
$HubBindHost = if ($LanHub) { "0.0.0.0" } else { "127.0.0.1" }

Write-Host "Neural System Voice — Windows SAPI 5 / OneCore Installer" -ForegroundColor Green
Write-Host "Repo Root : $RepoRoot"
Write-Host "Model     : $Model"
Write-Host "Profile   : $Profile"
Write-Host "Hub Bind  : ${HubBindHost}:${Port} (Local URL: $HubUrl)"

# 1. Prerequisites check
Write-Step "Checking prerequisites"
$dotnetCmd = Get-Command dotnet -ErrorAction SilentlyContinue
$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonCmd) { $pythonCmd = Get-Command python3 -ErrorAction SilentlyContinue }
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue

# Optional Blackwell RTX 5090 Mobile (GB203, sm_120, 24 GB GDDR7) detection & env setup
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
$detectedRtx5090Mobile = $false
if ($nvidiaSmi) {
    try {
        $gpuInfo = & $nvidiaSmi.Source --query-gpu=name,memory.total --format=csv,noheader 2>$null
        foreach ($line in @($gpuInfo)) {
            if ($line -match "RTX 5090" -and ($line -match "Laptop" -or $line -match "Mobile" -or $line -match "2[34]\d{3}")) {
                $detectedRtx5090Mobile = $true
            }
        }
    } catch {
        # Ignore nvidia-smi query failures on non-CUDA systems
    }
}

if ($BlackwellMobile -or $detectedRtx5090Mobile) {
    $env:TORCH_CUDA_ARCH_LIST = "12.0"
    Write-Host "RTX 5090 Mobile (GB203 / sm_120 / 24 GB GDDR7) mode enabled:" -ForegroundColor Yellow
    Write-Host "  - Set TORCH_CUDA_ARCH_LIST=12.0 (requires CUDA 12.8+ for native Blackwell kernels)"
    Write-Host "  - Safe VRAM ceiling: <= 20-21 GB (do not use 32 GB desktop RTX 5090 configs)"
    Write-Host "  - Attention backend: use FA2-Triton / FlashInfer (upstream FlashAttention-4 fails on sm_120)"
    Write-Host "  - Quantize heavy models: MOSS-TTS -> Q8_0, VibeVoice-ASR -> 4-bit, MiMo-V2.5-ASR -> FP8"
    if ($SkipLaunch) {
        Write-Host "  - Note: TORCH_CUDA_ARCH_LIST=12.0 is set for this process only; set `$env:TORCH_CUDA_ARCH_LIST='12.0' before launching the Hub manually."
    }
}

if (-not $SkipBuild -and -not $dotnetCmd) {
    throw ".NET 8 SDK not found. Install it via: winget install Microsoft.DotNet.SDK.8 (or re-run with -SkipBuild)."
}
if (-not $pythonCmd) {
    throw "Python 3.10+ not found. Install it via: winget install Python.Python.3.12"
}

$isAdmin = Test-Administrator
if ($MachineWide -and -not $isAdmin) {
    throw "-MachineWide requires an elevated Administrator PowerShell prompt."
}

$scope = if ($MachineWide) { "machine" } else { "user" }
$arch = if ([Environment]::Is64BitOperatingSystem) {
    if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "ARM64" } else { "x64" }
} else { "x64" }

# 2. Build & register .NET 8 COM SAPI 5 engine
if (-not $SkipBuild) {
    Write-Step "Building NeuralSystemVoice.Sapi5 (.NET 8 COM Host, $arch)"
    & dotnet build $CsProj -c Release -p:Platform=$arch
    if ($LASTEXITCODE -ne 0) {
        throw "dotnet build failed with exit code $LASTEXITCODE"
    }

    $comHostDll = Join-Path $BridgeDir "NeuralSystemVoice.Sapi5\bin\$arch\Release\net8.0-windows\NeuralSystemVoice.Sapi5.comhost.dll"
    if (-not (Test-Path $comHostDll)) {
        $comHostDll = Get-ChildItem -Path (Join-Path $BridgeDir "NeuralSystemVoice.Sapi5\bin") -Recurse -Filter "NeuralSystemVoice.Sapi5.comhost.dll" | Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $comHostDll -or -not (Test-Path $comHostDll)) {
        throw "Could not locate NeuralSystemVoice.Sapi5.comhost.dll after build."
    }

    Write-Step "Registering COM SAPI 5 engine ($comHostDll)"
    if ($isAdmin) {
        & regsvr32.exe /s $comHostDll
        if ($LASTEXITCODE -ne 0) {
            throw "regsvr32.exe failed with exit code $LASTEXITCODE"
        }
    } else {
        Write-Warning "Not running as Administrator: registering per-user HKCU CLSID entry."
        $clsidKey = "HKCU:\Software\Classes\CLSID\{8E4B2F91-6C3D-4A1E-9B7F-3D5C1A8E2F04}\InprocServer32"
        New-Item -Path $clsidKey -Force | Out-Null
        Set-ItemProperty -Path $clsidKey -Name "(Default)" -Value $comHostDll
        Set-ItemProperty -Path $clsidKey -Name "ThreadingModel" -Value "Both"
    }
}

# 3. Write shared config & register SAPI 5 + OneCore voice tokens
Write-Step "Writing active model & latency profile config"
& $pythonCmd.Source $BridgePy select --model $Model --profile $Profile --hub-url $HubUrl
if ($LASTEXITCODE -ne 0) {
    throw "windows_bridge.py select failed with exit code $LASTEXITCODE"
}

Write-Step "Registering SAPI 5 and Speech_OneCore voice tokens (scope: $scope)"
$regArgs = @($BridgePy, "register", "--scope", $scope)
if (-not $MachineWide) {
    # Per-user OneCore key works in HKCU on Windows 11 22H2+
    Write-Host "Registering per-user HKCU SAPI 5 & OneCore voice tokens and setting DefaultTokenId..."
}
& $pythonCmd.Source @regArgs
if ($LASTEXITCODE -ne 0) {
    throw "windows_bridge.py register failed with exit code $LASTEXITCODE"
}

# 4. Launch local Click-to-Switch Hub (or Pattern A LAN Hub)
if (-not $SkipLaunch -and (Test-Path $HubDir)) {
    Write-Step "Starting Neural System Voice Click-to-Switch Hub (${HubBindHost}:${Port})"
    if ($LanHub) {
        Write-Warning "Pattern A LAN Hub mode: binding to 0.0.0.0:$Port. Ensure Windows Firewall only allows Private LAN networks."
    }
    if ($uvCmd) {
        Start-Process -FilePath $uvCmd.Source -ArgumentList @("run", "neural-voice-hub", "--host", $HubBindHost, "--port", "$Port") -WorkingDirectory $HubDir -WindowStyle Minimized
    } else {
        Start-Process -FilePath $pythonCmd.Source -ArgumentList @("-m", "neural_voice_hub", "--host", $HubBindHost, "--port", "$Port") -WorkingDirectory $HubDir -WindowStyle Minimized
    }
    Start-Sleep -Seconds 2
    Start-Process $HubUrl
}

# 5. Live System.Speech verification
if (-not $SkipVoiceTest) {
    Write-Step "Verifying installed SAPI 5 voices via System.Speech"
    try {
        Add-Type -AssemblyName System.Speech
        $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $installed = $synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }
        Write-Host "Installed SAPI 5 Voices:" -ForegroundColor Yellow
        $installed | ForEach-Object { Write-Host "  - $_" }

        $targetVoice = $installed | Where-Object { $_ -like "Neural System Voice*" } | Select-Object -First 1
        if ($targetVoice) {
            $synth.SelectVoice($targetVoice)
            Write-Host "Selected '$targetVoice'. Speaking verification phrase..." -ForegroundColor Green
            $synth.Speak("Neural System Voice is active on Windows.")
        } else {
            Write-Warning "Neural System Voice token not yet enumerated. Try reopening PowerShell or running as Administrator with -MachineWide."
        }
        $synth.Dispose()
    } catch {
        Write-Warning "System.Speech verification warning: $_"
    }
}

Write-Host "`nDone! Open $HubUrl anytime to click-to-switch models, voice blends, and latency profiles." -ForegroundColor Green
