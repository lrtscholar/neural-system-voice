<#
.SYNOPSIS
    Cleanly removes Neural System Voice SAPI 5 / OneCore Registry tokens and COM registration.
#>

[CmdletBinding()]
param(
    [switch]$MachineWide
)

$ErrorActionPreference = "Continue"
$clsid = "{8E4B2F91-6C3D-4A1E-9B7F-3D5C1A8E2F04}"
$tokens = @(
    "NeuralSystemVoice_HeartNatural",
    "NeuralSystemVoice_MichaelNatural",
    "NeuralSystemVoice_EmmaUK",
    "NeuralSystemVoice_GeorgeUK"
)

$hives = if ($MachineWide) { @("HKLM:", "HKCU:") } else { @("HKCU:") }

foreach ($hive in $hives) {
    foreach ($root in @("SOFTWARE\Microsoft\Speech\Voices\Tokens", "SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens")) {
        foreach ($tok in $tokens) {
            $path = "$hive\$root\$tok"
            if (Test-Path $path) {
                Remove-Item -Path $path -Recurse -Force
                Write-Host "Removed $path"
            }
        }
    }
    $clsidPath = "$hive\Software\Classes\CLSID\$clsid"
    if (Test-Path $clsidPath) {
        Remove-Item -Path $clsidPath -Recurse -Force
        Write-Host "Removed COM registration $clsidPath"
    }
}

# Reset DefaultTokenId if it points to NeuralSystemVoice
$defaultKey = "HKCU:\SOFTWARE\Microsoft\Speech\Voices"
if (Test-Path $defaultKey) {
    $current = (Get-ItemProperty -Path $defaultKey -Name "DefaultTokenId" -ErrorAction SilentlyContinue).DefaultTokenId
    if ($current -like "*NeuralSystemVoice_*") {
        Remove-ItemProperty -Path $defaultKey -Name "DefaultTokenId" -ErrorAction SilentlyContinue
        Write-Host "Cleared HKCU DefaultTokenId (Windows will revert to built-in default voice)."
    }
}

Write-Host "Neural System Voice uninstalled from Windows SAPI 5 / OneCore." -ForegroundColor Green
