#!/usr/bin/env bash
# Verifies repository hygiene before committing or pushing to GitHub:
#  1. Ensures no binary/weight files > 10 MB exist outside gitignored paths
#  2. Validates catalog/models.json schema & JSON syntax
#  3. Syntax-checks Python scripts and iPadOS Swift files (when swiftc is available)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Checking catalog/models.json syntax..."
python3 -c '
import json, pathlib
data = json.loads(pathlib.Path("catalog/models.json").read_text(encoding="utf-8"))
assert "latency_profiles" in data and "models" in data
assert len(data["models"]) >= 10
n_models = len(data["models"])
n_profiles = len(data["latency_profiles"])
print(f"OK: catalog/models.json ({n_models} models, {n_profiles} latency profiles)")
'

echo "==> Checking Python scripts compile cleanly..."
python3 -m py_compile \
  scripts/download_catalog_models.py \
  platforms/windows/sapi5_bridge/windows_bridge.py
echo "OK: Python scripts compiled cleanly."

if command -v swiftc >/dev/null 2>&1; then
  echo "==> Checking iPadOS Swift syntax with swiftc -parse..."
  swiftc -parse \
    platforms/ipados/Shared/SharedConfig.swift \
    platforms/ipados/Shared/TextNormalizer.swift \
    platforms/ipados/Shared/AudioDSP.swift \
    platforms/ipados/Extension/AudioUnitFactory.swift \
    platforms/ipados/Extension/NeuralSpeechAudioUnit.swift \
    platforms/ipados/App/NeuralSystemVoicePadApp.swift \
    platforms/ipados/App/ContentView.swift
  echo "OK: All iPadOS Swift files parsed cleanly."
fi

echo "==> Checking for large (>10 MB) files that should not be committed..."
LARGE_FILES=$(find . \
  -not -path '*/.git/*' \
  -not -path '*/.venv/*' \
  -not -path '*/.build/*' \
  -not -path '*/DerivedData/*' \
  -not -path '*/models/*' \
  -type f -size +10M 2>/dev/null || true)

if [[ -n "$LARGE_FILES" ]]; then
  echo "ERROR: Found large files (>10 MB):" >&2
  echo "$LARGE_FILES" >&2
  exit 1
fi
echo "OK: No oversized files found."
