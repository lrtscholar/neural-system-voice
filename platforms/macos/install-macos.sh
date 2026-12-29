#!/bin/bash
# One-click macOS build, install, and System Voice registration for KokoroVoice
# (Apple Silicon, macOS 15+, Xcode 16+/26+/27+ with MetalToolchain).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

APP_NAME="KokoroVoice.app"
APP_DEST="/Applications/${APP_NAME}"
DERIVED_DATA="${SCRIPT_DIR}/.build/DerivedData"
RELEASE_APP="${DERIVED_DATA}/Build/Products/Release/${APP_NAME}"
EXT_ID="com.vicnaum.kokorovoice.extension"
DEFAULT_VOICE_NAME="Kokoro Heart Natural"
DEFAULT_VOICE_ID="148837514"
MAUI_CREATOR="1835364215"

echo "==> 1/6 Checking prerequisites (Xcode, xcodegen, Apple Silicon)..."
if [[ "$(uname -m)" != "arm64" ]]; then
  echo "ERROR: Kokoro-82M Native MLX requires Apple Silicon (arm64)." >&2
  exit 1
fi
if ! command -v xcodebuild >/dev/null 2>&1; then
  echo "ERROR: Xcode command-line tools not found. Install Xcode from the App Store." >&2
  exit 1
fi
if ! command -v xcodegen >/dev/null 2>&1; then
  if [[ -x /opt/homebrew/bin/xcodegen ]]; then
    export PATH="/opt/homebrew/bin:$PATH"
  else
    echo "Installing xcodegen via Homebrew..."
    brew install xcodegen
  fi
fi

echo "==> 2/6 Ensuring Kokoro-82M model weights are present..."
if [[ ! -f "Resources/kokoro-v1_0.safetensors" || ! -f "Resources/voices.npz" ]]; then
  ./download_models.sh
else
  echo "    Found existing weights in Resources/."
fi

echo "==> 3/6 Generating Xcode project via xcodegen..."
xcodegen generate

echo "==> 4/6 Building Release app (ad-hoc signed, ENABLE_HARDENED_RUNTIME=NO)..."
# IMPORTANT: Ad-hoc local builds MUST disable Hardened Runtime (Library Validation),
# otherwise macOS dyld rejects loading the embedded ad-hoc frameworks (KokoroSwift, MLX)
# because ad-hoc binaries have no Team ID. For notarized Developer ID distribution,
# pass CODE_SIGN_IDENTITY="Developer ID Application: ..." and ENABLE_HARDENED_RUNTIME=YES.
xcodebuild \
  -project KokoroVoice.xcodeproj \
  -scheme KokoroVoice \
  -configuration Release \
  -derivedDataPath "$DERIVED_DATA" \
  -destination 'platform=macOS' \
  CODE_SIGN_IDENTITY="-" \
  CODE_SIGN_STYLE=Manual \
  CODE_SIGNING_REQUIRED=YES \
  CODE_SIGNING_ALLOWED=YES \
  DEVELOPMENT_TEAM="" \
  PROVISIONING_PROFILE_SPECIFIER="" \
  ENABLE_HARDENED_RUNTIME=NO \
  SWIFT_ENABLE_EXPLICIT_MODULES=NO \
  build

echo "==> 5/6 Installing to ${APP_DEST} and verifying ad-hoc signatures..."
# Close any existing instance before replacing the app bundle
osascript -e 'tell application "KokoroVoice" to quit' 2>/dev/null || true
sleep 1

# Unregister any DerivedData copy so PlugInKit only resolves /Applications/KokoroVoice.app
pluginkit -r "${RELEASE_APP}/Contents/PlugIns/KokoroVoiceExtension.appex" 2>/dev/null || true
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister \
  -u "$RELEASE_APP" 2>/dev/null || true

rm -rf "$APP_DEST"
ditto "$RELEASE_APP" "$APP_DEST"

# Ensure embedded frameworks, extension, and app are ad-hoc signed WITHOUT -o runtime
for fw in "${APP_DEST}/Contents/Frameworks/"*.framework; do
  codesign --force --sign - "$fw"
done
codesign --force --sign - \
  --entitlements "${SCRIPT_DIR}/Extension/KokoroVoiceExtension.entitlements" \
  "${APP_DEST}/Contents/PlugIns/KokoroVoiceExtension.appex"
codesign --force --sign - \
  --entitlements "${SCRIPT_DIR}/App/KokoroVoice.entitlements" \
  "$APP_DEST"
codesign --verify --deep --strict "$APP_DEST"

echo "==> 6/6 Registering AudioUnit speech extension & launching KokoroVoice..."
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister \
  -f "$APP_DEST"
pluginkit -a "${APP_DEST}/Contents/PlugIns/KokoroVoiceExtension.appex"
pluginkit -e use -i "$EXT_ID" || true

open -g "$APP_DEST"
sleep 2
killall AXVisualSupportAgent MauiAUSP 2>/dev/null || true
sleep 2

echo
echo "==> Registered PlugInKit extension:"
pluginkit -m -v | grep -i kokoro || echo "WARNING: Extension not yet listed — try: sudo killall coreaudiod && open ${APP_DEST}"

# Configure default speech voice preferences for NSSpeechSynthesizer / `say`
defaults write com.apple.speech.voice.prefs SelectedVoiceName -string "$DEFAULT_VOICE_NAME"
defaults write com.apple.speech.voice.prefs SelectedVoiceID -int "$DEFAULT_VOICE_ID"
defaults write com.apple.speech.voice.prefs SelectedVoiceCreator -int "$MAUI_CREATOR"
killall cfprefsd 2>/dev/null || true

echo
echo "==> Registered macOS System Voices:"
swift -e 'import AVFoundation; AVSpeechSynthesisVoice.speechVoices().filter { $0.identifier.hasPrefix("com.vicnaum.kokorovoice.") }.forEach { print("  - \($0.name) [\($0.identifier)] (\($0.language))") }'

echo
echo "Done! To also select it in Spoken Content:"
echo "  System Settings -> Accessibility -> Spoken Content -> System voice -> ${DEFAULT_VOICE_NAME}"
open "x-apple.systempreferences:com.apple.preference.universalaccess?TextToSpeech" 2>/dev/null || true
