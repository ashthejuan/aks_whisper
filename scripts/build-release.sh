#!/usr/bin/env bash
# Build the macOS release bundle (.app + .dmg) locally, the same way CI does.
#
# Usage: scripts/build-release.sh [--identity NAME] [--updater]
#   --identity NAME  code-signing identity in the keychain (default: "aks_whisper Release", the
#                    one CI imports; use "aks_whisper Dev" locally). Self-signed, so the
#                    designated requirement is pinned to the certificate and macOS permissions
#                    (TCC) survive updates.
#   --updater        also produce updater artifacts (.app.tar.gz + .sig). Needs
#                    TAURI_SIGNING_PRIVATE_KEY (and _PASSWORD if set) in the environment.
#
# Needs: `cargo install tauri-cli --version "^2" --locked`, cmake, and the identity.
#
# ---------------------------------------------------------------------------------------------
# CI invocations (run from the repo root; the release workflow should mirror these)
#
# macOS (arm64, runner macos-15). First import the self-signed identity from the secrets
# MACOS_CERT_P12 / MACOS_CERT_PASSWORD (see `scripts/macos-dev-signing.sh create-release`) into a
# temporary keychain, trusted for code signing. Then:
#   export CI=true TAURI_BUNDLER_DMG_IGNORE_CI=true   # CI=true makes Tauri pass --skip-jenkins
#                                                     # to bundle_dmg.sh, which skips the Finder
#                                                     # AppleScript, so no background / icon
#                                                     # layout; the runner has a GUI session, so
#                                                     # the layout script can run
#   scripts/build-release.sh --identity "aks_whisper Release" --updater
# which is, in order:
#   scripts/fetch-llama-server.sh macos-arm64
#   scripts/macos-sign-resources.sh "aks_whisper Release"
#   APPLE_SIGNING_IDENTITY="aks_whisper Release" cargo tauri build --features metal \
#     --config crates/app/tauri.llama.conf.json --config crates/app/tauri.release.conf.json
# Artifacts: target/release/bundle/{macos/aks_whisper.app,dmg/*.dmg,macos/*.app.tar.gz{,.sig}}
#
# Windows (x64, runner windows-latest, GGML_NATIVE=OFF, PowerShell; Vulkan SDK installed first with
# humbletim/install-vulkan-sdk, CARGO_TARGET_DIR=D:\t to keep CMake paths short):
#   bash scripts/fetch-llama-server.sh win-vulkan-x64
#   pwsh scripts/fetch-vulkan-loader.ps1
#   cargo tauri build --features vulkan `
#     --config crates/app/tauri.llama.conf.json `
#     --config crates/app/tauri.vulkan.conf.json `
#     --config crates/app/tauri.release.conf.json
# Artifacts: $env:CARGO_TARGET_DIR\release\bundle\nsis\*-setup.exe (+ .sig).
# tauri.windows.conf.json / tauri.macos.conf.json (targets, installer art, DMG layout) are picked
# up automatically per platform; the --config files above carry what needs fetched files or
# secrets. The NSIS installer places the resources next to aks-app.exe ($INSTDIR), so
# vulkan-1.dll sits beside the exe and llama\ beside it.
# ---------------------------------------------------------------------------------------------
set -euo pipefail

# Never tune a release to the build machine's CPU (see .github/workflows/release.yml).
export GGML_NATIVE=OFF

IDENTITY="aks_whisper Release"
UPDATER=0
while (($#)); do
  case "$1" in
    --identity)
      IDENTITY="${2:?--identity needs a name}"
      shift 2
      ;;
    --updater)
      UPDATER=1
      shift
      ;;
    -h | --help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[[ "$(uname -s)-$(uname -m)" == "Darwin-arm64" ]] || {
  echo "error: this script builds the macOS arm64 bundle; Windows is built in CI (see the header)" >&2
  exit 1
}
cargo tauri --version >/dev/null 2>&1 || {
  echo 'error: cargo-tauri not found. Install it: cargo install tauri-cli --version "^2" --locked' >&2
  exit 1
}
security find-identity -p codesigning | grep "\"$IDENTITY\"" >/dev/null || {
  echo "error: code-signing identity \"$IDENTITY\" not found in the keychain" >&2
  exit 1
}
if ((UPDATER)) && [[ -z "${TAURI_SIGNING_PRIVATE_KEY:-}" ]]; then
  echo "error: --updater needs TAURI_SIGNING_PRIVATE_KEY in the environment" >&2
  exit 1
fi

if [[ ! -x crates/app/binaries/llama/llama-server ]]; then
  scripts/fetch-llama-server.sh macos-arm64
fi
scripts/macos-sign-resources.sh "$IDENTITY"

configs=(--config crates/app/tauri.llama.conf.json)
((UPDATER)) && configs+=(--config crates/app/tauri.release.conf.json)

APPLE_SIGNING_IDENTITY="$IDENTITY" cargo tauri build --features metal "${configs[@]}"

BUNDLE="${CARGO_TARGET_DIR:-$ROOT/target}/release/bundle"
APP="$BUNDLE/macos/aks_whisper.app"
[[ -d "$APP" ]] || {
  echo "error: $APP was not produced" >&2
  exit 1
}

echo
echo "== verifying $APP"
codesign --verify --deep --strict --verbose=2 "$APP"
codesign -d -r- "$APP" 2>&1 | sed -n 's/^designated => /designated requirement: /p'

echo
echo "== artifacts"
find "$BUNDLE" -maxdepth 2 \( -name '*.dmg' -o -name '*.app' -o -name '*.tar.gz' -o -name '*.sig' \) |
  sort | while read -r f; do
  printf '%8s  %s\n' "$(du -sh "$f" | cut -f1)" "$f"
done
