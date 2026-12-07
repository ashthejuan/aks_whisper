#!/usr/bin/env bash
# Sign every Mach-O file under crates/app/binaries/llama/ (the bundled llama.cpp sidecar).
#
# Tauri signs the app's main binary but not the files shipped as resources, and a bundle with
# unsigned nested code fails `codesign --verify --deep --strict`. Run this after
# scripts/fetch-llama-server.sh and before `cargo tauri build`.
#
# Usage: scripts/macos-sign-resources.sh <identity>
#   <identity>  keychain identity name or SHA-1, e.g. "aks_whisper Release" (CI) or
#               "aks_whisper Dev" (local).
#
# Hardened runtime is deliberately off (no `--options runtime`): releases are self-signed and
# not notarized, and the runtime's library validation would reject the sidecar's dylibs.
# Dylibs are signed first, the executable last.
set -euo pipefail

IDENTITY="${1:?usage: macos-sign-resources.sh <identity>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${ROOT}/crates/app/binaries/llama"

[[ -d "$DIR" ]] || {
  echo "error: $DIR not found; run scripts/fetch-llama-server.sh first" >&2
  exit 1
}

dylibs=()
execs=()
while IFS= read -r -d '' f; do
  # Symlinks are skipped: codesign follows them and the target is signed on its own.
  [[ -L "$f" ]] && continue
  desc="$(file -b "$f")"
  if [[ "$desc" == *Mach-O* ]]; then
    if [[ "$desc" == *"dynamically linked shared library"* || "$desc" == *bundle* ]]; then
      dylibs+=("$f")
    else
      execs+=("$f")
    fi
  fi
done < <(find "$DIR" -type f -print0)

all=(${dylibs[@]+"${dylibs[@]}"} ${execs[@]+"${execs[@]}"})
((${#all[@]} > 0)) || {
  echo "error: no Mach-O files under $DIR (wrong platform fetched?)" >&2
  exit 1
}

for f in "${all[@]}"; do
  codesign --force --timestamp=none --sign "$IDENTITY" "$f"
done
for f in "${all[@]}"; do
  codesign --verify --strict "$f"
  echo "signed ${f#"$ROOT"/}"
done
