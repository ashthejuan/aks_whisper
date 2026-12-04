#!/usr/bin/env bash
# Download the pinned llama.cpp release into crates/app/binaries/llama/ (gitignored).
#
# Usage: scripts/fetch-llama-server.sh [macos-arm64|win-vulkan-x64|win-cpu-x64]
# Default: the host platform (macOS arm64, or Windows x64 Vulkan in Git Bash).
#
# Keeps llama-server[.exe], its shared libraries and LICENSE; the app bundles the folder as
# the `llama/` resource (crates/app/tauri.llama.conf.json). Needs curl, tar (macOS) or unzip
# (Windows), and shasum or sha256sum.
set -euo pipefail

RELEASE="b12443"
BASE_URL="https://github.com/ggml-org/llama.cpp/releases/download/${RELEASE}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${ROOT}/crates/app/binaries/llama"

die() {
  echo "error: $*" >&2
  exit 1
}

host_flavor() {
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) echo "macos-arm64" ;;
    MINGW*-x86_64 | MSYS*-x86_64 | CYGWIN*-x86_64) echo "win-vulkan-x64" ;;
    *) die "no default build for $(uname -s) $(uname -m); pass one explicitly" ;;
  esac
}

# Sets ASSET and SHA256 for a flavor.
select_asset() {
  case "$1" in
    macos-arm64)
      ASSET="llama-${RELEASE}-bin-macos-arm64.tar.gz"
      SHA256="26969784c53c85878444e27bc58dc8ff7036a645a32b73e78bb53306db8eb154"
      ;;
    win-vulkan-x64)
      ASSET="llama-${RELEASE}-bin-win-vulkan-x64.zip"
      SHA256="314badf57028552a3436fe56fd7b77ffc5fa8ad2c728d414185c468bb8afa4ce"
      ;;
    win-cpu-x64)
      ASSET="llama-${RELEASE}-bin-win-cpu-x64.zip"
      SHA256="e4e0b4fb23cc8f2e6ac22934da0389f685295a9dc02b909cc6dd2377887808ad"
      ;;
    *) die "unknown flavor '$1' (expected macos-arm64, win-vulkan-x64 or win-cpu-x64)" ;;
  esac
}

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    die "need shasum or sha256sum"
  fi
}

extract() {
  local archive="$1" into="$2"
  case "${archive}" in
    *.tar.gz) tar -xzf "${archive}" -C "${into}" ;;
    *.zip) unzip -q "${archive}" -d "${into}" ;;
  esac
}

# The folder holding llama-server[.exe] inside the extracted tree (flattens a top dir).
server_dir() {
  local found
  found="$(find "$1" -type f \( -name llama-server -o -name llama-server.exe \) | head -n 1)"
  [ -n "${found}" ] || die "llama-server not found in ${ASSET}"
  dirname "${found}"
}

# Whether a file from the release belongs in the bundle. Symlinks are copied as plain files,
# so each macOS library is kept once, under the name the loader asks for (`libX.1.dylib`,
# which is what `@rpath` references point at); the `libX.dylib` dev alias and the
# `libX.1.0.0.dylib` real-file name would be duplicates. Other tools' `*-impl` libraries
# are not needed by llama-server.
wanted() {
  local f="$1" name
  name="$(basename "${f}")"
  case "${name}" in
    llama-server | llama-server.exe | LICENSE* | *.dll) return 0 ;;
    libllama-server-impl.dylib) return 0 ;;
    lib*-impl.dylib) return 1 ;;
    *.dylib)
      [[ "${name}" =~ ^lib[^.]+\.[0-9]+\.dylib$ ]] && return 0
      [ -L "${f}" ] && return 1
      [[ "${name}" =~ \.[0-9]+\.[0-9]+\.[0-9]+\.dylib$ ]] && return 1
      return 0
      ;;
    *) return 1 ;;
  esac
}

# Copy the wanted files into DEST as plain files (symlinks dereferenced).
install_files() {
  local src="$1" f
  rm -rf "${DEST}"
  mkdir -p "${DEST}"
  for f in "${src}"/*; do
    wanted "${f}" || continue
    cp -L "${f}" "${DEST}/"
  done
  if [ "$(uname -s)" = "Darwin" ]; then
    xattr -dr com.apple.quarantine "${DEST}" 2>/dev/null || true
  fi
}

# On a matching host, make sure the installed server actually loads its libraries.
smoke_test() {
  local flavor="$1"
  if [ "${flavor}" = "macos-arm64" ] && [ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ]; then
    "${DEST}/llama-server" --version >/dev/null 2>&1 || die "installed llama-server doesn't run"
  fi
}

main() {
  # Plain assignments (not `local x="$(...)"`) so a failing substitution stops the script.
  local flavor src
  flavor="${1:-}"
  [ -n "${flavor}" ] || flavor="$(host_flavor)"
  select_asset "${flavor}"

  # Global (not local) so the EXIT trap can still see it after main returns.
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT
  local tmp="${TMP_DIR}"

  echo "Downloading ${ASSET}..."
  curl -fL --proto '=https' --proto-redir '=https' --retry 3 --progress-bar -o "${tmp}/${ASSET}" "${BASE_URL}/${ASSET}"

  local actual
  actual="$(sha256_of "${tmp}/${ASSET}")"
  [ "${actual}" = "${SHA256}" ] || die "sha256 mismatch for ${ASSET}: got ${actual}"

  mkdir -p "${tmp}/x"
  extract "${tmp}/${ASSET}" "${tmp}/x"
  src="$(server_dir "${tmp}/x")"
  install_files "${src}"
  smoke_test "${flavor}"

  local server="${DEST}/llama-server"
  [ -f "${server}" ] || server="${DEST}/llama-server.exe"
  echo "${server}"
}

main "$@"
