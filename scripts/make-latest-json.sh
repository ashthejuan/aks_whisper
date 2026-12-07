#!/usr/bin/env bash
# Build the updater manifest (latest.json, Tauri v2 static format) and the Worker admin payload
# (release-payload.json) for one release.
#
# Usage: scripts/make-latest-json.sh <version> <tag> <notes-file> <sig-dir> <out-dir> [dmg-name]
#   <sig-dir> holds aks_whisper_<version>_aarch64.app.tar.gz.sig and exactly one
#   *_x64-setup.exe.sig. The .sig files are base64 text and are embedded verbatim.
#   dmg-name defaults to aks_whisper_<version>_aarch64.dmg.
# Needs jq. GITHUB_REPOSITORY overrides the repo used in the download URLs.
set -euo pipefail

if (($# < 5 || $# > 6)); then
  echo "usage: $0 <version> <tag> <notes-file> <sig-dir> <out-dir> [dmg-name]" >&2
  exit 2
fi
version="$1"
tag="$2"
notes_file="$3"
sig_dir="$4"
out_dir="$5"
dmg_name="${6:-aks_whisper_${version}_aarch64.dmg}"

[[ -f "$notes_file" ]] || { echo "error: notes file not found: $notes_file" >&2; exit 1; }
[[ -d "$sig_dir" ]] || { echo "error: sig dir not found: $sig_dir" >&2; exit 1; }
mkdir -p "$out_dir"

base="https://github.com/${GITHUB_REPOSITORY:-ashthejuan/aks_whisper}/releases/download/${tag}"

mac_asset="aks_whisper_${version}_aarch64.app.tar.gz"
mac_sig_file="${sig_dir}/${mac_asset}.sig"
[[ -f "$mac_sig_file" ]] || { echo "error: missing ${mac_sig_file}" >&2; exit 1; }

shopt -s nullglob
win_sigs=("${sig_dir}"/*_x64-setup.exe.sig)
shopt -u nullglob
if ((${#win_sigs[@]} != 1)); then
  echo "error: expected exactly one *_x64-setup.exe.sig in ${sig_dir}, found ${#win_sigs[@]}" >&2
  exit 1
fi
win_sig_file="${win_sigs[0]}"
win_asset="$(basename "${win_sig_file%.sig}")"

# $(...) strips trailing newlines; tr drops any stray CR.
mac_sig="$(tr -d '\r' <"$mac_sig_file")"
win_sig="$(tr -d '\r' <"$win_sig_file")"
[[ -n "$mac_sig" && -n "$win_sig" ]] || { echo "error: empty signature file" >&2; exit 1; }
notes="$(cat "$notes_file")"
pub_date="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

jq -n \
  --arg version "$version" --arg notes "$notes" --arg pub_date "$pub_date" \
  --arg mac_sig "$mac_sig" --arg mac_url "${base}/${mac_asset}" \
  --arg win_sig "$win_sig" --arg win_url "${base}/${win_asset}" \
  '{
    version: $version, notes: $notes, pub_date: $pub_date,
    platforms: {
      "darwin-aarch64":      {signature: $mac_sig, url: $mac_url},
      "darwin-aarch64-app":  {signature: $mac_sig, url: $mac_url},
      "windows-x86_64":      {signature: $win_sig, url: $win_url},
      "windows-x86_64-nsis": {signature: $win_sig, url: $win_url}
    }
  }' >"${out_dir}/latest.json"

jq -n \
  --arg version "$version" --arg notes "$notes" --arg pub_date "$pub_date" \
  --arg mac_sig "$mac_sig" --arg mac_url "${base}/${mac_asset}" \
  --arg dmg_url "${base}/${dmg_name}" \
  --arg win_sig "$win_sig" --arg win_url "${base}/${win_asset}" \
  '{
    version: $version, notes: $notes, pub_date: $pub_date,
    assets: [
      {platform: "darwin-aarch64",  kind: "updater",   url: $mac_url, signature: $mac_sig},
      {platform: "darwin-aarch64",  kind: "installer", url: $dmg_url, signature: null},
      {platform: "windows-x86_64",  kind: "updater",   url: $win_url, signature: $win_sig},
      {platform: "windows-x86_64",  kind: "installer", url: $win_url, signature: null}
    ]
  }' >"${out_dir}/release-payload.json"

echo "wrote ${out_dir}/latest.json and ${out_dir}/release-payload.json"
