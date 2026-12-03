#!/usr/bin/env bash
# Stable code-signing identity for macOS dev builds.
#
# macOS keys the Microphone / Accessibility / Input Monitoring grants (TCC) to the
# binary's code signature. Unsigned or ad-hoc signed builds get a new identity on every
# rebuild, so the grants silently reset. Signing every dev build with the same
# self-signed certificate keeps them.
#
# Usage:
#   scripts/macos-dev-signing.sh create          # once: create "aks_whisper Dev" in the login keychain
#   scripts/macos-dev-signing.sh sign <binary>   # after each build
#   scripts/macos-dev-signing.sh run [cargo args] # build the app, sign it, run it
set -euo pipefail

IDENTITY="${AKS_SIGNING_IDENTITY:-aks_whisper Dev}"
BUNDLE_ID="dev.aks.whisper"
KEYCHAIN="${HOME}/Library/Keychains/login.keychain-db"

create() {
  if security find-identity -p codesigning "$KEYCHAIN" | grep -q "\"$IDENTITY\""; then
    echo "identity \"$IDENTITY\" already exists"
    return
  fi
  local dir
  dir="$(mktemp -d)"
  trap 'rm -rf "$dir"' RETURN
  cat >"$dir/cert.cnf" <<EOF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = $IDENTITY
[ext]
basicConstraints = critical,CA:false
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
EOF
  openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
    -keyout "$dir/key.pem" -out "$dir/cert.pem" -config "$dir/cert.cnf"
  local pass
  pass="$(openssl rand -hex 16)"
  openssl pkcs12 -export -legacy -inkey "$dir/key.pem" -in "$dir/cert.pem" \
    -name "$IDENTITY" -out "$dir/id.p12" -passout "pass:$pass"
  security import "$dir/id.p12" -k "$KEYCHAIN" -P "$pass" -T /usr/bin/codesign
  # Trust the cert for code signing so codesign accepts it without prompts.
  security add-trusted-cert -r trustRoot -p codeSign -k "$KEYCHAIN" "$dir/cert.pem"
  echo "created \"$IDENTITY\". Grant permissions once to the signed build; they now survive rebuilds."
}

sign() {
  local bin="$1"
  codesign --force --sign "$IDENTITY" --identifier "$BUNDLE_ID" \
    --options runtime --entitlements "$(dirname "$0")/../crates/app/entitlements.plist" "$bin"
  codesign --verify --verbose=1 "$bin"
}

run() {
  cargo build -p aks-app --features metal "$@"
  local bin="target/debug/aks-app"
  for a in "$@"; do [[ "$a" == "--release" ]] && bin="target/release/aks-app"; done
  sign "$bin"
  exec "$bin"
}

case "${1:-}" in
  create) create ;;
  sign) sign "${2:?usage: sign <binary>}" ;;
  run) shift; run "$@" ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
