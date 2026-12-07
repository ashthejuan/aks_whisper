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
#   scripts/macos-dev-signing.sh create-release <out.p12>  # release identity -> .p12 for CI
#
# create-release makes a SEPARATE self-signed identity, "aks_whisper Release" (valid 10 years),
# and writes it as a password-protected .p12, then prints the base64 to store as the
# MACOS_CERT_P12 GitHub secret (the password goes in MACOS_CERT_PASSWORD). It does not touch
# the keychain. KEEP A BACKUP OF THE .p12 AND PASSWORD: macOS ties Microphone / Accessibility /
# Input Monitoring grants to this certificate, so losing it (or replacing it) resets every
# user's permissions on the next update.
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

create_release() {
  local out="${1:?usage: create-release <out.p12>}"
  local name="${AKS_RELEASE_IDENTITY:-aks_whisper Release}"
  if [[ -e "$out" ]]; then
    echo "error: $out already exists; refusing to overwrite" >&2
    exit 1
  fi
  local dir
  dir="$(mktemp -d)"
  trap 'rm -rf "$dir"' RETURN
  cat >"$dir/cert.cnf" <<CNF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = $name
[ext]
basicConstraints = critical,CA:false
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
CNF
  openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
    -keyout "$dir/key.pem" -out "$dir/cert.pem" -config "$dir/cert.cnf"
  local pass
  pass="$(openssl rand -hex 16)"
  # Password via the environment, not argv, so it never shows up in `ps`.
  P12_PASS="$pass" openssl pkcs12 -export -legacy -inkey "$dir/key.pem" -in "$dir/cert.pem" \
    -name "$name" -out "$out" -passout env:P12_PASS
  chmod 600 "$out"
  echo
  echo "wrote $out (identity \"$name\", valid 10 years)"
  echo "MACOS_CERT_PASSWORD (GitHub secret): $pass"
  echo "MACOS_CERT_P12 (GitHub secret, base64):"
  base64 <"$out" | tr -d '\n'
  echo
  echo
  echo "Back up $out and the password somewhere safe. Losing this certificate resets every"
  echo "user's macOS permissions on the next update."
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
  create-release) create_release "${2:-}" ;;
  sign) sign "${2:?usage: sign <binary>}" ;;
  run) shift; run "$@" ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
