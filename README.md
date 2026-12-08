# aks_whisper

A local-first voice dictation app for macOS and Windows. Hold a hotkey, speak, and release — your speech is transcribed locally with Whisper, optionally cleaned up by a local LLM, and pasted into whatever text field has focus.

Built in Rust with Tauri v2. Nothing leaves your machine unless you explicitly configure a remote OpenAI-compatible endpoint.

## Install

Download the latest installer from the website or GitHub Releases:

- **Website:** https://aks-whisper.akshitdg-7564.workers.dev
  - [macOS (Apple Silicon, `.dmg`)](https://aks-whisper.akshitdg-7564.workers.dev/download/mac)
  - [Windows (64-bit, `-setup.exe`)](https://aks-whisper.akshitdg-7564.workers.dev/download/windows)
- **GitHub Releases:** https://github.com/ashthejuan/aks_whisper/releases

Models (Whisper large-v3-turbo and Qwen3-1.7B by default) are not bundled in the installer; onboarding downloads them on first launch.

### First launch (unsigned builds)

`aks_whisper` is not signed with a paid Apple Developer ID or Microsoft code-signing certificate, so both operating systems warn you the first time you open it. Once installed, in-app updates are cryptographically verified with a minisign signature before anything is applied.

#### macOS (Apple Silicon, macOS 13+)

Intel Macs are not supported.

1. Open the `.dmg` and drag **aks_whisper** into **Applications**.
2. Open it once and let macOS block it. Click **Done** (not *Move to Trash*).
3. Open **System Settings → Privacy & Security**, scroll to the **Security** section, and click **Open Anyway** next to `aks_whisper`, then confirm with your password. (macOS 15+ removed the right-click → Open bypass.)
   Alternatively, clear the quarantine flag from Terminal:
   ```sh
   xattr -dr com.apple.quarantine /Applications/aks_whisper.app
   ```
4. Grant the three permissions when prompted (or enable them in **System Settings → Privacy & Security**):
   - **Microphone** — capture audio while the hotkey is held.
   - **Accessibility** — paste transcribed text into the active app.
   - **Input Monitoring** — detect the push-to-talk hotkey globally.

Releases are signed with a stable self-signed certificate so these permissions stay intact across in-app updates.

#### Windows (64-bit)

1. Run the downloaded `*_x64-setup.exe`.
2. When SmartScreen shows *"Windows protected your PC"*, click **More info → Run anyway**.
3. Follow the installer. It installs per-user (no admin / UAC prompt, including for future updates).

The Windows build ships with Vulkan GPU acceleration and bundles the Khronos `vulkan-1.dll` loader so it starts cleanly and falls back to CPU on machines without a Vulkan GPU runtime.

## Development

Prerequisites: Rust toolchain, `cmake` (for compiling `whisper.cpp`), and on Windows the Vulkan SDK if building with `--features vulkan`.

```sh
# Run tests
cargo test

# Run the desktop app (macOS)
cargo run -p aks-app --features metal

# Sign macOS dev builds with a stable identity so permissions survive rebuilds
scripts/macos-dev-signing.sh create   # once
scripts/macos-dev-signing.sh run --features metal
```

See [CLAUDE.md](CLAUDE.md) for the full list of CLI, LLM sidecar, and test commands.

## Building a release

### Publishing a tagged release (CI)

Releases are built and published by [`.github/workflows/release.yml`](.github/workflows/release.yml) when a `v*` tag is pushed:

1. Add release notes under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md).
2. From a clean, up-to-date `main` branch, run:
   ```sh
   scripts/release.sh <x.y.z>        # add --dry-run to preview
   ```
   This checks semver and changelog state, bumps `[workspace.package] version` in `Cargo.toml` / `Cargo.lock`, rolls `[Unreleased]` into `## [x.y.z] - YYYY-MM-DD`, commits `release v<x.y.z>`, creates an annotated tag `v<x.y.z>`, and asks before pushing `main` and the tag.
3. GitHub Actions runs four jobs:
   - `prepare` — verifies the tag matches `Cargo.toml` and creates a draft release with the changelog section.
   - `macos` (`macos-15`) — imports `MACOS_CERT_P12`, fetches `llama-server`, signs the sidecar, builds the `.app`, `.dmg`, and updater `.app.tar.gz` + `.sig`, and verifies `codesign --verify --deep --strict`.
   - `windows` (`windows-latest`) — installs the Vulkan SDK, fetches `llama-server` and `vulkan-1.dll`, runs the no-GPU CPU-fallback smoke test, and builds the NSIS `*_x64-setup.exe` + `.sig`.
   - `publish` — generates `latest.json` and the Worker payload via `scripts/make-latest-json.sh`, publishes the GitHub Release, and POSTs the release metadata to `${SITE_URL}/api/admin/releases`.

All release builds set `GGML_NATIVE=OFF` so binaries target a fixed CPU baseline (Apple M1 / x64 AVX2) rather than the CI runner's host CPU.

### Building installers locally

Install the Tauri CLI once:

```sh
cargo install tauri-cli --version "^2" --locked
```

**macOS (`.app` + `.dmg`):**

```sh
scripts/build-release.sh --identity "aks_whisper Dev"
# Add --updater to also produce .app.tar.gz + .sig (requires TAURI_SIGNING_PRIVATE_KEY)
```

**Windows (NSIS `-setup.exe`, PowerShell, with Vulkan SDK installed):**

```powershell
$env:GGML_NATIVE = "OFF"
bash scripts/fetch-llama-server.sh win-vulkan-x64
pwsh scripts/fetch-vulkan-loader.ps1
cargo tauri build --features vulkan `
  --config crates/app/tauri.llama.conf.json `
  --config crates/app/tauri.vulkan.conf.json
# Add `--config crates/app/tauri.release.conf.json` with TAURI_SIGNING_PRIVATE_KEY set for updater artifacts
```

### Release secrets and key backups

`.github/workflows/release.yml` uses these repository secrets and variables:

- `TAURI_SIGNING_PRIVATE_KEY` / `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` — minisign keypair used to sign in-app updates (public key is compiled into `crates/app/tauri.conf.json`).
- `MACOS_CERT_P12` / `MACOS_CERT_PASSWORD` — self-signed `"aks_whisper Release"` certificate created with `scripts/macos-dev-signing.sh create-release <out.p12>`.
- `RELEASE_API_TOKEN` (secret) and `SITE_URL` (variable) — used by `publish` to register the release with the Cloudflare Worker.

> **Back up the minisign private key and the `.p12` certificate offline.** Losing the minisign key strands every existing install on its current version (they will reject updates signed by any other key). Losing the `.p12` resets users' macOS permissions on the next update.

## License

Dual-licensed under `MIT OR Apache-2.0`. Third-party licenses for bundled components (`llama.cpp`, Khronos Vulkan-Loader, fonts) are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
