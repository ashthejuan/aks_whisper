# Windows testing strategy

The dev machine is an Apple Silicon Mac, so Windows is verified in layers. Only layer 1 exists today; the rest is **deferred future work**.

| Layer | What it covers | Where | Status |
|---|---|---|---|
| 1. CI | Builds, clippy, unit tests on Windows x64 (CPU); `vulkan` feature compile check | GitHub Actions `windows-latest` (`.github/workflows/ci.yml`) | **Done** |
| 2. VM | Windows platform behaviour (hotkeys, paste, overlay, tray, WebView2) | Windows 11 ARM VM on the Mac (Parallels, VMware Fusion, or UTM) | Deferred, start with Phase 1 `platform/windows.rs` |
| 3. Real GPU box | Vulkan and CPU latency, driver quirks | Used Windows PC with a GPU, or hourly Azure/AWS Windows GPU instance | Deferred, needed for Phase 0 Windows numbers and before Phase 5 |
| 4. Clean-machine install | Installer, SmartScreen, signing, auto-update | Fresh VM snapshot | Deferred, Phase 5 |

## Layer 1: CI (done)
- Jobs: `fmt`, `macos` (arm64; clippy CPU/Metal/Core ML, tests), `windows` (x64; clippy + tests, CPU), `windows-vulkan` (build only, Vulkan SDK via `humbletim/install-vulkan-sdk`).
- Model files are gitignored, so tests that need them skip themselves. CI proves compilation and unit tests, never performance.
- GitHub runners have no GPU: nothing Vulkan is executed.
- `RUSTFLAGS=-D warnings` is set, so Windows-only `#[cfg]` code with unused items fails CI.
- The workflow was validated locally only (YAML parse, same cargo commands on macOS, cross-`cargo check` of `aks-core`/`aks-audio` for `x86_64-pc-windows-msvc`). It has **not** run on GitHub yet; the first push may need tweaks (most likely the Vulkan SDK step).

## Layer 2: Windows 11 ARM VM (deferred)
- Build inside the VM for `aarch64-pc-windows-msvc` (Visual Studio Build Tools, Rust, cmake). x64 binaries run under emulation but must not be benchmarked.
- Mic passthrough works in Parallels, Fusion, and UTM.
- Test here: `WH_KEYBOARD_LL` push-to-talk, `SendInput` Ctrl+V, clipboard save/restore, the `WS_EX_NOACTIVATE` overlay never taking focus, tray, WebView2, UIPI (paste into an elevated window must fail gracefully), Slack/Chrome/VS Code/Notepad as targets.
- Do not trust: GPU performance (Vulkan passthrough on Apple Silicon is poor or missing) or GPU driver behaviour.
- Checklist to write when starting: a manual smoke test script per phase, run on a clean snapshot.

## Layer 3: real GPU hardware (deferred)
- Goal: fill the Vulkan and CPU rows of `context/phases/phase-0-results.md`. Targets: warm ~10 s clip < 1 s on a mid-range GPU.
- Needs the Vulkan SDK to build: `cargo run -p cli --release --features vulkan -- transcribe --wav models/jfk.wav --repeat 5`.
- Benchmarks use `--wav`, so no mic or display is needed. A cloud instance over RDP is enough for latency numbers.
- Also run NVIDIA, AMD, and Intel iGPU if available; Vulkan driver quality varies.

## Layer 4: release testing (deferred)
- Clean VM snapshot per release: install, first-run model download, permissions, auto-update from the previous version, uninstall.
- Check SmartScreen behaviour with the chosen signing option (Azure Trusted Signing or OV cert).
