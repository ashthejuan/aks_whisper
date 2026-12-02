# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

aks_whisper is a fully local Wispr Flow alternative: hold a hotkey, speak, and get cleaned-up text pasted into whatever text field has focus. It runs on macOS and Windows and is built in Rust with Tauri v2.

**No code exists yet.** The repo only holds the design and plan in `context`. Before writing code, read:
- `context/project-idea.md`: product scope, principles, default models.
- `context/phases/README.md`: architecture, crate layout, per-OS stack, risks.
- `context/phases/phase-N-*.md`: task checklists and acceptance criteria for each phase. Work starts at Phase 0.

When you implement a phase or a major feature, update the matching `context/phases` file with what was built, how, and which files changed. `context/phases/` is gitignored.

## Commands (planned; update once the workspace exists)

- `cargo build` / `cargo test` / `cargo clippy --all-targets`: Cargo workspace under `crates/`.
- `cargo test -p <crate> <test_name>`: run a single test.
- `cargo run -p cli -- transcribe [--wav <file>] [--repeat N]`: Phase 0 spike (record → whisper → print with timings).
- `cargo run -p cli -- eval`: score STT and cleanup against the personal eval set (`context/phases/eval-ongoing.md`).
- `cargo tauri dev` (from `crates/app`): run the desktop app.
- GPU features: `metal` (plus `coreml`) on macOS; `vulkan` on Windows, which needs the Vulkan SDK to build. CPU is the fallback.

## Architecture (big picture)

Pipeline: hotkey down → mic capture with ~300 ms pre-roll → hotkey up → VAD trim → STT → deterministic cleanup → LLM rewrite (optional) → paste into the focused field. **When the LLM times out, errors, or produces output that fails the guardrails, the app pastes the raw transcript instead. LLM failure must never block insertion.**

Planned crates: `core` (state machine, traits, config), `audio`, `stt`, `llm`, `platform` (`macos.rs` / `windows.rs`), `app` (Tauri), `cli`.

Key design decisions. Don't undo them without updating `context`:
- **Pluggable models.** The `SttEngine` and `LlmEngine` traits sit behind auto-detection of the file, folder, or URL the user supplies:
  - a ggml `.bin` → whisper-rs;
  - a `.gguf` → LLM, picked by `general.architecture`;
  - an ONNX folder → sherpa-onnx;
  - an `http(s)` URL → OpenAI-compatible endpoint.
  Swapping models must not require a restart.
- **STT runs in-process via `whisper-rs`. The LLM always goes through one OpenAI-compatible HTTP client.** Local `.gguf` files are served by a bundled `llama-server` sidecar. whisper-rs and llama.cpp bindings both vendor ggml and conflict if linked into one binary, so don't link llama.cpp into the app.
- **Defaults:** STT is Whisper large-v3-turbo q5_0; the LLM is Qwen3-1.7B Q4_K_M with thinking disabled.
- **Local-first.** Ship no built-in cloud endpoint. Remote endpoints are user-supplied only, and Cloudflare Workers AI is explicitly not used.
- **Text insertion:**
  - Save the clipboard, set the text, send Cmd/Ctrl+V, then restore the clipboard. Skip the restore if the clipboard changed in the meantime.
  - On macOS, snapshot all `NSPasteboard` items, not just plain text.
  - Fall back to `enigo` typing.
- **The overlay must never take focus.** On macOS use a non-activating `NSPanel` (`tauri-nspanel`); on Windows use `WS_EX_NOACTIVATE`. Otherwise the paste lands in the wrong window.
- **Push-to-talk hotkeys** use low-level hooks: `CGEventTap` on macOS, `WH_KEYBOARD_LL` on Windows. `tauri-plugin-global-shortcut` handles regular key combos.

## Platform gotchas

- On macOS, the app needs the Microphone, Accessibility, and Input Monitoring permissions. These reset on every rebuild unless dev builds are signed with a stable identity.
- macOS Secure Input (`IsSecureEventInputEnabled()`) blocks the key hooks and paste. Detect it and tell the user.
- The app can't ship on the Mac App Store, because the sandbox blocks the input hooks. Distribution is Developer ID signed and notarized.
- On Windows, input can't be injected into elevated (admin) windows because of UIPI.
