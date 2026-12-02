# aks_whisper — Project Idea

> Wispr Flow, but completely local.

## The pitch

Hold a hotkey, ramble, let go. Your speech is transcribed on-device, a small local LLM turns the ramble into clear, structured sentences that say what you actually meant, and the result is pasted into whatever text field is focused — in any app.

No cloud, no account, no subscription. Your voice never leaves your machine unless *you* point the app at a remote endpoint.

## Core principles

1. **Local-first.** Speech-to-text and the AI cleanup both run on the user's machine by default. No built-in cloud endpoint ships with the app.
2. **Plug and play models.** Point the app at any local model file (or folder, or OpenAI-compatible URL) and it detects the type and wires it up automatically. No config editing.
3. **Works everywhere you type.** Output is inserted into the currently focused text field of any application.
4. **Fast enough to be invisible.** Release-to-paste should feel instant (< ~1.5 s for a typical utterance with cleanup on).
5. **Never makes things worse.** If the AI layer fails, is slow, or produces something that isn't a faithful rewrite, the raw transcript is pasted instead.

## Scope

### In
- Cross-platform desktop app: **macOS and Windows**, built in **Rust + Tauri v2**.
- Custom voice input layer: hotkey handling (combos + modifier-only push-to-talk), recording, VAD, transcription — all our own logic (no dependency on Handy).
- Text insertion into the focused field (clipboard + paste with restore, typing fallback).
- Thin AI layer: "rewrite, never answer" cleanup with Raw / Clean / Structured modes.
- Plug-and-play model loading for both STT and LLM:
  - local model files (whisper.cpp `ggml .bin`, `.gguf` LLMs; ONNX STT later),
  - any OpenAI-compatible endpoint supplied by the user (Ollama, LM Studio, llama-server, vLLM, OpenAI, …).
- Model downloader for the defaults (from Hugging Face).
- Tray/menu-bar app, recording overlay, settings UI, history, custom vocabulary.

### Out (for now)
- Linux, mobile.
- Any hosted backend or bundled cloud AI (explicitly **not** Cloudflare Workers AI).
- Mac App Store distribution (sandbox forbids the input hooks we need).
- Real-time streaming transcription while speaking (possible later).

## Defaults

| Role | Default model | Size |
|---|---|---|
| Speech-to-text | **Whisper large-v3-turbo, q5_0** (`ggml-large-v3-turbo-q5_0.bin`) | ~550 MB |
| Cleanup LLM | **Qwen3-1.7B, Q4_K_M GGUF** (thinking disabled) | ~1.1 GB |

Users can swap either for any other local file or OpenAI-compatible endpoint.

## Pipeline

```
hotkey down ─► mic capture (≈300 ms pre-roll)
hotkey up   ─► VAD trim ─► STT ─► deterministic cleanup ─► LLM rewrite (optional) ─► paste into focused field
                                                              │ timeout / bad output
                                                              └─► paste raw transcript
```

## Stack at a glance

| Concern | Choice |
|---|---|
| Shell / UI | Tauri v2 + small Svelte/Solid frontend; tray (Win) / menu bar (mac) |
| Audio | `cpal` + `rubato` → 16 kHz mono f32; whisper.cpp VAD or Silero (`ort`) |
| STT | `whisper-rs` in-process (Metal + optional Core ML on mac, Vulkan/CPU on Windows) |
| LLM | One OpenAI-compatible client (`reqwest`); local `.gguf` served by a bundled `llama-server` sidecar |
| Hotkeys | `tauri-plugin-global-shortcut` + low-level hook (`CGEventTap` / `WH_KEYBOARD_LL`) for push-to-talk |
| Insertion | clipboard save → set → Cmd/Ctrl+V → restore; `enigo` typing fallback |
| Config | `serde` + TOML in OS app-data dir; API keys in OS keychain (`keyring`) |

## Distribution

Desktop app — no backend to host. Landing page on Cloudflare Pages, installers + update manifest on Cloudflare R2 (or GitHub Releases), models downloaded directly from Hugging Face. Signing: Apple Developer Program (mac), Azure Trusted Signing / OV cert (Windows, optional).

## Success criteria

- Dictate a rambling 15-second thought into Slack, a browser, and VS Code on both OSes; get a clean, faithful sentence pasted in under ~1.5 s.
- Clean mode never answers or acts on the dictated content.
- Swapping the STT or LLM model is a drag-and-drop (or URL paste) with no restart.

See [`phases/`](./phases/README.md) for the implementation plan.
