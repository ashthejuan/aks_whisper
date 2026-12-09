# Changelog

All notable changes to aks_whisper are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-09

### Changed

- New app icon, Windows tray icon and installer art in the website's two-ink riso style.

### Fixed

- The macOS menu bar icon is now centred.

## [0.1.0] - 2026-12-07

First release.

### Added

- Hold a hotkey, speak, release: the transcript is pasted into the focused text field on macOS and Windows. Hold-to-talk and toggle modes, with a short pre-roll so the first word is not clipped.
- Fully local speech recognition with Whisper large-v3-turbo (Core ML / Metal on macOS, Vulkan or CPU on Windows). Remote OpenAI-compatible speech endpoints can be added as an option.
- Optional rewrite pass with a local Qwen3 model served by a bundled `llama-server`: Raw, Clean and Structured modes. If the model is slow, fails or produces output that fails the safety checks, the plain transcript is pasted instead.
- Plug-and-play models: drop in a `.bin`, `.gguf`, ONNX folder or endpoint URL and it is detected and registered. Default models download with resume and checksum verification, and models switch without a restart.
- Per-app rules (terminals and code editors default to Raw), a custom vocabulary that biases recognition, and replacement rules applied after the rewrite.
- Menu-bar / tray app with a recording pill that never takes focus, recent dictations you can re-paste, a microphone picker, a searchable local history, and start at login.
- Settings window with model management, hotkey recorder, rewrite and history options, and an Export logs button.
