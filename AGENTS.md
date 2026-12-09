# AGENTS.md

This is the centralized agent instructions file for this project. All agents should follow these rules.

## Context, phases, and secrets

Refer to `context` directory for design, architecture, and/or security rules for the project. If context directory doesn't exist, make one. Also, update and create new files under `context/phases` whenever a major new feature or any changes are added to the project. Always keep this `/phases` directory in project root dir gitignore. These files will contain information about what has been implemented, how it has been done, and which files were changed. `/context` must be referenced as `context`. Never touch or view `.env` unless explicitly asked. Only make changes to `.env.example`. Go through `.agents/skills` for guidance on development best practices, do not initialize it yourself unless asked to do so.

## Development rules

Use subagents (decide model and effort based on task. Use Sonnet for building basic features, writing tests, fixing isolated bugs, small code reviews, and generating standard APIs, Opus for complex, high-stakes, large scale code reviews, or open-ended problems where deep reasoning is required, such as designing multi-layered systems, planning large-scale refactors, or untangling deeply complex business rules, situations where you do not yet clearly know the exact requirements and need the model to figure out what needs to be solved, or where Sonnet gives shallow or repeated wrong answers on a tough problem and increasing its thinking effort doesn't fix it) to execute plans. Dispatch a fresh implementer subagent per task, a task review (spec compliance + code quality) after each, and a broad whole-branch review at the end. Why subagents: You delegate tasks to specialized agents with isolated context. By precisely crafting their instructions and context, you ensure they stay focused and succeed at their task. They should never inherit your session's context or history — you construct exactly what they need. This also preserves your own context for coordination work. Do not pause to check in with your human partner between tasks. Execute all tasks from the plan without stopping. The only reasons to stop are the four named below, or all tasks complete. "Should I continue?" prompts and progress summaries waste their time — they asked you to execute the plan, so execute it. Reasons to stop: an irreversible or destructive operation; a security-sensitive action; a side effect outside this worktree that norms say you ask about first (a merge, a push to a shared branch, a publish); and a plan so broken that every path forward is a guess. For those, stop and ask.

## Diagram Rules

When asked to explain something at any point, use mermaid diagrams/flowcharts in the chat wherever you feel it helps. Architecture explanations, workflows, etc.

## Collaboration with other AI agents

When /init is run, create an AGENTS.md file with the above 4 instructions blocks + whatever you add in CLAUDE.md for the project.

---

## Project guidance

The following is the project-specific guidance from `CLAUDE.md`.

### Project status

aks_whisper is a fully local Wispr Flow alternative: hold a hotkey, speak, and get cleaned-up text pasted into whatever text field has focus. It runs on macOS and Windows and is built in Rust with Tauri v2.

**Phases 0 (spike), 1 (core loop), 2 (plug-and-play models), 3 (AI layer), 4 (polish) and 5 (ship, T1–T8) are implemented** (pending: T9 fresh-machine + update acceptance run; earlier leftovers: Structured-mode bullet quality; per-app rules switch Raw/Clean/Structured only, no casual/formal tone; Raw still capitalises the first letter; Phase 4 hand-tests and the Windows CI run of the LLM and overlay code): a Cargo workspace with `core` (config, model registry, pipeline state machine, cleanup), `audio` (pre-roll mic, energy VAD), `stt` (whisper-rs, OpenAI-compatible remote STT, model detection, GGUF reader), `llm` (OpenAI-compatible chat client, `llama-server` sidecar manager, prompts, guardrails, `RewriteEngine`), `download` (resumable, sha256-verified model downloads + default catalog), `platform` (key hooks, paste, permissions), `app` (Tauri tray app) and `cli` crates. Before writing code, read:
- `context/project-idea.md`: product scope, principles, default models.
- `context/phases/README.md`: architecture, crate layout, per-OS stack, risks.
- `context/phases/phase-N-*.md`: task checklists and acceptance criteria for each phase. Phase 0 is done except the Windows run; results are in `context/phases/phase-0-results.md`. Phase 1 is built; its notes and the remaining hand-testing are in `context/phases/phase-1-core-loop.md`. Phase 2 is built; its notes are in `context/phases/phase-2-plug-and-play.md` and the shared contracts (types, detection rules, app command/event contract) in `context/phases/phase-2-design.md`. Phase 3 is built; its tasks and notes are in `context/phases/phase-3-ai-layer.md` and the client/sidecar/prompt/app-wiring contracts in `context/phases/phase-3-design.md`. Phase 4 is built; its tasks, as-built notes and hand-test checklist are in `context/phases/phase-4-polish.md` and the contracts in `context/phases/phase-4-design.md`. Phase 5 (ship: brand, updater, packaging, release CI, Cloudflare Worker + site) is built except T9 acceptance; decisions and as-built notes are in `context/phases/phase-5-ship.md`.

When you implement a phase or a major feature, update the matching `context/phases` file with what was built, how, and which files changed. `context/phases/` is gitignored.

### Commands

- `cargo build` / `cargo test` / `cargo clippy --all-targets`: Cargo workspace under `crates/`.
- `cargo test -p <crate> <test_name>`: run a single test.
- `cargo run -p cli --release --features coreml -- transcribe [--wav <file>] [--save <file>] [--repeat N]`: record from the mic (Enter stops) or read a WAV, transcribe, print the text and timings. Other flags: `--model`, `--cpu`, `--language`, `--threads`, `--prompt`, `--no-flash-attn`, `--audio-ctx full|auto|N`, `--profile`. Remote STT instead of a local model: `--url <base> --remote-model <name> [--api-key-env VAR]` (the key is read from the env var, never argv).
- `cargo run -p cli -- detect <file|folder|url> [--role stt|llm]` / `detect --scan <dir>`: show what model auto-detection makes of an input. `cargo run -p cli -- models <url> [--api-key-env VAR]`: list an OpenAI-compatible endpoint's models.
- `cargo run -p cli --release -- llm (--gguf <file> [--server <bin>] [--ctx N] [--cpu] | --url <base> [--remote-model M] [--api-key-env VAR]) [--system <text>] [--stream] [--repeat N] [--no-think] <text>`: send one chat to a local `.gguf` (served by the llama-server sidecar) or a remote endpoint; prints the reply, startup time, elapsed, tokens, tok/s and finish_reason. The binary comes from `--server`, `AKS_LLAMA_SERVER`, next to the exe, `PATH`, or (debug builds only) `crates/app/binaries/llama/`.
- `scripts/fetch-llama-server.sh [macos-arm64|win-vulkan-x64|win-cpu-x64]`: download the pinned, sha256-checked llama.cpp release into `crates/app/binaries/llama/` (gitignored). Bundling it: `cargo tauri build --config crates/app/tauri.llama.conf.json` (ships the folder as the `llama/` resource).
- Build prerequisite: `cmake` (whisper-rs-sys compiles whisper.cpp).
- Models live in `models/` (gitignored): `ggml-large-v3-turbo-q5_0.bin` plus `ggml-large-v3-turbo-encoder.mlmodelc/` for Core ML. The first Core ML load spends about 16 s compiling for the Neural Engine.
- `cargo test -p cli --release --features metal --test e2e_rewrite -- --ignored --nocapture --test-threads=1`: end-to-end acceptance (real whisper + Qwen3 sidecar through the pipeline: LLM latency, raw mode, fallbacks). `cargo test -p aks-llm --release --test rewrite_real -- --ignored --nocapture --test-threads=1`: rewrite eval (needs `AKS_LLAMA_SERVER` or the fetched binary).
- `cargo run -p cli -- eval` (planned): score STT and cleanup against the personal eval set (`context/phases/eval-ongoing.md`).
- `cargo run -p aks-app --features coreml` (or `metal`): run the desktop tray app (no Node build step; the UI is static files in `crates/app/ui`). `AKS_CONFIG=<file>` overrides the config path (default: OS app-data dir `config.toml`); `RUST_LOG` sets the log level.
- App data: logs go to `~/Library/Logs/aks_whisper` (macOS) or `<data_local_dir>/logs`, daily rotation, 7 kept, override with `AKS_LOG_DIR`; dictation history is `<data dir>/history/history.json` (+ `audio/` if keep-audio is on), override with `AKS_HISTORY_DIR`. Settings has an "Export logs" button.
- `scripts/macos-dev-signing.sh create` once, then `scripts/macos-dev-signing.sh run --features metal`: sign dev builds with a stable self-signed identity so macOS permissions survive rebuilds.
- `python3 crates/app/scripts/gen_icons.py`: regenerate app and tray icons from the logo mark (stdlib only). `python3 crates/app/scripts/gen_brand_extras.py` (needs Pillow): DMG background, NSIS art, and website favicons into the gitignored `website/public/` (the OG card is `website/scripts/gen_og.py`). Brand sources: `assets/brand/` (logo SVG, Alegreya Sans); the look is the riso style in `context/website-style-guide.md`.
- Updates (T2): `scripts/release.sh [--dry-run] <x.y.z>` (from a clean, up-to-date `main`: bumps `[workspace.package] version`, rolls `CHANGELOG.md` `[Unreleased]` into `## [x.y.z] - date`, commits `release vX.Y.Z`, tags, then asks before pushing `main` + tag, which triggers the release workflow). `scripts/changelog-section.sh <x.y.z>` prints one version's notes. The in-app updater (`crates/app/src/updater.rs`, state shared by tray and Settings → About & updates) reads `plugins.updater` in `crates/app/tauri.conf.json`: endpoints are the Worker (`https://aks-whisper.akshitdg-7564.workers.dev/api/update/{{target}}/{{arch}}/{{current_version}}`) then GitHub `releases/latest/download/latest.json`. `pubkey` holds the maintainer's minisign public key (from `cargo tauri signer generate`); if it is ever reset to the placeholder `REPLACE_WITH_MINISIGN_PUBLIC_KEY` the app shows "Updates aren't configured in this build" and never contacts the network. `createUpdaterArtifacts` lives in `crates/app/tauri.release.conf.json` (CI passes `--config`; it needs `TAURI_SIGNING_PRIVATE_KEY`), so plain `cargo tauri build` works without the key. `[updates] auto_check` (default true) controls the 10 s-after-launch + every-6 h check in release builds; checks never install.
- Packaging (T3): `scripts/build-release.sh [--identity NAME] [--updater]` builds the macOS `.app` + `.dmg` locally like CI (fetch llama, `scripts/macos-sign-resources.sh <identity>` signs the sidecar Mach-O files, `cargo tauri build --features metal`, then `codesign --verify --deep --strict` and prints the designated requirement). Needs `cargo install tauri-cli --version "^2" --locked`. macOS releases use a stable self-signed identity (hardened runtime off, no notarization); `scripts/macos-dev-signing.sh create-release <out.p12>` makes the CI "aks_whisper Release" identity (losing it resets users' permissions). Per-platform bundle config is automatic (`crates/app/tauri.{macos,windows}.conf.json`: targets, DMG layout, NSIS art); `--config` files carry fetched/secret bits (`tauri.llama.conf.json`, `tauri.release.conf.json`, `tauri.vulkan.conf.json`). Windows: `scripts/fetch-vulkan-loader.ps1` pins LunarG's `vulkan-1.dll` (shipped beside the exe so the Vulkan build starts with no GPU runtime; whisper falls back to CPU); CI's `windows-vulkan` job smoke-tests this. Header of `build-release.sh` has the exact CI command lines; on CI set `TAURI_BUNDLER_DMG_IGNORE_CI=true` or the DMG gets no layout. Third-party licenses: `THIRD_PARTY_NOTICES.md`.
- Release CI (T4): `.github/workflows/release.yml` runs on a `v*` tag push (or `workflow_dispatch` with `tag`). `prepare` checks the tag equals `[workspace.package] version` and creates a draft release with the CHANGELOG section as notes; `macos` (macos-15) imports `MACOS_CERT_P12`/`MACOS_CERT_PASSWORD` into a temp keychain and runs `scripts/build-release.sh --identity "aks_whisper Release" --updater`, uploading `aks_whisper_<v>_aarch64.{dmg,app.tar.gz,app.tar.gz.sig}`; `windows` runs the no-GPU Vulkan smoke test, then `cargo tauri build` (llama + vulkan + release configs) and uploads `*_x64-setup.exe` + `.sig`; `publish` builds `latest.json` + the Worker payload with `scripts/make-latest-json.sh`, un-drafts the release, then POSTs `release-payload.json` to `${SITE_URL}/api/admin/releases` (bearer `RELEASE_API_TOKEN`; skipped with a warning while `vars.SITE_URL` or the secret is unset, since clients fall back to GitHub's `latest.json`). Secrets: `TAURI_SIGNING_PRIVATE_KEY(_PASSWORD)`, `MACOS_CERT_P12`, `MACOS_CERT_PASSWORD` (all set; the minisign key was regenerated 2026-12-08, before the first release, so back up the new one), `RELEASE_API_TOKEN` and variable `SITE_URL` (set 2026-12-08 with the Worker). Release builds set `GGML_NATIVE=OFF` so whisper.cpp targets a fixed CPU baseline (Apple M1 / x64 AVX2), not the build machine's. **Back up the minisign private key and the `.p12` offline**: losing the key strands every install on its current version, losing the `.p12` resets users' macOS permissions on the next update.
- Website / Worker (T5–T7, `website/` is gitignored and deployed locally — back it up separately): run from `website/`: `npm run dev` (local Worker + static site; copy `.dev.vars.example` → `.dev.vars` and run `npm run db:migrate:local` once), `npm test` (Vitest in Workers pool against local D1), `npm run typecheck`, `npm run types` (regenerates `worker-configuration.d.ts`), `npm run ship` (runs `npm test`, applies remote D1 migrations, and deploys with `wrangler deploy`). `python3 -I website/scripts/gen_og.py` regenerates `website/public/og.png`. Kill switch for a bad release: `POST ${SITE_URL}/api/admin/releases/<v>/pull` (or `/restore`) with `Authorization: Bearer $RELEASE_API_TOKEN`.
- GPU features (on `cli`/`aks-app`/`aks-stt`, none by default): `metal` (`coreml` implies `metal`) on macOS; `vulkan` on Windows, which needs the Vulkan SDK to build. CPU is the fallback.

### Architecture (big picture)

Pipeline: hotkey down → mic capture with ~300 ms pre-roll → hotkey up → VAD trim → STT → deterministic cleanup → LLM rewrite (optional) → paste into the focused field. **When the LLM times out, errors, or produces output that fails the guardrails, the app pastes the raw transcript instead. LLM failure must never block insertion.**

Crates: `core` (state machine, traits, config, model registry), `audio`, `stt`, `download`, `platform` (`macos.rs` / `windows.rs`), `app` (Tauri), `cli`, `llm` (chat client, sidecar).

Models are registered per role (STT / LLM) in `config.toml` (`[models]`); the app hot-swaps the active STT engine through `aks_stt::load_engine` and rolls the selection back if a load fails. Downloads go to `<OS data dir>/models`. Endpoint API keys live in the OS keychain (service `dev.aks.whisper`, user = model entry id), never in the config.

Key design decisions. Don't undo them without updating `context`:
- **Pluggable models.** The `SttEngine` trait (and the planned `LlmEngine`) sit behind auto-detection of the file, folder, or URL the user supplies:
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
- **The overlay must never take focus.** On macOS use a non-activating `NSPanel` (`tauri-nspanel`); on Windows use `WS_EX_NOACTIVATE`. Otherwise the paste lands in the wrong window. Implemented in `crates/app/src/overlay.rs`: `tauri-nspanel` needs the tauri `macos-private-api` feature and `"macOSPrivateApi": true` in `tauri.conf.json` to stay in sync; `ui.overlay.enabled = false` is the escape hatch.
- **Vocabulary and per-app rules live in `config.toml`.** `[vocabulary] words` feed the STT `initial_prompt` (capped at 500 chars); `[apps]` rules map a bundle id / exe name to Raw, Clean or Structured (terminals and IDEs default to Raw); `rewrite.dictionary` replacements are re-applied after the LLM. History and config writes go through `fsutil::write_atomic`.
- **Push-to-talk hotkeys** use low-level hooks: `CGEventTap` on macOS, `WH_KEYBOARD_LL` on Windows. `tauri-plugin-global-shortcut` handles regular key combos.
- **Distribution and updates (D1 / D5 / D7):**
  - **D1 (GitHub Releases as asset store):** Installers and updater bundles live on GitHub Releases, not R2. The Cloudflare Worker (`aks-whisper.akshitdg-7564.workers.dev`) + D1 serves `/download/{mac,windows}` (302 redirects), `/api/update/:target/:arch/:current`, `/api/latest`, `/api/releases`, and stores only anonymous per-day counts (no PII).
  - **D5 (Stable self-signed macOS certificate):** macOS releases are signed with a stable self-signed identity (`"aks_whisper Release"`, hardened runtime off, no notarization) so the designated requirement stays pinned to the cert leaf and macOS TCC permissions (Microphone, Accessibility, Input Monitoring) survive updates.
  - **D7 (Minisign-verified updater with failover):** `tauri-plugin-updater` verifies every update against the minisign public key compiled into `crates/app/tauri.conf.json`. Endpoints try the Worker first (giving us the `/pull` kill switch) and fall back to GitHub's `latest.json`.
  - **Don't lose the keys:** Keep offline backups of the minisign private key (`TAURI_SIGNING_PRIVATE_KEY`) and the macOS release `.p12` (`MACOS_CERT_P12`). Losing the minisign key strands every existing install on its current version; losing the `.p12` resets users' macOS permissions on the next update.

### CI and Windows testing

`.github/workflows/ci.yml` builds, lints, and tests on macOS arm64 and Windows x64 (CPU), plus a Vulkan build check. Tests that need model files skip themselves in CI. VM, GPU-hardware, and release testing for Windows are deferred; the plan is in `context/windows-testing.md`.

## Platform gotchas

- On macOS, the app needs the Microphone, Accessibility, and Input Monitoring permissions. These reset on every rebuild unless dev builds are signed with a stable identity.
- macOS Secure Input (`IsSecureEventInputEnabled()`) blocks the key hooks and paste. Detect it and tell the user.
- The app can't ship on the Mac App Store, because the sandbox blocks the input hooks. Distribution is currently a self-signed `.dmg` on GitHub Releases (Apple Developer ID signing and notarization are deferred).
- On Windows, input can't be injected into elevated (admin) windows because of UIPI.
