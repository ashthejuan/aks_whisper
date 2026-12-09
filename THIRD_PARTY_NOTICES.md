# Third-party notices

aks_whisper itself is MIT OR Apache-2.0. The release bundles contain these third-party
binaries and assets; each keeps its own license (copies ship in the bundle or this repo).

| Component | What it is | License |
| --- | --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server` and its ggml libraries, release `b12443`) | Local LLM sidecar, bundled as the `llama/` resource (license file: `llama/LICENSE`) | MIT |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) via `whisper-rs` | Speech-to-text, statically linked into the app | MIT |
| [Vulkan Loader](https://github.com/KhronosGroup/Vulkan-Loader) `vulkan-1.dll` (LunarG Vulkan Runtime 1.4.309.0), Windows only | Lets the Vulkan build start on PCs without a Vulkan runtime (CPU fallback); shipped next to the exe, license in `licenses/vulkan-loader-LICENSE.txt` | Apache-2.0 (with MIT components) |
| [Alegreya Sans](https://github.com/huertatipografica/Alegreya-Sans) (`assets/brand/fonts`, license `OFL-alegreyasans.txt` alongside) | Brand font used in the installer art and website | SIL Open Font License 1.1 |

Rust crates (Tauri, tokio, and others) are linked statically; their licenses are listed in
`Cargo.lock` and each crate's repository.

Whisper and Qwen model weights are not bundled: the app downloads them on first run from their
publishers (OpenAI Whisper weights under MIT as converted by ggml; Qwen3 under Apache-2.0).
