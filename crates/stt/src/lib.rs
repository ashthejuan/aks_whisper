//! Speech-to-text engines and model detection, implementing [`aks_core::SttEngine`].
//!
//! # Features
//! No default features (CPU only). GPU backends are opt-in and forwarded to `whisper-rs`:
//! `metal` and `coreml` (macOS), `vulkan` (Windows/Linux), `cuda` (NVIDIA).
//! **macOS builds should pass `--features metal`**; whisper-rs-sys does not enable
//! Metal automatically.

pub mod detect;
pub mod factory;
pub mod gguf;
pub mod openai;
mod whisper;

#[cfg(test)]
mod test_server;

pub use detect::{DetectError, detect, known_model_dirs, scan_folder};
pub use factory::{SttSpec, load_engine, spec_for_entry};
pub use openai::{OpenAiConfig, OpenAiSttEngine, list_models};
pub use whisper::{
    AudioCtx, EncoderTiming, HAS_GPU_BACKEND, WhisperConfig, WhisperCppEngine, system_info,
};
