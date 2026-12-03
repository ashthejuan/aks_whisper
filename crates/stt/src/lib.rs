//! Whisper.cpp speech-to-text engine (`whisper-rs`), implementing [`aks_core::SttEngine`].
//!
//! # Features
//! No default features (CPU only). GPU backends are opt-in and forwarded to `whisper-rs`:
//! `metal` and `coreml` (macOS), `vulkan` (Windows/Linux), `cuda` (NVIDIA).
//! **macOS builds should pass `--features metal`**; whisper-rs-sys does not enable
//! Metal automatically.

use std::path::Path;
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};

use aks_core::{AbortFlag, SttEngine, SttOpts};
use anyhow::{Context, Result, anyhow};
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

const MAX_THREADS: usize = 8;

/// Whether a GPU backend (Metal/Vulkan/CUDA) is compiled into whisper.cpp.
pub const HAS_GPU_BACKEND: bool =
    cfg!(any(feature = "metal", feature = "vulkan", feature = "cuda"));

/// Encoder frames per second of audio (1500 frames cover whisper's 30 s window).
const FRAMES_PER_SEC: f64 = 50.0;
/// Full encoder context (30 s).
const FULL_AUDIO_CTX: u32 = 1500;
/// Extra frames added by [`AudioCtx::Auto`] beyond the clip length (~2.5 s). Tighter
/// padding made turbo repeat the last phrase in Phase 0 tests.
const AUTO_AUDIO_CTX_PAD: u32 = 128;
/// Smallest context [`AudioCtx::Auto`] uses (~10 s). Below ~450 frames turbo repeated
/// short (1–2 s) utterances in Phase 0 tests.
const AUTO_AUDIO_CTX_MIN: u32 = 512;

/// How much of whisper's 30 s encoder window to compute.
///
/// The encoder always processes a fixed window; shrinking it to the clip length cuts
/// encode time roughly linearly, but whisper was trained on the full window, so a
/// reduced context can change the transcript. Ignored by the Core ML encoder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AudioCtx {
    /// Full 30 s window (whisper default, most accurate).
    #[default]
    Full,
    /// Clip length plus padding, at least ~10 s, capped at the full window.
    Auto,
    /// Fixed number of encoder frames (50 per second of audio).
    Frames(u32),
}

impl AudioCtx {
    /// Encoder frames to request for a clip of `n_samples` (0 = whisper default).
    fn frames(self, n_samples: usize) -> u32 {
        match self {
            Self::Full => 0,
            Self::Frames(n) => n.min(FULL_AUDIO_CTX),
            Self::Auto => {
                let secs = n_samples as f64 / f64::from(aks_core::SAMPLE_RATE);
                // Saturating float->int cast; clips are far below u32::MAX frames.
                let frames = (secs * FRAMES_PER_SEC).ceil() as u32;
                frames
                    .saturating_add(AUTO_AUDIO_CTX_PAD)
                    .clamp(AUTO_AUDIO_CTX_MIN, FULL_AUDIO_CTX)
            }
        }
    }
}

/// Load-time configuration for [`WhisperCppEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WhisperConfig {
    /// Use the compiled GPU backend (Metal/Vulkan/CUDA). CPU otherwise.
    pub use_gpu: bool,
    /// Flash attention. ~12% faster on Metal, but ~1.6x slower on CPU (Phase 0, M5).
    pub flash_attn: bool,
    /// Encoder context size used for each transcription.
    pub audio_ctx: AudioCtx,
}

impl WhisperConfig {
    /// Recommended defaults: GPU only if requested and a GPU backend is compiled in,
    /// flash attention only on GPU, full audio context.
    pub fn new(use_gpu: bool) -> Self {
        let use_gpu = use_gpu && HAS_GPU_BACKEND;
        Self {
            use_gpu,
            flash_attn: use_gpu,
            audio_ctx: AudioCtx::Full,
        }
    }
}

/// Time spent in the mel spectrogram and encoder for one clip (see
/// [`WhisperCppEngine::profile_encoder`]).
#[derive(Debug, Clone, Copy)]
pub struct EncoderTiming {
    pub mel: Duration,
    pub encode: Duration,
}

/// Route whisper.cpp / ggml logs into `tracing` (once per process).
fn init_logging() {
    static ONCE: Once = Once::new();
    ONCE.call_once(whisper_rs::install_logging_hooks);
}

/// Description of the compiled whisper.cpp backends/CPU features.
pub fn system_info() -> String {
    // Hooks must be installed first: querying system info initializes ggml backends (Metal),
    // which logs to stderr otherwise.
    init_logging();
    whisper_rs::print_system_info().trim().to_string()
}

/// In-process whisper.cpp engine. The model stays loaded and a state is reused across calls.
pub struct WhisperCppEngine {
    name: String,
    audio_ctx: AudioCtx,
    // Declared before `_ctx` so the state drops first.
    state: Mutex<WhisperState>,
    _ctx: WhisperContext,
}

impl WhisperCppEngine {
    /// Load a ggml `.bin` model.
    ///
    /// With the `coreml` feature, whisper.cpp also loads `<stem>-encoder.mlmodelc` from
    /// the same folder (the quantization suffix is dropped: `ggml-large-v3-turbo-q5_0.bin`
    /// uses `ggml-large-v3-turbo-encoder.mlmodelc`) and falls back to ggml if it is missing.
    pub fn load(path: &Path, config: WhisperConfig) -> Result<Self> {
        if !path.is_file() {
            return Err(anyhow!("whisper model not found: {}", path.display()));
        }
        init_logging();
        let mut params = WhisperContextParameters::default();
        params.use_gpu(config.use_gpu).flash_attn(config.flash_attn);
        let ctx = WhisperContext::new_with_params(path, params)
            .with_context(|| format!("failed to load whisper model {}", path.display()))?;
        let state = ctx
            .create_state()
            .context("failed to create whisper state")?;
        let name = path
            .file_name()
            .map_or_else(|| "whisper".into(), |n| n.to_string_lossy().into_owned());
        Ok(Self {
            name: format!("whisper.cpp:{name}"),
            audio_ctx: config.audio_ctx,
            state: Mutex::new(state),
            _ctx: ctx,
        })
    }

    /// Run only the mel spectrogram and encoder on `pcm` and time them. Diagnostics only:
    /// the decoder share of a transcription is roughly its total minus these.
    pub fn profile_encoder(&self, pcm_16k_mono: &[f32], opts: &SttOpts) -> Result<EncoderTiming> {
        let threads = usize::try_from(thread_count(opts)).unwrap_or(1);
        let mut state = self.lock_state()?;
        let t = Instant::now();
        state
            .pcm_to_mel(pcm_16k_mono, threads)
            .context("mel failed")?;
        let mel = t.elapsed();
        let t = Instant::now();
        state.encode(0, threads).context("encode failed")?;
        Ok(EncoderTiming {
            mel,
            encode: t.elapsed(),
        })
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, WhisperState>> {
        self.state
            .lock()
            .map_err(|_| anyhow!("whisper state mutex poisoned"))
    }
}

fn thread_count(opts: &SttOpts) -> i32 {
    let n = opts.n_threads.unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(4, |n| n.get().min(MAX_THREADS))
    });
    i32::try_from(n.max(1)).unwrap_or(1)
}

/// Reject option strings whisper-rs would panic on (it converts them to `CString`
/// with `expect`).
fn check_opts(opts: &SttOpts) -> Result<()> {
    let has_nul = |s: &Option<String>| s.as_deref().is_some_and(|s| s.contains('\0'));
    if has_nul(&opts.language) {
        return Err(anyhow!("language must not contain a NUL byte"));
    }
    if has_nul(&opts.initial_prompt) {
        return Err(anyhow!("initial prompt must not contain a NUL byte"));
    }
    Ok(())
}

/// C trampoline for whisper's abort callback. `user_data` is a `*const AbortFlag`.
unsafe extern "C" fn abort_trampoline(user_data: *mut std::ffi::c_void) -> bool {
    // SAFETY: see `build_params`; the pointer is a live `&AbortFlag` for the whole call.
    let flag = unsafe { &*user_data.cast::<AbortFlag>() };
    flag.is_aborted()
}

fn build_params<'a>(opts: &'a SttOpts, audio_ctx: u32) -> FullParams<'a, 'a> {
    let mut p = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    p.set_n_threads(thread_count(opts));
    p.set_translate(false);
    p.set_no_timestamps(true);
    p.set_single_segment(true);
    p.set_print_special(false);
    p.set_print_progress(false);
    p.set_print_realtime(false);
    p.set_print_timestamps(false);
    p.set_suppress_blank(true);
    p.set_suppress_nst(true);
    // Each push-to-talk utterance is independent: never prompt with the previous one.
    p.set_no_context(true);
    p.set_audio_ctx(i32::try_from(audio_ctx).unwrap_or(0));
    p.set_language(opts.language.as_deref());
    if let Some(prompt) = opts.initial_prompt.as_deref().filter(|s| !s.is_empty()) {
        p.set_initial_prompt(prompt);
    }
    // Abort is polled by whisper.cpp between decoder steps and encoder graph nodes on ggml
    // backends. A Core ML encode is a single opaque call and cannot be interrupted mid-run;
    // the abort takes effect once it returns.
    //
    // We do not use whisper-rs 0.16's `set_abort_callback_safe`: its trampoline casts the
    // user data to the closure type while the data is really a `Box<dyn FnMut>`, which is
    // undefined behavior and made every encode "fail" with error -6. Instead the user data
    // points at the caller's `AbortFlag`, which `opts` keeps alive for the whole `full()`
    // call. Nothing is boxed or leaked.
    if let Some(flag) = opts.abort.as_ref() {
        // SAFETY: `flag` is borrowed from `opts` (lifetime 'a), which outlives the returned
        // params; the trampoline only reads through the pointer (atomic load) and never
        // mutates it; `whisper_full` runs on the calling thread within that lifetime.
        unsafe {
            p.set_abort_callback(Some(abort_trampoline));
            p.set_abort_callback_user_data(std::ptr::from_ref(flag).cast_mut().cast());
        }
    }
    p
}

impl SttEngine for WhisperCppEngine {
    fn name(&self) -> &str {
        &self.name
    }

    fn transcribe(&self, pcm_16k_mono: &[f32], opts: &SttOpts) -> Result<String> {
        if pcm_16k_mono.is_empty() {
            return Ok(String::new());
        }
        check_opts(opts)?;
        let audio_ctx = self.audio_ctx.frames(pcm_16k_mono.len());
        let mut state = self.lock_state()?;
        state
            .full(build_params(opts, audio_ctx), pcm_16k_mono)
            .context("whisper inference failed")?;
        if opts.abort.as_ref().is_some_and(AbortFlag::is_aborted) {
            return Err(anyhow!("transcription cancelled"));
        }
        let mut text = String::new();
        for seg in state.as_iter() {
            let s = seg.to_str_lossy().context("invalid segment text")?;
            text.push_str(&s);
        }
        Ok(text.trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_flash_attn_only_on_gpu() {
        let cpu = WhisperConfig::new(false);
        assert!(!cpu.use_gpu && !cpu.flash_attn);
        let gpu = WhisperConfig::new(true);
        assert_eq!(gpu.use_gpu, HAS_GPU_BACKEND);
        assert_eq!(gpu.flash_attn, HAS_GPU_BACKEND);
        assert_eq!(gpu.audio_ctx, AudioCtx::Full);
    }

    #[test]
    fn nul_in_opts_is_an_error_not_a_panic() {
        assert!(check_opts(&SttOpts::default()).is_ok());
        let bad_prompt = SttOpts {
            initial_prompt: Some("a\0b".into()),
            ..SttOpts::default()
        };
        assert!(check_opts(&bad_prompt).is_err());
        let bad_lang = SttOpts {
            language: Some("e\0n".into()),
            ..SttOpts::default()
        };
        assert!(check_opts(&bad_lang).is_err());
    }

    #[test]
    fn audio_ctx_frames() {
        assert_eq!(AudioCtx::Full.frames(160_000), 0);
        assert_eq!(AudioCtx::Frames(768).frames(1), 768);
        assert_eq!(AudioCtx::Frames(5000).frames(1), FULL_AUDIO_CTX);
        // 12 s -> 600 frames + pad.
        assert_eq!(AudioCtx::Auto.frames(16_000 * 12), 600 + AUTO_AUDIO_CTX_PAD);
        // Short clips get the floor.
        assert_eq!(AudioCtx::Auto.frames(16_000), AUTO_AUDIO_CTX_MIN);
        // Longer than the window is capped.
        assert_eq!(AudioCtx::Auto.frames(16_000 * 40), FULL_AUDIO_CTX);
    }
}
