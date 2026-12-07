//! Shared types and traits for aks_whisper.

pub mod apps;
pub mod cleanup;
pub mod config;
pub mod endpoint;
pub mod fsutil;
pub mod history;
pub mod hotkey;
pub mod llm;
pub mod models;
pub mod pipeline;
pub mod vocabulary;

pub use apps::{DEFAULT_APP_RULES, app_matches};
pub use cleanup::{PrepassOptions, Replacement, apply_replacements, clean_transcript, prepass};
pub use config::{
    AppRule, AppStylesConfig, AudioConfig, Config, HistoryConfig, HotkeyConfig, HotkeyMode,
    InsertMethod, InsertionConfig, OverlayConfig, OverlayPosition, PipelineConfig, RewriteConfig,
    SttConfig, UiConfig, UpdatesConfig, VocabularyConfig, is_english,
};
pub use hotkey::{ModifierKey, Trigger};
pub use llm::{Fallback, LlmEngine, RewriteCtx, RewriteMode, scaled_rewrite_budget};
pub use models::{
    ModelBackend, ModelDescriptor, ModelEntry, ModelRole, ModelsConfig, new_model_id,
};
pub use pipeline::{
    AppProbe, Command, EngineLoader, Pipeline, PipelineEvent, PipelineHandle, PipelineOptions,
    PipelineState, RewriteResult, SpeechAudio,
};
pub use vocabulary::{VOCAB_PROMPT_MAX_CHARS, VocabPrompt, build_prompt};

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Sample rate (Hz) expected by STT engines.
pub const SAMPLE_RATE: u32 = 16_000;

/// Cooperative cancellation flag shared between the pipeline worker and whoever
/// cancels (hotkey thread, UI). Cheap to clone.
#[derive(Debug, Clone, Default)]
pub struct AbortFlag(Arc<AtomicBool>);

impl AbortFlag {
    pub fn new() -> Self {
        Self::default()
    }
    /// Request cancellation.
    pub fn abort(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
    /// Whether cancellation was requested.
    pub fn is_aborted(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
    /// Clear the flag before starting a new utterance.
    pub fn reset(&self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Options for a single transcription call.
#[derive(Debug, Clone)]
pub struct SttOpts {
    /// ISO language code, or `None` for auto-detect.
    pub language: Option<String>,
    /// Thread count, or `None` for the engine default.
    pub n_threads: Option<usize>,
    /// Optional prompt to bias the decoder (names, jargon).
    pub initial_prompt: Option<String>,
    /// When set and aborted, the engine should stop as soon as it can and return an error.
    pub abort: Option<AbortFlag>,
}

impl Default for SttOpts {
    fn default() -> Self {
        Self {
            language: Some("en".to_string()),
            n_threads: None,
            initial_prompt: None,
            abort: None,
        }
    }
}

/// A speech-to-text engine.
pub trait SttEngine: Send + Sync {
    /// Human-readable engine/model name.
    fn name(&self) -> &str;

    /// Transcribe audio. Input is 16 kHz mono f32 in [-1, 1].
    fn transcribe(&self, pcm_16k_mono: &[f32], opts: &SttOpts) -> anyhow::Result<String>;
}

/// A microphone (or test double) that the pipeline worker starts and stops.
///
/// Implementations capture on their own thread (e.g. the cpal callback); these calls must
/// return quickly.
pub trait AudioSource: Send {
    /// Begin an utterance. Audio from the pre-roll buffer (if any) is included.
    fn start(&mut self) -> anyhow::Result<()>;
    /// End the utterance and return it as 16 kHz mono f32.
    fn stop(&mut self) -> anyhow::Result<Vec<f32>>;
    /// End the utterance and discard it.
    fn abort(&mut self);
}

/// Voice-activity detection used to trim silence before STT.
pub trait Vad: Send {
    /// Return the sub-slice of `pcm_16k_mono` that contains speech (with a little padding),
    /// or `None` when there is no speech at all (the pipeline then skips STT).
    fn trim<'a>(&self, pcm_16k_mono: &'a [f32]) -> Option<&'a [f32]>;
}

/// Where the final text goes (paste into the focused field, or a test double).
pub trait TextSink: Send {
    /// Insert `text`. To let the UI explain a failure, return an error built from
    /// [`InsertFailed`] (`anyhow::Error::new(InsertFailed(..))`); the pipeline downcasts it
    /// and reports [`PipelineEvent::InsertFailed`]. Other errors are reported as
    /// [`InsertFailure::Other`].
    fn insert(&mut self, text: &str) -> anyhow::Result<()>;
}

/// Why text could not be inserted.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "kind", content = "message", rename_all = "snake_case")]
pub enum InsertFailure {
    /// macOS Secure Input is on (a password field), so synthetic keys are blocked.
    SecureInput,
    /// The OS permission to post key events (macOS Accessibility) is missing.
    NoAccessibility,
    /// Anything else.
    Other(String),
}

impl std::fmt::Display for InsertFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SecureInput => f.write_str("secure input is on"),
            Self::NoAccessibility => f.write_str("accessibility permission is missing"),
            Self::Other(m) => f.write_str(m),
        }
    }
}

/// Error type a [`TextSink`] returns to classify a failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsertFailed(pub InsertFailure);

impl std::fmt::Display for InsertFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cannot insert text: {}", self.0)
    }
}

impl std::error::Error for InsertFailed {}

impl InsertFailure {
    /// Classify a sink error: an [`InsertFailed`] anywhere in the chain, else `Other`.
    pub fn classify(err: &anyhow::Error) -> Self {
        match err.downcast_ref::<InsertFailed>() {
            Some(InsertFailed(f)) => f.clone(),
            None => Self::Other(format!("{err:#}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_opts_are_english() {
        let o = SttOpts::default();
        assert_eq!(o.language.as_deref(), Some("en"));
        assert!(o.n_threads.is_none() && o.initial_prompt.is_none() && o.abort.is_none());
    }

    #[test]
    fn insert_failure_classification() {
        let e = anyhow::Error::new(InsertFailed(InsertFailure::SecureInput));
        assert_eq!(InsertFailure::classify(&e), InsertFailure::SecureInput);
        let e = anyhow::Error::new(InsertFailed(InsertFailure::NoAccessibility)).context("paste");
        assert_eq!(InsertFailure::classify(&e), InsertFailure::NoAccessibility);
        let e = anyhow::anyhow!("boom");
        assert_eq!(
            InsertFailure::classify(&e),
            InsertFailure::Other("boom".into())
        );
    }

    #[test]
    fn abort_flag_is_shared_between_clones() {
        let a = AbortFlag::new();
        let b = a.clone();
        assert!(!b.is_aborted());
        a.abort();
        assert!(b.is_aborted());
        b.reset();
        assert!(!a.is_aborted());
    }
}
