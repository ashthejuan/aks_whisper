//! Shared types and traits for aks_whisper.

/// Sample rate (Hz) expected by STT engines.
pub const SAMPLE_RATE: u32 = 16_000;

/// Options for a single transcription call.
#[derive(Debug, Clone)]
pub struct SttOpts {
    /// ISO language code, or `None` for auto-detect.
    pub language: Option<String>,
    /// Thread count, or `None` for the engine default.
    pub n_threads: Option<usize>,
    /// Optional prompt to bias the decoder (names, jargon).
    pub initial_prompt: Option<String>,
}

impl Default for SttOpts {
    fn default() -> Self {
        Self {
            language: Some("en".to_string()),
            n_threads: None,
            initial_prompt: None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_opts_are_english() {
        let o = SttOpts::default();
        assert_eq!(o.language.as_deref(), Some("en"));
        assert!(o.n_threads.is_none() && o.initial_prompt.is_none());
    }
}
