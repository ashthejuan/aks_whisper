//! What the app is doing right now, reduced to one status line and one tray glyph.
//!
//! Pure data: the UI updater thread owns the mutations, the tray and windows render
//! [`StatusView`].

use aks_core::{ModelBackend, PipelineState, RewriteResult};
use serde::Serialize;

/// Longest status line shown in the tray menu; longer messages are cut with an ellipsis.
const MAX_LINE_CHARS: usize = 64;

/// State of the speech model.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ModelStatus {
    /// No speech model selected (and no dev default found).
    Missing,
    /// Loading on a background thread; `name` is the entry's display name.
    Loading { name: String },
    /// Loaded and handed to the pipeline.
    Ready { name: String, load_ms: u64 },
    /// The last load failed.
    Failed { message: String },
}

/// Timing of the last inserted transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LastTranscript {
    pub chars: usize,
    pub audio_ms: u64,
    pub stt_ms: u64,
    pub total_ms: u64,
}

/// The rewrite model as last built (see `llm.rs`), plus the last rewrite outcome.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RewriteStatus {
    /// Display name of the active LLM entry, if one is set.
    pub model: Option<String>,
    /// Its backend.
    pub backend: Option<ModelBackend>,
    /// Why no engine could be built (e.g. "llama-server not found").
    pub error: Option<String>,
    /// What the rewrite step did for the last transcript (never contains text).
    pub last: Option<RewriteResult>,
}

/// A condition that blocks inserting text and stays shown until it clears.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InsertProblem {
    /// macOS Secure Input is on.
    SecureInput,
    /// macOS Accessibility permission is missing.
    NoAccessibility,
}

/// Which tray icon to show.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Glyph {
    Idle,
    Recording,
    Busy,
    /// Dictation cannot work right now (see the status line).
    Error,
}

/// Everything that feeds the status line.
#[derive(Debug, Clone, PartialEq)]
pub struct Status {
    pub pipeline: PipelineState,
    pub model: ModelStatus,
    pub mic_error: Option<String>,
    /// The OS denied microphone access (macOS).
    pub mic_denied: bool,
    /// Set when the configured hotkey cannot work (bad trigger, hook refused, combo taken).
    pub hotkey_error: Option<String>,
    /// Sticky: shown until the condition clears (re-checked by the UI thread).
    pub insert_problem: Option<InsertProblem>,
    /// Short-lived message (last error, no speech), with its id for expiry.
    pub notice: Option<(u64, String)>,
    pub last: Option<LastTranscript>,
    pub rewrite: RewriteStatus,
}

impl Default for Status {
    fn default() -> Self {
        Self {
            pipeline: PipelineState::Idle,
            model: ModelStatus::Missing,
            mic_error: None,
            mic_denied: false,
            hotkey_error: None,
            insert_problem: None,
            notice: None,
            last: None,
            rewrite: RewriteStatus::default(),
        }
    }
}

/// Serializable snapshot for the windows (`status` event / `pipeline_state` command).
#[derive(Debug, Clone, Serialize)]
pub struct StatusView {
    pub line: String,
    pub pipeline: PipelineState,
    pub model: ModelStatus,
    pub mic_error: Option<String>,
    pub mic_denied: bool,
    pub hotkey_error: Option<String>,
    pub insert_problem: Option<InsertProblem>,
    pub notice: Option<String>,
    pub last: Option<LastTranscript>,
    pub rewrite: RewriteStatus,
}

impl Status {
    /// The one-line summary, most urgent first: an active recording/transcription, then a
    /// sticky insert problem, then a fresh notice, then anything that stops dictation from
    /// working, then "Ready".
    pub fn line(&self) -> String {
        let line = match &self.pipeline {
            PipelineState::Recording => "Recording…".to_string(),
            PipelineState::Transcribing => "Transcribing…".to_string(),
            PipelineState::Rewriting => "Rewriting…".to_string(),
            PipelineState::Inserting => "Inserting…".to_string(),
            _ => self.idle_line(),
        };
        truncate(&line, MAX_LINE_CHARS)
    }

    fn idle_line(&self) -> String {
        match self.insert_problem {
            Some(InsertProblem::SecureInput) => {
                return "Secure input on — dictation paused".into();
            }
            Some(InsertProblem::NoAccessibility) => {
                return "Accessibility needed — open Permissions…".into();
            }
            None => {}
        }
        if let Some((_, n)) = &self.notice {
            return n.clone();
        }
        match &self.model {
            ModelStatus::Missing => return "No model — open Settings".into(),
            ModelStatus::Loading { .. } => return "Loading model…".into(),
            ModelStatus::Failed { message } => return format!("Model error: {message}"),
            ModelStatus::Ready { .. } => {}
        }
        if let Some(e) = &self.hotkey_error {
            return format!("Hotkey unavailable: {e}");
        }
        if self.mic_denied {
            return "Microphone permission needed — open Permissions…".into();
        }
        if let Some(e) = &self.mic_error {
            return format!("Microphone unavailable: {e}");
        }
        "Ready".into()
    }

    /// Whether something stops dictation from working until the user acts.
    pub fn blocked(&self) -> bool {
        self.insert_problem.is_some()
            || matches!(
                self.model,
                ModelStatus::Missing | ModelStatus::Failed { .. }
            )
            || self.hotkey_error.is_some()
            || self.mic_denied
            || self.mic_error.is_some()
    }

    /// Tray icon for the current state.
    pub fn glyph(&self) -> Glyph {
        match self.pipeline {
            PipelineState::Recording => Glyph::Recording,
            PipelineState::Transcribing | PipelineState::Rewriting | PipelineState::Inserting => {
                Glyph::Busy
            }
            _ if self.blocked() => Glyph::Error,
            _ => Glyph::Idle,
        }
    }

    /// Snapshot for the UI.
    pub fn view(&self) -> StatusView {
        StatusView {
            line: self.line(),
            pipeline: self.pipeline.clone(),
            model: self.model.clone(),
            mic_error: self.mic_error.clone(),
            mic_denied: self.mic_denied,
            hotkey_error: self.hotkey_error.clone(),
            insert_problem: self.insert_problem,
            notice: self.notice.as_ref().map(|(_, n)| n.clone()),
            last: self.last,
            rewrite: self.rewrite.clone(),
        }
    }
}

/// Cut `s` to at most `max` characters, ending with `…` when shortened.
fn truncate(s: &str, max: usize) -> String {
    let first_line = s.lines().next().unwrap_or_default();
    if first_line.chars().count() <= max && first_line.len() == s.len() {
        return s.to_string();
    }
    let mut out: String = first_line.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready() -> Status {
        Status {
            model: ModelStatus::Ready {
                name: "m".into(),
                load_ms: 1,
            },
            ..Status::default()
        }
    }

    #[test]
    fn default_is_missing_model() {
        assert_eq!(Status::default().line(), "No model — open Settings");
    }

    #[test]
    fn priority_order() {
        let mut s = ready();
        assert_eq!(s.line(), "Ready");
        s.mic_error = Some("no device".into());
        assert_eq!(s.line(), "Microphone unavailable: no device");
        s.mic_denied = true;
        assert_eq!(s.line(), "Microphone permission needed — open Permissions…");
        s.hotkey_error = Some("grant Input Monitoring".into());
        assert!(s.line().starts_with("Hotkey unavailable"));
        s.model = ModelStatus::Loading { name: "x".into() };
        assert_eq!(s.line(), "Loading model…");
        s.notice = Some((1, "No speech detected".into()));
        assert_eq!(s.line(), "No speech detected");
        s.insert_problem = Some(InsertProblem::NoAccessibility);
        assert_eq!(s.line(), "Accessibility needed — open Permissions…");
        assert_eq!(s.glyph(), Glyph::Error);
        s.pipeline = PipelineState::Recording;
        assert_eq!(s.line(), "Recording…");
        assert_eq!(s.glyph(), Glyph::Recording);
        s.pipeline = PipelineState::Inserting;
        assert_eq!(s.glyph(), Glyph::Busy);
        s.pipeline = PipelineState::Rewriting;
        assert_eq!(s.line(), "Rewriting…");
        assert_eq!(s.glyph(), Glyph::Busy);
        s.pipeline = PipelineState::Idle;
        assert_eq!(s.glyph(), Glyph::Error);
        let mut r = ready();
        assert_eq!(r.glyph(), Glyph::Idle);
        r.insert_problem = Some(InsertProblem::SecureInput);
        assert_eq!(r.line(), "Secure input on — dictation paused");
        assert_eq!(Status::default().glyph(), Glyph::Error, "no model");
    }

    #[test]
    fn long_lines_are_truncated() {
        let mut s = ready();
        s.notice = Some((1, "x".repeat(200)));
        let line = s.line();
        assert_eq!(line.chars().count(), MAX_LINE_CHARS);
        assert!(line.ends_with('…'));
        s.notice = Some((1, "first\nsecond".into()));
        assert_eq!(s.line(), "first…");
    }

    #[test]
    fn view_serializes() {
        let v = serde_json::to_value(ready().view()).unwrap_or_default();
        assert_eq!(v["line"], "Ready");
        assert_eq!(v["model"]["state"], "ready");
        assert_eq!(v["pipeline"]["state"], "idle");
        assert!(v["rewrite"]["last"].is_null());
        let mut s = ready();
        s.rewrite.last = Some(RewriteResult::Rewritten { llm_ms: 12 });
        s.rewrite.backend = Some(ModelBackend::LlamaServer);
        let v = serde_json::to_value(s.view()).unwrap_or_default();
        assert_eq!(v["rewrite"]["last"]["kind"], "rewritten");
        assert_eq!(v["rewrite"]["backend"], "llama_server");
    }
}
