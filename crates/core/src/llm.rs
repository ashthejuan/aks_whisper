//! The LLM rewrite interface: modes, per-call context, failure reasons and the engine trait.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::AbortFlag;

/// How much the transcript is rewritten.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewriteMode {
    /// No LLM; paste the pre-passed transcript.
    Raw,
    /// Light cleanup: grammar, punctuation, false starts.
    #[default]
    Clean,
    /// Cleanup plus structure (lists, paragraphs).
    Structured,
}

/// Per-call context for [`LlmEngine::rewrite`].
#[derive(Debug, Clone)]
pub struct RewriteCtx {
    /// Rewrite mode. `Raw` never reaches an engine.
    pub mode: RewriteMode,
    /// Time allowed for the whole rewrite, including any sidecar wait.
    pub budget: Duration,
    /// Cooperative cancellation.
    pub abort: Option<AbortFlag>,
    /// Frontmost app id, for later per-app styles.
    pub app: Option<String>,
}

impl Default for RewriteCtx {
    fn default() -> Self {
        Self {
            mode: RewriteMode::Clean,
            budget: Duration::from_secs(2),
            abort: None,
            app: None,
        }
    }
}

/// Why the raw (pre-passed) text was used instead of an LLM rewrite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum Fallback {
    /// The budget ran out.
    Timeout,
    /// The user cancelled.
    Aborted,
    /// Server not ready or startable, connect error, auth failure.
    Unavailable(String),
    /// A guardrail refused the output: name plus short detail, e.g. `length_ratio 2.3`.
    Rejected(String),
    /// Any other failure.
    Error(String),
}

impl std::fmt::Display for Fallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Timeout => f.write_str("timed out"),
            Self::Aborted => f.write_str("aborted"),
            Self::Unavailable(m) => write!(f, "unavailable: {m}"),
            Self::Rejected(m) => write!(f, "rejected: {m}"),
            Self::Error(m) => write!(f, "error: {m}"),
        }
    }
}

impl std::error::Error for Fallback {}

/// A text-rewriting model. Implementations must never block insertion: any failure is a
/// [`Fallback`], after which the caller pastes the raw text.
pub trait LlmEngine: Send + Sync {
    /// Human-readable engine/model name.
    fn name(&self) -> &str;

    /// Rewrite `text` (already pre-passed). Never panics; returns within about `ctx.budget`.
    fn rewrite(&self, text: &str, ctx: &RewriteCtx) -> Result<String, Fallback>;

    /// Start loading in the background (hotkey down). Default: no-op.
    fn prewarm(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctx_defaults() {
        let c = RewriteCtx::default();
        assert_eq!(c.mode, RewriteMode::Clean);
        assert_eq!(c.budget, Duration::from_secs(2));
        assert!(c.abort.is_none() && c.app.is_none());
    }

    #[test]
    fn mode_serde() {
        for (m, s) in [
            (RewriteMode::Raw, "\"raw\""),
            (RewriteMode::Clean, "\"clean\""),
            (RewriteMode::Structured, "\"structured\""),
        ] {
            assert_eq!(serde_json::to_string(&m).unwrap(), s);
            assert_eq!(serde_json::from_str::<RewriteMode>(s).unwrap(), m);
        }
        assert_eq!(RewriteMode::default(), RewriteMode::Clean);
    }

    #[test]
    fn fallback_serde_round_trip() {
        for f in [
            Fallback::Timeout,
            Fallback::Aborted,
            Fallback::Unavailable("refused".into()),
            Fallback::Rejected("length_ratio 2.3".into()),
            Fallback::Error("boom".into()),
        ] {
            let json = serde_json::to_string(&f).unwrap();
            assert_eq!(serde_json::from_str::<Fallback>(&json).unwrap(), f);
        }
        assert_eq!(
            serde_json::to_string(&Fallback::Rejected("x".into())).unwrap(),
            r#"{"kind":"rejected","detail":"x"}"#
        );
    }

    #[test]
    fn fallback_display_is_short() {
        assert_eq!(Fallback::Timeout.to_string(), "timed out");
        assert_eq!(
            Fallback::Rejected("len".into()).to_string(),
            "rejected: len"
        );
    }

    struct Echo;
    impl LlmEngine for Echo {
        fn name(&self) -> &str {
            "echo"
        }
        fn rewrite(&self, text: &str, _: &RewriteCtx) -> Result<String, Fallback> {
            Ok(text.to_string())
        }
    }

    #[test]
    fn trait_is_object_safe_with_default_prewarm() {
        let e: Box<dyn LlmEngine> = Box::new(Echo);
        e.prewarm();
        assert_eq!(e.rewrite("hi", &RewriteCtx::default()).unwrap(), "hi");
    }
}
