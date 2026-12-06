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

/// Expected output tokens covered by the configured base budget before length scaling kicks in.
const BASE_BUDGET_TOKENS: f64 = 80.0;
/// Extra time granted per expected token above [`BASE_BUDGET_TOKENS`] at a 2 s base budget
/// (20 ms/token = 50 tok/s allowance).
const EXTRA_MS_PER_TOKEN: f64 = 20.0;
/// Ceiling for length-scaled budgets (a higher user-configured `base` is never shrunk).
const MAX_SCALED_BUDGET: Duration = Duration::from_secs(10);

/// Effective rewrite budget for `text`: starts at `base` (for short dictations) and scales up
/// with expected output length for longer transcripts, capped at `base.max(10 s)`.
///
/// Budgets below 2 s scale proportionally so tight user/test timeouts stay tight.
pub fn scaled_rewrite_budget(base: Duration, text: &str, mode: RewriteMode) -> Duration {
    let mut est_tokens = text.chars().count() as f64 / 3.5 * 1.1 + 8.0;
    if mode == RewriteMode::Structured {
        est_tokens *= 1.3;
    }
    let extra_tokens = (est_tokens - BASE_BUDGET_TOKENS).max(0.0);
    if extra_tokens <= 0.0 {
        return base;
    }
    let scale = (base.as_secs_f64() / 2.0).min(1.0);
    let extra_secs = extra_tokens * (EXTRA_MS_PER_TOKEN / 1000.0) * scale;
    let extra = if extra_secs.is_finite() && extra_secs > 0.0 {
        Duration::from_secs_f64(extra_secs.min(MAX_SCALED_BUDGET.as_secs_f64()))
    } else {
        Duration::ZERO
    };
    let cap = base.max(MAX_SCALED_BUDGET);
    base.saturating_add(extra).min(cap)
}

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

    #[test]
    fn scaled_budget_keeps_short_text_at_base_and_scales_long_text() {
        let base = Duration::from_secs(2);
        // Short text stays at base.
        assert_eq!(
            scaled_rewrite_budget(base, "hello world", RewriteMode::Clean),
            base
        );
        // 522-char Structured dictation (~223 est tokens) gets ~4.8 s instead of 2 s.
        let med = "a".repeat(522);
        let med_budget = scaled_rewrite_budget(base, &med, RewriteMode::Structured);
        assert!(
            med_budget > Duration::from_millis(4500) && med_budget < Duration::from_millis(5500),
            "{med_budget:?}"
        );
        // Huge text is capped at MAX_SCALED_BUDGET (10 s).
        let huge = "a".repeat(10_000);
        assert_eq!(
            scaled_rewrite_budget(base, &huge, RewriteMode::Structured),
            MAX_SCALED_BUDGET
        );
        // A higher user budget is never shrunk.
        let big = Duration::from_secs(20);
        assert_eq!(scaled_rewrite_budget(big, &huge, RewriteMode::Clean), big);
        // Duration::MAX never panics or overflows.
        assert_eq!(
            scaled_rewrite_budget(Duration::MAX, &huge, RewriteMode::Clean),
            Duration::MAX
        );
    }
}
