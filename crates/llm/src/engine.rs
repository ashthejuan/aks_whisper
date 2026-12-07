//! [`RewriteEngine`]: the [`LlmEngine`] that rewrites transcripts through a local
//! `llama-server` sidecar or a remote OpenAI-compatible endpoint.
//!
//! The whole call (sidecar wait + HTTP exchange) fits in `ctx.budget`; every failure becomes
//! a [`Fallback`] so the caller pastes the raw text.
//!
//! Before sending, the engine runs the pre-pass again with sentence-initial discourse markers
//! stripped ("okay so", "basically", …), which the small model otherwise keeps. It also
//! skips the request (as [`Fallback::Timeout`]) when the reply can't fit the remaining
//! budget: `expected_tokens_for(text)` at the observed decode speed (running average, initially
//! 80 tok/s) plus a fixed 80 ms overhead. Under the default 2 s budget that means
//! dictations longer than roughly 450-550 characters (about 40 s of speech) get the pre-pass only.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use aks_core::{AbortFlag, Fallback, LlmEngine, PrepassOptions, RewriteCtx, RewriteMode, prepass};
use serde_json::json;

use crate::client::{ChatRequest, ChatResponse, LlmError, OpenAiLlmClient};
use crate::sidecar::{Sidecar, SidecarEndpoint, SidecarError};
use crate::{guard, prompt};

/// Below this much remaining budget a request isn't worth sending.
const MIN_REMAINING: Duration = Duration::from_millis(50);
/// Cap for an "unlimited" budget, so deadline arithmetic never overflows.
const MAX_BUDGET: Duration = Duration::from_secs(24 * 3600);
/// Default sampling temperature.
const DEFAULT_TEMPERATURE: f32 = 0.2;
/// Decode speed assumed before any reply has been measured.
const INITIAL_TOKENS_PER_SEC: f64 = 80.0;
/// Per-request time on top of decoding (HTTP, prompt processing of the transcript; measured
/// 60–80 ms with the shared prefix cached).
const REQUEST_OVERHEAD: Duration = Duration::from_millis(80);
/// Weight of a new speed sample in the running average.
const SPEED_WEIGHT: f64 = 0.3;
/// Replies shorter than this many tokens don't update the speed (overhead dominates).
const MIN_SPEED_SAMPLE: u64 = 8;

/// Where rewrite requests go.
pub enum LlmBackend {
    /// A managed local `llama-server` (thinking disabled per request).
    Sidecar(Sidecar),
    /// A user-supplied OpenAI-compatible endpoint.
    Remote(OpenAiLlmClient),
}

/// Rewrites pre-passed transcripts with an LLM, guarded by [`guard`].
pub struct RewriteEngine {
    backend: LlmBackend,
    name: String,
    model_hint: Option<String>,
    temperature: f32,
    prepass: PrepassOptions,
    /// Observed decode speed (tokens per second, running average).
    tokens_per_sec: Mutex<f64>,
    /// Client for the sidecar's current endpoint (port and key change per launch).
    sidecar_client: Mutex<Option<(SidecarEndpoint, OpenAiLlmClient)>>,
    /// Whether to send OpenAI-standard `"reasoning_effort": "none"` on remote requests;
    /// cleared automatically if the endpoint rejects it with HTTP 400/422.
    remote_reasoning_effort: AtomicBool,
}

/// One rewrite with the model's sanitized output kept, for evals: `output` is `None` when no
/// reply came back.
#[derive(Debug, Clone)]
pub struct RewriteTrace {
    /// The text sent to the model (after the engine's own pre-pass).
    pub sent: String,
    /// The sanitized reply, whether or not the guards accepted it.
    pub output: Option<String>,
    /// What [`LlmEngine::rewrite`] returns.
    pub result: Result<String, Fallback>,
}

impl RewriteEngine {
    /// An engine over a sidecar. `model_hint` (e.g. the `.gguf` file name) selects
    /// model-specific prompt tweaks; the name defaults to the model file's stem.
    pub fn sidecar(s: Sidecar, model_hint: Option<String>) -> Self {
        let model = s.config().model;
        let name = model
            .file_stem()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "llama-server".into());
        Self::with_backend(LlmBackend::Sidecar(s), name, model_hint)
    }

    /// An engine over a remote endpoint. `model_hint` is usually the remote model name; the
    /// name is the hint or the endpoint's `host[:port]` (never its path or credentials).
    pub fn remote(c: OpenAiLlmClient, model_hint: Option<String>) -> Self {
        let name = model_hint
            .clone()
            .unwrap_or_else(|| host_label(c.base_url()));
        Self::with_backend(LlmBackend::Remote(c), name, model_hint)
    }

    fn with_backend(backend: LlmBackend, name: String, model_hint: Option<String>) -> Self {
        Self {
            backend,
            name,
            model_hint,
            temperature: DEFAULT_TEMPERATURE,
            prepass: PrepassOptions {
                strip_discourse_markers: true,
                ..Default::default()
            },
            tokens_per_sec: Mutex::new(INITIAL_TOKENS_PER_SEC),
            sidecar_client: Mutex::new(None),
            remote_reasoning_effort: AtomicBool::new(true),
        }
    }

    /// Use `t` as the sampling temperature (default 0.2). Non-finite values are ignored.
    pub fn with_temperature(mut self, t: f32) -> Self {
        if t.is_finite() {
            self.temperature = t;
        }
        self
    }

    /// Pre-pass options applied to the text before it is sent (default: English, fillers
    /// and discourse markers removed, no dictionary).
    pub fn with_prepass(mut self, opts: PrepassOptions) -> Self {
        self.prepass = opts;
        self
    }

    /// The backend requests go to.
    pub fn backend(&self) -> &LlmBackend {
        &self.backend
    }

    /// The text the engine would send for `text` (its own pre-pass applied).
    pub fn prepare(&self, text: &str) -> String {
        prepass(text, &self.prepass)
    }

    /// Output-token cap for `text` in `mode` on this backend.
    fn max_tokens(&self, text: &str, mode: RewriteMode) -> u32 {
        match self.backend {
            LlmBackend::Sidecar(_) => prompt::max_tokens_for(text, mode),
            LlmBackend::Remote(_) => prompt::remote_max_tokens_for(text, mode),
        }
    }

    /// The chat request for `text` (sent as is); disables thinking on sidecar requests and
    /// sets OpenAI-standard `reasoning_effort: "none"` on remote requests (until rejected).
    pub fn request(&self, text: &str, mode: RewriteMode, timeout: Duration) -> ChatRequest {
        let mut req = ChatRequest {
            messages: prompt::build_messages(text, mode, self.model_hint.as_deref()),
            temperature: Some(self.temperature),
            max_tokens: Some(self.max_tokens(text, mode)),
            timeout: Some(timeout),
            ..Default::default()
        };
        match self.backend {
            LlmBackend::Sidecar(_) => {
                req.extra.insert(
                    "chat_template_kwargs".into(),
                    json!({ "enable_thinking": false }),
                );
            }
            LlmBackend::Remote(_) => {
                if self.remote_reasoning_effort.load(Ordering::Relaxed) {
                    req.extra.insert("reasoning_effort".into(), json!("none"));
                }
            }
        }
        req
    }

    /// Like [`LlmEngine::rewrite`], also returning what was sent and the model's sanitized
    /// output (for evals that score the guards).
    pub fn rewrite_traced(&self, text: &str, ctx: &RewriteCtx) -> RewriteTrace {
        if ctx.mode == RewriteMode::Raw || text.trim().is_empty() {
            return RewriteTrace {
                sent: text.to_string(),
                output: None,
                result: Ok(text.to_string()),
            };
        }
        let deadline = Deadline::after(ctx.budget);
        let sent = self.prepare(text);
        if sent.is_empty() {
            // Only fillers: nothing to rewrite.
            return RewriteTrace {
                sent,
                output: None,
                result: Ok(text.to_string()),
            };
        }
        let (reply, output, result) = match self.send(&sent, ctx, deadline) {
            Ok(r) => {
                let out = guard::sanitize(&sent, &r.content);
                let res = accept_sanitized(&sent, &r, &out, ctx.mode);
                (Some(r), Some(out), res)
            }
            Err(e) => (None, None, Err(e)),
        };
        if let Err(f) = &result {
            if let Some(r) = &reply {
                tracing::info!(
                    max_tokens = self.max_tokens(&sent, ctx.mode),
                    prompt_tokens = r.usage.map(|u| u.prompt_tokens),
                    completion_tokens = r.usage.map(|u| u.completion_tokens),
                    output_chars = output.as_ref().map(|o| o.chars().count()),
                    finish_reason = r.finish_reason.as_deref(),
                    "rewrite fell back: {f}"
                );
            } else {
                tracing::info!("rewrite fell back: {f}");
            }
            if let Some(out) = &output {
                tracing::debug!("rejected rewrite: input {sent:?} output {out:?}");
            }
        }
        RewriteTrace {
            sent,
            output,
            result,
        }
    }

    /// Send one request within `deadline`, via the sidecar or the remote client.
    fn send(
        &self,
        text: &str,
        ctx: &RewriteCtx,
        deadline: Deadline,
    ) -> Result<ChatResponse, Fallback> {
        let abort = ctx.abort.as_ref();
        if abort.is_some_and(AbortFlag::is_aborted) {
            return Err(Fallback::Aborted);
        }
        let reply = match &self.backend {
            LlmBackend::Remote(c) => {
                let timeout = self.time_for(text, ctx.mode, deadline)?;
                let req = self.request(text, ctx.mode, timeout);
                let sent_reasoning = req.extra.contains_key("reasoning_effort");
                match c.chat(&req, abort) {
                    Err(LlmError::Http {
                        status: 400 | 422, ..
                    }) if sent_reasoning => {
                        tracing::info!(
                            "remote endpoint rejected reasoning_effort; retrying without it"
                        );
                        self.remote_reasoning_effort.store(false, Ordering::Relaxed);
                        let retry_timeout = deadline.remaining_for_request()?;
                        c.chat(&self.request(text, ctx.mode, retry_timeout), abort)
                    }
                    other => other,
                }
            }
            LlmBackend::Sidecar(s) => {
                let _ = self.time_for(text, ctx.mode, deadline)?;
                let lease = s
                    .acquire_with(abort, deadline.remaining_for_request()?)
                    .map_err(map_sidecar_error)?;
                let client = self.client_for(&lease)?;
                let timeout = self.time_for(text, ctx.mode, deadline)?;
                client.chat(&self.request(text, ctx.mode, timeout), abort)
            }
        };
        let reply = reply.map_err(map_llm_error)?;
        self.observe(&reply);
        Ok(reply)
    }

    /// The remaining budget, or `Timeout` when the reply can't be expected to fit in it.
    fn time_for(
        &self,
        text: &str,
        mode: RewriteMode,
        deadline: Deadline,
    ) -> Result<Duration, Fallback> {
        let left = deadline.remaining_for_request()?;
        let tps = *self
            .tokens_per_sec
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let expected = estimate(prompt::expected_tokens_for(text, mode), tps);
        if expected > left {
            tracing::info!(
                "rewrite skipped: needs about {} ms, {} ms left",
                expected.as_millis(),
                left.as_millis()
            );
            return Err(Fallback::Timeout);
        }
        Ok(left)
    }

    /// Fold a reply's decode speed into the running average.
    fn observe(&self, reply: &ChatResponse) {
        let Some(sample) = speed_sample(reply) else {
            return;
        };
        let mut tps = self
            .tokens_per_sec
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *tps = (1.0 - SPEED_WEIGHT) * *tps + SPEED_WEIGHT * sample;
    }

    /// A client for `ep`, reusing the cached one while the endpoint is unchanged.
    fn client_for(&self, ep: &SidecarEndpoint) -> Result<OpenAiLlmClient, Fallback> {
        let mut cache = self
            .sidecar_client
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some((cached_ep, c)) = cache.as_ref()
            && cached_ep == ep
        {
            return Ok(c.clone());
        }
        let c = OpenAiLlmClient::new(ep.llm_endpoint(MAX_BUDGET))
            .map_err(|_| Fallback::Error("couldn't create the HTTP client".into()))?;
        *cache = Some((ep.clone(), c.clone()));
        Ok(c)
    }
}

impl LlmEngine for RewriteEngine {
    fn name(&self) -> &str {
        &self.name
    }

    fn rewrite(&self, text: &str, ctx: &RewriteCtx) -> Result<String, Fallback> {
        self.rewrite_traced(text, ctx).result
    }

    fn prewarm(&self) {
        if let LlmBackend::Sidecar(s) = &self.backend {
            s.prewarm();
        }
    }
}

/// Expected time for a reply of up to `max_tokens` at `tps` tokens per second.
fn estimate(max_tokens: u32, tps: f64) -> Duration {
    let decode = f64::from(max_tokens) / tps.max(1.0);
    REQUEST_OVERHEAD + Duration::from_secs_f64(decode.min(MAX_BUDGET.as_secs_f64()))
}

/// Decode speed of one reply (completion tokens over elapsed minus overhead), if it is long
/// enough to say anything.
fn speed_sample(reply: &ChatResponse) -> Option<f64> {
    let n = reply.usage?.completion_tokens;
    if n < MIN_SPEED_SAMPLE {
        return None;
    }
    let secs = reply
        .elapsed
        .saturating_sub(REQUEST_OVERHEAD)
        .as_secs_f64()
        .max(0.01);
    Some((n as f64 / secs).clamp(5.0, 5000.0))
}

/// Validate an already-sanitized reply, or reject it.
fn accept_sanitized(
    input: &str,
    reply: &ChatResponse,
    sanitized: &str,
    mode: RewriteMode,
) -> Result<String, Fallback> {
    if reply.finish_reason.as_deref() == Some("length") {
        return Err(Fallback::Rejected("truncated".into()));
    }
    guard::check(input, sanitized, mode).map_err(Fallback::Rejected)?;
    Ok(sanitized.to_string())
}

/// `host[:port]` of a URL, without scheme, credentials or path.
fn host_label(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host)
        .to_string()
}

/// Absolute end of the rewrite budget.
#[derive(Clone, Copy)]
struct Deadline(Instant);

impl Deadline {
    fn after(budget: Duration) -> Self {
        Self(Instant::now() + budget.min(MAX_BUDGET))
    }

    /// Time left, or `Timeout` when too little remains to start a step.
    fn remaining_for_request(self) -> Result<Duration, Fallback> {
        let left = self.0.saturating_duration_since(Instant::now());
        if left < MIN_REMAINING {
            Err(Fallback::Timeout)
        } else {
            Ok(left)
        }
    }
}

fn map_sidecar_error(e: SidecarError) -> Fallback {
    match e {
        SidecarError::WaitTimeout(_) => Fallback::Timeout,
        SidecarError::Aborted => Fallback::Aborted,
        other => Fallback::Unavailable(other.to_string()),
    }
}

/// Map a client error. `Error` details are fixed phrases plus the status code: response
/// bodies are never included, since a server may echo the dictated text.
fn map_llm_error(e: LlmError) -> Fallback {
    tracing::debug!("rewrite request failed: {e}");
    match e {
        LlmError::Timeout(_) => Fallback::Timeout,
        LlmError::Aborted => Fallback::Aborted,
        LlmError::Connect(_) | LlmError::Unauthorized(_) => Fallback::Unavailable(e.to_string()),
        LlmError::Http { status, .. } => Fallback::Error(format!("HTTP {status}")),
        LlmError::BadResponse(_) => Fallback::Error("unexpected reply".into()),
        LlmError::Other(_) => Fallback::Error("request failed".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::LlmEndpoint;
    use crate::test_server::{Reply, Req, serve};
    use serde_json::Value;
    use std::sync::Arc;

    fn reply(content: &str, finish: &str) -> String {
        json!({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}
        })
        .to_string()
    }

    fn remote(url: &str, hint: Option<&str>) -> RewriteEngine {
        let c = OpenAiLlmClient::new(LlmEndpoint {
            base_url: url.into(),
            model: hint.map(str::to_string),
            api_key: None,
            timeout: Duration::from_secs(30),
        })
        .unwrap();
        RewriteEngine::remote(c, hint.map(str::to_string))
    }

    fn ctx(mode: RewriteMode) -> RewriteCtx {
        RewriteCtx {
            mode,
            ..Default::default()
        }
    }

    fn body(seen: &Mutex<Vec<Req>>) -> Value {
        serde_json::from_slice(&seen.lock().unwrap()[0].body).unwrap()
    }

    #[test]
    fn raw_mode_passes_through_without_a_request() {
        let (url, seen) = serve(|_| Reply::json(200, &reply("changed", "stop")));
        let e = remote(&url, None);
        let out = e.rewrite("um hello there", &ctx(RewriteMode::Raw));
        assert_eq!(out, Ok("um hello there".into()));
        assert_eq!(e.rewrite("  ", &ctx(RewriteMode::Clean)), Ok("  ".into()));
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn clean_rewrite_returns_sanitized_output() {
        let (url, seen) = serve(|_| {
            Reply::json(
                200,
                &reply("<transcript>Let's meet on Wednesday.</transcript>", "stop"),
            )
        });
        let e = remote(&url, Some("qwen3-1.7b"));
        let out = e.rewrite(
            "let's meet on Tuesday no wait Wednesday",
            &ctx(RewriteMode::Clean),
        );
        assert_eq!(out, Ok("Let's meet on Wednesday.".into()));
        let b = body(&seen);
        // Remote requests never carry the sidecar-only kwargs; they send OpenAI-standard
        // reasoning_effort instead.
        assert!(b.get("chat_template_kwargs").is_none());
        assert_eq!(b["reasoning_effort"], "none");
        assert_eq!(b["temperature"], 0.2);
        assert_eq!(b["max_tokens"], 512);
        assert_eq!(b["model"], "qwen3-1.7b");
        let msgs = b["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        let last = msgs.last().unwrap()["content"].as_str().unwrap();
        assert!(last.contains("<transcript>Let's meet on Tuesday") && last.ends_with("/no_think"));
    }

    #[test]
    fn exhausted_budget_times_out_without_sending() {
        let (url, seen) = serve(|_| Reply::json(200, &reply("Hi.", "stop")));
        let e = remote(&url, None);
        let c = RewriteCtx {
            budget: Duration::from_millis(10),
            ..Default::default()
        };
        assert_eq!(e.rewrite("hi", &c), Err(Fallback::Timeout));
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn slow_server_times_out_within_budget() {
        let (url, _) = serve(|_| Reply::Stall);
        let e = remote(&url, None);
        let c = RewriteCtx {
            budget: Duration::from_millis(300),
            ..Default::default()
        };
        let t = Instant::now();
        assert_eq!(e.rewrite("hi there", &c), Err(Fallback::Timeout));
        assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
    }

    #[test]
    fn abort_maps_to_aborted() {
        let (url, _) = serve(|_| Reply::Stall);
        let e = remote(&url, None);
        let abort = AbortFlag::new();
        let c = RewriteCtx {
            abort: Some(abort.clone()),
            ..Default::default()
        };
        let a2 = abort.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            a2.abort();
        });
        assert_eq!(e.rewrite("hi there", &c), Err(Fallback::Aborted));
        // Already aborted: no request.
        let (url, seen) = serve(|_| Reply::json(200, &reply("Hi.", "stop")));
        assert_eq!(remote(&url, None).rewrite("hi", &c), Err(Fallback::Aborted));
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn unauthorized_and_connect_are_unavailable() {
        let (url, _) = serve(|_| Reply::json(401, r#"{"error":"bad key"}"#));
        let r = remote(&url, None).rewrite("hi there", &ctx(RewriteMode::Clean));
        assert!(matches!(r, Err(Fallback::Unavailable(_))), "{r:?}");
        // A port nobody listens on.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let dead = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let r = remote(&dead, None).rewrite("hi there", &ctx(RewriteMode::Clean));
        // Windows retries a refused loopback connect for ~2 s, which can outlast the budget.
        assert!(
            matches!(r, Err(Fallback::Unavailable(_)) | Err(Fallback::Timeout)),
            "{r:?}"
        );
    }

    #[test]
    fn server_error_is_error_without_the_body() {
        let (url, _) = serve(|_| Reply::json(500, r#"{"error":"you said: hi there"}"#));
        let r = remote(&url, None).rewrite("hi there", &ctx(RewriteMode::Clean));
        assert_eq!(r, Err(Fallback::Error("HTTP 500".into())));
    }

    #[test]
    fn bad_response_is_error() {
        let (url, _) = serve(|_| Reply::json(200, r#"{"not":"a chat reply, hi there"}"#));
        let r = remote(&url, None).rewrite("hi there", &ctx(RewriteMode::Clean));
        assert_eq!(r, Err(Fallback::Error("unexpected reply".into())));
    }

    #[test]
    fn think_only_reply_is_rejected_empty() {
        let (url, _) = serve(|_| Reply::json(200, &reply("<think>hmm, the user", "stop")));
        let r = remote(&url, None).rewrite("hi there", &ctx(RewriteMode::Clean));
        assert_eq!(r, Err(Fallback::Rejected("empty".into())));
    }

    #[test]
    fn discourse_markers_are_stripped_before_sending() {
        let (url, seen) = serve(|_| Reply::json(200, &reply("The plan is done.", "stop")));
        let e = remote(&url, None);
        let t = e.rewrite_traced(
            "Okay so basically the plan is done",
            &ctx(RewriteMode::Clean),
        );
        assert_eq!(t.sent, "The plan is done");
        assert_eq!(t.result, Ok("The plan is done.".into()));
        let b = body(&seen);
        let last = b["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            last.contains("<transcript>The plan is done</transcript>"),
            "{last}"
        );
        // Filler-only text is returned as is, without a request.
        let (url, seen) = serve(|_| Reply::json(200, &reply("x", "stop")));
        assert_eq!(
            remote(&url, None).rewrite("um uh", &ctx(RewriteMode::Clean)),
            Ok("um uh".into())
        );
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn long_text_that_cannot_fit_is_skipped() {
        let (url, seen) = serve(|_| Reply::json(200, &reply("x", "stop")));
        let text = "word ".repeat(200); // ~1000 chars: ~460 max tokens, ~6 s at 80 tok/s
        let c = RewriteCtx {
            budget: Duration::from_secs(2),
            ..Default::default()
        };
        assert_eq!(
            remote(&url, None).rewrite(&text, &c),
            Err(Fallback::Timeout)
        );
        assert!(seen.lock().unwrap().is_empty());
        // With enough budget it is sent.
        let c = RewriteCtx {
            budget: Duration::from_secs(30),
            ..Default::default()
        };
        let _ = remote(&url, None).rewrite(&text, &c);
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_twenty_second_dictation_fits_the_default_budget() {
        // 333 chars (the case that used to be skipped: the estimate used the 1.5x cap).
        let text = "x".repeat(333);
        let t = estimate(
            prompt::expected_tokens_for(&text, RewriteMode::Clean),
            INITIAL_TOKENS_PER_SEC,
        );
        assert!(t < Duration::from_millis(1800), "{t:?}");
    }

    #[test]
    fn speed_estimate_follows_replies() {
        assert_eq!(
            estimate(80, 80.0),
            REQUEST_OVERHEAD + Duration::from_secs(1)
        );
        let r = ChatResponse {
            usage: Some(crate::client::Usage {
                prompt_tokens: 10,
                completion_tokens: 100,
            }),
            elapsed: Duration::from_millis(1080),
            ..Default::default()
        };
        assert_eq!(speed_sample(&r), Some(100.0));
        let short = ChatResponse {
            usage: Some(crate::client::Usage {
                prompt_tokens: 10,
                completion_tokens: 3,
            }),
            ..r.clone()
        };
        assert_eq!(speed_sample(&short), None);
        assert_eq!(speed_sample(&ChatResponse::default()), None);
    }

    #[test]
    fn host_label_drops_credentials_and_path() {
        assert_eq!(
            host_label("https://user:secret@api.example.com:8443/v1"),
            "api.example.com:8443"
        );
        assert_eq!(host_label("http://127.0.0.1:8080/v1"), "127.0.0.1:8080");
        assert_eq!(host_label("https://host/v1?key=abc"), "host");
    }

    #[test]
    fn guard_rejection_is_rejected() {
        let (url, _) = serve(|_| Reply::json(200, &reply("Sure! Paris.", "stop")));
        let r =
            remote(&url, None).rewrite("what's the capital of France?", &ctx(RewriteMode::Clean));
        assert_eq!(r, Err(Fallback::Rejected("answer_prefix \"sure\"".into())));
    }

    #[test]
    fn truncated_reply_is_rejected() {
        let (url, _) = serve(|_| Reply::json(200, &reply("Hello there", "length")));
        let r = remote(&url, None).rewrite("hello there", &ctx(RewriteMode::Clean));
        assert_eq!(r, Err(Fallback::Rejected("truncated".into())));
    }

    #[test]
    fn structured_mode_raises_max_tokens() {
        // Sidecar uses the tight local cap.
        let s = Sidecar::new(crate::SidecarConfig::new(
            "/nonexistent/llama-server".into(),
            "/nonexistent/Qwen3-1.7B.gguf".into(),
        ));
        let sidecar_engine = RewriteEngine::sidecar(s, None);
        let mid = "a".repeat(350);
        assert_eq!(
            sidecar_engine
                .request(&mid, RewriteMode::Structured, Duration::from_secs(1))
                .max_tokens,
            Some(236)
        );
        // Remote uses the wider cap (2× local, min 512, max 4096).
        let (url, seen) = serve(|_| Reply::json(200, &reply("A list.", "stop")));
        let long = "a".repeat(909);
        let c = RewriteCtx {
            mode: RewriteMode::Structured,
            budget: Duration::from_secs(30),
            ..Default::default()
        };
        let _ = remote(&url, None).rewrite(&long, &c);
        assert_eq!(body(&seen)["max_tokens"], 1096);
    }

    #[test]
    fn remote_retries_without_reasoning_effort_when_rejected() {
        let (url, seen) = serve(|req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            if v.get("reasoning_effort").is_some() {
                Reply::json(
                    400,
                    r#"{"error":"unsupported parameter: reasoning_effort"}"#,
                )
            } else {
                Reply::json(200, &reply("Hello there.", "stop"))
            }
        });
        let e = remote(&url, Some("strict-model"));
        assert_eq!(
            e.rewrite("hello there", &ctx(RewriteMode::Clean)),
            Ok("Hello there.".into())
        );
        // First request sent reasoning_effort, got 400, then retried without it.
        assert_eq!(seen.lock().unwrap().len(), 2);
        // Subsequent requests remember and omit reasoning_effort on the first try.
        assert_eq!(
            e.rewrite("hello there", &ctx(RewriteMode::Clean)),
            Ok("Hello there.".into())
        );
        assert_eq!(seen.lock().unwrap().len(), 3);
        let last: serde_json::Value =
            serde_json::from_slice(&seen.lock().unwrap().last().unwrap().body).unwrap();
        assert!(last.get("reasoning_effort").is_none());
    }

    #[test]
    fn engine_is_shareable_and_named() {
        let (url, _) = serve(|_| Reply::json(200, &reply("Hi.", "stop")));
        let e: Arc<dyn LlmEngine> = Arc::new(remote(&url, Some("m")));
        assert_eq!(e.name(), "m");
        e.prewarm(); // no-op for remote
        let e2 = Arc::new(remote(&url, None));
        assert!(e2.name().starts_with("127.0.0.1:"), "{}", e2.name());
    }

    #[test]
    fn sidecar_requests_disable_thinking() {
        let s = Sidecar::new(crate::SidecarConfig::new(
            "/nonexistent/llama-server".into(),
            "/nonexistent/Qwen3-1.7B.gguf".into(),
        ));
        let e = RewriteEngine::sidecar(s, Some("Qwen3-1.7B.gguf".into()));
        assert_eq!(e.name(), "Qwen3-1.7B");
        let req = e.request("hi", RewriteMode::Clean, Duration::from_secs(1));
        assert_eq!(req.extra["chat_template_kwargs"]["enable_thinking"], false);
        assert!(req.extra.get("reasoning_effort").is_none());
        assert_eq!(req.max_tokens, Some(64));
        // A missing binary is a setup problem, not a timeout.
        let r = e.rewrite("hi there", &ctx(RewriteMode::Clean));
        assert!(matches!(r, Err(Fallback::Unavailable(_))), "{r:?}");
        // A dictation too long to fit the budget skips before starting the sidecar.
        let long = "word ".repeat(200);
        assert_eq!(
            e.rewrite(&long, &ctx(RewriteMode::Clean)),
            Err(Fallback::Timeout)
        );
    }

    #[test]
    fn with_temperature_ignores_non_finite() {
        let (url, _) = serve(|_| Reply::json(200, &reply("Hi.", "stop")));
        let e = remote(&url, None)
            .with_temperature(0.5)
            .with_temperature(f32::NAN)
            .with_temperature(f32::INFINITY)
            .with_temperature(f32::NEG_INFINITY);
        let req = e.request("hi", RewriteMode::Clean, Duration::from_secs(1));
        assert_eq!(req.temperature, Some(0.5));
    }

    #[test]
    fn rewrite_traced_keeps_sanitized_output_on_guard_rejection() {
        let (url, _) =
            serve(|_| Reply::json(200, &reply("<think>hmm</think>Sure! Paris.", "stop")));
        let e = remote(&url, None);
        let t = e.rewrite_traced("what's the capital of France?", &ctx(RewriteMode::Clean));
        assert_eq!(t.output.as_deref(), Some("Sure! Paris."));
        assert_eq!(
            t.result,
            Err(Fallback::Rejected("answer_prefix \"sure\"".into()))
        );
    }

    #[test]
    fn structured_multi_bullet_passes_through() {
        let out = "For the trip we need to:\n- Buy sunscreen\n- Book the hotel\n- Rent a car";
        let (url, _) = serve(move |_| Reply::json(200, &reply(out, "stop")));
        let e = remote(&url, None);
        let res = e.rewrite(
            "for the trip we need to buy sunscreen book the hotel and rent a car",
            &ctx(RewriteMode::Structured),
        );
        assert_eq!(res, Ok(out.into()));
    }

    #[test]
    fn client_for_refreshes_when_sidecar_endpoint_changes() {
        let (url, _) = serve(|_| Reply::json(200, &reply("Hi.", "stop")));
        let e = remote(&url, None);
        let ep1 = SidecarEndpoint {
            base_url: "http://127.0.0.1:10001/v1".into(),
            api_key: "key-1".into(),
        };
        let ep2 = SidecarEndpoint {
            base_url: "http://127.0.0.1:10002/v1".into(),
            api_key: "key-2".into(),
        };
        let c1 = e.client_for(&ep1).unwrap();
        assert_eq!(c1.base_url(), ep1.base_url);
        let c1_cached = e.client_for(&ep1).unwrap();
        assert_eq!(c1_cached.base_url(), ep1.base_url);
        let c2 = e.client_for(&ep2).unwrap();
        assert_eq!(c2.base_url(), ep2.base_url);
    }

    #[test]
    fn observe_updates_tokens_per_sec_across_replies() {
        let (url, _) = serve(|_| Reply::json(200, &reply("Hi.", "stop")));
        let e = remote(&url, None);
        let tps = || *e.tokens_per_sec.lock().unwrap();
        assert_eq!(tps(), INITIAL_TOKENS_PER_SEC);
        let r = ChatResponse {
            usage: Some(crate::client::Usage {
                prompt_tokens: 10,
                completion_tokens: 200,
            }),
            elapsed: Duration::from_millis(1080), // 200 tok / 1.0 s = 200 tok/s
            ..Default::default()
        };
        e.observe(&r);
        let after_first = (1.0 - SPEED_WEIGHT) * INITIAL_TOKENS_PER_SEC + SPEED_WEIGHT * 200.0;
        assert!((tps() - after_first).abs() < 1e-6, "{}", tps());
        e.observe(&r);
        let after_second = (1.0 - SPEED_WEIGHT) * after_first + SPEED_WEIGHT * 200.0;
        assert!((tps() - after_second).abs() < 1e-6, "{}", tps());
    }
}
