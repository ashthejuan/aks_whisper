//! Blocking OpenAI-compatible chat client (`/chat/completions`, `/models`).
//!
//! Each call builds a small `tokio` current-thread runtime on the caller's thread and
//! `block_on`s the request, racing it against the [`AbortFlag`] (polled every
//! [`ABORT_POLL`]) and the deadline. Losing the race drops the request future, which closes
//! the socket, so `llama-server` stops generating and frees its single slot at once. There
//! is no helper thread; `on_delta` runs on the caller's thread.
//!
//! A runtime is built per call (cheap, and a current-thread runtime must not be driven
//! from two threads at once, so a shared one would serialize callers). Because a pooled
//! connection would die with its runtime, the HTTP client keeps no idle connections (and
//! is HTTP/1 only, since HTTP/2 would multiplex over a connection owned by another runtime).
//!
//! The deadline covers the whole exchange, connect included, so the client sets no separate
//! connect timeout. After the race ends the runtime is torn down with
//! `shutdown_background`: a plain drop would wait for `spawn_blocking` work such as the
//! hostname lookup, which can take many seconds and would defeat the timeout and abort.

use std::fmt;
use std::future::Future;
use std::time::{Duration, Instant};

use aks_core::AbortFlag;
use aks_core::endpoint::{
    ERROR_BODY_LIMIT, OK_BODY_LIMIT, bearer_key, host_port, is_loopback, normalize_base_url,
    snippet,
};
use reqwest::StatusCode;
use reqwest::{Client, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// How often a pending request checks the abort flag and deadline.
const ABORT_POLL: Duration = Duration::from_millis(50);
/// Where and how to reach an OpenAI-compatible server.
#[derive(Clone)]
pub struct LlmEndpoint {
    /// API base URL; normalized by [`OpenAiLlmClient::new`].
    pub base_url: String,
    /// Sent as `"model"` when set; omitted otherwise (llama-server ignores it).
    pub model: Option<String>,
    /// Bearer token; sent only when non-blank.
    pub api_key: Option<String>,
    /// Default per-request timeout (connect to last byte).
    pub timeout: Duration,
}

impl fmt::Debug for LlmEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlmEndpoint")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Author of a chat message.
#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Instructions to the model.
    System,
    /// The end user's text.
    User,
    /// A previous model reply.
    Assistant,
}

/// One chat message.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct ChatMessage {
    /// Who wrote it.
    pub role: Role,
    /// The text.
    pub content: String,
}

impl ChatMessage {
    fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
    /// A system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }
    /// A user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }
    /// An assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }
}

/// A chat-completion request.
#[derive(Clone, Debug, Default)]
pub struct ChatRequest {
    /// The conversation.
    pub messages: Vec<ChatMessage>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Maximum tokens to generate.
    pub max_tokens: Option<u32>,
    /// Stop sequences; omitted when empty.
    pub stop: Vec<String>,
    /// Overrides [`LlmEndpoint::timeout`] for this call.
    pub timeout: Option<Duration>,
    /// Merged into the top-level body last, so it can override any field (for example
    /// `"chat_template_kwargs": {"enable_thinking": false}`).
    pub extra: Map<String, Value>,
}

/// Token counts reported by the server.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// Tokens in the prompt.
    pub prompt_tokens: u64,
    /// Tokens generated.
    pub completion_tokens: u64,
}

/// A completed chat reply.
#[derive(Clone, Debug, Default)]
pub struct ChatResponse {
    /// `choices[0].message.content` (`null` becomes empty).
    pub content: String,
    /// `reasoning_content`, when the server sent any.
    pub reasoning: Option<String>,
    /// Why generation stopped, e.g. `stop` or `length`.
    pub finish_reason: Option<String>,
    /// Token usage, when reported.
    pub usage: Option<Usage>,
    /// Model name the server reported.
    pub model: Option<String>,
    /// Wall time of the HTTP exchange.
    pub elapsed: Duration,
}

/// Why an LLM call failed. `Display` is short and user-facing and never contains the key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LlmError {
    /// The whole exchange took longer than the limit.
    Timeout(Duration),
    /// The caller's [`AbortFlag`] fired.
    Aborted,
    /// The server is unreachable or refused the connection.
    Connect(String),
    /// HTTP 401 or 403.
    Unauthorized(u16),
    /// Any other non-success status; `body` is a short snippet with the key redacted.
    Http {
        /// HTTP status code.
        status: u16,
        /// Up to 300 characters of the response body.
        body: String,
    },
    /// The server answered, but not with an OpenAI-style reply.
    BadResponse(String),
    /// Anything else (transport failures, client setup).
    Other(String),
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LlmError::Timeout(d) => write!(f, "timed out after {:.1} s", d.as_secs_f64()),
            LlmError::Aborted => f.write_str("cancelled"),
            LlmError::Connect(host) => write!(f, "couldn't reach {host}"),
            LlmError::Unauthorized(s) => write!(f, "the server rejected the API key ({s})"),
            LlmError::Http { status, body } if body.is_empty() => {
                write!(f, "the server answered HTTP {status}")
            }
            LlmError::Http { status, body } => {
                write!(f, "the server answered HTTP {status}: {body}")
            }
            LlmError::BadResponse(m) => write!(f, "unexpected reply from the server: {m}"),
            LlmError::Other(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for LlmError {}

/// Blocking client for one OpenAI-compatible endpoint. Cheap to clone.
#[derive(Clone)]
pub struct OpenAiLlmClient {
    http: Client,
    base: String,
    model: Option<String>,
    key: Option<String>,
    timeout: Duration,
}

impl fmt::Debug for OpenAiLlmClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiLlmClient")
            .field("base", &self.base)
            .field("model", &self.model)
            .field("api_key", &self.key.as_ref().map(|_| "<redacted>"))
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl OpenAiLlmClient {
    /// Build a client. Normalizes the base URL and trims the key; does not touch the network.
    pub fn new(ep: LlmEndpoint) -> anyhow::Result<Self> {
        Self::with_builder(ep, Client::builder())
    }

    /// [`new`](Self::new) on a caller-configured builder (tests inject a DNS resolver).
    fn with_builder(ep: LlmEndpoint, builder: reqwest::ClientBuilder) -> anyhow::Result<Self> {
        let base = normalize_base_url(&ep.base_url)?;
        let mut b = builder
            .redirect(reqwest::redirect::Policy::none())
            // Pooled connections would die with the per-call runtime; HTTP/2 would share
            // one connection across those runtimes, so stay on HTTP/1.
            .pool_max_idle_per_host(0)
            .http1_only()
            .user_agent(concat!("aks_whisper/", env!("CARGO_PKG_VERSION")));
        if is_loopback(&base) {
            b = b.no_proxy();
        }
        Ok(Self {
            http: b.build()?,
            base,
            model: ep.model,
            key: bearer_key(ep.api_key.as_deref()).map(str::to_string),
            timeout: ep.timeout,
        })
    }

    /// The normalized API base URL.
    pub fn base_url(&self) -> &str {
        &self.base
    }

    /// Send a chat request and wait for the full reply.
    ///
    /// If `abort` fires this returns [`LlmError::Aborted`] within about 50 ms and the
    /// connection is closed.
    pub fn chat(
        &self,
        req: &ChatRequest,
        abort: Option<&AbortFlag>,
    ) -> Result<ChatResponse, LlmError> {
        let body = self.body(req, false);
        self.run(req.timeout, abort, self.chat_inner(body))
    }

    /// Like [`chat`](Self::chat) with `"stream": true`: `on_delta` receives each content
    /// piece, in order, on the caller's thread. The returned response holds the whole text.
    pub fn chat_stream(
        &self,
        req: &ChatRequest,
        abort: Option<&AbortFlag>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        let body = self.body(req, true);
        self.run(req.timeout, abort, self.stream_inner(body, abort, on_delta))
    }

    /// List model ids from `GET {base}/models`, in the order the server gives them.
    pub fn list_models(&self) -> Result<Vec<String>, LlmError> {
        self.run(None, None, self.models_inner())
    }

    /// Drive `fut` on a fresh current-thread runtime, racing abort and the deadline.
    fn run<T>(
        &self,
        timeout: Option<Duration>,
        abort: Option<&AbortFlag>,
        fut: impl Future<Output = Result<T, LlmError>>,
    ) -> Result<T, LlmError> {
        let timeout = timeout.unwrap_or(self.timeout);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| LlmError::Other(format!("couldn't start the request runtime: {e}")))?;
        let rt = BackgroundRuntime(Some(rt));
        rt.get().block_on(async {
            tokio::select! {
                r = fut => r,
                () = abort_requested(abort) => Err(LlmError::Aborted),
                () = tokio::time::sleep(timeout) => Err(LlmError::Timeout(timeout)),
            }
        })
    }

    async fn chat_inner(&self, body: Vec<u8>) -> Result<ChatResponse, LlmError> {
        let start = Instant::now();
        let resp = self.post(body, false).await?;
        let text = self.read_text(resp).await?;
        let mut acc = Acc::default();
        acc.apply(self.parse_reply(&text)?);
        Ok(acc.finish(start))
    }

    async fn stream_inner(
        &self,
        body: Vec<u8>,
        abort: Option<&AbortFlag>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        let start = Instant::now();
        let mut resp = self.post(body, true).await?;
        let mut acc = Acc::default();
        if !is_event_stream(&resp) {
            // The server ignored `stream: true` and sent one JSON reply.
            let text = self.read_text(resp).await?;
            if let Some(piece) = acc.apply(self.parse_reply(&text)?) {
                on_delta(&piece);
            }
            return Ok(acc.finish(start));
        }
        let mut parser = SseParser::default();
        let mut total = 0usize;
        let mut done = false;
        'read: while let Some(chunk) = resp.chunk().await.map_err(|e| self.transport_error(e))? {
            total += chunk.len();
            if total as u64 > OK_BODY_LIMIT {
                return Err(LlmError::BadResponse("reply too large".into()));
            }
            for data in parser.push(&chunk) {
                if data.trim() == "[DONE]" {
                    done = true;
                    break 'read;
                }
                if let Some(piece) = acc.apply(self.parse_event(&data)?) {
                    on_delta(&piece);
                    if abort.is_some_and(AbortFlag::is_aborted) {
                        return Err(LlmError::Aborted);
                    }
                }
            }
        }
        if !done && acc.content.is_empty() && acc.reasoning.is_none() {
            return Err(LlmError::BadResponse(
                "the stream ended without a reply".into(),
            ));
        }
        Ok(acc.finish(start))
    }

    async fn models_inner(&self) -> Result<Vec<String>, LlmError> {
        #[derive(Deserialize)]
        struct List {
            data: Vec<Item>,
        }
        #[derive(Deserialize)]
        struct Item {
            id: String,
        }
        let resp = self.send(self.http.get(self.url("/models"))).await?;
        let text = self.read_text(resp).await?;
        let list: List = serde_json::from_str(&text)
            .map_err(|_| LlmError::BadResponse("not a model list".into()))?;
        Ok(list.data.into_iter().map(|m| m.id).collect())
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    /// POST the chat body; `sse` adds `Accept: text/event-stream`.
    async fn post(&self, body: Vec<u8>, sse: bool) -> Result<Response, LlmError> {
        let mut req = self
            .http
            .post(self.url("/chat/completions"))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body);
        if sse {
            req = req.header(reqwest::header::ACCEPT, "text/event-stream");
        }
        self.send(req).await
    }

    /// Send with auth; map transport errors and non-success statuses.
    async fn send(&self, req: reqwest::RequestBuilder) -> Result<Response, LlmError> {
        let req = match &self.key {
            Some(k) => req.bearer_auth(k),
            None => req,
        };
        let resp = req.send().await.map_err(|e| self.transport_error(e))?;
        let status = resp.status();
        match status {
            s if s.is_success() => Ok(resp),
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                Err(LlmError::Unauthorized(status.as_u16()))
            }
            _ => Err(LlmError::Http {
                status: status.as_u16(),
                body: snippet(&self.read_error_body(resp).await, self.key.as_deref()),
            }),
        }
    }

    /// Read a whole successful body; errors mid-body are errors, and so is exceeding the cap.
    async fn read_text(&self, mut resp: Response) -> Result<String, LlmError> {
        let mut buf = Vec::new();
        while let Some(chunk) = resp.chunk().await.map_err(|e| self.transport_error(e))? {
            buf.extend_from_slice(&chunk);
            if buf.len() as u64 > OK_BODY_LIMIT {
                return Err(LlmError::BadResponse("reply too large".into()));
            }
        }
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    /// Best-effort read of an error body (up to the limit; read errors just end it).
    async fn read_error_body(&self, mut resp: Response) -> String {
        let mut buf = Vec::new();
        while buf.len() as u64 <= ERROR_BODY_LIMIT {
            match resp.chunk().await {
                Ok(Some(c)) => buf.extend_from_slice(&c),
                _ => break,
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn transport_error(&self, e: reqwest::Error) -> LlmError {
        let host = host_port(&self.base);
        // No reqwest-level timeout is set, so `run`'s deadline is the only timeout.
        if e.is_connect() {
            LlmError::Connect(host)
        } else {
            LlmError::Other(format!("request to {host} failed: {}", e.without_url()))
        }
    }

    /// Parse a stream event or reply; an `{"error": ...}` payload is an error.
    fn parse_event(&self, text: &str) -> Result<RawChunk, LlmError> {
        let chunk: RawChunk = serde_json::from_str(text)
            .map_err(|_| LlmError::BadResponse(snippet(text, self.key.as_deref())))?;
        if chunk.error.is_some() && chunk.choices.is_empty() {
            return Err(LlmError::BadResponse(snippet(text, self.key.as_deref())));
        }
        Ok(chunk)
    }

    /// Parse a non-stream reply, which must carry at least one choice.
    fn parse_reply(&self, text: &str) -> Result<RawChunk, LlmError> {
        let chunk = self.parse_event(text)?;
        if chunk.choices.is_empty() {
            return Err(LlmError::BadResponse("reply has no choices".into()));
        }
        Ok(chunk)
    }

    /// Request body. A non-finite temperature is skipped. `extra` is merged last and can
    /// override anything except `stream`, which is forced to the calling method's value.
    fn body(&self, req: &ChatRequest, stream: bool) -> Vec<u8> {
        let mut m = Map::new();
        if let Some(model) = &self.model {
            m.insert("model".into(), model.clone().into());
        }
        m.insert(
            "messages".into(),
            serde_json::to_value(&req.messages).unwrap_or_default(),
        );
        if let Some(t) = req
            .temperature
            .filter(|t| t.is_finite())
            .and_then(|t| t.to_string().parse::<f64>().ok())
        {
            m.insert("temperature".into(), t.into());
        }
        if let Some(n) = req.max_tokens {
            m.insert("max_tokens".into(), n.into());
        }
        if !req.stop.is_empty() {
            m.insert("stop".into(), req.stop.clone().into());
        }
        m.extend(req.extra.clone());
        m.insert("stream".into(), stream.into());
        serde_json::to_vec(&Value::Object(m)).unwrap_or_default()
    }
}

/// Owns a runtime and shuts it down without waiting for blocking tasks (DNS lookups run
/// there and can't be cancelled) when dropped, including on early return or panic.
struct BackgroundRuntime(Option<tokio::runtime::Runtime>);

impl BackgroundRuntime {
    fn get(&self) -> &tokio::runtime::Runtime {
        self.0.as_ref().expect("runtime present until drop")
    }
}

impl Drop for BackgroundRuntime {
    fn drop(&mut self) {
        if let Some(rt) = self.0.take() {
            rt.shutdown_background();
        }
    }
}

/// Resolves once `abort` is set (checked every [`ABORT_POLL`]); never resolves without one.
async fn abort_requested(abort: Option<&AbortFlag>) {
    let Some(flag) = abort else {
        return std::future::pending().await;
    };
    let mut tick = tokio::time::interval(ABORT_POLL);
    while !flag.is_aborted() {
        tick.tick().await;
    }
}

fn is_event_stream(resp: &Response) -> bool {
    resp.headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("text/event-stream"))
}

/// Incremental Server-Sent Events parser: feed bytes, get back the `data` of each
/// completed event (multiple `data:` lines joined with `\n`).
///
/// Lines may end in `\n` or `\r\n`; `:` comments and non-`data` fields are ignored; a
/// single space after the colon is optional. Bytes are decoded per complete line, so a
/// multi-byte character split across network chunks is safe. An event still open at the
/// end of the stream is discarded, as the SSE spec says.
#[derive(Default)]
struct SseParser {
    buf: Vec<u8>,
    data: Vec<String>,
}

impl SseParser {
    fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(bytes);
        let mut events = Vec::new();
        while let Some(nl) = self.buf.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = self.buf.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&raw[..nl]);
            if let Some(ev) = self.line(line.strip_suffix('\r').unwrap_or(&line)) {
                events.push(ev);
            }
        }
        events
    }

    /// Handle one line; returns an event when a blank line completes one.
    fn line(&mut self, line: &str) -> Option<String> {
        if line.is_empty() {
            return (!self.data.is_empty()).then(|| std::mem::take(&mut self.data).join("\n"));
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        if field == "data" {
            self.data
                .push(value.strip_prefix(' ').unwrap_or(value).to_string());
        }
        None
    }
}

/// A reply, or one stream event (`message` for replies, `delta` for events).
#[derive(Deserialize)]
struct RawChunk {
    #[serde(default)]
    choices: Vec<RawChoice>,
    usage: Option<RawUsage>,
    model: Option<String>,
    error: Option<Value>,
}

#[derive(Deserialize)]
struct RawUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct RawChoice {
    message: Option<RawMessage>,
    delta: Option<RawMessage>,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct RawMessage {
    content: Option<Content>,
    reasoning_content: Option<Value>,
    reasoning: Option<Value>,
}

/// `content` as a plain string or an array of `{"type":"text","text":...}` parts.
#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
struct Part {
    text: Option<String>,
}

impl Content {
    fn into_text(self) -> String {
        match self {
            Content::Text(t) => t,
            Content::Parts(p) => p.into_iter().filter_map(|p| p.text).collect(),
        }
    }
}

/// Accumulates replies or stream events into one response.
#[derive(Default)]
struct Acc {
    content: String,
    reasoning: Option<String>,
    finish_reason: Option<String>,
    usage: Option<Usage>,
    model: Option<String>,
}

impl Acc {
    /// Fold in one chunk; returns the content piece it carried, if any.
    fn apply(&mut self, chunk: RawChunk) -> Option<String> {
        if let Some(u) = chunk.usage {
            self.usage = Some(Usage {
                prompt_tokens: u.prompt_tokens.unwrap_or(0),
                completion_tokens: u.completion_tokens.unwrap_or(0),
            });
        }
        self.model = chunk.model.or(self.model.take());
        let choice = chunk.choices.into_iter().next()?;
        self.finish_reason = choice.finish_reason.or(self.finish_reason.take());
        let msg = choice.delta.or(choice.message)?;
        let reasoning = [msg.reasoning_content, msg.reasoning]
            .into_iter()
            .flatten()
            .find_map(|v| v.as_str().filter(|s| !s.is_empty()).map(str::to_string));
        if let Some(r) = reasoning {
            self.reasoning.get_or_insert_with(String::new).push_str(&r);
        }
        let piece = msg.content?.into_text();
        if piece.is_empty() {
            return None;
        }
        self.content.push_str(&piece);
        Some(piece)
    }

    fn finish(self, start: Instant) -> ChatResponse {
        ChatResponse {
            content: self.content,
            reasoning: self.reasoning,
            finish_reason: self.finish_reason,
            usage: self.usage,
            model: self.model,
            elapsed: start.elapsed(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{Reply, serve};
    use serde_json::json;
    use std::sync::Arc;

    const OK: &str = r#"{"model":"m1","choices":[{"message":{"role":"assistant","content":"Hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2}}"#;

    fn ep(url: &str, key: Option<&str>) -> LlmEndpoint {
        LlmEndpoint {
            base_url: url.into(),
            model: None,
            api_key: key.map(str::to_string),
            timeout: Duration::from_secs(5),
        }
    }

    fn client(url: &str, key: Option<&str>) -> OpenAiLlmClient {
        OpenAiLlmClient::new(ep(url, key)).unwrap()
    }

    /// Resolver whose lookup blocks a `spawn_blocking` thread, like getaddrinfo does.
    struct SlowResolver;

    impl reqwest::dns::Resolve for SlowResolver {
        fn resolve(&self, _name: reqwest::dns::Name) -> reqwest::dns::Resolving {
            Box::pin(async {
                tokio::task::spawn_blocking(|| std::thread::sleep(Duration::from_secs(3)))
                    .await
                    .ok();
                let addrs: reqwest::dns::Addrs = Box::new(std::iter::empty());
                Ok(addrs)
            })
        }
    }

    fn slow_dns_client(timeout: Duration) -> OpenAiLlmClient {
        let mut e = ep("http://slow-dns.test:8080", None);
        e.timeout = timeout;
        OpenAiLlmClient::with_builder(e, Client::builder().dns_resolver(Arc::new(SlowResolver)))
            .unwrap()
    }

    #[test]
    fn timeout_returns_promptly_despite_blocking_dns() {
        let c = slow_dns_client(Duration::from_millis(200));
        let start = Instant::now();
        let err = c.chat(&req(), None).unwrap_err();
        assert_eq!(err, LlmError::Timeout(Duration::from_millis(200)));
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "{:?}",
            start.elapsed()
        );
    }

    #[test]
    fn request_timeout_override_is_reported_and_enforced() {
        let c = slow_dns_client(Duration::from_secs(30));
        let r = ChatRequest {
            timeout: Some(Duration::from_millis(150)),
            ..req()
        };
        let start = Instant::now();
        let err = c.chat(&r, None).unwrap_err();
        assert_eq!(err, LlmError::Timeout(Duration::from_millis(150)));
        assert!(start.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn abort_returns_promptly_despite_blocking_dns() {
        let c = slow_dns_client(Duration::from_secs(30));
        let abort = AbortFlag::new();
        let a2 = abort.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            a2.abort();
        });
        let start = Instant::now();
        let err = c.chat(&req(), Some(&abort)).unwrap_err();
        assert_eq!(err, LlmError::Aborted);
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "{:?}",
            start.elapsed()
        );
    }

    fn req() -> ChatRequest {
        ChatRequest {
            messages: vec![ChatMessage::system("s"), ChatMessage::user("hi")],
            ..Default::default()
        }
    }

    fn sent_body(seen: &std::sync::Mutex<Vec<crate::test_server::Req>>) -> Value {
        let seen = seen.lock().unwrap();
        serde_json::from_slice(&seen[0].body).unwrap()
    }

    fn chunk(content: &str) -> String {
        json!({"choices":[{"delta":{"content":content}}]}).to_string()
    }

    #[test]
    fn body_shape_defaults() {
        let (url, seen) = serve(|_| Reply::json(200, OK));
        client(&url, None).chat(&req(), None).unwrap();
        let b = sent_body(&seen);
        assert!(b.get("model").is_none());
        assert!(b.get("stop").is_none());
        assert!(b.get("temperature").is_none());
        assert_eq!(b["stream"], false);
        assert_eq!(b["messages"][0], json!({"role":"system","content":"s"}));
        assert_eq!(b["messages"][1], json!({"role":"user","content":"hi"}));
        let head = seen.lock().unwrap()[0].head.clone();
        assert!(head.starts_with("POST /v1/chat/completions"), "{head}");
    }

    #[test]
    fn body_shape_options_and_extra_override() {
        let (url, seen) = serve(|_| Reply::json(200, OK));
        let mut e = ep(&url, None);
        e.model = Some("qwen".into());
        let mut r = req();
        r.temperature = Some(0.2);
        r.max_tokens = Some(64);
        r.stop = vec!["\n\n".into()];
        r.extra.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": false}),
        );
        r.extra.insert("max_tokens".into(), json!(8));
        OpenAiLlmClient::new(e).unwrap().chat(&r, None).unwrap();
        let b = sent_body(&seen);
        assert_eq!(b["model"], "qwen");
        assert_eq!(b["temperature"], 0.2);
        assert_eq!(b["stop"], json!(["\n\n"]));
        assert_eq!(b["max_tokens"], 8);
        assert_eq!(b["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn bearer_only_for_non_blank_key() {
        let (url, seen) = serve(|_| Reply::json(200, OK));
        client(&url, Some("sk-test")).chat(&req(), None).unwrap();
        client(&url, Some("  ")).chat(&req(), None).unwrap();
        client(&url, None).chat(&req(), None).unwrap();
        let seen = seen.lock().unwrap();
        assert!(seen[0].head.contains("authorization: bearer sk-test"));
        assert!(!seen[1].head.contains("authorization"));
        assert!(!seen[2].head.contains("authorization"));
    }

    #[test]
    fn parses_response() {
        let (url, _) = serve(|_| Reply::json(200, OK));
        let r = client(&url, None).chat(&req(), None).unwrap();
        assert_eq!(r.content, "Hello");
        assert_eq!(r.finish_reason.as_deref(), Some("stop"));
        assert_eq!(r.model.as_deref(), Some("m1"));
        assert_eq!(
            r.usage,
            Some(Usage {
                prompt_tokens: 7,
                completion_tokens: 2
            })
        );
        assert!(r.reasoning.is_none());
    }

    #[test]
    fn null_content_and_reasoning() {
        let body = r#"{"choices":[{"message":{"content":null,"reasoning_content":"hmm"}}]}"#;
        let (url, _) = serve(move |_| Reply::json(200, body));
        let r = client(&url, None).chat(&req(), None).unwrap();
        assert_eq!(r.content, "");
        assert_eq!(r.reasoning.as_deref(), Some("hmm"));
        assert!(r.usage.is_none());
    }

    #[test]
    fn auth_failures() {
        for code in [401, 403] {
            let (url, _) = serve(move |_| Reply::json(code, "{}"));
            let e = client(&url, Some("sk-k")).chat(&req(), None).unwrap_err();
            assert_eq!(e, LlmError::Unauthorized(code));
            assert!(!e.to_string().contains("sk-k"));
        }
    }

    #[test]
    fn http_error_snippet_truncated_and_redacted() {
        let body = format!("bad key sk-secret {}", "x".repeat(1000));
        let (url, _) = serve(move |_| Reply::json(500, &body));
        let e = client(&url, Some("sk-secret"))
            .chat(&req(), None)
            .unwrap_err();
        let LlmError::Http { status, body } = &e else {
            panic!("{e:?}");
        };
        assert_eq!(*status, 500);
        assert!(body.chars().count() <= 300);
        assert!(body.contains("<redacted>"));
        assert!(!e.to_string().contains("sk-secret"));
    }

    #[test]
    fn bad_responses() {
        for body in ["not json at all", r#"{"id":"x"}"#, r#"{"choices":[]}"#] {
            let (url, _) = serve(move |_| Reply::json(200, body));
            let e = client(&url, None).chat(&req(), None).unwrap_err();
            assert!(matches!(e, LlmError::BadResponse(_)), "{body}: {e:?}");
        }
    }

    #[test]
    fn connection_refused() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        drop(l);
        let e = client(&url, None).chat(&req(), None).unwrap_err();
        assert!(matches!(e, LlmError::Connect(_)), "{e:?}");
    }

    #[test]
    fn timeout_and_per_request_override() {
        let (url, _) = serve(|_| Reply::Stall);
        let mut e = ep(&url, None);
        e.timeout = Duration::from_millis(300);
        let c = OpenAiLlmClient::new(e).unwrap();
        let t = Instant::now();
        assert_eq!(
            c.chat(&req(), None).unwrap_err(),
            LlmError::Timeout(Duration::from_millis(300))
        );
        assert!(t.elapsed() < Duration::from_secs(2));

        let mut r = req();
        r.timeout = Some(Duration::from_millis(150));
        assert_eq!(
            client(&url, None).chat(&r, None).unwrap_err(),
            LlmError::Timeout(Duration::from_millis(150))
        );
        assert_eq!(
            LlmError::Timeout(Duration::from_millis(2000)).to_string(),
            "timed out after 2.0 s"
        );
    }

    #[test]
    fn abort_is_quick() {
        let (url, _) = serve(|_| Reply::Stall);
        let flag = AbortFlag::new();
        let f2 = flag.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            f2.abort();
        });
        let t = Instant::now();
        let e = client(&url, None).chat(&req(), Some(&flag)).unwrap_err();
        assert_eq!(e, LlmError::Aborted);
        assert!(t.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn stream_delivers_deltas_in_order() {
        let events = [
            r#"{"model":"m","choices":[{"delta":{"role":"assistant"}}]}"#.to_string(),
            chunk("Hel"),
            json!({"choices":[{"delta":{"reasoning_content":"th"}}]}).to_string(),
            chunk("lo"),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}})
                .to_string(),
            "[DONE]".to_string(),
        ];
        let (url, seen) = serve(move |_| Reply::Sse(events.to_vec(), Duration::ZERO));
        let mut got = Vec::new();
        let r = client(&url, None)
            .chat_stream(&req(), None, &mut |d| got.push(d.to_string()))
            .unwrap();
        assert_eq!(got, ["Hel", "lo"]);
        assert_eq!(r.content, "Hello");
        assert_eq!(r.reasoning.as_deref(), Some("th"));
        assert_eq!(r.finish_reason.as_deref(), Some("stop"));
        assert_eq!(r.model.as_deref(), Some("m"));
        assert_eq!(r.usage.map(|u| u.completion_tokens), Some(2));
        assert_eq!(sent_body(&seen)["stream"], true);
    }

    #[test]
    fn stream_without_done_is_ok_with_content() {
        let c1 = chunk("Hi");
        let (url, _) = serve(move |_| Reply::Sse(vec![c1.clone()], Duration::ZERO));
        let r = client(&url, None)
            .chat_stream(&req(), None, &mut |_| {})
            .unwrap();
        assert_eq!(r.content, "Hi");

        let (url, _) = serve(|_| Reply::sse(&[]));
        let e = client(&url, None)
            .chat_stream(&req(), None, &mut |_| {})
            .unwrap_err();
        assert!(matches!(e, LlmError::BadResponse(_)), "{e:?}");
    }

    #[test]
    fn stream_falls_back_to_plain_json() {
        let (url, _) = serve(|_| Reply::json(200, OK));
        let mut got = String::new();
        let r = client(&url, None)
            .chat_stream(&req(), None, &mut |d| got.push_str(d))
            .unwrap();
        assert_eq!((got.as_str(), r.content.as_str()), ("Hello", "Hello"));
    }

    #[test]
    fn abort_mid_stream() {
        let events: Vec<String> = (0..10).map(|i| chunk(&i.to_string())).collect();
        let (url, _) = serve(move |_| Reply::Sse(events.clone(), Duration::from_millis(200)));
        let flag = AbortFlag::new();
        let t = Instant::now();
        let mut n = 0;
        let e = client(&url, None)
            .chat_stream(&req(), Some(&flag), &mut |_| {
                n += 1;
                flag.abort();
            })
            .unwrap_err();
        assert_eq!(e, LlmError::Aborted);
        assert_eq!(n, 1);
        assert!(t.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn stream_timeout() {
        let events: Vec<String> = (0..10).map(|i| chunk(&i.to_string())).collect();
        let (url, _) = serve(move |_| Reply::Sse(events.clone(), Duration::from_millis(200)));
        let mut r = req();
        r.timeout = Some(Duration::from_millis(500));
        let e = client(&url, None)
            .chat_stream(&r, None, &mut |_| {})
            .unwrap_err();
        assert_eq!(e, LlmError::Timeout(Duration::from_millis(500)));
    }

    #[test]
    fn lists_models() {
        let body = r#"{"data":[{"id":"b"},{"id":"a"}]}"#;
        let (url, seen) = serve(move |_| Reply::json(200, body));
        assert_eq!(client(&url, None).list_models().unwrap(), ["b", "a"]);
        assert!(seen.lock().unwrap()[0].head.starts_with("GET /v1/models"));

        let (url, _) = serve(|_| Reply::json(200, "{}"));
        let e = client(&url, None).list_models().unwrap_err();
        assert!(matches!(e, LlmError::BadResponse(_)));
    }

    #[test]
    fn redirects_are_not_followed() {
        let (target, target_seen) = serve(|_| Reply::json(200, OK));
        let (url, _) = serve(move |_| Reply::Redirect(format!("{target}/v1/chat/completions")));
        let e = client(&url, None).chat(&req(), None).unwrap_err();
        assert!(matches!(e, LlmError::Http { status: 302, .. }), "{e:?}");
        assert!(target_seen.lock().unwrap().is_empty());
    }

    #[test]
    fn debug_redacts_key() {
        let c = client("http://localhost:1", Some("sk-secret"));
        assert!(!format!("{c:?}").contains("sk-secret"));
        assert!(!format!("{:?}", ep("http://x", Some("sk-secret"))).contains("sk-secret"));
        assert_eq!(c.base_url(), "http://localhost:1/v1");
    }

    fn raw(chunks: &[&[u8]]) -> Reply {
        Reply::Raw(
            chunks.iter().map(|c| c.to_vec()).collect(),
            Duration::from_millis(20),
        )
    }

    fn stream_text(reply: Reply) -> (Result<ChatResponse, LlmError>, Vec<String>) {
        let (url, _) = serve(move |_| match &reply {
            Reply::Raw(c, d) => Reply::Raw(c.clone(), *d),
            Reply::Sse(c, d) => Reply::Sse(c.clone(), *d),
            _ => unreachable!(),
        });
        let mut got = Vec::new();
        let r = client(&url, None).chat_stream(&req(), None, &mut |d| got.push(d.to_string()));
        (r, got)
    }

    fn wait_closed(flag: &std::sync::atomic::AtomicBool) -> bool {
        for _ in 0..30 {
            if flag.load(std::sync::atomic::Ordering::SeqCst) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        false
    }

    #[test]
    fn connection_closed_after_abort_and_timeout() {
        for stream in [false, true] {
            let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let c2 = closed.clone();
            let (url, _) = serve(move |_| Reply::Hold(c2.clone()));
            let flag = AbortFlag::new();
            let f2 = flag.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(200));
                f2.abort();
            });
            let c = client(&url, None);
            let e = if stream {
                c.chat_stream(&req(), Some(&flag), &mut |_| {}).unwrap_err()
            } else {
                c.chat(&req(), Some(&flag)).unwrap_err()
            };
            assert_eq!(e, LlmError::Aborted);
            assert!(
                wait_closed(&closed),
                "abort left the socket open (stream={stream})"
            );
        }
        let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let c2 = closed.clone();
        let (url, _) = serve(move |_| Reply::Hold(c2.clone()));
        let mut r = req();
        r.timeout = Some(Duration::from_millis(200));
        let e = client(&url, None)
            .chat_stream(&r, None, &mut |_| {})
            .unwrap_err();
        assert!(matches!(e, LlmError::Timeout(_)));
        assert!(wait_closed(&closed), "timeout left the socket open");
    }

    #[test]
    fn sse_crlf_comments_and_fields() {
        let (r, got) = stream_text(raw(&[
            b": hello\r\nevent: message\r\nid: 1\r\nretry: 5\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"A\"}}]}\r\n\r\n",
            b"data:{\"choices\":[{\"delta\":{\"content\":\"B\"}}]}\n\n",
            b"data:[DONE]\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"IGNORED\"}}]}\n\n",
        ]));
        assert_eq!(got, ["A", "B"]);
        assert_eq!(r.unwrap().content, "AB");
    }

    #[test]
    fn sse_event_split_across_writes_and_multiline_data() {
        let (r, got) = stream_text(raw(&[
            b"data: {\"choices\":[{\"del",
            b"ta\":{\"content\":\"x\"}}]}\n",
            b"\ndata: {\"choices\":[{\"delta\":\ndata: {\"content\":\"y\"}}]}\n\n",
            b"data: [DONE]\n\n",
        ]));
        assert_eq!(got, ["x", "y"]);
        assert_eq!(r.unwrap().content, "xy");
    }

    #[test]
    fn sse_multibyte_char_split_across_writes() {
        let (r, got) = stream_text(raw(&[
            b"data: {\"choices\":[{\"delta\":{\"content\":\"caf\xC3",
            b"\xA9 \xE2\x82",
            b"\xAC\"}}]}\n\ndata: [DONE]\n\n",
        ]));
        assert_eq!(got, ["caf\u{e9} \u{20ac}"]);
        assert!(r.is_ok());
    }

    #[test]
    fn stream_error_event_is_error_and_redacted() {
        let events = [
            chunk("a"),
            r#"{"error":{"message":"boom sk-secret"}}"#.to_string(),
        ];
        let (url, _) = serve(move |_| Reply::Sse(events.to_vec(), Duration::ZERO));
        let e = client(&url, Some("sk-secret"))
            .chat_stream(&req(), None, &mut |_| {})
            .unwrap_err();
        let LlmError::BadResponse(m) = &e else {
            panic!("{e:?}")
        };
        assert!(m.contains("boom") && !m.contains("sk-secret"), "{m}");
    }

    #[test]
    fn stream_http_errors_redact_key() {
        let (url, _) = serve(|_| Reply::json(401, "{}"));
        let e = client(&url, Some("sk-secret"))
            .chat_stream(&req(), None, &mut |_| {})
            .unwrap_err();
        assert_eq!(e, LlmError::Unauthorized(401));
        let (url, _) = serve(|_| Reply::json(500, "oops sk-secret"));
        let e = client(&url, Some("sk-secret"))
            .chat_stream(&req(), None, &mut |_| {})
            .unwrap_err();
        assert_eq!(
            e,
            LlmError::Http {
                status: 500,
                body: "oops <redacted>".into()
            }
        );
    }

    #[test]
    fn stream_sends_accept_header() {
        let (url, seen) = serve(|_| Reply::sse(&["[DONE]"]));
        client(&url, None)
            .chat_stream(&req(), None, &mut |_| {})
            .unwrap();
        assert!(
            seen.lock().unwrap()[0]
                .head
                .contains("accept: text/event-stream")
        );
    }

    #[test]
    fn reasoning_only_stream_and_keepalive_chunks() {
        let events = [
            json!({"choices":[],"prompt_filter_results":[{}]}).to_string(),
            json!({"model":"m","choices":[]}).to_string(),
            json!({"choices":[{"delta":{"reasoning":"think"}}]}).to_string(),
        ];
        let (url, _) = serve(move |_| Reply::Sse(events.to_vec(), Duration::ZERO));
        let mut got = 0;
        let r = client(&url, None)
            .chat_stream(&req(), None, &mut |_| got += 1)
            .unwrap();
        assert_eq!((got, r.content.as_str()), (0, ""));
        assert_eq!(r.reasoning.as_deref(), Some("think"));
        assert_eq!(r.model.as_deref(), Some("m"));
    }

    #[test]
    fn oversized_reply_is_rejected() {
        let body = format!(
            r#"{{"choices":[{{"message":{{"content":"{}"}}}}]}}"#,
            "a".repeat(5 * 1024 * 1024)
        );
        let (url, _) = serve(move |_| Reply::json(200, &body));
        let e = client(&url, None).chat(&req(), None).unwrap_err();
        assert_eq!(e, LlmError::BadResponse("reply too large".into()));
    }

    #[test]
    fn lenient_usage_and_content_parts() {
        let body = r#"{"choices":[{"message":{"content":[{"type":"text","text":"Hel"},{"type":"text","text":"lo"}]}}],"usage":{"prompt_tokens":null,"completion_tokens":4}}"#;
        let (url, _) = serve(move |_| Reply::json(200, body));
        let r = client(&url, None).chat(&req(), None).unwrap();
        assert_eq!(r.content, "Hello");
        assert_eq!(
            r.usage,
            Some(Usage {
                prompt_tokens: 0,
                completion_tokens: 4
            })
        );
        let body = r#"{"choices":[{"message":{"content":"x"}}],"usage":null}"#;
        let (url, _) = serve(move |_| Reply::json(200, body));
        assert!(
            client(&url, None)
                .chat(&req(), None)
                .unwrap()
                .usage
                .is_none()
        );
    }

    #[test]
    fn stream_flag_forced_and_key_trimmed() {
        let (url, seen) = serve(|_| Reply::json(200, OK));
        let mut r = req();
        r.extra.insert("stream".into(), json!(true));
        r.temperature = Some(f32::NAN);
        client(&url, Some("  sk-t \n")).chat(&r, None).unwrap();
        let b = sent_body(&seen);
        assert_eq!(b["stream"], false);
        assert!(b.get("temperature").is_none());
        assert!(
            seen.lock().unwrap()[0]
                .head
                .contains("authorization: bearer sk-t\n")
        );
    }
}
