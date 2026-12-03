//! OpenAI-compatible endpoint helpers and the remote speech-to-text engine.

use std::fmt;
use std::io::{Cursor, Read};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use aks_core::{SttEngine, SttOpts};
use anyhow::{Context, Result, anyhow, bail};
use reqwest::StatusCode;
use reqwest::blocking::{Client, multipart};
use serde::Deserialize;

/// How often a pending request checks the abort flag.
const ABORT_POLL: Duration = Duration::from_millis(50);
/// Maximum characters of an error response body included in messages.
const BODY_SNIPPET_CHARS: usize = 300;
/// Maximum bytes read from an error body.
const ERROR_BODY_LIMIT: u64 = 64 * 1024;
/// Maximum bytes read from a successful response body.
const OK_BODY_LIMIT: u64 = 4 * 1024 * 1024;

/// Settings for an OpenAI-compatible STT endpoint.
#[derive(Clone)]
pub struct OpenAiConfig {
    /// API base URL (normalized, e.g. `http://localhost:8080/v1`).
    pub base_url: String,
    /// Model name sent in requests.
    pub model: String,
    /// Bearer token; sent only when non-empty.
    pub api_key: Option<String>,
    /// Per-request timeout.
    pub timeout: Duration,
}

impl fmt::Debug for OpenAiConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiConfig")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Whether the authority of `url` is a loopback host (localhost, 127.0.0.0/8, ::1).
fn is_loopback(url: &str) -> bool {
    let hp = host_port(url);
    let host = if let Some(inner) = hp.strip_prefix('[') {
        inner.split(']').next().unwrap_or("")
    } else {
        hp.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Build the HTTP client. Loopback endpoints bypass any system proxy.
fn build_client(timeout: Duration, base_url: &str) -> Result<Client> {
    let mut b = Client::builder()
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(concat!("aks_whisper/", env!("CARGO_PKG_VERSION")));
    if is_loopback(base_url) {
        b = b.no_proxy();
    }
    b.build().context("failed to build HTTP client")
}

fn bearer(key: Option<&str>) -> Option<&str> {
    key.filter(|k| !k.trim().is_empty())
}

/// Read at most `limit` bytes of a response body as lossy UTF-8.
fn read_limited(resp: reqwest::blocking::Response, limit: u64) -> String {
    let mut buf = Vec::new();
    let _ = resp.take(limit).read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}

/// Truncate to at most [`BODY_SNIPPET_CHARS`] characters (char-boundary safe), with the
/// API key (if any) redacted first.
fn snippet(body: &str, key: Option<&str>) -> String {
    let body = match bearer(key) {
        Some(k) => body.replace(k, "<redacted>"),
        None => body.to_string(),
    };
    body.trim().chars().take(BODY_SNIPPET_CHARS).collect()
}

/// Encode 16 kHz mono f32 samples as a 16-bit PCM WAV in memory.
pub(crate) fn encode_wav(pcm: &[f32]) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: aks_core::SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cur = Cursor::new(Vec::with_capacity(44 + pcm.len() * 2));
    {
        let mut w = hound::WavWriter::new(&mut cur, spec).context("wav header")?;
        for &s in pcm {
            let v = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
            w.write_sample(v).context("wav sample")?;
        }
        w.finalize().context("wav finalize")?;
    }
    Ok(cur.into_inner())
}

#[derive(Deserialize)]
struct TranscriptionResponse {
    text: String,
}

/// Speech-to-text through an OpenAI-compatible `/audio/transcriptions` endpoint.
pub struct OpenAiSttEngine {
    client: Client,
    url: String,
    model: String,
    api_key: Option<String>,
    name: String,
}

impl fmt::Debug for OpenAiSttEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiSttEngine")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl OpenAiSttEngine {
    /// Build an engine. Does not touch the network.
    pub fn new(config: OpenAiConfig) -> Result<Self> {
        let base = normalize_base_url(&config.base_url)?;
        let name = format!("openai:{}@{}", config.model, host_port(&base));
        Ok(Self {
            client: build_client(config.timeout, &base)?,
            url: format!("{base}/audio/transcriptions"),
            model: config.model,
            api_key: bearer(config.api_key.as_deref()).map(str::to_string),
            name,
        })
    }
}

impl SttEngine for OpenAiSttEngine {
    fn name(&self) -> &str {
        &self.name
    }

    /// Blocking. If `opts.abort` fires, this returns "transcription cancelled" within about
    /// 50 ms, but the helper thread running the HTTP request keeps going until the request
    /// completes or hits the configured timeout; its result is discarded.
    fn transcribe(&self, pcm_16k_mono: &[f32], opts: &SttOpts) -> Result<String> {
        if pcm_16k_mono.is_empty() {
            return Ok(String::new());
        }
        let wav = encode_wav(pcm_16k_mono)?;
        let client = self.client.clone();
        let url = self.url.clone();
        let model = self.model.clone();
        let key = self.api_key.clone();
        let language = opts.language.clone().filter(|l| !l.is_empty());
        let prompt = opts.initial_prompt.clone().filter(|p| !p.is_empty());
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let result = (|| -> Result<String> {
                let part = multipart::Part::bytes(wav)
                    .file_name("audio.wav")
                    .mime_str("audio/wav")
                    .context("audio part")?;
                let mut form = multipart::Form::new()
                    .part("file", part)
                    .text("model", model)
                    .text("response_format", "json");
                if let Some(l) = language {
                    form = form.text("language", l);
                }
                if let Some(p) = prompt {
                    form = form.text("prompt", p);
                }
                let mut req = client.post(&url).multipart(form);
                if let Some(k) = &key {
                    req = req.bearer_auth(k);
                }
                let resp = req.send().map_err(|e| request_error(&url, e))?;
                let status = resp.status();
                if !status.is_success() {
                    let body = read_limited(resp, ERROR_BODY_LIMIT);
                    bail!(
                        "transcription failed: HTTP {status}: {}",
                        snippet(&body, key.as_deref())
                    );
                }
                let body = read_limited(resp, OK_BODY_LIMIT);
                let parsed: TranscriptionResponse = serde_json::from_str(&body).map_err(|_| {
                    anyhow!(
                        "unexpected transcription response: {}",
                        snippet(&body, key.as_deref())
                    )
                })?;
                Ok(parsed.text.trim().to_string())
            })();
            let _ = tx.send(result);
        });
        loop {
            if opts.abort.as_ref().is_some_and(|a| a.is_aborted()) {
                bail!("transcription cancelled");
            }
            match rx.recv_timeout(ABORT_POLL) {
                Ok(r) => return r,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => bail!("transcription request failed"),
            }
        }
    }
}

/// Describe a transport error without leaking headers.
fn request_error(url: &str, e: reqwest::Error) -> anyhow::Error {
    let host = host_port(url);
    if e.is_timeout() {
        anyhow!("request to {host} timed out")
    } else if e.is_connect() {
        anyhow!("couldn't reach {host}")
    } else {
        anyhow!("request to {host} failed: {}", e.without_url())
    }
}

#[derive(Deserialize)]
struct ModelList {
    data: Vec<ModelItem>,
}

#[derive(Deserialize)]
struct ModelItem {
    id: String,
}

/// Why a model-list request failed. `Hard` means the endpoint is unreachable or rejected
/// us; `Soft` means it answered but not with a usable list.
pub(crate) enum ListFailure {
    Hard(anyhow::Error),
    Soft(anyhow::Error),
}

impl ListFailure {
    fn into_error(self) -> anyhow::Error {
        match self {
            ListFailure::Hard(e) | ListFailure::Soft(e) => e,
        }
    }
}

/// List model ids offered by `GET {base}/models`, sorted and deduplicated.
///
/// Blocking: callers in an async context must use `spawn_blocking` or a plain thread.
pub fn list_models(
    base_url: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<Vec<String>> {
    list_models_classified(base_url, api_key, timeout).map_err(ListFailure::into_error)
}

pub(crate) fn list_models_classified(
    base_url: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> std::result::Result<Vec<String>, ListFailure> {
    use ListFailure::{Hard, Soft};
    let base = normalize_base_url(base_url).map_err(Hard)?;
    let host = host_port(&base);
    let client = build_client(timeout, &base).map_err(Hard)?;
    let mut req = client.get(format!("{base}/models"));
    if let Some(k) = bearer(api_key) {
        req = req.bearer_auth(k);
    }
    let resp = req.send().map_err(|e| {
        Hard(if e.is_connect() {
            anyhow!("Couldn't reach {host} \u{2014} is the server running?")
        } else if e.is_timeout() {
            anyhow!("{host} did not answer in time")
        } else {
            anyhow!("Request to {host} failed: {}", e.without_url())
        })
    })?;
    let status = resp.status();
    match status {
        s if s.is_success() => {}
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            return Err(Hard(anyhow!("The server rejected the API key ({status})")));
        }
        StatusCode::NOT_FOUND => {
            return Err(Soft(anyhow!(
                "{host} has no /v1/models; is this an OpenAI-compatible URL?"
            )));
        }
        _ => {
            let body = read_limited(resp, ERROR_BODY_LIMIT);
            return Err(Soft(anyhow!(
                "{host} answered HTTP {status}: {}",
                snippet(&body, api_key)
            )));
        }
    }
    let body = read_limited(resp, OK_BODY_LIMIT);
    let list: ModelList = serde_json::from_str(&body).map_err(|_| {
        Soft(anyhow!(
            "{host} returned an invalid model list; is this an OpenAI-compatible URL?"
        ))
    })?;
    let mut ids: Vec<String> = list.data.into_iter().map(|m| m.id).collect();
    ids.sort();
    ids.dedup();
    Ok(ids)
}

/// Check that `{base}/audio/transcriptions` exists by sending a 0.2 s silent clip.
///
/// 404, 405 and 501 mean the server cannot transcribe speech; unreachable, timed-out and
/// key-rejected (401/403) endpoints also fail. Any other answer (200, 400, 422, 5xx, empty
/// text) counts as present. Blocking.
pub(crate) fn probe_transcriptions(
    base_url: &str,
    model: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<()> {
    let base = normalize_base_url(base_url)?;
    let host = host_port(&base);
    let url = format!("{base}/audio/transcriptions");
    let wav = encode_wav(&vec![0.0f32; aks_core::SAMPLE_RATE as usize / 5])?;
    let part = multipart::Part::bytes(wav)
        .file_name("audio.wav")
        .mime_str("audio/wav")
        .context("audio part")?;
    let form = multipart::Form::new()
        .part("file", part)
        .text("model", model.to_string())
        .text("response_format", "json");
    let mut req = build_client(timeout, &base)?.post(&url).multipart(form);
    if let Some(k) = bearer(api_key) {
        req = req.bearer_auth(k);
    }
    let resp = req.send().map_err(|e| {
        if e.is_connect() {
            anyhow!("Couldn't reach {host} \u{2014} is the server running?")
        } else if e.is_timeout() {
            anyhow!("{host} did not answer in time")
        } else {
            anyhow!("Request to {host} failed: {}", e.without_url())
        }
    })?;
    match resp.status() {
        StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED | StatusCode::NOT_IMPLEMENTED => {
            bail!(
                "{host} has no /v1/audio/transcriptions \u{2014} it can't transcribe speech. \
                 Ollama and LM Studio serve language models; use them as the Rewrite model."
            )
        }
        s @ (StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) => {
            bail!("The server rejected the API key ({s})")
        }
        _ => Ok(()),
    }
}

/// Endpoint suffixes users commonly paste; stripped before the version rule.
const ENDPOINT_SUFFIXES: [&str; 4] = [
    "/chat/completions",
    "/audio/transcriptions",
    "/completions",
    "/models",
];

/// Normalize a user-supplied endpoint to an API base URL.
///
/// Accepts `http://` and `https://` only (scheme is lowercased), trims whitespace and
/// trailing `/`, strips a pasted endpoint suffix such as `/chat/completions`, and appends
/// `/v1` unless the last path segment is already a version (`v` plus digits, any case).
/// Queries, fragments, credentials in the URL, bad ports and empty hosts are rejected.
pub fn normalize_base_url(input: &str) -> Result<String> {
    let s = input.trim();
    let (scheme, rest) = if let Some(r) = strip_scheme(s, "http://") {
        ("http://", r)
    } else if let Some(r) = strip_scheme(s, "https://") {
        ("https://", r)
    } else {
        bail!("endpoint must start with http:// or https://");
    };
    if s.contains('?') || s.contains('#') {
        bail!("endpoint must not contain a query string or fragment");
    }
    if s.chars().any(char::is_whitespace) {
        bail!("endpoint must not contain spaces");
    }
    let (authority, path) = match rest.find('/') {
        Some(i) => rest.split_at(i),
        None => (rest, ""),
    };
    if authority.contains('@') {
        bail!("endpoint must not contain credentials; put the key in the API key field");
    }
    validate_authority(authority)?;
    let authority = authority.to_ascii_lowercase();
    let authority = authority.as_str();
    let mut path = path.trim_end_matches('/');
    for suffix in ENDPOINT_SUFFIXES {
        if let Some(p) = path.strip_suffix(suffix) {
            path = p;
            break;
        }
    }
    let last = path.rsplit('/').next().unwrap_or("");
    let versioned = last
        .strip_prefix(['v', 'V'])
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
    Ok(if versioned {
        format!("{scheme}{authority}{path}")
    } else {
        format!("{scheme}{authority}{path}/v1")
    })
}

/// Check `host[:port]` (host may be a bracketed IPv6 literal).
fn validate_authority(authority: &str) -> Result<()> {
    let (host, port) = if let Some(inner) = authority.strip_prefix('[') {
        let Some((host, after)) = inner.split_once(']') else {
            bail!("endpoint has an unclosed [ in the host");
        };
        match after {
            "" => (host, None),
            a => match a.strip_prefix(':') {
                Some(p) => (host, Some(p)),
                None => bail!("endpoint has unexpected text after the IPv6 address"),
            },
        }
    } else {
        match authority.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        }
    };
    if host.is_empty() {
        bail!("endpoint has no host");
    }
    if let Some(p) = port {
        match p.parse::<u16>() {
            Ok(n) if n >= 1 && p.bytes().all(|b| b.is_ascii_digit()) => {}
            _ => bail!("endpoint port must be 1-65535"),
        }
    }
    Ok(())
}

/// Case-insensitive scheme prefix strip.
fn strip_scheme<'a>(s: &'a str, scheme: &str) -> Option<&'a str> {
    let head = s.get(..scheme.len())?;
    head.eq_ignore_ascii_case(scheme)
        .then(|| &s[scheme.len()..])
}

/// `host[:port]` of an authority or URL, without scheme, userinfo or path.
pub(crate) fn host_port(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split('/').next().unwrap_or("");
    authority.rsplit('@').next().unwrap_or("").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(s: &str) -> String {
        normalize_base_url(s).unwrap()
    }

    #[test]
    fn appends_v1() {
        assert_eq!(n("http://localhost:8080"), "http://localhost:8080/v1");
        assert_eq!(n("http://localhost:8080/"), "http://localhost:8080/v1");
        assert_eq!(
            n("https://api.example.com/openai"),
            "https://api.example.com/openai/v1"
        );
        assert_eq!(n("  https://x.io  "), "https://x.io/v1");
    }

    #[test]
    fn keeps_existing_version() {
        assert_eq!(n("https://api.openai.com/v1"), "https://api.openai.com/v1");
        assert_eq!(n("https://api.openai.com/v1/"), "https://api.openai.com/v1");
        assert_eq!(n("https://x.io/api/v2"), "https://x.io/api/v2");
        // `v` alone or `vx` is not a version.
        assert_eq!(n("https://x.io/v"), "https://x.io/v/v1");
        assert_eq!(n("https://x.io/v1beta"), "https://x.io/v1beta/v1");
    }

    #[test]
    fn version_case_insensitive() {
        assert_eq!(n("https://x.io/V1"), "https://x.io/V1");
    }

    #[test]
    fn strips_endpoint_suffixes() {
        assert_eq!(n("https://x.io/v1/chat/completions"), "https://x.io/v1");
        assert_eq!(
            n("https://x.io/v1/audio/transcriptions/"),
            "https://x.io/v1"
        );
        assert_eq!(n("https://x.io/v1/models"), "https://x.io/v1");
        assert_eq!(n("https://x.io/v1/completions"), "https://x.io/v1");
        assert_eq!(n("https://x.io/chat/completions"), "https://x.io/v1");
    }

    #[test]
    fn port_validation() {
        assert_eq!(n("http://h:65535"), "http://h:65535/v1");
        for bad in [
            "http://h:0",
            "http://h:65536",
            "http://h:abc",
            "http://h:",
            "http://h:+80",
        ] {
            assert!(normalize_base_url(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn ipv6_hosts() {
        assert_eq!(n("http://[::1]:8080"), "http://[::1]:8080/v1");
        assert_eq!(n("http://[::1]"), "http://[::1]/v1");
        for bad in [
            "http://[::1",
            "http://[::1]x",
            "http://[]:80",
            "http://[::1]:99999",
        ] {
            assert!(normalize_base_url(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rejects_credentials() {
        let e = normalize_base_url("https://user:pw@x.io")
            .unwrap_err()
            .to_string();
        assert!(e.contains("API key"), "{e}");
    }

    #[test]
    fn host_lowercased_path_kept() {
        assert_eq!(
            n("http://LocalHost:8080/API"),
            "http://localhost:8080/API/v1"
        );
        assert_eq!(n("https://Api.OpenAI.com/v1"), "https://api.openai.com/v1");
        assert_eq!(n("http://[::1]:80"), "http://[::1]:80/v1");
    }

    #[test]
    fn scheme_case_insensitive() {
        assert_eq!(n("HTTPS://x.io"), "https://x.io/v1");
    }

    #[test]
    fn rejects_bad_input() {
        for bad in [
            "",
            "localhost:8080",
            "ftp://x.io",
            "http://",
            "http:///v1",
            "http://:8080",
            "https://x.io/v1?key=1",
            "https://x.io/v1#frag",
            "https://x .io",
            "http://",
        ] {
            assert!(normalize_base_url(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn host_port_extraction() {
        assert_eq!(host_port("http://localhost:8080/v1"), "localhost:8080");
        assert_eq!(host_port("https://user:pw@api.x.io/v1"), "api.x.io");
        assert_eq!(host_port("https://api.x.io"), "api.x.io");
    }
}

#[cfg(test)]
mod engine_tests {
    use super::*;
    use crate::test_server::{Reply, serve};
    use aks_core::AbortFlag;
    use std::time::Instant;

    fn cfg(url: &str, key: Option<&str>) -> OpenAiConfig {
        OpenAiConfig {
            base_url: url.to_string(),
            model: "whisper-1".into(),
            api_key: key.map(str::to_string),
            timeout: Duration::from_secs(5),
        }
    }

    fn has(hay: &[u8], needle: &[u8]) -> bool {
        hay.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn transcribes_and_sends_expected_request() {
        let (url, seen) = serve(|_| Reply::json(200, r#"{"text":" hi "}"#));
        let engine = OpenAiSttEngine::new(cfg(&url, Some("k"))).unwrap();
        assert!(engine.name().starts_with("openai:whisper-1@127.0.0.1:"));
        let out = engine
            .transcribe(&[0.1, -2.0, 2.0, 0.0], &SttOpts::default())
            .unwrap();
        assert_eq!(out, "hi");
        let req = seen.lock().unwrap()[0].clone();
        assert!(
            req.head.starts_with("POST /v1/audio/transcriptions"),
            "{}",
            req.head
        );
        assert!(req.head.contains("authorization: bearer k"));
        assert!(req.head.contains("user-agent: aks_whisper/"));
        assert!(has(&req.body, b"whisper-1"));
        assert!(has(&req.body, b"name=\"language\""));
        assert!(has(&req.body, b"filename=\"audio.wav\""));
        assert!(has(&req.body, b"RIFF"));
        assert!(has(&req.body, b"WAVE"));
        assert!(has(&req.body, &16000u32.to_le_bytes()));
        assert!(!has(&req.body, b"name=\"prompt\""));
        let opts = SttOpts {
            language: Some("fr".into()),
            initial_prompt: Some("Kubernetes".into()),
            ..SttOpts::default()
        };
        engine.transcribe(&[0.1; 8], &opts).unwrap();
        let req = seen.lock().unwrap()[1].clone();
        assert!(has(&req.body, b"name=\"language\"\r\n\r\nfr"));
        assert!(has(&req.body, b"name=\"prompt\"\r\n\r\nKubernetes"));
    }

    #[test]
    fn encode_wav_format_and_clamping() {
        let bytes = encode_wav(&[0.0, 2.0, -2.0, 0.5]).unwrap();
        let mut r = hound::WavReader::new(Cursor::new(bytes)).unwrap();
        let spec = r.spec();
        assert_eq!(
            (spec.channels, spec.sample_rate, spec.bits_per_sample),
            (1, 16000, 16)
        );
        let samples: Vec<i16> = r.samples::<i16>().map(Result::unwrap).collect();
        assert_eq!(samples.len(), 4);
        assert_eq!(samples[0], 0);
        assert_eq!(samples[1], 32767);
        assert_eq!(samples[2], -32767);
    }

    #[test]
    fn redirects_are_not_followed() {
        let (target, target_seen) = serve(|_| Reply::json(200, r#"{"text":"x"}"#));
        let loc = format!("{target}/v1/audio/transcriptions");
        let (url, _) = serve(move |_| Reply::Redirect(loc.clone()));
        let e = OpenAiSttEngine::new(cfg(&url, None)).unwrap();
        assert!(e.transcribe(&[0.0; 10], &SttOpts::default()).is_err());
        std::thread::sleep(Duration::from_millis(100));
        assert!(target_seen.lock().unwrap().is_empty());
    }

    #[test]
    fn loopback_detection_and_snippet_redaction() {
        for u in [
            "http://localhost:1/v1",
            "http://127.0.0.5/v1",
            "http://[::1]:2/v1",
        ] {
            assert!(is_loopback(u), "{u}");
        }
        assert!(!is_loopback("https://api.openai.com/v1"));
        assert_eq!(
            snippet("bad key sk-123 here", Some("sk-123")),
            "bad key <redacted> here"
        );
        assert_eq!(snippet(&"x".repeat(1000), None).len(), 300);
    }

    #[test]
    fn no_auth_header_without_key() {
        let (url, seen) = serve(|_| Reply::json(200, r#"{"text":"x"}"#));
        for key in [None, Some("")] {
            let e = OpenAiSttEngine::new(cfg(&url, key)).unwrap();
            e.transcribe(&[0.0; 10], &SttOpts::default()).unwrap();
        }
        for r in seen.lock().unwrap().iter() {
            assert!(!r.head.contains("authorization"));
        }
    }

    #[test]
    fn empty_pcm_is_empty_text() {
        let e = OpenAiSttEngine::new(cfg("http://127.0.0.1:9", None)).unwrap();
        assert_eq!(e.transcribe(&[], &SttOpts::default()).unwrap(), "");
    }

    #[test]
    fn http_error_includes_status_and_body_not_key() {
        let (url, _) = serve(|_| Reply::json(500, "boom \u{e9}\u{e9} details"));
        let e = OpenAiSttEngine::new(cfg(&url, Some("topsecret"))).unwrap();
        let err = format!(
            "{:#}",
            e.transcribe(&[0.0; 10], &SttOpts::default()).unwrap_err()
        );
        assert!(err.contains("500") && err.contains("boom"), "{err}");
        assert!(!err.contains("topsecret"));
        assert!(!format!("{:?}", cfg(&url, Some("topsecret"))).contains("topsecret"));
    }

    #[test]
    fn abort_returns_promptly() {
        let (url, _) = serve(|_| Reply::Stall);
        let e = OpenAiSttEngine::new(cfg(&url, None)).unwrap();
        let abort = AbortFlag::new();
        let a2 = abort.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            a2.abort();
        });
        let opts = SttOpts {
            abort: Some(abort),
            ..SttOpts::default()
        };
        let t = Instant::now();
        let err = e.transcribe(&[0.0; 100], &opts).unwrap_err();
        assert!(err.to_string().contains("cancelled"));
        assert!(t.elapsed() < Duration::from_millis(500));
    }

    #[test]
    fn list_models_parses_sorted_deduped() {
        let (url, seen) =
            serve(|_| Reply::json(200, r#"{"data":[{"id":"b"},{"id":"a"},{"id":"b"}]}"#));
        let ids = list_models(&url, Some("k"), Duration::from_secs(5)).unwrap();
        assert_eq!(ids, ["a", "b"]);
        let req = seen.lock().unwrap()[0].clone();
        assert!(req.head.starts_with("GET /v1/models"));
        assert!(req.head.contains("authorization: bearer k"));
    }

    #[test]
    fn list_models_friendly_errors() {
        let t = Duration::from_secs(5);
        let (u, _) = serve(|_| Reply::json(401, "{}"));
        assert!(
            list_models(&u, None, t)
                .unwrap_err()
                .to_string()
                .contains("rejected the API key")
        );
        let (u, _) = serve(|_| Reply::json(404, "nope"));
        assert!(
            list_models(&u, None, t)
                .unwrap_err()
                .to_string()
                .contains("no /v1/models")
        );
        let (u, _) = serve(|_| Reply::json(200, "<html>"));
        assert!(
            list_models(&u, None, t)
                .unwrap_err()
                .to_string()
                .contains("invalid model list")
        );
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let err = list_models(&format!("http://127.0.0.1:{port}"), None, t).unwrap_err();
        assert!(err.to_string().contains("is the server running?"), "{err}");
    }
}
