//! Resumable, checksum-verified file downloader for model files.
//!
//! Data is written to `<dest>.part`, resumed with HTTP `Range`, hashed
//! incrementally with sha256 and renamed to `dest` once verified.

pub mod catalog;

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use reqwest::StatusCode;
use reqwest::blocking::Client;
use reqwest::header::{CONTENT_RANGE, RANGE, RETRY_AFTER};
use sha2::{Digest, Sha256};

const MAX_RETRIES: u32 = 3;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(100);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const HEADER_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_ATTEMPTS: u32 = 20;
const MAX_RETRY_AFTER: Duration = Duration::from_secs(30);
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const CANCEL_POLL: Duration = Duration::from_millis(100);
const RETRY_BACKOFF: Duration = Duration::from_millis(200);

/// What to download and where to put it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadSpec {
    /// Source URL (redirects are followed).
    pub url: String,
    /// Final destination path.
    pub dest: PathBuf,
    /// Expected sha256 as lowercase hex, if known.
    pub sha256: Option<String>,
    /// Expected final size in bytes, if known.
    pub size: Option<u64>,
}

/// Download progress snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    /// Bytes on disk so far (including resumed bytes).
    pub downloaded: u64,
    /// Total size, when the server (or the spec) tells us.
    pub total: Option<u64>,
}

/// Why a download failed.
#[derive(Debug)]
pub enum DownloadError {
    /// The caller set the cancel flag; the `.part` file is kept for resuming.
    Cancelled,
    /// The downloaded file did not match the expected sha256.
    Checksum {
        /// Expected hex digest.
        expected: String,
        /// Actual hex digest.
        actual: String,
    },
    /// Network or server problem (also used for a final size mismatch).
    Http(String),
    /// Local filesystem problem.
    Io(std::io::Error),
}

impl fmt::Display for DownloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "The download was cancelled."),
            Self::Checksum { .. } => write!(
                f,
                "The downloaded file is corrupt (checksum mismatch). The partial file was discarded, so a retry starts over."
            ),
            Self::Http(msg) => write!(f, "Download failed: {msg}"),
            Self::Io(e) => write!(f, "Could not save the file: {e}"),
        }
    }
}

impl std::error::Error for DownloadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for DownloadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Outcome of a single HTTP attempt.
enum AttemptError {
    /// Worth retrying (connection problems, timeouts, 5xx, 408, 429).
    Transient {
        msg: String,
        retry_after: Option<Duration>,
    },
    Fatal(DownloadError),
}

impl AttemptError {
    fn transient(msg: impl Into<String>) -> Self {
        Self::Transient {
            msg: msg.into(),
            retry_after: None,
        }
    }
}

impl From<DownloadError> for AttemptError {
    fn from(e: DownloadError) -> Self {
        Self::Fatal(e)
    }
}

impl From<std::io::Error> for AttemptError {
    fn from(e: std::io::Error) -> Self {
        Self::Fatal(DownloadError::Io(e))
    }
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(char::from(DIGITS[usize::from(b >> 4)]));
        s.push(char::from(DIGITS[usize::from(b & 0xf)]));
    }
    s
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    dest.with_file_name(name)
}

/// sha256 of a file, plus its length. Polls `cancel` per chunk and reports
/// bytes hashed so far (throttled) through `on_hashed`.
fn hash_file(
    path: &Path,
    cancel: &AtomicBool,
    mut on_hashed: impl FnMut(u64),
) -> Result<(Sha256, u64), DownloadError> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    let mut last_emit: Option<Instant> = None;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(DownloadError::Cancelled);
        }
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
        if last_emit.is_none_or(|t| t.elapsed() >= PROGRESS_INTERVAL) {
            last_emit = Some(Instant::now());
            on_hashed(total);
        }
    }
    Ok((hasher, total))
}

fn same_hash(expected: &str, actual: &str) -> bool {
    expected.eq_ignore_ascii_case(actual)
}

/// Parse the total from `Content-Range: bytes */N` or `bytes a-b/N`.
fn content_range_total(value: &str) -> Option<u64> {
    value.rsplit('/').next()?.trim().parse().ok()
}

/// Parse the start offset from `Content-Range: bytes a-b/N`.
fn content_range_start(value: &str) -> Option<u64> {
    let range = value.trim().strip_prefix("bytes")?.trim();
    range.split('-').next()?.trim().parse().ok()
}

/// Download `spec.url` to `spec.dest`, resuming and verifying as needed.
///
/// `cancel` is polled (at least every ~100 ms, including while connecting and
/// while hashing a resumed part); when set the download stops with
/// [`DownloadError::Cancelled`] and the `.part` file is kept. `on_progress`
/// is called at most every ~100 ms, plus once at the end.
///
/// Callers must not run two downloads to the same `dest` concurrently, and
/// must unload a model before re-downloading over it (on Windows, renaming
/// over a file that is open fails).
pub fn download(
    spec: &DownloadSpec,
    cancel: &AtomicBool,
    on_progress: impl FnMut(Progress),
) -> Result<PathBuf, DownloadError> {
    download_with(spec, cancel, on_progress, &Timeouts::default())
}

/// Tunable timeouts (overridden in tests).
struct Timeouts {
    header: Duration,
    stall: Duration,
    backoff: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            header: HEADER_TIMEOUT,
            stall: READ_TIMEOUT,
            backoff: RETRY_BACKOFF,
        }
    }
}

/// Sleep for `dur` in slices of at most 100 ms, stopping early on cancel.
fn sleep_cancellable(dur: Duration, cancel: &AtomicBool) -> Result<(), DownloadError> {
    let end = Instant::now() + dur;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(DownloadError::Cancelled);
        }
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(());
        }
        std::thread::sleep(left.min(CANCEL_POLL));
    }
}

fn download_with(
    spec: &DownloadSpec,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(Progress),
    timeouts: &Timeouts,
) -> Result<PathBuf, DownloadError> {
    if already_complete(spec, cancel, &mut on_progress)? {
        tracing::debug!(dest = %spec.dest.display(), "already downloaded");
        return Ok(spec.dest.clone());
    }
    if let Some(parent) = spec.dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let part = part_path(&spec.dest);
    let client = Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(None)
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .user_agent(concat!("aks_whisper/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| DownloadError::Http(e.to_string()))?;

    let mut retries = 0u32;
    for _ in 0..MAX_ATTEMPTS {
        if cancel.load(Ordering::Relaxed) {
            return Err(DownloadError::Cancelled);
        }
        let mut progressed = false;
        let res = attempt(
            &client,
            spec,
            &part,
            cancel,
            &mut on_progress,
            timeouts,
            &mut progressed,
        );
        match res {
            Ok(()) => return Ok(spec.dest.clone()),
            Err(AttemptError::Fatal(e)) => return Err(e),
            Err(AttemptError::Transient { msg, retry_after }) => {
                if progressed {
                    retries = 0;
                }
                if retries >= MAX_RETRIES {
                    return Err(DownloadError::Http(msg));
                }
                retries += 1;
                tracing::warn!(retries, %msg, "download interrupted, retrying");
                let delay = retry_after
                    .map(|d| d.min(MAX_RETRY_AFTER))
                    .unwrap_or(timeouts.backoff * retries);
                sleep_cancellable(delay, cancel)?;
            }
        }
    }
    Err(DownloadError::Http(
        "too many interrupted attempts".to_string(),
    ))
}

/// True if `dest` exists and matches the expected checksum (or size, when no
/// checksum is known).
fn already_complete(
    spec: &DownloadSpec,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(Progress),
) -> Result<bool, DownloadError> {
    let Ok(meta) = fs::metadata(&spec.dest) else {
        return Ok(false);
    };
    if !meta.is_file() {
        return Ok(false);
    }
    if let Some(size) = spec.size
        && meta.len() != size
    {
        return Ok(false);
    }
    let ok = match &spec.sha256 {
        Some(expected) => {
            let total = Some(meta.len());
            match hash_file(&spec.dest, cancel, |n| {
                on_progress(Progress {
                    downloaded: n,
                    total,
                })
            }) {
                Ok((h, _)) => same_hash(expected, &hex(&h.finalize())),
                Err(DownloadError::Cancelled) => return Err(DownloadError::Cancelled),
                Err(_) => false,
            }
        }
        None => spec.size.is_some(),
    };
    if ok {
        on_progress(Progress {
            downloaded: meta.len(),
            total: Some(meta.len()),
        });
    }
    Ok(ok)
}

/// Response head, sent by the worker thread before any body chunks.
struct Head {
    status: StatusCode,
    content_range: Option<String>,
    content_length: Option<u64>,
    retry_after: Option<Duration>,
}

enum Msg {
    Head(Head),
    Chunk(Vec<u8>),
    Err(String),
}

fn attempt(
    client: &Client,
    spec: &DownloadSpec,
    part: &Path,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(Progress),
    timeouts: &Timeouts,
    progressed: &mut bool,
) -> Result<(), AttemptError> {
    let (mut hasher, mut have) = if part.exists() {
        hash_file(part, cancel, |n| {
            on_progress(Progress {
                downloaded: n,
                total: spec.size,
            })
        })?
    } else {
        (Sha256::new(), 0)
    };

    // reqwest's blocking client has neither a header nor a read timeout and
    // cannot be interrupted, so a worker thread sends the request and reads
    // the body; this thread polls `cancel` and enforces the timeouts. An
    // abandoned worker exits once its socket errors or the channel closes.
    let (tx, rx) = mpsc::sync_channel::<Msg>(4);
    {
        let client = client.clone();
        let url = spec.url.clone();
        std::thread::spawn(move || worker(client, url, have, tx));
    }

    let deadline = Instant::now() + timeouts.header;
    let head = loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(AttemptError::Fatal(DownloadError::Cancelled));
        }
        match rx.recv_timeout(CANCEL_POLL) {
            Ok(Msg::Head(h)) => break h,
            Ok(Msg::Err(e)) => return Err(AttemptError::transient(e)),
            Ok(Msg::Chunk(_)) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(AttemptError::transient("connection closed"));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if Instant::now() >= deadline {
                    return Err(AttemptError::transient("server did not respond"));
                }
            }
        }
    };
    let status = head.status;

    let total: Option<u64>;
    if status == StatusCode::RANGE_NOT_SATISFIABLE {
        let known = head
            .content_range
            .as_deref()
            .and_then(content_range_total)
            .or(spec.size);
        if known == Some(have) {
            on_progress(Progress {
                downloaded: have,
                total: Some(have),
            });
            return finalize(spec, part, hasher, have);
        }
        // Our partial data is unusable; start over.
        let _ = fs::remove_file(part);
        return Err(AttemptError::transient("server rejected the resume range"));
    } else if status == StatusCode::PARTIAL_CONTENT {
        if head.content_range.as_deref().and_then(content_range_start) != Some(have) {
            let _ = fs::remove_file(part);
            return Err(AttemptError::transient("unexpected resume offset"));
        }
        total = head.content_length.map(|l| l + have);
    } else if status == StatusCode::OK {
        // Server ignored Range (or we asked for everything): restart.
        have = 0;
        hasher = Sha256::new();
        total = head.content_length;
    } else if status.is_server_error()
        || status == StatusCode::REQUEST_TIMEOUT
        || status == StatusCode::TOO_MANY_REQUESTS
    {
        return Err(AttemptError::Transient {
            msg: format!("server returned {status}"),
            retry_after: head.retry_after,
        });
    } else {
        return Err(AttemptError::Fatal(DownloadError::Http(format!(
            "server returned {status}"
        ))));
    }
    let total = total.or(spec.size);

    let mut file = if have == 0 {
        File::create(part)?
    } else {
        OpenOptions::new().append(true).open(part)?
    };

    let mut stalled = Instant::now();
    let mut last_emit: Option<Instant> = None;
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = file.flush();
            return Err(AttemptError::Fatal(DownloadError::Cancelled));
        }
        let chunk = match rx.recv_timeout(CANCEL_POLL) {
            Ok(Msg::Chunk(chunk)) => {
                stalled = Instant::now();
                chunk
            }
            Ok(Msg::Err(e)) => {
                let _ = file.flush();
                return Err(AttemptError::transient(e));
            }
            Ok(Msg::Head(_)) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if stalled.elapsed() >= timeouts.stall {
                    let _ = file.flush();
                    return Err(AttemptError::transient("connection stalled"));
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        file.write_all(&chunk)?;
        hasher.update(&chunk);
        have += chunk.len() as u64;
        *progressed = true;
        if last_emit.is_none_or(|t| t.elapsed() >= PROGRESS_INTERVAL) {
            last_emit = Some(Instant::now());
            on_progress(Progress {
                downloaded: have,
                total,
            });
        }
    }
    file.flush()?;
    drop(file);

    if let Some(t) = total
        && have < t
    {
        return Err(AttemptError::transient("connection closed early"));
    }
    on_progress(Progress {
        downloaded: have,
        total,
    });
    finalize(spec, part, hasher, have)
}

/// Send the request, report the head, then stream the body in chunks.
fn worker(client: Client, url: String, have: u64, tx: mpsc::SyncSender<Msg>) {
    let mut req = client.get(&url);
    if have > 0 {
        req = req.header(RANGE, format!("bytes={have}-"));
    }
    let mut resp = match req.send() {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(Msg::Err(e.to_string()));
            return;
        }
    };
    let status = resp.status();
    let header = |name| {
        resp.headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    };
    let head = Head {
        status,
        content_range: header(CONTENT_RANGE),
        content_length: resp.content_length(),
        retry_after: header(RETRY_AFTER)
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(Duration::from_secs),
    };
    if tx.send(Msg::Head(head)).is_err() {
        return;
    }
    if status != StatusCode::OK && status != StatusCode::PARTIAL_CONTENT {
        return;
    }
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let msg = match resp.read(&mut buf) {
            Ok(0) => return,
            Ok(n) => Msg::Chunk(buf[..n].to_vec()),
            Err(e) => Msg::Err(e.to_string()),
        };
        let failed = matches!(msg, Msg::Err(_));
        if tx.send(msg).is_err() || failed {
            return;
        }
    }
}

fn finalize(
    spec: &DownloadSpec,
    part: &Path,
    hasher: Sha256,
    len: u64,
) -> Result<(), AttemptError> {
    let actual = hex(&hasher.finalize());
    if let Some(expected) = &spec.sha256
        && !same_hash(expected, &actual)
    {
        let _ = fs::remove_file(part);
        return Err(AttemptError::Fatal(DownloadError::Checksum {
            expected: expected.clone(),
            actual,
        }));
    }
    if let Some(size) = spec.size
        && size != len
    {
        let _ = fs::remove_file(part);
        return Err(AttemptError::Fatal(DownloadError::Http(format!(
            "unexpected file size ({len} bytes, expected {size})"
        ))));
    }
    fs::rename(part, &spec.dest)?;
    Ok(())
}

#[cfg(test)]
mod tests;
