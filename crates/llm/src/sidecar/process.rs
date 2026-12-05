//! One `llama-server` child process: spawn, log capture, health polling, kill on drop.
//!
//! Everything here runs without the sidecar's lock held; [`launch`] can take a minute while
//! the model loads.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::{SidecarConfig, SidecarError};

/// How often startup polls `/health` and the child's exit status.
const HEALTH_POLL: Duration = Duration::from_millis(100);
/// Per-request limit for one `/health` probe.
const HEALTH_TIMEOUT: Duration = Duration::from_secs(1);
/// Spawn attempts when the server reports that its port was taken.
const BIND_ATTEMPTS: u32 = 3;
/// Log lines kept for error messages.
const LOG_TAIL_LINES: usize = 40;
/// How long to wait for the log readers to drain after the child exited.
const DRAIN_LIMIT: Duration = Duration::from_secs(1);
/// llama-server's messages when it can't listen on the port.
const BIND_FAILURE_MARKERS: [&str; 2] = ["couldn't bind", "address already in use"];

#[cfg(windows)]
pub(super) use crate::job_windows::KillOnCloseJob as ProcessJob;

/// Unix has no kill-on-close job: the server is killed on `stop()` / drop only, so a hard
/// crash of the app (SIGKILL, abort) leaves an orphaned `llama-server` running.
#[cfg(not(windows))]
pub(super) struct ProcessJob;

#[cfg(not(windows))]
impl ProcessJob {
    pub(super) fn new() -> std::io::Result<Self> {
        Ok(Self)
    }

    pub(super) fn assign(&self, _child: &Child) -> std::io::Result<()> {
        Ok(())
    }
}

/// Last lines the server printed, shared with the reader threads.
#[derive(Clone, Default)]
struct LogTail(Arc<Mutex<VecDeque<String>>>);

impl LogTail {
    fn push(&self, line: String) {
        let mut lines = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if lines.len() == LOG_TAIL_LINES {
            lines.pop_front();
        }
        lines.push_back(line);
    }

    fn text(&self) -> String {
        let lines = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        lines.iter().cloned().collect::<Vec<_>>().join("\n")
    }
}

/// A running `llama-server`. Dropping it kills and reaps the process.
pub(super) struct ServerProcess {
    child: Child,
    port: u16,
    logs: LogTail,
    readers: Vec<JoinHandle<()>>,
    /// Pidfile written for this child; removed on drop if it still names it.
    pidfile: Option<PathBuf>,
}

impl ServerProcess {
    /// The loopback port the server listens on.
    pub(super) fn port(&self) -> u16 {
        self.port
    }

    /// `Some(exit code)` once the process has exited (the code is `None` for a signal).
    pub(super) fn exit_code(&mut self) -> Option<Option<i32>> {
        match self.child.try_wait() {
            Ok(Some(status)) => Some(status.code()),
            Ok(None) => None,
            Err(e) => {
                tracing::warn!("llama-server status check failed: {e}");
                Some(None)
            }
        }
    }

    /// The last log lines, joined by newlines.
    pub(super) fn log_tail(&self) -> String {
        self.logs.text()
    }

    /// The OS process id.
    pub(super) fn pid(&self) -> u32 {
        self.child.id()
    }

    /// After an exit, give the reader threads a moment to collect the final lines.
    fn drain_logs(&mut self) {
        let deadline = Instant::now() + DRAIN_LIMIT;
        while Instant::now() < deadline && self.readers.iter().any(|r| !r.is_finished()) {
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn exited_error(&mut self, code: Option<i32>) -> SidecarError {
        self.drain_logs();
        SidecarError::Exited {
            code,
            log_tail: self.log_tail(),
        }
    }

    fn bind_failed(&self) -> bool {
        let tail = self.log_tail().to_lowercase();
        BIND_FAILURE_MARKERS.iter().any(|m| tail.contains(m))
    }
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        // `kill` on an already-exited child is a harmless error; `wait` reaps it either way.
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(path) = &self.pidfile {
            super::stale::remove_if_pid(path, self.child.id());
        }
    }
}

/// Start `llama-server` and wait until it is ready: `/health` answers 200, the process is
/// still ours and alive, and an authenticated `GET /v1/models` answers 200.
///
/// Retries on a fresh port (up to [`BIND_ATTEMPTS`]) when the server says the port was
/// taken. `cancelled` is polled between health probes; when it returns true the start is
/// abandoned with [`SidecarError::Stopped`]. Returns the process and its API key.
pub(super) fn launch(
    cfg: &SidecarConfig,
    job: Option<&ProcessJob>,
    cancelled: &dyn Fn() -> bool,
) -> Result<(ServerProcess, String), SidecarError> {
    check_files(cfg)?;
    let deadline = deadline_after(cfg.startup_timeout);
    let mut attempt = 1;
    loop {
        let key = random_key();
        let mut process = spawn(cfg, &key, job)?;
        match wait_ready(&mut process, &key, cfg.startup_timeout, deadline, cancelled) {
            Ok(()) => return Ok((process, key)),
            Err(SidecarError::Exited { .. })
                if process.bind_failed() && attempt < BIND_ATTEMPTS =>
            {
                tracing::warn!("llama-server couldn't bind port {}; retrying", process.port);
                attempt += 1;
            }
            Err(e) => return Err(e),
        }
    }
}

fn check_files(cfg: &SidecarConfig) -> Result<(), SidecarError> {
    if !cfg.binary.is_file() {
        return Err(SidecarError::BinaryMissing(cfg.binary.clone()));
    }
    if !cfg.model.is_file() {
        return Err(SidecarError::ModelMissing(cfg.model.clone()));
    }
    Ok(())
}

fn spawn(
    cfg: &SidecarConfig,
    key: &str,
    job: Option<&ProcessJob>,
) -> Result<ServerProcess, SidecarError> {
    let port = free_port().map_err(|e| SidecarError::Spawn(format!("no free port: {e}")))?;
    // Absolute, so the path in the pidfile matches what `ps` shows for the process.
    let binary = std::path::absolute(&cfg.binary).unwrap_or_else(|_| cfg.binary.clone());
    let mut cmd = Command::new(&binary);
    cmd.args(server_args(cfg, port))
        .env("LLAMA_API_KEY", key)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_console(&mut cmd);
    let child = cmd
        .spawn()
        .map_err(|e| SidecarError::Spawn(e.to_string()))?;
    // The child runs briefly before it joins the job. If the app died in that window the
    // server would be orphaned; llama-server spawns no children of its own, so nothing
    // else can escape the job. (Closing the gap needs CREATE_SUSPENDED + a raw thread
    // resume, which std's Command doesn't expose.)
    if let Some(job) = job
        && let Err(e) = job.assign(&child)
    {
        tracing::warn!("couldn't tie llama-server to the app's lifetime: {e}");
    }
    tracing::info!(pid = child.id(), port, "llama-server spawned");
    // Own the child before anything else can fail, so an error below kills it.
    let mut process = ServerProcess {
        child,
        port,
        logs: LogTail::default(),
        readers: Vec::new(),
        pidfile: None,
    };
    if let Some(path) = &cfg.pidfile {
        // Set only once written, so a failed write never deletes someone else's file.
        if super::stale::write(path, process.child.id(), &binary) {
            process.pidfile = Some(path.clone());
        }
    }
    let pipes: [Option<Box<dyn Read + Send>>; 2] = [
        process
            .child
            .stdout
            .take()
            .map(|p| Box::new(p) as Box<dyn Read + Send>),
        process
            .child
            .stderr
            .take()
            .map(|p| Box::new(p) as Box<dyn Read + Send>),
    ];
    for pipe in pipes.into_iter().flatten() {
        let reader = forward_lines(pipe, process.logs.clone())
            .map_err(|e| SidecarError::Spawn(format!("no log reader thread: {e}")))?;
        process.readers.push(reader);
    }
    Ok(process)
}

#[cfg(windows)]
fn hide_console(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    /// `CREATE_NO_WINDOW` from `winbase.h`.
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn hide_console(_cmd: &mut Command) {}

/// The full `llama-server` argument list for `cfg` on `port`.
pub(super) fn server_args(cfg: &SidecarConfig, port: u16) -> Vec<OsString> {
    let gpu_layers = cfg
        .gpu_layers
        .map_or_else(|| "all".to_string(), |n| n.to_string());
    let mut args: Vec<OsString> = vec!["-m".into(), cfg.model.clone().into_os_string()];
    for (flag, value) in [
        ("--host", Ipv4Addr::LOCALHOST.to_string()),
        ("--port", port.to_string()),
        ("-c", cfg.ctx_size.to_string()),
        ("-ngl", gpu_layers),
        ("-np", "1".to_string()),
    ] {
        args.push(flag.into());
        args.push(value.into());
    }
    args.extend(["--jinja".into(), "--no-webui".into()]);
    if cfg.reasoning_off {
        args.extend(["--reasoning".into(), "off".into()]);
    }
    if let Some(t) = cfg.threads {
        args.extend(["-t".into(), t.to_string().into()]);
    }
    args.extend(cfg.extra_args.iter().map(OsString::from));
    args
}

/// Forward each line of `pipe` to `tracing` and the log tail until EOF.
fn forward_lines(pipe: Box<dyn Read + Send>, logs: LogTail) -> std::io::Result<JoinHandle<()>> {
    thread::Builder::new()
        .name("llama-server-log".into())
        .spawn(move || {
            let mut reader = BufReader::new(pipe);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let line = String::from_utf8_lossy(&buf).trim_end().to_string();
                        tracing::debug!(target: "llama-server", "{line}");
                        logs.push(line);
                    }
                }
            }
        })
}

/// `now + d`, saturating to a year ahead when `d` is too large to add.
pub(super) fn deadline_after(d: Duration) -> Instant {
    let now = Instant::now();
    now.checked_add(d)
        .or_else(|| now.checked_add(Duration::from_secs(365 * 24 * 3600)))
        .unwrap_or(now)
}

/// Poll until ready, exited, cancelled, or past `deadline`.
fn wait_ready(
    process: &mut ServerProcess,
    key: &str,
    limit: Duration,
    deadline: Instant,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), SidecarError> {
    loop {
        if let Some(code) = process.exit_code() {
            return Err(process.exited_error(code));
        }
        if cancelled() {
            return Err(SidecarError::Stopped);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(SidecarError::StartupTimeout(limit));
        }
        if is_ready(process, key, left.min(HEALTH_TIMEOUT)) {
            return Ok(());
        }
        thread::sleep(HEALTH_POLL.min(left));
    }
}

/// `/health` is 200, our process is still alive, and our key opens `/v1/models`. The last
/// two make sure a foreign listener that grabbed the port isn't mistaken for our server.
fn is_ready(process: &mut ServerProcess, key: &str, timeout: Duration) -> bool {
    let port = process.port;
    http_status(port, "/health", None, deadline_after(timeout)) == Some(200)
        && process.exit_code().is_none()
        && http_status(port, "/v1/models", Some(key), deadline_after(timeout)) == Some(200)
}

/// Status code of `GET path` on the loopback `port`, or `None` on any failure or when the
/// reply isn't HTTP/1.x. The whole exchange must finish by `deadline`.
///
/// A plain `TcpStream` exchange: the status line is all that matters, and this keeps the
/// startup poll free of an HTTP runtime.
fn http_status(port: u16, path: &str, key: Option<&str>, deadline: Instant) -> Option<u16> {
    let left = || Some(deadline.saturating_duration_since(Instant::now())).filter(|d| !d.is_zero());
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let mut stream = TcpStream::connect_timeout(&addr, left()?).ok()?;
    let auth = key.map_or_else(String::new, |k| format!("Authorization: Bearer {k}\r\n"));
    let request =
        format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Connection: close\r\n\r\n");
    stream.set_write_timeout(Some(left()?)).ok()?;
    stream.write_all(request.as_bytes()).ok()?;
    // Read the status line byte by byte, re-arming the timeout to the remaining time so a
    // server that trickles bytes can't stretch the probe past `deadline`.
    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    while !line.ends_with(b"\n") && line.len() < 256 {
        stream.set_read_timeout(Some(left()?)).ok()?;
        match stream.read(&mut byte).ok()? {
            0 => break,
            _ => line.push(byte[0]),
        }
    }
    let line = String::from_utf8_lossy(&line);
    let mut parts = line.split_whitespace();
    if !parts.next()?.starts_with("HTTP/1.") {
        return None;
    }
    parts.next()?.parse().ok()
}

/// A port that was free a moment ago (bind to port 0, read it, release it).
fn free_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    Ok(listener.local_addr()?.port())
}

/// 32 hex chars for the per-launch API key.
///
/// The key only keeps other local processes off the sidecar's port; it is not meant to
/// resist a cryptographic attacker. On unix it comes from `/dev/urandom`, on Windows from `BCryptGenRandom`. Otherwise (and as a
/// fallback) it is two SipHash outputs keyed by std's `RandomState`, whose keys are seeded
/// from the OS random source, over time, pid and a counter.
fn random_key() -> String {
    os_random_key().unwrap_or_else(hashed_key)
}

#[cfg(unix)]
fn os_random_key() -> Option<String> {
    let mut bytes = [0u8; 16];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .ok()?;
    Some(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(windows)]
fn os_random_key() -> Option<String> {
    use windows::Win32::Security::Cryptography::{
        BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom,
    };
    let mut bytes = [0u8; 16];
    // SAFETY: no algorithm handle with the system-preferred RNG flag; `bytes` is a valid
    // writable buffer for the whole call.
    let status = unsafe { BCryptGenRandom(None, &mut bytes, BCRYPT_USE_SYSTEM_PREFERRED_RNG) };
    status
        .is_ok()
        .then(|| bytes.iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(not(any(unix, windows)))]
fn os_random_key() -> Option<String> {
    None
}

fn hashed_key() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    (0..2u8)
        .map(|half| {
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_u128(nanos);
            h.write_u32(std::process::id());
            h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
            h.write_u8(half);
            format!("{:016x}", h.finish())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_follow_the_config() {
        let mut cfg = SidecarConfig::new("/bin/llama-server".into(), "/m/q.gguf".into());
        let args = |cfg: &SidecarConfig| -> Vec<String> {
            server_args(cfg, 4242)
                .into_iter()
                .map(|a| a.into_string().unwrap())
                .collect()
        };
        assert_eq!(
            args(&cfg).join(" "),
            "-m /m/q.gguf --host 127.0.0.1 --port 4242 -c 4096 -ngl all -np 1 --jinja \
             --no-webui --reasoning off"
        );
        cfg.gpu_layers = Some(0);
        cfg.threads = Some(4);
        cfg.reasoning_off = false;
        cfg.extra_args = vec!["--foo".into()];
        let joined = args(&cfg).join(" ");
        assert!(joined.contains("-ngl 0"));
        assert!(joined.ends_with("--no-webui -t 4 --foo"));
    }

    #[test]
    fn keys_are_hex_and_differ() {
        for key in [random_key(), hashed_key()] {
            assert_eq!(key.len(), 32);
            assert!(key.chars().all(|c| c.is_ascii_hexdigit()));
        }
        assert_ne!(random_key(), random_key());
        assert_ne!(hashed_key(), hashed_key());
    }

    #[test]
    fn log_tail_keeps_the_last_lines() {
        let tail = LogTail::default();
        for i in 0..50 {
            tail.push(format!("line {i}"));
        }
        let text = tail.text();
        assert!(text.starts_with("line 10\n"));
        assert!(text.ends_with("line 49"));
    }

    #[test]
    fn probe_reads_the_status_line_and_sends_the_key() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let mut heads = Vec::new();
            for line in [
                "HTTP/1.1 503 Loading",
                "HTTP/1.1 200 OK",
                "SSH-2.0-OpenSSH 200",
            ] {
                let (mut conn, _) = listener.accept().unwrap();
                let mut buf = [0u8; 512];
                let n = conn.read(&mut buf).unwrap();
                heads.push(String::from_utf8_lossy(&buf[..n]).to_string());
                conn.write_all(format!("{line}\r\n\r\n").as_bytes())
                    .unwrap();
            }
            heads
        });
        let probe = |key| http_status(port, "/v1/models", key, deadline_after(HEALTH_TIMEOUT));
        assert_eq!(probe(None), Some(503));
        assert_eq!(probe(Some("k1")), Some(200));
        assert_eq!(probe(None), None, "not HTTP/1.x");
        let heads = server.join().unwrap();
        assert!(!heads[0].contains("Authorization"));
        assert!(heads[1].contains("Authorization: Bearer k1\r\n"));
        let closed = free_port().unwrap();
        assert_eq!(
            http_status(closed, "/health", None, deadline_after(HEALTH_TIMEOUT)),
            None
        );
    }

    #[test]
    fn probe_respects_the_whole_deadline() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        // Accepts and trickles a byte every 100 ms, never finishing the line.
        thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            for _ in 0..30 {
                if conn.write_all(b"H").is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(100));
            }
        });
        let t = Instant::now();
        let deadline = deadline_after(Duration::from_millis(300));
        assert_eq!(http_status(port, "/health", None, deadline), None);
        assert!(t.elapsed() < Duration::from_millis(1000));
    }

    #[test]
    fn huge_deadlines_saturate() {
        assert!(deadline_after(Duration::MAX) > Instant::now());
    }
}
