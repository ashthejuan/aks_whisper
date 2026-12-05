//! Manager for the bundled `llama-server` that serves local `.gguf` models.
//!
//! A [`Sidecar`] starts the server on first use ([`Sidecar::acquire`] or
//! [`Sidecar::prewarm`]), hands out [`Lease`]s with the endpoint and per-launch API key,
//! restarts it lazily after a crash, backs off when it keeps crashing, and stops it after an
//! idle period.
//!
//! ## State machine
//!
//! All state sits in one `Mutex<Inner>` with a `Condvar` for "a start finished":
//!
//! ```text
//! Stopped / Failed --begin_start--> Starting --finish_start--> Ready | Failed
//! Starting / Ready --halt (stop, reconfigure, idle, drop)--> Stopped
//! Ready --note_exit (process died)--> Stopped
//! ```
//!
//! Every start runs on its own `llama-server-start` thread (spawn + readiness polling, up to
//! `startup_timeout`) with the lock released, so [`Sidecar::status`] stays responsive and a
//! caller can stop waiting ([`Sidecar::acquire_with`]) without cancelling the start for
//! others. Callers wait on the condvar for that start's outcome, so concurrent callers share
//! one process. A start abandoned by `halt` sees the state change at its next poll, kills
//! its process and reports [`SidecarError::Stopped`] to everyone waiting on it. A newer
//! start does not spawn until every abandoned start has reaped its child, so two servers
//! never run at once.
//!
//! Killing a server waits for the child to exit, which can take a while, so a transition
//! never drops a live [`ServerProcess`] itself: `halt`, `reap_idle` and `finish_start`
//! hand it back as a [`Retired`] and the caller drops it after releasing the lock. (A
//! process that already exited on its own, in `note_exit`, is reaped and cheap to drop.)
//! A retired process still counts in `starts_in_flight` until [`Shared::retire`] has killed
//! it, so a newer start cannot spawn while the old server is still shutting down.
//!
//! The start thread holds only a `Weak` to the sidecar: dropping the last handle cancels it.

mod process;
mod stale;

use std::collections::VecDeque;
use std::fmt;
use std::ops::Deref;
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use aks_core::AbortFlag;
use serde::Serialize;

use crate::client::LlmEndpoint;
use process::{ProcessJob, ServerProcess};
pub use stale::kill_stale;

/// A server that dies sooner than this after becoming ready counts as a crash.
const EARLY_DEATH: Duration = Duration::from_secs(30);
/// Failures within this window are counted towards a crash loop.
const CRASH_WINDOW: Duration = Duration::from_secs(120);
/// Failures within [`CRASH_WINDOW`] that make a crash loop.
const CRASH_LIMIT: usize = 3;
/// How long `acquire` refuses to spawn after a crash loop.
const CRASH_BACKOFF: Duration = Duration::from_secs(60);
/// Longest nap of the reaper thread between checks.
const REAPER_TICK: Duration = Duration::from_secs(1);
/// How often a waiting `acquire_with` checks its abort flag.
const ABORT_POLL: Duration = Duration::from_millis(50);

/// How to run `llama-server`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SidecarConfig {
    /// The `llama-server` binary.
    pub binary: PathBuf,
    /// The `.gguf` model to serve.
    pub model: PathBuf,
    /// Context size in tokens (`-c`).
    pub ctx_size: u32,
    /// Layers to offload to the GPU (`-ngl`); `None` offloads all, `Some(0)` is CPU only.
    pub gpu_layers: Option<u32>,
    /// CPU threads (`-t`); `None` keeps llama-server's default.
    pub threads: Option<u32>,
    /// Pass `--reasoning off` (no thinking blocks).
    pub reasoning_off: bool,
    /// How long a start may take before it is killed (first GPU loads can be slow).
    pub startup_timeout: Duration,
    /// Stop the server after this long without a lease; `None` keeps it running.
    pub idle_timeout: Option<Duration>,
    /// Extra arguments appended last.
    pub extra_args: Vec<String>,
    /// Where to record the running server's pid and binary path (see [`kill_stale`]), so a
    /// later run of the app can kill a server orphaned by a crash. `None` writes nothing.
    ///
    /// This is part of the config's equality, so [`Sidecar::reconfigure`] with only a
    /// different pidfile restarts the server: the new file must name the new process.
    pub pidfile: Option<PathBuf>,
}

impl SidecarConfig {
    /// Defaults: 4096 context, all layers on the GPU, reasoning off, 120 s startup limit,
    /// 10 min idle timeout.
    pub fn new(binary: PathBuf, model: PathBuf) -> Self {
        Self {
            binary,
            model,
            ctx_size: 4096,
            gpu_layers: None,
            threads: None,
            reasoning_off: true,
            startup_timeout: Duration::from_secs(120),
            idle_timeout: Some(Duration::from_secs(600)),
            extra_args: Vec::new(),
            pidfile: None,
        }
    }
}

/// Where a ready sidecar listens. `Debug` redacts the key.
#[derive(Clone, PartialEq, Eq)]
pub struct SidecarEndpoint {
    /// `http://127.0.0.1:PORT/v1`.
    pub base_url: String,
    /// The per-launch API key (Bearer token).
    pub api_key: String,
}

impl SidecarEndpoint {
    /// Client settings for this endpoint (no model name; llama-server serves one model).
    pub fn llm_endpoint(&self, timeout: Duration) -> LlmEndpoint {
        LlmEndpoint {
            base_url: self.base_url.clone(),
            model: None,
            api_key: Some(self.api_key.clone()),
            timeout,
        }
    }
}

impl fmt::Debug for SidecarEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SidecarEndpoint")
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

/// What the sidecar is doing, for the UI.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SidecarStatus {
    /// No server process.
    Stopped,
    /// Spawned and loading the model.
    Starting,
    /// Serving on `127.0.0.1:port`.
    Ready {
        /// The loopback port.
        port: u16,
    },
    /// The last start failed (or it keeps crashing); the next `acquire` retries unless the
    /// crash-loop backoff is active.
    Failed {
        /// User-facing reason.
        message: String,
    },
}

/// Why the sidecar couldn't provide a server. `Display` is short and user-facing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SidecarError {
    /// The `llama-server` binary is not there.
    BinaryMissing(PathBuf),
    /// The model file is not there.
    ModelMissing(PathBuf),
    /// The process couldn't be spawned.
    Spawn(String),
    /// The server didn't become healthy in time; it was killed.
    StartupTimeout(Duration),
    /// The server exited while starting.
    Exited {
        /// Exit code; `None` when killed by a signal.
        code: Option<i32>,
        /// Its last log lines.
        log_tail: String,
    },
    /// It failed repeatedly; no new start is attempted for a while.
    CrashLoop {
        /// Log lines from the last failure.
        log_tail: String,
    },
    /// `stop` or `reconfigure` cancelled the start this call was waiting for.
    Stopped,
    /// [`Sidecar::acquire_with`] gave up after its `max_wait`; the start goes on for others.
    WaitTimeout(Duration),
    /// [`Sidecar::acquire_with`]'s abort flag fired; the start goes on for others.
    Aborted,
}

impl SidecarError {
    /// Whether this failure counts towards a crash loop. Only a server that actually ran and
    /// failed does; a missing file or a spawn error is fixed by the user, not by waiting.
    fn counts_as_crash(&self) -> bool {
        matches!(
            self,
            SidecarError::Exited { .. } | SidecarError::StartupTimeout(_)
        )
    }

    /// Server log lines attached to the error, if any.
    pub fn log_tail(&self) -> Option<&str> {
        match self {
            SidecarError::Exited { log_tail, .. } | SidecarError::CrashLoop { log_tail } => {
                Some(log_tail)
            }
            _ => None,
        }
    }
}

impl fmt::Display for SidecarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SidecarError::BinaryMissing(p) => {
                write!(f, "llama-server not found at {}", p.display())
            }
            SidecarError::ModelMissing(p) => write!(f, "model file not found: {}", p.display()),
            SidecarError::Spawn(m) => write!(f, "couldn't start llama-server: {m}"),
            SidecarError::StartupTimeout(d) => write!(
                f,
                "llama-server didn't become ready within {:.0} s",
                d.as_secs_f64()
            ),
            SidecarError::Exited { code, log_tail } => {
                match code {
                    Some(c) => write!(f, "llama-server exited during startup (code {c})")?,
                    None => f.write_str("llama-server was killed during startup")?,
                }
                match log_tail.lines().next_back() {
                    Some(last) if !last.trim().is_empty() => write!(f, ": {}", last.trim()),
                    _ => Ok(()),
                }
            }
            SidecarError::CrashLoop { .. } => {
                f.write_str("llama-server keeps crashing; waiting a minute before retrying")
            }
            SidecarError::Stopped => f.write_str("llama-server was stopped before it was ready"),
            SidecarError::WaitTimeout(d) => write!(
                f,
                "llama-server wasn't ready within {:.1} s",
                d.as_secs_f64()
            ),
            SidecarError::Aborted => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for SidecarError {}

/// Shared handle to one managed `llama-server`. Cloning shares the server; dropping the last
/// handle (and the last [`Lease`]) kills it.
#[derive(Clone)]
pub struct Sidecar {
    shared: Arc<Shared>,
}

/// Keeps the server from being idle-stopped while alive and derefs to its endpoint.
///
/// A lease does not keep the process alive through `stop`/`reconfigure`: requests then just
/// fail, and the caller falls back to the raw transcript.
pub struct Lease {
    endpoint: Arc<SidecarEndpoint>,
    shared: Arc<Shared>,
}

impl Deref for Lease {
    type Target = SidecarEndpoint;
    fn deref(&self) -> &SidecarEndpoint {
        &self.endpoint
    }
}

impl fmt::Debug for Lease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Lease").field(&*self.endpoint).finish()
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut inner = self.shared.lock();
        inner.leases = inner.leases.saturating_sub(1);
        inner.last_used = Instant::now();
        drop(inner);
        self.shared.wake_reaper();
    }
}

struct Shared {
    inner: Mutex<Inner>,
    /// Signalled whenever a start finishes or is cancelled.
    start_done: Condvar,
    reaper: OnceLock<Thread>,
    /// Shared with start threads, which outlive neither the job nor need the `Shared`.
    job: Option<Arc<ProcessJob>>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Kill a retired server with the lock released, then let a waiting start proceed.
    fn retire(&self, retired: Retired) {
        if retired.is_none() {
            return;
        }
        drop(retired);
        let mut inner = self.lock();
        inner.starts_in_flight = inner.starts_in_flight.saturating_sub(1);
        drop(inner);
        self.start_done.notify_all();
    }

    fn wake_reaper(&self) {
        if let Some(t) = self.reaper.get() {
            t.unpark();
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // `Inner` drops right after this and kills the server; the reaper's next upgrade fails.
        self.wake_reaper();
    }
}

enum State {
    Stopped,
    Starting,
    Ready(Running),
    Failed(SidecarError),
}

/// A server taken out of the state machine and counted in `starts_in_flight`. Pass it to
/// [`Shared::retire`], which kills it with the lock released and then uncounts it.
type Retired = Option<ServerProcess>;

struct Running {
    process: ServerProcess,
    endpoint: Arc<SidecarEndpoint>,
    ready_at: Instant,
}

/// Identifies one start; carries the config it was begun with.
struct StartTicket {
    id: u64,
    cfg: SidecarConfig,
}

struct Inner {
    cfg: SidecarConfig,
    state: State,
    /// Id of the most recent start.
    start_seq: u64,
    /// Outcome of start `id`, kept so every thread that waited on it sees the same result.
    outcome: Option<(u64, Result<(), SidecarError>)>,
    /// Start threads that haven't finished (the current one plus cancelled ones still
    /// reaping their child).
    starts_in_flight: usize,
    leases: usize,
    last_used: Instant,
    failures: FailureLog,
}

impl Inner {
    fn new(cfg: SidecarConfig) -> Self {
        Self {
            cfg,
            state: State::Stopped,
            start_seq: 0,
            outcome: None,
            starts_in_flight: 0,
            leases: 0,
            last_used: Instant::now(),
            failures: FailureLog::default(),
        }
    }

    /// Stopped/Failed → Starting, unless a crash loop is backing off.
    fn begin_start(&mut self) -> Result<StartTicket, SidecarError> {
        if let Some(e) = self.failures.crash_loop(Instant::now()) {
            self.state = State::Failed(e.clone());
            return Err(e);
        }
        self.start_seq += 1;
        self.starts_in_flight += 1;
        self.state = State::Starting;
        Ok(StartTicket {
            id: self.start_seq,
            cfg: self.cfg.clone(),
        })
    }

    /// True while start `id` is the one in progress (not cancelled or superseded).
    fn is_current_start(&self, id: u64) -> bool {
        self.start_seq == id && matches!(self.state, State::Starting)
    }

    /// Starting → Ready | Failed. A stale start's process is returned to be killed by the
    /// caller, outside the lock. Called exactly once per started ticket.
    #[must_use = "drop the retired process after releasing the lock"]
    fn finish_start(
        &mut self,
        id: u64,
        result: Result<(ServerProcess, String), SidecarError>,
    ) -> Retired {
        if !self.is_current_start(id) {
            // This thread's slot stays counted until the process is retired.
            return match result {
                Ok((process, _)) => Some(process),
                Err(_) => {
                    self.starts_in_flight = self.starts_in_flight.saturating_sub(1);
                    None
                }
            };
        }
        self.starts_in_flight = self.starts_in_flight.saturating_sub(1);
        match result {
            Ok((process, api_key)) => {
                let base_url = format!("http://127.0.0.1:{}/v1", process.port());
                tracing::info!(pid = process.pid(), %base_url, "llama-server ready");
                self.state = State::Ready(Running {
                    process,
                    endpoint: Arc::new(SidecarEndpoint { base_url, api_key }),
                    ready_at: Instant::now(),
                });
                self.last_used = Instant::now();
                self.outcome = Some((id, Ok(())));
            }
            Err(e) => {
                tracing::warn!("llama-server start failed: {e}");
                if e.counts_as_crash() {
                    self.failures
                        .record(Instant::now(), e.log_tail().unwrap_or(""));
                }
                self.state = State::Failed(e.clone());
                self.outcome = Some((id, Err(e)));
            }
        }
        None
    }

    /// Any state → Stopped, cancelling a start in progress. Returns the server to kill.
    #[must_use = "drop the retired process after releasing the lock"]
    fn halt(&mut self) -> Retired {
        if matches!(self.state, State::Starting) {
            self.outcome = Some((self.start_seq, Err(SidecarError::Stopped)));
        }
        match std::mem::replace(&mut self.state, State::Stopped) {
            State::Ready(run) => {
                self.starts_in_flight += 1;
                Some(run.process)
            }
            _ => None,
        }
    }

    /// Ready → Stopped when the process has died; an early death counts as a crash.
    fn note_exit(&mut self) {
        let State::Ready(run) = &mut self.state else {
            return;
        };
        let Some(code) = run.process.exit_code() else {
            return;
        };
        let tail = run.process.log_tail();
        tracing::warn!(?code, "llama-server exited; it restarts on next use");
        if run.ready_at.elapsed() < EARLY_DEATH {
            self.failures.record(Instant::now(), &tail);
        } else {
            self.failures.clear();
        }
        self.state = State::Stopped;
    }

    /// Stop an unused server once the idle timeout has passed. Returns how long the reaper
    /// may sleep before the next check, and the server to kill (outside the lock).
    #[must_use = "drop the retired process after releasing the lock"]
    fn reap_idle(&mut self, now: Instant) -> (Duration, Retired) {
        let (State::Ready(_), 0, Some(limit)) = (&self.state, self.leases, self.cfg.idle_timeout)
        else {
            return (REAPER_TICK, None);
        };
        let idle = now.saturating_duration_since(self.last_used);
        if idle < limit {
            return ((limit - idle).min(REAPER_TICK), None);
        }
        tracing::info!("stopping idle llama-server");
        self.failures.clear();
        (REAPER_TICK, self.halt())
    }

    /// The error of start `id`, if it failed.
    fn start_error(&self, id: u64) -> Option<SidecarError> {
        match &self.outcome {
            Some((done, Err(e))) if *done == id => Some(e.clone()),
            _ => None,
        }
    }

    /// Failed(CrashLoop) → Stopped once the backoff has run out.
    fn expire_backoff(&mut self) {
        if matches!(self.state, State::Failed(SidecarError::CrashLoop { .. }))
            && self.failures.crash_loop(Instant::now()).is_none()
        {
            self.state = State::Stopped;
        }
    }

    fn status(&self) -> SidecarStatus {
        match &self.state {
            State::Stopped => SidecarStatus::Stopped,
            State::Starting => SidecarStatus::Starting,
            State::Ready(run) => SidecarStatus::Ready {
                port: run.process.port(),
            },
            State::Failed(e) => SidecarStatus::Failed {
                message: e.to_string(),
            },
        }
    }
}

/// Recent start failures and early deaths, for crash-loop detection.
#[derive(Default)]
struct FailureLog {
    times: VecDeque<Instant>,
    last_tail: String,
}

impl FailureLog {
    fn record(&mut self, now: Instant, log_tail: &str) {
        self.times.push_back(now);
        self.last_tail = log_tail.to_string();
        self.prune(now);
    }

    fn clear(&mut self) {
        self.times.clear();
    }

    fn prune(&mut self, now: Instant) {
        while let Some(&t) = self.times.front()
            && now.saturating_duration_since(t) > CRASH_WINDOW
        {
            self.times.pop_front();
        }
    }

    /// `Some(CrashLoop)` while [`CRASH_LIMIT`] failures fell within [`CRASH_WINDOW`] and the
    /// last one is less than [`CRASH_BACKOFF`] old.
    fn crash_loop(&mut self, now: Instant) -> Option<SidecarError> {
        self.prune(now);
        let last = *self.times.back()?;
        let looping =
            self.times.len() >= CRASH_LIMIT && now.saturating_duration_since(last) < CRASH_BACKOFF;
        looping.then(|| SidecarError::CrashLoop {
            log_tail: self.last_tail.clone(),
        })
    }
}

impl Sidecar {
    /// A manager for `cfg`. Starts nothing until [`acquire`](Self::acquire) or
    /// [`prewarm`](Self::prewarm).
    pub fn new(cfg: SidecarConfig) -> Self {
        let job = ProcessJob::new()
            .inspect_err(|e| tracing::warn!("no kill-on-close job for llama-server: {e}"))
            .ok()
            .map(Arc::new);
        let shared = Arc::new(Shared {
            inner: Mutex::new(Inner::new(cfg)),
            start_done: Condvar::new(),
            reaper: OnceLock::new(),
            job,
        });
        spawn_reaper(&shared);
        Self { shared }
    }

    /// A lease on a healthy server, starting it first if needed. Blocks until the start
    /// succeeds or fails (at most about `startup_timeout`). Concurrent callers share one start
    /// and get the same endpoint or the same error.
    pub fn acquire(&self) -> Result<Lease, SidecarError> {
        self.acquire_with(None, Duration::MAX)
    }

    /// Like [`acquire`](Self::acquire), but waits at most `max_wait` and gives up when
    /// `abort` fires ([`SidecarError::WaitTimeout`] / [`SidecarError::Aborted`]). Giving up
    /// leaves the start running, so a later call (or another waiter) still gets the server.
    ///
    /// The pipeline calls [`prewarm`](Self::prewarm) on hotkey-down and this after STT with
    /// the remaining LLM time budget.
    pub fn acquire_with(
        &self,
        abort: Option<&AbortFlag>,
        max_wait: Duration,
    ) -> Result<Lease, SidecarError> {
        let limit = WaitLimit {
            abort,
            max_wait,
            deadline: process::deadline_after(max_wait),
        };
        let mut inner = self.shared.lock();
        loop {
            limit.check()?;
            inner.note_exit();
            if let Some(lease) = self.lease_if_ready(&mut inner) {
                return Ok(lease);
            }
            let id = match inner.state {
                State::Starting => inner.start_seq,
                _ => self.spawn_start(&mut inner)?,
            };
            inner = self.wait_for_start(inner, id, &limit)?;
            if let Some(e) = inner.start_error(id) {
                return Err(e);
            }
        }
    }

    /// A lease only if the server is ready right now; never starts or waits.
    pub fn try_acquire(&self) -> Option<Lease> {
        let mut inner = self.shared.lock();
        inner.note_exit();
        self.lease_if_ready(&mut inner)
    }

    /// Start the server in the background if it isn't running or starting; returns at once.
    /// Does nothing during a crash-loop backoff. A ready server counts as used now, so the
    /// idle reaper won't unload it while the dictation that prewarmed it is still recording.
    pub fn prewarm(&self) {
        let mut inner = self.shared.lock();
        inner.note_exit();
        match inner.state {
            State::Stopped | State::Failed(_) => {
                let _ = self.spawn_start(&mut inner);
            }
            State::Ready(_) => inner.last_used = Instant::now(),
            _ => {}
        }
    }

    /// Current state (cheap; never waits for a start).
    pub fn status(&self) -> SidecarStatus {
        let mut inner = self.shared.lock();
        inner.note_exit();
        inner.expire_backoff();
        inner.status()
    }

    /// The current configuration.
    pub fn config(&self) -> SidecarConfig {
        self.shared.lock().cfg.clone()
    }

    /// Use `cfg` from now on. If it differs from the current one, the running server (or a
    /// start in progress) is stopped and the crash-loop state cleared; the next `acquire`
    /// starts the new one. An identical config changes nothing.
    pub fn reconfigure(&self, cfg: SidecarConfig) {
        let mut inner = self.shared.lock();
        if inner.cfg == cfg {
            return;
        }
        inner.cfg = cfg;
        inner.failures.clear();
        let retired = inner.halt();
        drop(inner);
        self.shared.start_done.notify_all();
        self.shared.retire(retired);
    }

    /// Kill the server now (in-flight requests fail) and clear the crash-loop state.
    pub fn stop(&self) {
        let mut inner = self.shared.lock();
        inner.failures.clear();
        let retired = inner.halt();
        drop(inner);
        self.shared.start_done.notify_all();
        self.shared.retire(retired);
    }

    fn lease_if_ready(&self, inner: &mut Inner) -> Option<Lease> {
        let State::Ready(run) = &inner.state else {
            return None;
        };
        let endpoint = run.endpoint.clone();
        inner.leases += 1;
        Some(Lease {
            endpoint,
            shared: self.shared.clone(),
        })
    }

    /// Stopped/Failed → Starting and hand the start to a new thread. Returns the start id.
    fn spawn_start(&self, inner: &mut Inner) -> Result<u64, SidecarError> {
        let ticket = inner.begin_start()?;
        let id = ticket.id;
        let weak = Arc::downgrade(&self.shared);
        let job = self.shared.job.clone();
        let spawned = thread::Builder::new()
            .name("llama-server-start".into())
            .spawn(move || run_start(weak, job, ticket));
        if let Err(e) = spawned {
            // Nothing was launched, so there is no process to retire.
            let retired = inner.finish_start(id, Err(SidecarError::Spawn(e.to_string())));
            debug_assert!(retired.is_none());
            self.shared.start_done.notify_all();
        }
        Ok(id)
    }

    /// Wait (lock released) until start `id` is no longer the one in progress, or `limit`
    /// runs out.
    fn wait_for_start<'a>(
        &'a self,
        mut inner: MutexGuard<'a, Inner>,
        id: u64,
        limit: &WaitLimit<'_>,
    ) -> Result<MutexGuard<'a, Inner>, SidecarError> {
        while inner.is_current_start(id) {
            let nap = limit.check()?;
            inner = self
                .shared
                .start_done
                .wait_timeout(inner, nap)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        Ok(inner)
    }
}

/// How long and until what an `acquire_with` call waits.
struct WaitLimit<'a> {
    abort: Option<&'a AbortFlag>,
    max_wait: Duration,
    deadline: Instant,
}

impl WaitLimit<'_> {
    /// `Err` when aborted or past the deadline; otherwise how long the next wait may last.
    fn check(&self) -> Result<Duration, SidecarError> {
        if self.abort.is_some_and(AbortFlag::is_aborted) {
            return Err(SidecarError::Aborted);
        }
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(SidecarError::WaitTimeout(self.max_wait));
        }
        Ok(if self.abort.is_some() {
            left.min(ABORT_POLL)
        } else {
            left
        })
    }
}

/// Body of a `llama-server-start` thread: wait for older cancelled starts to reap their
/// children, launch, then record the outcome. Holds only a `Weak`, so dropping the last
/// `Sidecar` cancels the start. A panic in the launch is reported as a failed start so
/// waiters never hang.
fn run_start(weak: Weak<Shared>, job: Option<Arc<ProcessJob>>, ticket: StartTicket) {
    let id = ticket.id;
    let cancelled = || {
        weak.upgrade()
            .is_none_or(|s| !s.lock().is_current_start(id))
    };
    let result = if wait_turn(&weak, id) {
        panic::catch_unwind(AssertUnwindSafe(|| {
            process::launch(&ticket.cfg, job.as_deref(), &cancelled)
        }))
        .unwrap_or_else(|_| Err(SidecarError::Spawn("the start panicked".into())))
    } else {
        Err(SidecarError::Stopped)
    };
    if let Some(shared) = weak.upgrade() {
        let retired = shared.lock().finish_start(id, result);
        shared.start_done.notify_all();
        shared.retire(retired);
    }
}

/// Block until start `id` is the only start thread left; false if it was cancelled meanwhile.
fn wait_turn(weak: &Weak<Shared>, id: u64) -> bool {
    let Some(shared) = weak.upgrade() else {
        return false;
    };
    let inner = shared
        .start_done
        .wait_while(shared.lock(), |i| {
            i.is_current_start(id) && i.starts_in_flight > 1
        })
        .unwrap_or_else(PoisonError::into_inner);
    inner.is_current_start(id)
}

/// One reaper thread per sidecar: notices dead servers and stops idle ones. Holds only a
/// `Weak`, so it exits once the last handle is gone.
fn spawn_reaper(shared: &Arc<Shared>) {
    let weak = Arc::downgrade(shared);
    match thread::Builder::new()
        .name("llama-server-reaper".into())
        .spawn(move || reaper_loop(weak))
    {
        Ok(handle) => {
            let _ = shared.reaper.set(handle.thread().clone());
        }
        Err(e) => tracing::warn!("no idle reaper for llama-server: {e}"),
    }
}

fn reaper_loop(weak: Weak<Shared>) {
    while let Some(shared) = weak.upgrade() {
        let (nap, retired) = {
            let mut inner = shared.lock();
            inner.note_exit();
            inner.reap_idle(Instant::now())
        };
        shared.retire(retired);
        drop(shared);
        thread::park_timeout(nap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crash_loop_needs_three_recent_failures() {
        let mut log = FailureLog::default();
        let t0 = Instant::now();
        log.record(t0, "a");
        log.record(t0 + Duration::from_secs(1), "b");
        assert!(log.crash_loop(t0 + Duration::from_secs(2)).is_none());
        log.record(t0 + Duration::from_secs(2), "c");
        let e = log.crash_loop(t0 + Duration::from_secs(3)).unwrap();
        assert_eq!(e.log_tail(), Some("c"));
        // Backoff ends 60 s after the last failure.
        assert!(log.crash_loop(t0 + Duration::from_secs(63)).is_none());
        log.clear();
        assert!(log.crash_loop(t0 + Duration::from_secs(3)).is_none());
    }

    #[test]
    fn old_failures_fall_out_of_the_window() {
        let mut log = FailureLog::default();
        let t0 = Instant::now();
        log.record(t0, "");
        log.record(t0 + Duration::from_secs(100), "");
        log.record(t0 + Duration::from_secs(130), "");
        assert!(log.crash_loop(t0 + Duration::from_secs(131)).is_none());
    }

    #[test]
    fn status_shows_stopped_once_the_backoff_expires() {
        let mut inner = Inner::new(SidecarConfig::new("b".into(), "m".into()));
        let now = Instant::now();
        let Some(long_ago) = now.checked_sub(Duration::from_secs(61)) else {
            return; // monotonic clock started less than a minute ago
        };
        for _ in 0..CRASH_LIMIT {
            inner.failures.record(long_ago, "");
        }
        inner.state = State::Failed(SidecarError::CrashLoop {
            log_tail: String::new(),
        });
        inner.expire_backoff();
        assert_eq!(inner.status(), SidecarStatus::Stopped);

        for _ in 0..CRASH_LIMIT {
            inner.failures.record(now, "");
        }
        inner.state = State::Failed(SidecarError::CrashLoop {
            log_tail: String::new(),
        });
        inner.expire_backoff();
        assert!(matches!(inner.status(), SidecarStatus::Failed { .. }));
    }

    #[test]
    fn only_real_failures_count_as_crashes() {
        assert!(SidecarError::StartupTimeout(Duration::from_secs(1)).counts_as_crash());
        assert!(
            SidecarError::Exited {
                code: Some(1),
                log_tail: String::new()
            }
            .counts_as_crash()
        );
        assert!(!SidecarError::ModelMissing("m".into()).counts_as_crash());
        assert!(!SidecarError::Spawn("x".into()).counts_as_crash());
    }

    #[test]
    fn exited_display_uses_last_log_line() {
        let e = SidecarError::Exited {
            code: Some(1),
            log_tail: "loading\nerror: bad magic\n".into(),
        };
        assert_eq!(
            e.to_string(),
            "llama-server exited during startup (code 1): error: bad magic"
        );
    }

    #[test]
    fn endpoint_debug_redacts_key() {
        let ep = SidecarEndpoint {
            base_url: "http://127.0.0.1:1/v1".into(),
            api_key: "sekrit".into(),
        };
        assert!(!format!("{ep:?}").contains("sekrit"));
        assert_eq!(
            ep.llm_endpoint(Duration::from_secs(1)).api_key.as_deref(),
            Some("sekrit")
        );
    }

    #[test]
    fn status_serializes_tagged() {
        let json = serde_json::to_string(&SidecarStatus::Ready { port: 9 }).unwrap();
        assert_eq!(json, r#"{"state":"ready","port":9}"#);
    }
}
