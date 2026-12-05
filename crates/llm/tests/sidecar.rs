//! Sidecar lifecycle tests against `aks-fake-llama-server`, plus one ignored test against the
//! real `llama-server`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use aks_core::AbortFlag;
use aks_llm::{
    ChatMessage, ChatRequest, LlmEndpoint, LlmError, OpenAiLlmClient, Sidecar, SidecarConfig,
    SidecarError, SidecarStatus, kill_stale,
};
use tempfile::TempDir;

const FAKE: &str = env!("CARGO_BIN_EXE_aks-fake-llama-server");

/// A temp dir with a dummy model, a pid file and a marker path for one fake server.
struct Fixture {
    dir: TempDir,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.gguf"), b"GGUF").unwrap();
        Self { dir }
    }

    fn pidfile(&self) -> PathBuf {
        self.dir.path().join("pids")
    }

    fn argv_file(&self) -> PathBuf {
        self.dir.path().join("argv")
    }

    fn model(&self) -> PathBuf {
        self.dir.path().join("model.gguf")
    }

    fn config(&self, mode: &str) -> SidecarConfig {
        self.config_loading(mode, 300)
    }

    /// Like `config`, with the fake's "loading" phase lasting `load_ms`.
    fn config_loading(&self, mode: &str, load_ms: u64) -> SidecarConfig {
        let mut cfg = SidecarConfig::new(FAKE.into(), self.model());
        cfg.startup_timeout = Duration::from_secs(10);
        cfg.extra_args = [
            "--fake-mode",
            mode,
            "--fake-load-ms",
            &load_ms.to_string(),
            "--fake-pidfile",
            &self.pidfile().to_string_lossy(),
            "--fake-argv-file",
            &self.argv_file().to_string_lossy(),
            "--fake-marker",
            &self.dir.path().join("marker").to_string_lossy(),
        ]
        .map(String::from)
        .to_vec();
        cfg
    }

    fn sidecar(&self, mode: &str) -> Sidecar {
        Sidecar::new(self.config(mode))
    }

    /// The argv of every start, one line each.
    fn argvs(&self) -> Vec<String> {
        std::fs::read_to_string(self.argv_file())
            .unwrap_or_default()
            .lines()
            .map(String::from)
            .collect()
    }

    /// Every pid the fake wrote, in spawn order.
    fn pids(&self) -> Vec<u32> {
        std::fs::read_to_string(self.pidfile())
            .unwrap_or_default()
            .lines()
            .map(|l| l.parse().unwrap())
            .collect()
    }

    fn last_pid(&self) -> u32 {
        *self.pids().last().expect("no fake server was spawned")
    }
}

fn process_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
    #[cfg(windows)]
    {
        let out = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).contains(&pid.to_string())
    }
}

/// Poll `cond` every 20 ms for up to `limit`.
fn wait_until(limit: Duration, mut cond: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        if cond() {
            return true;
        }
        thread::sleep(Duration::from_millis(20));
    }
    cond()
}

fn gone(pid: u32) -> bool {
    wait_until(Duration::from_secs(3), || !process_alive(pid))
}

fn chat(ep: LlmEndpoint, text: &str) -> Result<String, LlmError> {
    let client = OpenAiLlmClient::new(ep).unwrap();
    let req = ChatRequest {
        messages: vec![ChatMessage::user(text)],
        ..Default::default()
    };
    client.chat(&req, None).map(|r| r.content)
}

#[test]
fn acquire_starts_a_private_server() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("ok");
    assert_eq!(sidecar.status(), SidecarStatus::Stopped);
    let lease = sidecar.acquire().unwrap();
    assert!(lease.base_url.starts_with("http://127.0.0.1:"));
    assert!(lease.base_url.ends_with("/v1"));
    assert_eq!(lease.api_key.len(), 32);

    let reply = chat(lease.llm_endpoint(Duration::from_secs(5)), "hello there");
    assert_eq!(reply.unwrap(), "echo: hello there");

    let mut keyless = lease.llm_endpoint(Duration::from_secs(5));
    keyless.api_key = None;
    assert_eq!(chat(keyless, "hi"), Err(LlmError::Unauthorized(401)));
}

#[test]
fn concurrent_acquires_share_one_process() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("ok");
    let barrier = Arc::new(Barrier::new(4));
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let (s, b) = (sidecar.clone(), barrier.clone());
            thread::spawn(move || {
                b.wait();
                s.acquire().unwrap().base_url.clone()
            })
        })
        .collect();
    let urls: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(urls.iter().all(|u| *u == urls[0]));
    assert_eq!(fx.pids().len(), 1);
}

#[test]
fn prewarm_returns_at_once_and_acquire_joins_the_start() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("ok");
    let t = Instant::now();
    sidecar.prewarm();
    assert!(t.elapsed() < Duration::from_millis(200));
    assert_eq!(sidecar.status(), SidecarStatus::Starting);
    sidecar.prewarm(); // no second start
    let lease = sidecar.acquire().unwrap();
    assert!(matches!(sidecar.status(), SidecarStatus::Ready { .. }));
    assert_eq!(fx.pids().len(), 1);
    drop(lease);
}

#[test]
fn status_goes_stopped_starting_ready_stopped() {
    let fx = Fixture::new();
    let sidecar = Sidecar::new(fx.config_loading("ok", 1000));
    assert_eq!(sidecar.status(), SidecarStatus::Stopped);
    let s = sidecar.clone();
    let starter = thread::spawn(move || s.acquire().map(|l| l.base_url.clone()));
    // Status answers while the start is in progress (the fake loads for 1 s).
    assert!(wait_until(Duration::from_secs(2), || {
        sidecar.status() == SidecarStatus::Starting
    }));
    let url = starter.join().unwrap().unwrap();
    let SidecarStatus::Ready { port } = sidecar.status() else {
        panic!("not ready: {:?}", sidecar.status());
    };
    assert!(url.contains(&format!(":{port}/")));
    let pid = fx.last_pid();
    sidecar.stop();
    assert_eq!(sidecar.status(), SidecarStatus::Stopped);
    assert!(gone(pid));
}

#[test]
fn crash_reports_exit_with_log_tail() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("crash");
    let err = sidecar.acquire().unwrap_err();
    let SidecarError::Exited { code, log_tail } = &err else {
        panic!("unexpected {err:?}");
    };
    assert_eq!(*code, Some(1));
    assert!(
        log_tail.contains("fake crash while loading the model"),
        "{log_tail}"
    );
    assert!(matches!(sidecar.status(), SidecarStatus::Failed { .. }));
}

#[test]
fn hang_times_out_and_kills_the_process() {
    let fx = Fixture::new();
    let mut cfg = fx.config("hang");
    cfg.startup_timeout = Duration::from_millis(800);
    let sidecar = Sidecar::new(cfg);
    let t = Instant::now();
    let err = sidecar.acquire().unwrap_err();
    assert_eq!(
        err,
        SidecarError::StartupTimeout(Duration::from_millis(800))
    );
    assert!(t.elapsed() < Duration::from_secs(3));
    assert!(gone(fx.last_pid()));
}

#[test]
fn bind_failure_is_retried_on_a_new_port() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("bind_fail_once");
    let lease = sidecar.acquire().unwrap();
    assert_eq!(fx.pids().len(), 2);
    let reply = chat(lease.llm_endpoint(Duration::from_secs(5)), "x").unwrap();
    assert_eq!(reply, "echo: x");
}

#[test]
fn dead_server_is_restarted_on_next_acquire() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("die_after_ready");
    drop(sidecar.acquire().unwrap());
    let first = fx.last_pid();
    // The reaper (or status) notices the exit and reaps the process.
    assert!(wait_until(Duration::from_secs(5), || {
        sidecar.status() == SidecarStatus::Stopped
    }));
    assert!(gone(first));
    let _lease = sidecar.acquire().unwrap();
    let second = fx.last_pid();
    assert_ne!(first, second);
}

#[test]
fn crash_loop_stops_spawning() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("crash");
    for _ in 0..3 {
        assert!(matches!(
            sidecar.acquire(),
            Err(SidecarError::Exited { .. })
        ));
    }
    let t = Instant::now();
    let err = sidecar.acquire().unwrap_err();
    assert!(t.elapsed() < Duration::from_millis(500));
    let SidecarError::CrashLoop { log_tail } = &err else {
        panic!("unexpected {err:?}");
    };
    assert!(log_tail.contains("fake crash"));
    assert_eq!(fx.pids().len(), 3);
    sidecar.prewarm(); // also refuses during the backoff
    assert_eq!(fx.pids().len(), 3);
    assert!(matches!(sidecar.status(), SidecarStatus::Failed { .. }));
    // `stop` clears the crash-loop state, so the next acquire tries again.
    sidecar.stop();
    assert!(matches!(
        sidecar.acquire(),
        Err(SidecarError::Exited { .. })
    ));
    assert_eq!(fx.pids().len(), 4);
}

#[test]
fn idle_server_is_stopped_unless_leased() {
    let fx = Fixture::new();
    let mut cfg = fx.config("ok");
    cfg.idle_timeout = Some(Duration::from_millis(500));
    let sidecar = Sidecar::new(cfg);
    let lease = sidecar.acquire().unwrap();
    let pid = fx.last_pid();
    thread::sleep(Duration::from_millis(1200)); // well past the idle timeout, but leased
    assert!(matches!(sidecar.status(), SidecarStatus::Ready { .. }));
    assert!(process_alive(pid));
    drop(lease);
    assert!(wait_until(Duration::from_secs(3), || {
        sidecar.status() == SidecarStatus::Stopped
    }));
    assert!(gone(pid));
}

#[test]
fn prewarm_keeps_a_ready_server_from_idling_out() {
    let fx = Fixture::new();
    let mut cfg = fx.config("ok");
    cfg.idle_timeout = Some(Duration::from_millis(400));
    let sidecar = Sidecar::new(cfg);
    drop(sidecar.acquire().unwrap());
    let pid = fx.last_pid();
    for _ in 0..6 {
        thread::sleep(Duration::from_millis(200));
        sidecar.prewarm();
    }
    // 1.2 s past the last use, but prewarmed every 200 ms.
    assert!(matches!(sidecar.status(), SidecarStatus::Ready { .. }));
    assert!(process_alive(pid));
    assert!(wait_until(Duration::from_secs(3), || {
        sidecar.status() == SidecarStatus::Stopped
    }));
}

#[test]
fn stop_and_last_drop_kill_the_server() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("ok");
    drop(sidecar.acquire().unwrap());
    let pid = fx.last_pid();
    sidecar.stop();
    assert!(gone(pid));

    let other = sidecar.clone();
    drop(sidecar.acquire().unwrap());
    let pid = fx.last_pid();
    drop(sidecar);
    assert!(process_alive(pid), "a clone still holds the server");
    drop(other);
    assert!(gone(pid));
}

#[test]
fn reconfigure_restarts_only_on_change() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("ok");
    drop(sidecar.acquire().unwrap());
    let first = fx.last_pid();

    sidecar.reconfigure(sidecar.config());
    assert!(matches!(sidecar.status(), SidecarStatus::Ready { .. }));
    drop(sidecar.acquire().unwrap());
    assert_eq!(fx.pids().len(), 1);

    let mut cfg = sidecar.config();
    cfg.ctx_size = 2048;
    sidecar.reconfigure(cfg);
    assert_eq!(sidecar.status(), SidecarStatus::Stopped);
    assert!(gone(first));
    drop(sidecar.acquire().unwrap());
    assert_eq!(fx.pids().len(), 2);
    assert_eq!(sidecar.config().ctx_size, 2048);
}

#[test]
fn stop_cancels_a_start_in_progress() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("hang");
    let s = sidecar.clone();
    let waiter = thread::spawn(move || s.acquire().map(|_| ()));
    assert!(wait_until(Duration::from_secs(2), || !fx.pids().is_empty()));
    sidecar.stop();
    assert_eq!(waiter.join().unwrap(), Err(SidecarError::Stopped));
    assert!(gone(fx.last_pid()));
}

#[test]
fn missing_files_are_reported() {
    let fx = Fixture::new();
    let missing = fx.dir.path().join("nope");

    let mut cfg = fx.config("ok");
    cfg.binary = missing.clone();
    let err = Sidecar::new(cfg).acquire().unwrap_err();
    assert_eq!(err, SidecarError::BinaryMissing(missing.clone()));

    let mut cfg = fx.config("ok");
    cfg.model = missing.clone();
    let err = Sidecar::new(cfg).acquire().unwrap_err();
    assert_eq!(err, SidecarError::ModelMissing(missing));
    assert!(fx.pids().is_empty());
}

#[test]
fn api_key_is_not_in_argv() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("ok");
    let lease = sidecar.acquire().unwrap();
    let argv = fx.argvs().pop().unwrap();
    assert!(argv.contains("--port"), "{argv}");
    assert!(
        !argv.contains(&lease.api_key),
        "key leaked into argv: {argv}"
    );
}

#[test]
fn try_acquire_never_starts_anything() {
    let fx = Fixture::new();
    let sidecar = Sidecar::new(fx.config_loading("ok", 1000));
    assert!(sidecar.try_acquire().is_none());
    assert!(fx.pids().is_empty());
    sidecar.prewarm();
    assert!(sidecar.try_acquire().is_none(), "still starting");
    drop(sidecar.acquire().unwrap());
    let lease = sidecar.try_acquire().unwrap();
    assert!(lease.base_url.starts_with("http://127.0.0.1:"));
    assert_eq!(fx.pids().len(), 1);
}

#[test]
fn acquire_with_times_out_but_the_start_goes_on() {
    let fx = Fixture::new();
    let sidecar = Sidecar::new(fx.config_loading("ok", 1500));
    let t = Instant::now();
    let err = sidecar
        .acquire_with(None, Duration::from_millis(300))
        .unwrap_err();
    assert_eq!(err, SidecarError::WaitTimeout(Duration::from_millis(300)));
    assert!(t.elapsed() < Duration::from_millis(1000));
    assert_eq!(sidecar.status(), SidecarStatus::Starting);
    drop(sidecar.acquire().unwrap());
    assert_eq!(fx.pids().len(), 1, "the waiter joined the same start");
}

#[test]
fn acquire_with_aborts_promptly() {
    let fx = Fixture::new();
    let sidecar = Sidecar::new(fx.config_loading("ok", 1500));
    let flag = AbortFlag::new();
    let aborter = {
        let flag = flag.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            flag.abort();
        })
    };
    let t = Instant::now();
    let err = sidecar
        .acquire_with(Some(&flag), Duration::from_secs(10))
        .unwrap_err();
    assert_eq!(err, SidecarError::Aborted);
    assert!(t.elapsed() < Duration::from_millis(1000));
    aborter.join().unwrap();
    assert_eq!(sidecar.status(), SidecarStatus::Starting);
    // An already-aborted flag returns at once, even when the server is ready.
    drop(sidecar.acquire().unwrap());
    assert_eq!(
        sidecar
            .acquire_with(Some(&flag), Duration::from_secs(1))
            .unwrap_err(),
        SidecarError::Aborted
    );
    flag.reset();
    assert!(
        sidecar
            .acquire_with(Some(&flag), Duration::from_secs(1))
            .is_ok()
    );
    assert_eq!(fx.pids().len(), 1);
}

#[test]
fn missing_model_never_becomes_a_crash_loop() {
    let fx = Fixture::new();
    std::fs::remove_file(fx.model()).unwrap();
    let sidecar = fx.sidecar("ok");
    for _ in 0..4 {
        assert_eq!(
            sidecar.acquire().unwrap_err(),
            SidecarError::ModelMissing(fx.model())
        );
    }
    std::fs::write(fx.model(), b"GGUF").unwrap();
    assert!(sidecar.acquire().is_ok());
}

#[test]
fn early_deaths_make_a_crash_loop() {
    let fx = Fixture::new();
    let sidecar = Sidecar::new(fx.config_loading("die_after_ready", 0));
    for _ in 0..3 {
        drop(sidecar.acquire().unwrap());
        assert!(wait_until(Duration::from_secs(3), || {
            sidecar.status() == SidecarStatus::Stopped
        }));
    }
    let err = sidecar.acquire().unwrap_err();
    assert!(matches!(err, SidecarError::CrashLoop { .. }), "{err:?}");
    assert_eq!(fx.pids().len(), 3);
}

#[test]
fn reconfigure_during_a_start_restarts_with_the_new_config() {
    let fx = Fixture::new();
    let sidecar = Sidecar::new(fx.config_loading("ok", 1500));
    sidecar.prewarm();
    assert!(wait_until(Duration::from_secs(2), || !fx.pids().is_empty()));
    let first = fx.last_pid();
    let mut cfg = sidecar.config();
    cfg.ctx_size = 2048;
    sidecar.reconfigure(cfg);
    assert_eq!(sidecar.status(), SidecarStatus::Stopped);
    let lease = sidecar.acquire().unwrap();
    // The cancelled start reaped its child before the new one spawned.
    assert!(!process_alive(first));
    assert_eq!(fx.pids().len(), 2);
    assert!(fx.argvs()[1].contains("-c 2048"), "{:?}", fx.argvs());
    drop(lease);
}

#[test]
fn stop_cancels_a_prewarm() {
    let fx = Fixture::new();
    let sidecar = Sidecar::new(fx.config_loading("ok", 1500));
    sidecar.prewarm();
    assert!(wait_until(Duration::from_secs(2), || !fx.pids().is_empty()));
    sidecar.stop();
    assert_eq!(sidecar.status(), SidecarStatus::Stopped);
    assert!(gone(fx.last_pid()));
    thread::sleep(Duration::from_millis(300)); // nothing restarts on its own
    assert_eq!(fx.pids().len(), 1);
    assert_eq!(sidecar.status(), SidecarStatus::Stopped);
}

#[test]
fn lease_outliving_stop_just_fails_requests() {
    let fx = Fixture::new();
    let sidecar = fx.sidecar("ok");
    let lease = sidecar.acquire().unwrap();
    sidecar.stop();
    assert!(gone(fx.last_pid()));
    let err = chat(lease.llm_endpoint(Duration::from_millis(500)), "hi").unwrap_err();
    // Refused on unix; Windows retries a refused loopback connect for ~2 s, so the request
    // times out there instead. Either way it fails without panicking.
    assert!(
        matches!(err, LlmError::Connect(_) | LlmError::Timeout(_)),
        "{err:?}"
    );
    drop(lease);
    assert_eq!(sidecar.status(), SidecarStatus::Stopped);
}

/// `RewriteEngine` over the fake sidecar: thinking is disabled per request, and a start that
/// can't finish within the budget is a timeout.
#[test]
fn rewrite_engine_over_the_sidecar_disables_thinking() {
    use aks_core::{Fallback, LlmEngine, RewriteCtx};
    let fx = Fixture::new();
    let engine = aks_llm::RewriteEngine::sidecar(fx.sidecar("ok"), Some("Qwen3-1.7B".into()));
    // Plenty of budget: the first call includes the fake's start.
    let ctx = RewriteCtx {
        budget: Duration::from_secs(10),
        ..Default::default()
    };
    // The fake prefixes `THINKING ` unless `enable_thinking: false` was sent.
    assert_eq!(
        engine.rewrite("Hello there.", &ctx).unwrap(),
        "Hello there."
    );
    // A start that can't finish within the budget is a timeout, not an error.
    // Budget must exceed the initial ~880 ms decode estimate so `send` actually attempts the start.
    let slow_sidecar = Sidecar::new(fx.config_loading("ok", 5_000));
    let slow = aks_llm::RewriteEngine::sidecar(slow_sidecar.clone(), None);
    let short = RewriteCtx {
        budget: Duration::from_millis(1_100),
        ..Default::default()
    };
    let t = Instant::now();
    assert_eq!(slow.rewrite("Hello there.", &short), Err(Fallback::Timeout));
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    // Don't leave the still-starting fake behind when the test binary exits.
    assert!(wait_until(Duration::from_secs(2), || fx.pids().len() >= 2));
    slow_sidecar.stop();
    assert!(gone(fx.last_pid()));
}

/// Starts the real `llama-server` with the default model. Run with
/// `AKS_LLAMA_SERVER=<path> cargo test -p aks-llm --release -- --ignored --nocapture`.
#[test]
#[ignore = "needs llama-server and models/Qwen3-1.7B-Q4_K_M.gguf"]
fn real_llama_server_answers() {
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-1.7B-Q4_K_M.gguf");
    let Some(binary) = aks_llm::find_llama_server(&[]) else {
        eprintln!("skipped: no llama-server (set AKS_LLAMA_SERVER)");
        return;
    };
    if !model.is_file() {
        eprintln!("skipped: {} is missing", model.display());
        return;
    }
    let sidecar = Sidecar::new(SidecarConfig::new(binary, model));
    let t = Instant::now();
    let lease = sidecar.acquire().unwrap();
    eprintln!("startup: {:.2} s", t.elapsed().as_secs_f64());

    let client = OpenAiLlmClient::new(lease.llm_endpoint(Duration::from_secs(60))).unwrap();
    let req = ChatRequest {
        messages: vec![ChatMessage::user("Say hello in one short sentence.")],
        max_tokens: Some(32),
        ..Default::default()
    };
    let reply = client.chat(&req, None).unwrap();
    eprintln!(
        "reply in {:.2} s: {:?} ({:?})",
        reply.elapsed.as_secs_f64(),
        reply.content,
        reply.usage
    );
    assert!(!reply.content.trim().is_empty());
}

fn read_pidfile(path: &Path) -> Option<(u32, String)> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    Some((lines.next()?.parse().ok()?, lines.next()?.to_string()))
}

#[test]
fn pidfile_is_written_on_start_and_removed_on_stop() {
    let fx = Fixture::new();
    let path = fx.dir.path().join("sub").join("llama.pid");
    let mut cfg = fx.config("ok");
    cfg.pidfile = Some(path.clone());
    let sidecar = Sidecar::new(cfg);
    drop(sidecar.acquire().unwrap());
    let (pid, binary) = read_pidfile(&path).expect("pidfile written");
    assert_eq!(pid, fx.last_pid());
    assert!(Path::new(&binary).is_absolute());
    assert_eq!(Path::new(&binary), Path::new(FAKE));
    sidecar.stop();
    assert!(!path.exists());
    assert!(gone(pid));
}

#[test]
fn pidfile_is_removed_when_the_server_goes_idle() {
    let fx = Fixture::new();
    let path = fx.dir.path().join("llama.pid");
    let mut cfg = fx.config("ok");
    cfg.pidfile = Some(path.clone());
    cfg.idle_timeout = Some(Duration::from_millis(300));
    let sidecar = Sidecar::new(cfg);
    drop(sidecar.acquire().unwrap());
    assert!(path.exists());
    assert!(wait_until(Duration::from_secs(3), || !path.exists()));
}

#[test]
fn pidfile_is_removed_after_a_failed_start() {
    let fx = Fixture::new();
    let path = fx.dir.path().join("llama.pid");
    let mut cfg = fx.config("crash");
    cfg.pidfile = Some(path.clone());
    let sidecar = Sidecar::new(cfg);
    assert!(sidecar.acquire().is_err());
    assert!(!path.exists());
}

#[cfg(unix)]
fn spawn_fake_directly(fx: &Fixture) -> std::process::Child {
    let port = std::net::TcpListener::bind(("127.0.0.1", 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    std::process::Command::new(FAKE)
        .args(["--port", &port.to_string(), "--fake-mode", "hang"])
        .arg("-m")
        .arg(fx.model())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap()
}

#[cfg(unix)]
#[test]
fn kill_stale_kills_a_matching_orphan() {
    let fx = Fixture::new();
    let mut child = spawn_fake_directly(&fx);
    let pid = child.id();
    let path = fx.dir.path().join("llama.pid");
    std::fs::write(&path, format!("{pid}\n{FAKE}\n")).unwrap();
    // Reap the child as soon as it dies, as init would for a real orphan.
    let waiter = thread::spawn(move || child.wait());
    assert_eq!(kill_stale(&path), Some(pid));
    waiter.join().unwrap().unwrap();
    assert!(gone(pid));
    assert!(!path.exists());
}

#[cfg(unix)]
#[test]
fn kill_stale_leaves_a_different_program_alone() {
    let fx = Fixture::new();
    let mut child = std::process::Command::new("sleep")
        .arg("30")
        .spawn()
        .unwrap();
    let pid = child.id();
    let path = fx.dir.path().join("llama.pid");
    std::fs::write(&path, format!("{pid}\n{FAKE}\n")).unwrap();
    assert_eq!(kill_stale(&path), None);
    assert!(process_alive(pid));
    assert!(!path.exists());
    child.kill().unwrap();
    child.wait().unwrap();
}

#[test]
fn kill_stale_ignores_missing_and_malformed_files() {
    let fx = Fixture::new();
    let path = fx.dir.path().join("llama.pid");
    assert_eq!(kill_stale(&path), None);
    for junk in ["", "not a pid\n/bin/x\n", "123\n", "1\n/sbin/launchd\n"] {
        std::fs::write(&path, junk).unwrap();
        assert_eq!(kill_stale(&path), None, "{junk:?}");
        assert!(!path.exists());
    }
    // A pid that no longer exists.
    std::fs::write(&path, format!("4000000\n{FAKE}\n")).unwrap();
    assert_eq!(kill_stale(&path), None);
    assert!(!path.exists());
}
