//! The LLM rewrite runtime: builds the [`RewriteEngine`] for the active LLM entry, hands it
//! to the pipeline with [`Command::SetLlm`], and owns the one long-lived `llama-server`
//! [`Sidecar`] handle (reused across rebuilds; reconfigured, never recreated).
//!
//! Builds run on their own thread (the keychain can block) and are serialized by
//! [`LlmRuntime::build`]; a generation counter makes a superseded build drop its result, so
//! only the newest build touches the sidecar, the pipeline and the status. LLM failure never
//! blocks insertion: without an engine the pipeline pastes the pre-passed text.
//!
//! Locks here are leaves: none is held across a `Sidecar` call, keychain access or I/O,
//! except `build`, which only build threads take.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use aks_core::config::data_dir;
use aks_core::{
    Command, Config, Fallback, LlmEngine, ModelBackend, ModelEntry, ModelRole, RewriteConfig,
    RewriteMode, RewriteResult,
};
use aks_llm::{
    LlmBackend, LlmEndpoint, OpenAiLlmClient, RewriteEngine, Sidecar, SidecarConfig, SidecarStatus,
};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};

use crate::app::{AppState, UiMsg, lock};
use crate::secrets;
use crate::settings;
use crate::status::RewriteStatus;

/// File (in the app's data dir) recording the running `llama-server`, for crash cleanup.
pub const PIDFILE_NAME: &str = "llama-server.pid";
/// Event emitted to all windows (payload: the new [`Config`]) when the tray changes it.
pub const CONFIG_CHANGED: &str = "config-changed";
/// Request timeout for an endpoint entry without its own.
const DEFAULT_REMOTE_TIMEOUT_SECS: u64 = 30;
/// Longest wait at shutdown for an in-flight build's hand-over.
const SHUTDOWN_BUILD_WAIT: Duration = Duration::from_secs(2);
/// How often the late stop checks whether the old local engine is gone.
const LATE_STOP_POLL: Duration = Duration::from_millis(250);
/// Longest the late stop waits for the old local engine to be dropped.
const LATE_STOP_MAX_WAIT: Duration = Duration::from_secs(600);
/// Least time between two "rewrite model unavailable" notices.
const NOTICE_EVERY: Duration = Duration::from_secs(60);
/// Shown after a dictation whose rewrite failed because the model is unavailable.
pub const UNAVAILABLE_NOTICE: &str = "Rewrite model isn't available; pasted the text unrewritten";
/// Shown when Clean/Structured is picked without a rewrite model.
pub const NO_MODEL_NOTICE: &str =
    "No rewrite model is set; text is pasted after basic cleanup. Add one in Settings → Models.";

/// Where the sidecar records its pid (`<data_dir>/llama-server.pid`).
pub fn pidfile() -> Option<PathBuf> {
    data_dir().map(|d| d.join(PIDFILE_NAME))
}

/// Rewrite runtime stored in [`AppState`].
#[derive(Default)]
pub struct LlmRuntime {
    /// Generation of the newest build request.
    requested: AtomicU64,
    /// Serializes build threads (and only those).
    build: Mutex<()>,
    /// The one `llama-server` manager, created on first local use.
    sidecar: Mutex<Option<Sidecar>>,
    /// The engine last handed to the pipeline (for prewarming on mode switches).
    engine: Mutex<Option<Arc<RewriteEngine>>>,
    /// Registry id of that engine's entry.
    running_id: Mutex<Option<String>>,
    notices: Mutex<NoticeLimiter>,
    /// Set once by [`LlmRuntime::shutdown`].
    shut_down: AtomicBool,
}

impl LlmRuntime {
    fn next_generation(&self) -> u64 {
        self.requested.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn is_current(&self, generation: u64) -> bool {
        // A newer request (or shutdown, which bumps the counter) supersedes `generation`.
        self.requested.load(Ordering::SeqCst) == generation
    }

    /// Registry id of the entry whose engine the pipeline has.
    pub fn running_id(&self) -> Option<String> {
        lock(&self.running_id).clone()
    }

    /// Start loading the current engine's model in the background (no-op without one).
    pub fn prewarm(&self) {
        let engine = lock(&self.engine).clone();
        if let Some(e) = engine {
            e.prewarm();
        }
    }

    /// State of the local server, if one was ever configured.
    pub fn sidecar_status(&self) -> Option<SidecarStatus> {
        let s = lock(&self.sidecar).clone();
        s.map(|s| s.status())
    }

    /// Whether to show the "unavailable" notice for `r` now (at most once per minute).
    pub fn allow_notice(&self, r: &RewriteResult, now: Instant) -> bool {
        wants_notice(r) && lock(&self.notices).allow(now)
    }

    /// Quitting: supersede any build, let an in-flight hand-over finish (bounded wait for
    /// `build`), then stop the server. Idempotent. Call after the pipeline has shut down.
    pub fn shutdown(&self) {
        if self.shut_down.swap(true, Ordering::SeqCst) {
            return;
        }
        self.next_generation();
        let deadline = Instant::now() + SHUTDOWN_BUILD_WAIT;
        loop {
            match self.build.try_lock() {
                Ok(g) => {
                    drop(g);
                    break;
                }
                Err(std::sync::TryLockError::Poisoned(_)) => break,
                Err(std::sync::TryLockError::WouldBlock) if Instant::now() >= deadline => {
                    tracing::warn!("a rewrite engine build is still running; stopping anyway");
                    break;
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        }
        self.stop_sidecar();
        tracing::info!("rewrite runtime shut down");
    }

    /// Whether the engine the pipeline has now is not a local one.
    fn engine_is_remote_or_none(&self) -> bool {
        let e = lock(&self.engine).clone();
        e.is_none_or(|e| !matches!(e.backend(), LlmBackend::Sidecar(_)))
    }

    /// Stop the local server now (mode switched to Raw, quitting, model changed). It
    /// starts again on the next prewarm or rewrite.
    pub fn stop_sidecar(&self) {
        let s = lock(&self.sidecar).clone();
        if let Some(s) = s {
            s.stop();
        }
    }

    /// The sidecar for `cfg`: the existing handle reconfigured (restarts only if `cfg`
    /// differs), or a new one. Called only under `build`.
    fn sidecar_for(&self, cfg: SidecarConfig) -> Sidecar {
        let existing = lock(&self.sidecar).clone();
        match existing {
            Some(s) => {
                if s.config() != cfg {
                    tracing::info!(model = %cfg.model.display(), "llama-server settings changed");
                }
                s.reconfigure(cfg);
                s
            }
            None => {
                let s = Sidecar::new(cfg);
                *lock(&self.sidecar) = Some(s.clone());
                s
            }
        }
    }
}

/// Rate limit for the "unavailable" notice.
#[derive(Debug, Default)]
pub struct NoticeLimiter {
    last: Option<Instant>,
}

impl NoticeLimiter {
    /// Whether a notice may be shown at `now`; records it when allowed.
    pub fn allow(&mut self, now: Instant) -> bool {
        if self
            .last
            .is_some_and(|t| now.saturating_duration_since(t) < NOTICE_EVERY)
        {
            return false;
        }
        self.last = Some(now);
        true
    }
}

/// Whether a rewrite outcome deserves a notice: only when the model was unavailable.
/// Timeouts, guard rejections and other errors stay in the log.
pub fn wants_notice(r: &RewriteResult) -> bool {
    matches!(
        r,
        RewriteResult::Fallback {
            reason: Fallback::Unavailable(_),
            ..
        }
    )
}

/// Short label, time and fallback reason of a rewrite outcome, for the log (never text).
pub fn describe(r: &RewriteResult) -> (&'static str, Option<u64>, Option<String>) {
    match r {
        RewriteResult::Off => ("off", None, None),
        RewriteResult::NoModel => ("no_model", None, None),
        RewriteResult::Rewritten { llm_ms } => ("rewritten", Some(*llm_ms), None),
        RewriteResult::Fallback { llm_ms, reason } => {
            ("fallback", Some(*llm_ms), Some(reason.to_string()))
        }
    }
}

/// `llama-server` settings for `model` from the `[rewrite]` config.
pub fn sidecar_config(
    binary: PathBuf,
    model: PathBuf,
    rewrite: &RewriteConfig,
    pidfile: Option<PathBuf>,
) -> SidecarConfig {
    SidecarConfig {
        ctx_size: rewrite.ctx_size,
        gpu_layers: if rewrite.use_gpu { None } else { Some(0) },
        idle_timeout: (rewrite.keep_loaded_mins > 0)
            .then(|| Duration::from_secs(u64::from(rewrite.keep_loaded_mins) * 60)),
        pidfile,
        ..SidecarConfig::new(binary, model)
    }
}

/// What a build produced.
enum Outcome {
    /// No active LLM entry.
    NoModel,
    Engine(Arc<RewriteEngine>),
    /// The entry is set but no engine could be built; the message is for the user.
    Failed(String),
}

/// Rebuild the rewrite engine for `cfg` in the background (only spawns a thread).
pub fn apply(app: &AppHandle, cfg: &Config) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    let generation = state.llm.next_generation();
    let app2 = app.clone();
    let cfg = cfg.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-llm-build".into())
        .spawn(move || run_build(&app2, &cfg, generation));
    if let Err(e) = spawned {
        tracing::warn!("cannot start the rewrite engine build: {e}");
        if state.llm.is_current(generation) {
            state.update_status(|s| s.rewrite.error = Some(format!("cannot start build: {e}")));
        }
    }
}

fn run_build(app: &AppHandle, cfg: &Config, generation: u64) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    let rt = &state.llm;
    let _build = lock(&rt.build);
    if !rt.is_current(generation) {
        return;
    }
    let entry = cfg.models.active(ModelRole::Llm).cloned();
    let outcome = build(app, rt, entry.as_ref(), cfg);
    // A newer build waits on `build` and will set everything up again.
    if !rt.is_current(generation) {
        tracing::info!("discarding superseded rewrite engine build");
        return;
    }
    hand_over(app, &state, entry.as_ref(), outcome, generation);
}

fn build(app: &AppHandle, rt: &LlmRuntime, entry: Option<&ModelEntry>, cfg: &Config) -> Outcome {
    let Some(e) = entry else {
        return Outcome::NoModel;
    };
    let built = match e.backend {
        ModelBackend::LlamaServer => build_local(app, rt, e, &cfg.rewrite),
        ModelBackend::OpenAi => build_remote(e),
        other => Err(format!("{other:?} models can't rewrite text")),
    };
    match built {
        Ok(engine) => Outcome::Engine(Arc::new(
            engine.with_prepass(cfg.rewrite.prepass_options(&cfg.stt.language, true)),
        )),
        Err(m) => Outcome::Failed(m),
    }
}

fn llama_dirs(app: &AppHandle) -> Vec<PathBuf> {
    app.path()
        .resource_dir()
        .ok()
        .map(|d| d.join("llama"))
        .into_iter()
        .collect()
}

fn build_local(
    app: &AppHandle,
    rt: &LlmRuntime,
    e: &ModelEntry,
    rewrite: &RewriteConfig,
) -> Result<RewriteEngine, String> {
    let binary = aks_llm::find_llama_server(&llama_dirs(app))
        .ok_or_else(|| "llama-server not found".to_string())?;
    let model = PathBuf::from(&e.source);
    if !model.is_file() {
        return Err(format!("model file not found: {}", model.display()));
    }
    let pid = pidfile();
    if let Some(dir) = pid.as_ref().and_then(|p| p.parent())
        && let Err(err) = std::fs::create_dir_all(dir)
    {
        tracing::warn!("cannot create {}: {err}", dir.display());
    }
    let hint = model.file_name().map(|n| n.to_string_lossy().into_owned());
    let sidecar = rt.sidecar_for(sidecar_config(binary, model, rewrite, pid));
    Ok(RewriteEngine::sidecar(sidecar, hint))
}

fn build_remote(e: &ModelEntry) -> Result<RewriteEngine, String> {
    let api_key = if e.has_api_key {
        let key = secrets::get_api_key(&e.id)?;
        if key.is_none() {
            tracing::warn!(id = %e.id, "API key flagged but not in the keychain; sending none");
        }
        key
    } else {
        None
    };
    let endpoint = LlmEndpoint {
        base_url: e.source.clone(),
        model: e.remote_model.clone(),
        api_key,
        timeout: Duration::from_secs(e.timeout_secs.unwrap_or(DEFAULT_REMOTE_TIMEOUT_SECS)),
    };
    let client = OpenAiLlmClient::new(endpoint).map_err(|err| format!("{err:#}"))?;
    Ok(RewriteEngine::remote(client, e.remote_model.clone()))
}

/// Give the outcome to the pipeline, stop an unneeded server, record the status and
/// prewarm. Called under `build` by the current generation only.
fn hand_over(
    app: &AppHandle,
    state: &AppState,
    entry: Option<&ModelEntry>,
    outcome: Outcome,
    generation: u64,
) {
    let rt = &state.llm;
    // The mode now, not when the build was requested: a switch to Raw meanwhile wins.
    let mode = lock(&state.config).rewrite.mode;
    let error = match outcome {
        Outcome::Engine(engine) => {
            tracing::info!(engine = %engine.name(), "rewrite engine ready");
            // Our own strong ref to the old engine goes here, so only the pipeline (and
            // abandoned rewrite threads) can keep it alive.
            let old = lock(&rt.engine).replace(Arc::clone(&engine));
            *lock(&rt.running_id) = entry.map(|e| e.id.clone());
            // Replace the engine first, so the old (local) one stops being used, then stop
            // the server it may have started.
            state.pipeline.send(Command::SetLlm(Some(engine.clone())));
            if !matches!(engine.backend(), LlmBackend::Sidecar(_)) {
                stop_sidecar_now_and_later(app, rt, generation, old);
            }
            if mode != RewriteMode::Raw {
                engine.prewarm();
            }
            None
        }
        Outcome::NoModel | Outcome::Failed(_) => {
            let old = lock(&rt.engine).take();
            *lock(&rt.running_id) = None;
            state.pipeline.send(Command::SetLlm(None));
            stop_sidecar_now_and_later(app, rt, generation, old);
            match outcome {
                Outcome::Failed(m) => {
                    tracing::warn!("no rewrite engine: {m}");
                    if mode != RewriteMode::Raw && lock(&rt.notices).allow(Instant::now()) {
                        let _ = state
                            .ui
                            .send(UiMsg::Notice(format!("Rewrite model unavailable: {m}")));
                    }
                    Some(m)
                }
                _ => {
                    tracing::info!("no rewrite model set");
                    None
                }
            }
        }
    };
    state.update_status(|s| {
        s.rewrite.model = entry.map(|e| e.name.clone());
        s.rewrite.backend = entry.map(|e| e.backend);
        s.rewrite.error = error;
    });
}

/// Wait until every strong ref behind `weak` is gone, checking every `poll`, for at most
/// `max`. Returns whether it was dropped in time.
pub fn wait_until_dropped<T: ?Sized>(weak: &Weak<T>, poll: Duration, max: Duration) -> bool {
    let deadline = Instant::now() + max;
    loop {
        if weak.strong_count() == 0 {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        std::thread::sleep(poll.min(deadline - now));
    }
}

/// Stop the server now, and again once the replaced engine `old` is gone (if it was local).
///
/// `SetLlm` is queued, and the pipeline applies it only between dictations (it can sit in
/// STT for many seconds first), so the old local engine may still prewarm or rewrite and
/// restart the server after the first stop. The late stop waits (bounded) until nothing
/// holds the old engine any more, then stops the server again unless a newer build (or
/// shutdown) superseded `generation` or the current engine is local again.
fn stop_sidecar_now_and_later(
    app: &AppHandle,
    rt: &LlmRuntime,
    generation: u64,
    old: Option<Arc<RewriteEngine>>,
) {
    rt.stop_sidecar();
    let Some(old) = old.filter(|e| matches!(e.backend(), LlmBackend::Sidecar(_))) else {
        return;
    };
    let weak = Arc::downgrade(&old);
    drop(old);
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-llm-late-stop".into())
        .spawn(move || {
            if !wait_until_dropped(&weak, LATE_STOP_POLL, LATE_STOP_MAX_WAIT) {
                tracing::warn!("old rewrite engine still in use after {LATE_STOP_MAX_WAIT:?}");
            }
            let Some(state) = app.try_state::<AppState>() else {
                return;
            };
            let rt = &state.llm;
            let _build = lock(&rt.build);
            if rt.is_current(generation) && rt.engine_is_remote_or_none() {
                rt.stop_sidecar();
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("cannot schedule the late llama-server stop: {e}");
    }
}

/// Startup: kill a server orphaned by a crashed earlier run, then build the engine.
/// Blocking for up to about a second: call it off the main thread.
pub fn start(app: &AppHandle, cfg: &Config) {
    if let Some(p) = pidfile()
        && let Some(pid) = aks_llm::kill_stale(&p)
    {
        tracing::info!(pid, "stopped a stale llama-server from a previous run");
    }
    apply(app, cfg);
}

/// Switch the rewrite mode (tray and settings command): save it, send the new pipeline
/// options, update the tray checks, stop the server in Raw (prewarm otherwise) and tell the
/// windows.
/// Blocking (saves the config).
pub fn set_mode(app: &AppHandle, mode: RewriteMode) -> Result<(), String> {
    let state = app
        .try_state::<AppState>()
        .ok_or("the app is not ready yet")?;
    let cfg = {
        let _apply = lock(&state.apply_lock);
        let cfg = {
            let mut cfg = lock(&state.config);
            if cfg.rewrite.mode != mode {
                let mut next = cfg.clone();
                next.rewrite.mode = mode;
                if let Some(path) = &state.config_path {
                    next.save(path).map_err(|e| format!("{e:#}"))?;
                }
                *cfg = next;
            }
            cfg.clone()
        };
        state
            .pipeline
            .send(Command::SetOptions(settings::pipeline_options(&cfg)));
        // Under the apply lock (but not the config lock: this waits for the main thread),
        // so racing switches and settings saves leave the checks matching the saved mode.
        state.mode_menu.set(mode);
        cfg
    };
    tracing::info!(?mode, "rewrite mode set");
    if mode == RewriteMode::Raw {
        // Nothing rewrites in Raw: free the model's memory.
        state.llm.stop_sidecar();
    } else {
        if cfg.models.active(ModelRole::Llm).is_none() {
            let _ = state.ui.send(UiMsg::Notice(NO_MODEL_NOTICE.into()));
        }
        state.llm.prewarm();
    }
    let _ = app.emit(CONFIG_CHANGED, &cfg);
    Ok(())
}

/// What the rewrite step can do right now, for the settings window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RewriteState {
    /// Mode is Raw.
    Off,
    /// No LLM entry is active.
    NoModel,
    /// Local server not running (starts on the next dictation).
    Stopped,
    /// Local server loading the model.
    Starting,
    /// Local server serving.
    Ready,
    /// Local server failed to start (see `message`).
    Failed,
    /// A remote endpoint is used.
    Remote,
    /// The engine could not be built (see `message`).
    Error,
}

/// `rewrite_status` command result.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RewriteStatusView {
    pub mode: RewriteMode,
    pub model: Option<String>,
    pub backend: Option<ModelBackend>,
    pub state: RewriteState,
    pub message: Option<String>,
    pub last: Option<RewriteResult>,
}

/// Combine the mode, the built status and the local server's state.
pub fn status_view(
    mode: RewriteMode,
    rs: &RewriteStatus,
    sidecar: Option<SidecarStatus>,
) -> RewriteStatusView {
    let (state, message) = if mode == RewriteMode::Raw {
        (RewriteState::Off, rs.error.clone())
    } else if let Some(e) = &rs.error {
        (RewriteState::Error, Some(e.clone()))
    } else if rs.model.is_none() {
        (RewriteState::NoModel, None)
    } else if rs.backend == Some(ModelBackend::OpenAi) {
        (RewriteState::Remote, None)
    } else {
        match sidecar {
            None | Some(SidecarStatus::Stopped) => (RewriteState::Stopped, None),
            Some(SidecarStatus::Starting) => (RewriteState::Starting, None),
            Some(SidecarStatus::Ready { .. }) => (RewriteState::Ready, None),
            Some(SidecarStatus::Failed { message }) => (RewriteState::Failed, Some(message)),
        }
    };
    RewriteStatusView {
        mode,
        model: rs.model.clone(),
        backend: rs.backend,
        state,
        message,
        last: rs.last.clone(),
    }
}

/// Current [`RewriteStatusView`]. Briefly locks the sidecar: call off the main thread.
pub fn current_view(app: &AppHandle) -> Result<RewriteStatusView, String> {
    let state = app
        .try_state::<AppState>()
        .ok_or("the app is not ready yet")?;
    let mode = lock(&state.config).rewrite.mode;
    let rs = lock(&state.status).rewrite.clone();
    let sidecar = if rs.backend == Some(ModelBackend::LlamaServer) {
        state.llm.sidecar_status()
    } else {
        None
    };
    Ok(status_view(mode, &rs, sidecar))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local() -> RewriteStatus {
        RewriteStatus {
            model: Some("Qwen3-1.7B-Q4_K_M.gguf".into()),
            backend: Some(ModelBackend::LlamaServer),
            error: None,
            last: None,
        }
    }

    #[test]
    fn sidecar_config_from_rewrite_settings() {
        let mut r = RewriteConfig::default();
        let c = sidecar_config("/b".into(), "/m.gguf".into(), &r, Some("/d/p.pid".into()));
        assert_eq!(c.binary, PathBuf::from("/b"));
        assert_eq!(c.model, PathBuf::from("/m.gguf"));
        assert_eq!(c.ctx_size, 4096);
        assert_eq!(c.gpu_layers, None);
        assert_eq!(c.idle_timeout, Some(Duration::from_secs(600)));
        assert_eq!(c.pidfile, Some(PathBuf::from("/d/p.pid")));
        assert!(c.reasoning_off, "thinking stays disabled");
        r.use_gpu = false;
        r.ctx_size = 2048;
        r.keep_loaded_mins = 0;
        let c = sidecar_config("/b".into(), "/m.gguf".into(), &r, None);
        assert_eq!(c.gpu_layers, Some(0));
        assert_eq!(c.ctx_size, 2048);
        assert_eq!(c.idle_timeout, None, "0 = never unload");
        assert_eq!(c.pidfile, None);
        r.keep_loaded_mins = 3;
        let c = sidecar_config("/b".into(), "/m.gguf".into(), &r, None);
        assert_eq!(c.idle_timeout, Some(Duration::from_secs(180)));
    }

    #[test]
    fn status_mapping() {
        let clean = RewriteMode::Clean;
        let ready = SidecarStatus::Ready { port: 8080 };
        assert_eq!(
            status_view(RewriteMode::Raw, &local(), Some(ready.clone())).state,
            RewriteState::Off
        );
        assert_eq!(
            status_view(clean, &RewriteStatus::default(), None).state,
            RewriteState::NoModel
        );
        assert_eq!(
            status_view(clean, &local(), Some(ready)).state,
            RewriteState::Ready
        );
        assert_eq!(
            status_view(clean, &local(), None).state,
            RewriteState::Stopped
        );
        assert_eq!(
            status_view(clean, &local(), Some(SidecarStatus::Starting)).state,
            RewriteState::Starting
        );
        let failed = status_view(
            clean,
            &local(),
            Some(SidecarStatus::Failed {
                message: "crashed".into(),
            }),
        );
        assert_eq!(failed.state, RewriteState::Failed);
        assert_eq!(failed.message.as_deref(), Some("crashed"));
        let mut err = local();
        err.error = Some("llama-server not found".into());
        let v = status_view(clean, &err, None);
        assert_eq!(v.state, RewriteState::Error);
        assert_eq!(v.message.as_deref(), Some("llama-server not found"));
        let remote = RewriteStatus {
            model: Some("gpt".into()),
            backend: Some(ModelBackend::OpenAi),
            ..RewriteStatus::default()
        };
        assert_eq!(
            status_view(RewriteMode::Structured, &remote, None).state,
            RewriteState::Remote
        );
    }

    #[test]
    fn status_view_json_shape() {
        let mut rs = local();
        rs.last = Some(RewriteResult::Fallback {
            llm_ms: 2000,
            reason: Fallback::Timeout,
        });
        let v = status_view(
            RewriteMode::Clean,
            &rs,
            Some(SidecarStatus::Ready { port: 1 }),
        );
        let j = serde_json::to_value(&v).unwrap_or_default();
        assert_eq!(
            j,
            serde_json::json!({
                "mode": "clean",
                "model": "Qwen3-1.7B-Q4_K_M.gguf",
                "backend": "llama_server",
                "state": "ready",
                "message": null,
                "last": {"kind": "fallback", "llm_ms": 2000, "reason": {"kind": "timeout"}}
            })
        );
        let none = status_view(RewriteMode::Raw, &RewriteStatus::default(), None);
        let j = serde_json::to_value(&none).unwrap_or_default();
        assert_eq!(j["state"], "off");
        assert!(j["backend"].is_null() && j["last"].is_null());
    }

    #[test]
    fn notices_only_for_unavailable_or_error_and_rate_limited() {
        let fb = |reason| RewriteResult::Fallback { llm_ms: 1, reason };
        assert!(wants_notice(&fb(Fallback::Unavailable("refused".into()))));
        assert!(!wants_notice(&fb(Fallback::Error("empty".into()))));
        assert!(!wants_notice(&fb(Fallback::Timeout)));
        assert!(!wants_notice(&fb(Fallback::Rejected("len".into()))));
        assert!(!wants_notice(&fb(Fallback::Aborted)));
        assert!(!wants_notice(&RewriteResult::Rewritten { llm_ms: 1 }));
        assert!(!wants_notice(&RewriteResult::NoModel));
        let mut l = NoticeLimiter::default();
        let t0 = Instant::now();
        assert!(l.allow(t0));
        assert!(!l.allow(t0 + Duration::from_secs(1)));
        assert!(!l.allow(t0 + Duration::from_secs(59)));
        assert!(l.allow(t0 + Duration::from_secs(60)));
        assert!(!l.allow(t0 + Duration::from_secs(61)));
    }

    #[test]
    fn wait_until_dropped_sees_the_last_ref_go() {
        let strong = Arc::new(1);
        let weak = Arc::downgrade(&strong);
        let poll = Duration::from_millis(5);
        assert!(!wait_until_dropped(&weak, poll, Duration::from_millis(30)));
        let holder = Arc::clone(&strong);
        drop(strong);
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            drop(holder);
        });
        assert!(wait_until_dropped(&weak, poll, Duration::from_secs(5)));
        let _ = t.join();
        assert!(
            wait_until_dropped(&weak, poll, Duration::ZERO),
            "already gone"
        );
    }

    #[test]
    fn only_the_newest_build_hands_over() {
        let rt = LlmRuntime::default();
        let a = rt.next_generation();
        assert!(rt.is_current(a));
        let b = rt.next_generation();
        assert!(!rt.is_current(a) && rt.is_current(b));
        rt.shutdown();
        assert!(!rt.is_current(b), "shutdown supersedes in-flight builds");
        rt.shutdown(); // idempotent
    }

    #[test]
    fn raw_mode_keeps_the_error_message() {
        let mut err = local();
        err.error = Some("llama-server not found".into());
        let v = status_view(RewriteMode::Raw, &err, None);
        assert_eq!(v.state, RewriteState::Off);
        assert_eq!(v.message.as_deref(), Some("llama-server not found"));
    }

    #[test]
    fn describe_never_has_text() {
        assert_eq!(describe(&RewriteResult::Off), ("off", None, None));
        assert_eq!(
            describe(&RewriteResult::Fallback {
                llm_ms: 7,
                reason: Fallback::Rejected("length_ratio 2.3".into())
            }),
            (
                "fallback",
                Some(7),
                Some("rejected: length_ratio 2.3".into())
            )
        );
    }
}
