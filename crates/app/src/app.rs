//! App state, startup, applying settings, and the UI updater thread.
//!
//! Threads and what they may do:
//! - main thread: Tauri event loop, tray menu, global-shortcut callbacks. Never locks
//!   [`AppState::hotkeys`] (registering shortcuts waits for the main thread).
//! - `aks-pipeline`: the pipeline worker; its events go into the UI channel, nothing else.
//! - `aks-ui`: owns the tray; applies [`UiMsg`]s to [`Status`], updates the tray and sends
//!   the (text-free) `status` event to the settings window.
//! - hook dispatcher / model loader / blocking command workers: send commands or
//!   [`UiMsg`]s.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use aks_audio::{EnergyVad, MicProbe};
use aks_core::HotkeyConfig;
use aks_core::{
    Command, Config, InsertFailure, Pipeline, PipelineEvent, PipelineHandle, PipelineState,
    RewriteMode, Trigger,
};
use aks_platform::permissions::{self, PermissionState, PermissionStatus};
use tauri::{AppHandle, Emitter, Manager};

use crate::downloads::Downloads;
use crate::history::{self, HistoryHandle, HistoryMsg};
use crate::hotkeys::{HotkeyCtx, Hotkeys};
use crate::llm::{self, LlmRuntime};
use crate::mic::{FallbackTracker, LazyMic};
use crate::overlay::{self, Overlay};
use crate::settings::{self, Changes};
use crate::sink::AppSink;
use crate::sound::{self, Cue};
use crate::status::{InsertProblem, LastTranscript, ModelStatus, Status, StatusView};
use crate::tray::{ModeMenu, Tray};
use crate::updater::{self, Updater};
use crate::{model, models, window};

/// How long a notice (errors, "no speech") stays in the status line.
const NOTICE_TTL: Duration = Duration::from_secs(6);
/// How often the UI thread re-checks a sticky insert problem.
const RECHECK_EVERY: Duration = Duration::from_secs(2);
/// Minimum time between automatic attempts to start the key hook.
const HOOK_RETRY_EVERY: Duration = Duration::from_secs(5);
/// Longest wait for the pipeline to stop when quitting.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(2);

/// Messages for the UI updater thread.
pub enum UiMsg {
    /// An event from the pipeline worker.
    Pipeline(PipelineEvent),
    /// Show a short-lived notice.
    Notice(String),
    /// Clear notice `id` if it is still the one shown.
    ExpireNotice(u64),
    /// Show a sticky insert problem until it clears.
    InsertProblem(InsertProblem),
    /// The microphone failed (`Some`) or recovered (`None`).
    MicError(Option<String>),
    /// Status changed elsewhere; re-render.
    Refresh,
    /// A fresh input device list from the `aks-devices` thread.
    Devices(Vec<String>),
    /// Rebuild the tray's Recent and Microphone submenus (a click may have toggled a check).
    RebuildMenus,
    /// Show (`Some(label)`) or hide (`None`) the tray's "Update App" item.
    UpdateMenu(Option<String>),
}

/// Sender side of the UI channel (cheap to clone, usable from any thread).
pub type UiSender = Sender<UiMsg>;

/// Lock a mutex, recovering the data if a panicking thread poisoned it.
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The engine last handed to the pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Running {
    /// Generation of the request that produced it.
    pub generation: u64,
    /// Registry id (`"dev-default"` for the dev default).
    pub id: String,
    /// Display name of the entry.
    pub name: String,
}

/// Model load bookkeeping: the latest request, the one last handed to the pipeline, and
/// what the pipeline runs.
///
/// Every `SetEngine` handoff yields exactly one `ModelLoaded`, in order, so `pending`
/// pairs each event with the generation it belongs to; an event for anything other than
/// the current `running` engine (e.g. a deferred swap that was followed by an unload) is
/// stale and ignored.
#[derive(Debug, Default)]
pub struct ModelGen {
    pub requested: u64,
    pub handed: u64,
    /// Set at handoff (before the pipeline confirms); `None` after an unload.
    pub running: Option<Running>,
    /// Load time of `running`, once the pipeline confirmed it.
    pub load_ms: Option<u64>,
    /// Generations handed over whose `ModelLoaded` has not arrived yet.
    pending: VecDeque<u64>,
}

impl ModelGen {
    /// Start a new request; returns its generation.
    pub fn request(&mut self) -> u64 {
        self.requested += 1;
        self.requested
    }

    /// Record a handoff of `generation`'s engine to the pipeline.
    pub fn hand_over(&mut self, generation: u64, id: &str, name: &str) {
        self.handed = generation;
        self.running = Some(Running {
            generation,
            id: id.to_string(),
            name: name.to_string(),
        });
        self.load_ms = None;
        self.pending.push_back(generation);
    }

    /// Record an unload request (nothing runs once the pipeline applies it).
    pub fn unload(&mut self) {
        let generation = self.request();
        self.handed = generation;
        self.running = None;
        self.load_ms = None;
    }

    /// The pipeline confirmed a handoff. Returns `(name, load_ms)` to show as Ready, or
    /// `None` when the event is stale or a newer load is in flight.
    pub fn on_loaded(&mut self, load_ms: u64) -> Option<(String, u64)> {
        let generation = self.pending.pop_front()?;
        let running = self
            .running
            .as_ref()
            .filter(|r| r.generation == generation)?;
        let name = running.name.clone();
        self.load_ms = Some(load_ms);
        (self.handed == self.requested).then_some((name, load_ms))
    }
}

/// Shared app state (`app.state::<AppState>()`).
pub struct AppState {
    /// The config as saved on disk (the dev-default model is not in here).
    pub config: Mutex<Config>,
    /// Where the config is saved; `None` when the OS has no config directory.
    pub config_path: Option<PathBuf>,
    /// Default model found next to the working directory (dev builds). Used in memory only,
    /// while no STT entry is active.
    pub dev_model: Option<PathBuf>,
    /// Default-model download jobs.
    pub downloads: Downloads,
    /// Held across diff + save + apply so concurrent saves apply in order.
    pub apply_lock: Mutex<()>,
    pub pipeline: PipelineHandle,
    pub status: Mutex<Status>,
    /// Last transcript (inserted or not), for the tray's "Copy last transcript". Never sent
    /// to the windows.
    pub last_text: Mutex<Option<String>>,
    pub hotkeys: Mutex<Hotkeys>,
    pub hotkey_ctx: Arc<HotkeyCtx>,
    pub model_gen: Mutex<ModelGen>,
    /// The LLM rewrite engine and its `llama-server`.
    pub llm: LlmRuntime,
    /// The tray's rewrite-mode check items.
    pub mode_menu: ModeMenu,
    /// Dictation history (writes go through its worker thread).
    pub history: HistoryHandle,
    /// Input level and device of the microphone; shared by every rebuilt mic.
    pub mic_probe: MicProbe,
    /// The recording pill.
    pub overlay: Overlay,
    /// Update checks and installs, shared by the tray and Settings.
    pub updater: Updater,
    /// Set once [`shutdown`] has started.
    shutting_down: AtomicBool,
    last_hook_retry: Mutex<Option<Instant>>,
    /// Last seen microphone permission, to rebuild the mic when it becomes granted.
    mic_perm: Mutex<Option<PermissionState>>,
    pub ui: UiSender,
}

impl AppState {
    /// Mutate the status and re-render.
    pub fn update_status(&self, f: impl FnOnce(&mut Status)) {
        f(&mut lock(&self.status));
        let _ = self.ui.send(UiMsg::Refresh);
    }

    pub fn set_model(&self, m: ModelStatus) {
        self.update_status(|s| s.model = m);
    }

    pub fn view(&self) -> StatusView {
        lock(&self.status).view()
    }

    /// Whether a usable speech model is configured: an active entry (or the dev default)
    /// whose file still exists (endpoints always count).
    pub fn has_speech_model(&self) -> bool {
        settings::effective_stt(&lock(&self.config), self.dev_model.as_deref())
            .is_some_and(|e| crate::models::entry_exists(&e))
    }

    /// Whether the configured trigger is a single modifier (which needs the key hook).
    pub fn trigger_is_modifier(&self) -> bool {
        matches!(
            Trigger::parse(&lock(&self.config).hotkey.trigger),
            Ok(Trigger::Modifier(_))
        )
    }

    /// Apply a hotkey config: prepare under the lock, start the hook outside it, then
    /// register the combo. Returns the problem to show, if the hotkey cannot work.
    pub fn apply_hotkeys(&self, cfg: &HotkeyConfig) -> Result<(), String> {
        let (combo, request) = {
            let mut hk = lock(&self.hotkeys);
            (hk.prepare(cfg), hk.hook_request())
        };
        let hook = match request {
            Some(req) => req.start().map(|h| {
                let extra = lock(&self.hotkeys).install_hook(h);
                drop(extra);
            }),
            None => Ok(()),
        };
        match combo? {
            Some(shortcut) => {
                lock(&self.hotkeys).register_combo(shortcut)?;
                if let Err(e) = hook {
                    tracing::info!("key hook unavailable ({e}); Escape uses the fallback");
                }
                Ok(())
            }
            None => hook,
        }
    }

    /// Re-evaluate OS conditions: sticky insert problems, microphone permission (rebuilding
    /// the mic once it is granted) and the key hook (retried, throttled, once Input
    /// Monitoring allows it). Called by the UI thread every couple of seconds and by the
    /// onboarding poll. Returns whether the status changed.
    pub fn periodic_checks(&self) -> bool {
        let perms = permissions::status();
        let mut changed = recheck_problem(self);
        changed |= self.check_mic_permission(perms.microphone);
        let hook_down = !lock(&self.hotkeys).hook_running();
        if hook_down
            && matches!(
                perms.input_monitoring,
                PermissionState::Granted | PermissionState::NotApplicable
            )
        {
            self.retry_hook();
        }
        changed
    }

    /// Track the microphone permission. A stream opened before access was granted delivers
    /// silence, so on a change to Granted the mic is rebuilt and swapped in.
    fn check_mic_permission(&self, now: PermissionState) -> bool {
        let before = lock(&self.mic_perm).replace(now);
        if before == Some(now) {
            return false;
        }
        tracing::info!(?before, ?now, "microphone permission changed");
        if now == PermissionState::Granted && before.is_some() {
            let cfg = lock(&self.config).clone();
            let (mic, err) =
                LazyMic::new(settings::mic_config(&cfg, &self.mic_probe), self.ui.clone());
            self.pipeline.send(Command::ReplaceAudio(Box::new(mic)));
            lock(&self.status).mic_error = err;
        }
        lock(&self.status).mic_denied = now == PermissionState::Denied;
        true
    }

    /// Start the key hook if it is not running (e.g. after Input Monitoring was granted).
    /// Throttled; the hook is started outside the hotkeys lock.
    pub fn retry_hook(&self) {
        {
            let mut last = lock(&self.last_hook_retry);
            if last.is_some_and(|t| t.elapsed() < HOOK_RETRY_EVERY) {
                return;
            }
            *last = Some(Instant::now());
        }
        let (request, needs) = {
            let hk = lock(&self.hotkeys);
            (hk.hook_request(), hk.needs_hook())
        };
        let Some(request) = request else { return };
        let result = request.start().map(|h| {
            let extra = lock(&self.hotkeys).install_hook(h);
            drop(extra);
        });
        if needs {
            self.update_status(|s| s.hotkey_error = result.err());
        }
    }
}

fn missing(p: PermissionState) -> bool {
    matches!(p, PermissionState::Denied | PermissionState::NotDetermined)
}

/// Whether to open onboarding automatically: a required permission is missing.
/// Input Monitoring is required only when the trigger is a single modifier (combos work
/// without it; it then only adds Escape-to-cancel).
///
/// Until the user has pressed Done once (`onboarding_done`), a missing Input Monitoring also
/// opens it even for a combo trigger, so first-time users see the optional permission;
/// after Done, only required permissions do. Likewise, before Done, having no speech model
/// (no active entry and no dev default) opens it so the user can pick or download one.
pub fn needs_onboarding(
    perms: &PermissionStatus,
    trigger_is_modifier: bool,
    onboarding_done: bool,
    has_speech_model: bool,
) -> bool {
    missing(perms.microphone)
        || missing(perms.accessibility)
        || ((trigger_is_modifier || !onboarding_done) && missing(perms.input_monitoring))
        || (!onboarding_done && !has_speech_model)
}

/// Config file location: `$AKS_CONFIG` if set (tests, smoke runs), else the OS default.
fn config_path() -> Option<PathBuf> {
    std::env::var_os("AKS_CONFIG")
        .map(PathBuf::from)
        .or_else(Config::default_path)
}

/// Tauri `setup`: load config, build the pipeline, tray and hotkeys, start the model load.
pub fn setup(app: &mut tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "macos")]
    app.set_activation_policy(tauri::ActivationPolicy::Accessory);
    let handle = app.handle().clone();

    let config_path = config_path();
    let (config, warning, migrated) = match &config_path {
        Some(p) => Config::load_or_default_migrated(p),
        None => (
            Config::default(),
            Some("no config directory; settings cannot be saved".to_string()),
            false,
        ),
    };
    tracing::info!(path = ?config_path, "config loaded");
    if migrated && let Some(p) = &config_path {
        match config.save(p) {
            Ok(()) => tracing::info!("config migrated to the model registry and saved"),
            Err(e) => tracing::warn!("config migrated but not saved: {e:#}"),
        }
    }
    // Looked up even when an entry is active, so removing it can fall back to this.
    let dev_model = model::find_default_model();
    let effective = settings::effective_stt(&config, dev_model.as_deref());
    if let Some(e) = &effective
        && e.id == settings::DEV_DEFAULT_ID
    {
        tracing::info!(path = %e.source, "no model selected; using the dev default");
    }
    let use_gpu = config.stt.use_gpu;

    let (history, history_rx) = HistoryHandle::new();
    let (ui_tx, ui_rx) = mpsc::channel();
    if let Some(w) = warning {
        tracing::warn!("{w}");
        let _ = ui_tx.send(UiMsg::Notice(w));
    }
    let mic_probe = MicProbe::new();
    let (mic, mic_error) = LazyMic::new(settings::mic_config(&config, &mic_probe), ui_tx.clone());
    let events = ui_tx.clone();
    let pipeline = Pipeline::spawn(
        Box::new(mic),
        Box::new(EnergyVad::new(settings::vad_config(&config))),
        Box::new(AppSink::new(settings::insert_options(&config))),
        settings::pipeline_options(&config),
        move |ev| {
            let _ = events.send(UiMsg::Pipeline(ev));
        },
    );
    pipeline.send(Command::SetAppProbe(Some(Arc::new(
        aks_platform::frontmost_app,
    ))));
    tracing::info!("pipeline started");
    let hotkey_ctx = HotkeyCtx::new(pipeline.clone(), config.hotkey.mode, ui_tx.clone());
    let (tray, mode_menu) = Tray::build(&handle, config.rewrite.mode)?;
    let llm_config = config.clone();

    let hotkey_cfg = config.hotkey.clone();
    let is_modifier = matches!(
        Trigger::parse(&hotkey_cfg.trigger),
        Ok(Trigger::Modifier(_))
    );
    let perms = permissions::status();
    let show_onboarding = needs_onboarding(
        &perms,
        is_modifier,
        config.ui.onboarding_done,
        effective.is_some(),
    );
    app.manage(AppState {
        config: Mutex::new(config),
        config_path,
        dev_model,
        downloads: Downloads::default(),
        apply_lock: Mutex::new(()),
        pipeline,
        status: Mutex::new(Status {
            mic_error,
            mic_denied: perms.microphone == PermissionState::Denied,
            ..Status::default()
        }),
        last_text: Mutex::new(None),
        hotkeys: Mutex::new(Hotkeys::new(handle.clone(), Arc::clone(&hotkey_ctx))),
        hotkey_ctx,
        model_gen: Mutex::new(ModelGen::default()),
        llm: LlmRuntime::default(),
        mode_menu,
        history,
        mic_probe,
        overlay: Overlay::default(),
        updater: Updater::new(updater::initial_state(&handle)),
        shutting_down: AtomicBool::new(false),
        last_hook_retry: Mutex::new(None),
        mic_perm: Mutex::new(Some(perms.microphone)),
        ui: ui_tx.clone(),
    });

    // Created hidden now (on the main thread), so showing it at hotkey-down is instant.
    overlay::create_at_startup(&handle, &handle.state::<AppState>());

    history::spawn_worker(&handle, history_rx);
    // Retention may have shrunk since the last run.
    handle.state::<AppState>().history.send(HistoryMsg::Prune);

    let ui_handle = handle.clone();
    std::thread::Builder::new()
        .name("aks-ui".into())
        .spawn(move || run_ui_updater(&ui_handle, &ui_rx, &tray, &ui_tx))?;

    // The model takes longest: start it first (it only spawns a loader thread).
    model::load_in_background(&handle, effective, use_gpu);
    // Kill a server orphaned by a crash (waits up to ~1 s), then build the rewrite engine.
    let llm_handle = handle.clone();
    if let Err(e) = std::thread::Builder::new()
        .name("aks-llm-start".into())
        .spawn(move || llm::start(&llm_handle, &llm_config))
    {
        tracing::warn!("cannot start the rewrite engine: {e}; dictation pastes unrewritten text");
    }
    updater::spawn_auto_check(&handle);
    // Migrated entries lack size/details; fill them in without blocking startup.
    models::redetect_in_background(&handle);

    // Registering shortcuts waits for the main thread, so do it once the event loop runs.
    let start_handle = handle.clone();
    std::thread::Builder::new()
        .name("aks-startup".into())
        .spawn(move || {
            let Some(state) = start_handle.try_state::<AppState>() else {
                return;
            };
            let result = state.apply_hotkeys(&hotkey_cfg);
            if let Err(e) = &result {
                tracing::warn!("hotkey: {e}");
            }
            state.update_status(|s| s.hotkey_error = result.err());
        })?;

    if show_onboarding {
        window::open_onboarding_async(&handle);
    }
    Ok(())
}

/// Validate, persist and apply settings from the settings window. Blocking: run it off the
/// main thread. Only the fields the window owns are taken from `incoming`. Returns
/// non-fatal warnings for the UI.
pub fn apply_config(app: &AppHandle, incoming: &Config) -> Result<Vec<String>, String> {
    commit_config(app, |cfg| settings::merge_owned(cfg, incoming)).map(|(_, warnings)| warnings)
}

/// Mutate the config through the same validate / atomic save / apply path as the settings
/// window, then tell every window (`config-changed`). Blocking: run it off the main thread.
/// Returns non-fatal warnings.
pub fn update_config(app: &AppHandle, f: impl FnOnce(&mut Config)) -> Result<Vec<String>, String> {
    let (next, warnings) = commit_config(app, |cfg| {
        let mut next = cfg.clone();
        f(&mut next);
        next
    })?;
    let _ = app.emit(llm::CONFIG_CHANGED, &next);
    Ok(warnings)
}

/// Under `apply_lock`: build the next config from the current one, validate, save
/// atomically, swap it in and apply what changed. Returns the new config and warnings.
fn commit_config(
    app: &AppHandle,
    make: impl FnOnce(&Config) -> Config,
) -> Result<(Config, Vec<String>), String> {
    let state = app.state::<AppState>();
    let _apply = lock(&state.apply_lock);
    let path = state
        .config_path
        .clone()
        .ok_or("no config directory on this system; cannot save")?;
    let (next, changes) = {
        let mut cfg = lock(&state.config);
        let next = make(&cfg);
        settings::validate(&next)?;
        // Compares the effective speech models (including the dev default).
        let changes = settings::diff(&cfg, &next, state.dev_model.as_deref());
        next.save(&path).map_err(|e| format!("{e:#}"))?;
        *cfg = next.clone();
        (next, changes)
    };
    tracing::info!(?changes, "settings saved");
    let warnings = apply_changes(app, &state, &next, changes);
    Ok((next, warnings))
}

fn apply_changes(app: &AppHandle, state: &AppState, cfg: &Config, ch: Changes) -> Vec<String> {
    let mut warnings = Vec::new();
    if ch.options {
        state
            .pipeline
            .send(Command::SetOptions(settings::pipeline_options(cfg)));
    }
    if ch.history {
        state.history.send(HistoryMsg::Prune);
    }
    if ch.overlay {
        overlay::on_config(app, state, cfg);
    }
    if ch.vad {
        let vad = EnergyVad::new(settings::vad_config(cfg));
        state.pipeline.send(Command::ReplaceVad(Box::new(vad)));
    }
    if ch.sink {
        let sink = AppSink::new(settings::insert_options(cfg));
        state.pipeline.send(Command::ReplaceSink(Box::new(sink)));
    }
    if ch.audio {
        let (mic, err) = LazyMic::new(
            settings::mic_config(cfg, &state.mic_probe),
            state.ui.clone(),
        );
        state.pipeline.send(Command::ReplaceAudio(Box::new(mic)));
        if let Some(e) = &err {
            warnings.push(format!("Microphone: {e}"));
        }
        state.update_status(|s| s.mic_error = err);
    }
    if ch.hotkey {
        // A dictation started with the old hotkey could not be finished with the new one.
        if state.pipeline.state() != PipelineState::Idle {
            state.pipeline.cancel();
        }
        let result = state.apply_hotkeys(&cfg.hotkey);
        if let Err(e) = &result {
            warnings.push(format!("Hotkey: {e}"));
        }
        state.update_status(|s| s.hotkey_error = result.err());
    }
    if ch.model {
        let eff = settings::effective_stt(cfg, state.dev_model.as_deref());
        model::load_in_background(app, eff, cfg.stt.use_gpu);
    }
    if ch.llm {
        // Prewarms after the rebuild when the mode is not Raw.
        llm::apply(app, cfg);
    } else if ch.mode && cfg.rewrite.mode != RewriteMode::Raw {
        state.llm.prewarm();
    }
    if ch.mode {
        state.mode_menu.set(cfg.rewrite.mode);
        if cfg.rewrite.mode == RewriteMode::Raw {
            // Nothing rewrites in Raw: free the model's memory.
            state.llm.stop_sidecar();
        }
        // Same event as a tray switch, so every window sees the saved mode.
        let _ = app.emit(llm::CONFIG_CHANGED, cfg);
    }
    warnings
}

/// Mark onboarding as done and save (mutated and saved under the config lock).
pub fn finish_onboarding(app: &AppHandle) -> Result<(), String> {
    let state = app.state::<AppState>();
    {
        let mut cfg = lock(&state.config);
        if !cfg.ui.onboarding_done {
            let mut next = cfg.clone();
            next.ui.onboarding_done = true;
            if let Some(path) = &state.config_path {
                next.save(path).map_err(|e| format!("{e:#}"))?;
            }
            *cfg = next;
        }
    }
    state.retry_hook();
    Ok(())
}

/// Stop the pipeline (bounded wait), then the rewrite runtime and its `llama-server`.
/// Idempotent: the tray's Quit and `RunEvent::Exit` both call it. Blocks for a few seconds
/// at most.
pub fn shutdown(app: &AppHandle) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    if state.shutting_down.swap(true, Ordering::SeqCst) {
        return;
    }
    let pipeline = state.pipeline.clone();
    let (tx, rx) = mpsc::channel();
    let _ = std::thread::Builder::new()
        .name("aks-shutdown".into())
        .spawn(move || {
            pipeline.shutdown();
            let _ = tx.send(());
        });
    if rx.recv_timeout(SHUTDOWN_WAIT).is_err() {
        tracing::warn!("pipeline did not stop within {SHUTDOWN_WAIT:?}; exiting");
    }
    // No dictation can prewarm or rewrite any more: now the server can stay stopped.
    state.llm.shutdown();
}

/// Whether [`shutdown`] has started (the app can no longer dictate).
pub fn is_shutting_down(app: &AppHandle) -> bool {
    app.try_state::<AppState>()
        .is_some_and(|s| s.shutting_down.load(Ordering::SeqCst))
}

/// Quit from the tray: shut down off the main thread with bounded waits, then exit.
pub fn quit(app: &AppHandle) {
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-quit".into())
        .spawn(move || {
            shutdown(&app);
            app.exit(0);
        });
    if spawned.is_err() {
        // Could not start the helper thread; exit without waiting.
        std::process::exit(0);
    }
}

/// Whether a sticky insert problem has gone away.
fn problem_cleared(p: InsertProblem) -> bool {
    match p {
        InsertProblem::SecureInput => !permissions::secure_input_enabled(),
        InsertProblem::NoAccessibility => {
            permissions::status().accessibility == PermissionState::Granted
        }
    }
}

/// Clear the sticky insert problem if its condition is gone. Returns whether it changed.
fn recheck_problem(state: &AppState) -> bool {
    let current = lock(&state.status).insert_problem;
    let Some(p) = current else { return false };
    if !problem_cleared(p) {
        return false;
    }
    let mut s = lock(&state.status);
    if s.insert_problem == Some(p) {
        s.insert_problem = None;
        return true;
    }
    false
}

/// The UI updater loop: apply messages to the status, then render tray and settings footer.
fn run_ui_updater(app: &AppHandle, rx: &Receiver<UiMsg>, tray: &Tray, tx: &UiSender) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    let mut notice_seq = 0u64;
    let mut menus = MenuSync::default();
    spawn_device_lister(app, tx);
    let mut last_check = Instant::now();
    loop {
        let received = match rx.recv_timeout(RECHECK_EVERY) {
            Ok(m) => Some(m),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        // Periodic checks run every RECHECK_EVERY even while messages keep arriving.
        let mut changed = false;
        if last_check.elapsed() >= RECHECK_EVERY {
            last_check = Instant::now();
            changed = state.periodic_checks();
        }
        let msg = match received {
            Some(m) => m,
            None if changed => UiMsg::Refresh,
            None => {
                sync_menus(app, &state, tray, &mut menus);
                continue;
            }
        };
        match msg {
            UiMsg::Pipeline(ev) => on_pipeline_event(app, &state, ev),
            UiMsg::Notice(text) => {
                notice_seq += 1;
                let id = notice_seq;
                tracing::info!(notice = %text);
                lock(&state.status).notice = Some((id, text));
                let tx = tx.clone();
                let _ = std::thread::Builder::new()
                    .name("aks-notice".into())
                    .spawn(move || {
                        std::thread::sleep(NOTICE_TTL);
                        let _ = tx.send(UiMsg::ExpireNotice(id));
                    });
            }
            UiMsg::ExpireNotice(id) => {
                let mut s = lock(&state.status);
                if s.notice.as_ref().is_some_and(|(n, _)| *n == id) {
                    s.notice = None;
                }
            }
            UiMsg::InsertProblem(p) => {
                tracing::info!(problem = ?p, "insertion blocked");
                lock(&state.status).insert_problem = Some(p);
            }
            UiMsg::MicError(e) => lock(&state.status).mic_error = e,
            UiMsg::Refresh => {}
            UiMsg::Devices(d) => menus.devices = d,
            UiMsg::RebuildMenus => tray.invalidate_menus(),
            UiMsg::UpdateMenu(label) => tray.set_update_item(label.as_deref()),
        }
        sync_menus(app, &state, tray, &mut menus);
        let (view, glyph) = {
            let s = lock(&state.status);
            (s.view(), s.glyph())
        };
        let has_text = lock(&state.last_text).is_some();
        tray.update(&view.line, glyph, has_text);
        // Only the settings window shows live status; the view carries no transcript text.
        let _ = app.emit_to(window::SETTINGS, "status", &view);
    }
}

/// How often the input device list is re-read while idle.
const DEVICE_REFRESH_EVERY: Duration = Duration::from_secs(10);
/// Entries in the tray's Recent submenu.
const RECENT_COUNT: usize = 5;

/// UI-thread state for the tray's Recent and Microphone submenus and fallback notices.
#[derive(Default)]
struct MenuSync {
    devices: Vec<String>,
    fallback: FallbackTracker,
}

/// Re-list input devices every [`DEVICE_REFRESH_EVERY`] while the pipeline is idle, on a
/// dedicated thread: CoreAudio enumeration can block for a while (Bluetooth headsets) and
/// must not delay the overlay or tray. One thread, so at most one listing is ever in flight;
/// results go to the UI thread as [`UiMsg::Devices`].
fn spawn_device_lister(app: &AppHandle, tx: &UiSender) {
    let app = app.clone();
    let tx = tx.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-devices".into())
        .spawn(move || {
            loop {
                let idle = app
                    .try_state::<AppState>()
                    .is_some_and(|s| lock(&s.status).pipeline == PipelineState::Idle);
                if idle {
                    match aks_audio::list_input_devices() {
                        Ok(d) => {
                            if tx.send(UiMsg::Devices(d)).is_err() {
                                return;
                            }
                        }
                        Err(e) => tracing::debug!("listing input devices failed: {e:#}"),
                    }
                }
                std::thread::sleep(DEVICE_REFRESH_EVERY);
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("cannot start the device listing thread: {e}");
    }
}

/// Keep the submenus and microphone notices current. Cheap when nothing changed: a
/// submenu is rebuilt (on the main thread) only when its content differs.
fn sync_menus(app: &AppHandle, state: &AppState, tray: &Tray, menus: &mut MenuSync) {
    let recent = state
        .history
        .with(|h| {
            h.entries()
                .iter()
                .take(RECENT_COUNT)
                .map(|e| (e.id.clone(), crate::tray::recent_label(&e.text)))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    tray.sync_recent(app, recent);

    let configured = lock(&state.config).audio.device.clone();
    tray.sync_mics(
        app,
        crate::mic::device_rows(&menus.devices, configured.as_deref()),
    );
    if let Some(notice) = menus
        .fallback
        .observe(state.mic_probe.device().as_ref(), configured.as_deref())
    {
        let _ = state.ui.send(UiMsg::Notice(notice));
    }
}

fn is_busy(s: &PipelineState) -> bool {
    matches!(
        s,
        PipelineState::Recording
            | PipelineState::Transcribing
            | PipelineState::Rewriting
            | PipelineState::Inserting
    )
}

/// Apply one pipeline event to the status; play cues; manage the Escape fallback.
fn on_pipeline_event(app: &AppHandle, state: &AppState, ev: PipelineEvent) {
    let (cues, volume, history_on) = {
        let cfg = lock(&state.config);
        (cfg.ui.sound_cues, cfg.ui.sound_volume, cfg.history.enabled)
    };
    if history_on && let Some((entry, speech)) = history::entry_from_event(&ev, history::now_ms()) {
        state.history.send(HistoryMsg::Record(entry, speech));
    }
    overlay::on_event(app, state, &ev);
    match ev {
        PipelineEvent::State(new) => {
            let prev = std::mem::replace(&mut lock(&state.status).pipeline, new.clone());
            match &new {
                PipelineState::Recording => {
                    lock(&state.status).notice = None;
                    // A recording got past the secure-input check: re-evaluate the problem.
                    recheck_problem(state);
                    if cues {
                        sound::play(app, Cue::Start, volume);
                    }
                }
                PipelineState::Transcribing if cues && prev == PipelineState::Recording => {
                    sound::play(app, Cue::Stop, volume)
                }
                PipelineState::Error(m) => {
                    tracing::warn!("pipeline error: {m}");
                    let _ = state.ui.send(UiMsg::Notice(m.clone()));
                }
                _ => {}
            }
            if is_busy(&new) != is_busy(&prev) {
                lock(&state.hotkeys).set_escape_fallback(is_busy(&new));
            }
        }
        PipelineEvent::Started { app, mode } => {
            // The overlay handled it above; the app id is not logged beyond debug.
            tracing::debug!(?app, ?mode, "recording started");
        }
        PipelineEvent::Transcript {
            text,
            audio_ms,
            stt_ms,
            total_ms,
            rewrite,
            ..
        } => {
            let chars = text.chars().count();
            let (kind, llm_ms, reason) = llm::describe(&rewrite);
            tracing::info!(chars, audio_ms, stt_ms, total_ms, rewrite = kind, llm_ms = ?llm_ms, reason = ?reason, "inserted");
            *lock(&state.last_text) = Some(text);
            if state.llm.allow_notice(&rewrite, Instant::now()) {
                let _ = state.ui.send(UiMsg::Notice(llm::UNAVAILABLE_NOTICE.into()));
            }
            let mut s = lock(&state.status);
            s.rewrite.last = Some(rewrite);
            s.last = Some(LastTranscript {
                chars,
                audio_ms,
                stt_ms,
                total_ms,
            });
            // Insertion worked, so whatever blocked it before is gone.
            s.insert_problem = None;
        }
        PipelineEvent::InsertFailed { reason, text, .. } => {
            tracing::warn!(%reason, chars = text.chars().count(), "insertion failed");
            *lock(&state.last_text) = Some(text);
            match reason {
                InsertFailure::SecureInput => {
                    lock(&state.status).insert_problem = Some(InsertProblem::SecureInput);
                }
                InsertFailure::NoAccessibility => {
                    lock(&state.status).insert_problem = Some(InsertProblem::NoAccessibility);
                }
                InsertFailure::Other(m) => {
                    let _ = state.ui.send(UiMsg::Notice(format!(
                        "Could not insert text ({m}) — use Copy last transcript"
                    )));
                }
            }
        }
        PipelineEvent::ModelNotReady => {
            // Nothing was recorded (and no start cue played: there was no Recording state).
            let text = match lock(&state.status).model {
                ModelStatus::Loading { .. } => "Model loading…",
                _ => "No model — open Settings",
            };
            let _ = state.ui.send(UiMsg::Notice(text.into()));
        }
        PipelineEvent::NoSpeech => {
            let _ = state.ui.send(UiMsg::Notice("No speech detected".into()));
        }
        PipelineEvent::TooShort => tracing::debug!("recording too short; ignored"),
        PipelineEvent::ModelLoaded { name, load_ms } => {
            let ready = lock(&state.model_gen).on_loaded(load_ms);
            match ready {
                Some((display, load_ms)) => {
                    tracing::info!(engine = %name, load_ms, "model ready");
                    lock(&state.status).model = ModelStatus::Ready {
                        name: display,
                        load_ms,
                    };
                }
                None => tracing::info!(engine = %name, "stale or superseded model handoff"),
            }
        }
        PipelineEvent::ModelError { message } => {
            tracing::error!("model error: {message}");
            lock(&state.status).model = ModelStatus::Failed { message };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perms(m: PermissionState, a: PermissionState, i: PermissionState) -> PermissionStatus {
        PermissionStatus {
            microphone: m,
            accessibility: a,
            input_monitoring: i,
        }
    }

    #[test]
    fn model_gen_ignores_stale_handoffs() {
        let mut g = ModelGen::default();
        let a = g.request();
        g.hand_over(a, "a", "A");
        assert_eq!(g.on_loaded(5), Some(("A".into(), 5)));
        assert_eq!(g.running.as_ref().map(|r| r.id.as_str()), Some("a"));
        // A newer request in flight: the confirmation is recorded but not shown.
        let b = g.request();
        g.hand_over(b, "b", "B");
        let c = g.request();
        assert_eq!(g.on_loaded(7), None);
        assert_eq!(g.load_ms, Some(7));
        assert_ne!(g.handed, g.requested);
        // c fails: handed catches up; B keeps running.
        g.handed = c;
        assert_eq!(g.running.as_ref().map(|r| r.generation), Some(b));
        // Handoff followed by an unload before the pipeline confirmed: stale.
        let d = g.request();
        g.hand_over(d, "d", "D");
        g.unload();
        assert_eq!(g.on_loaded(9), None);
        assert!(g.running.is_none() && g.load_ms.is_none());
        // No pending handoff at all (e.g. a LoadModel from elsewhere): ignored.
        assert_eq!(g.on_loaded(1), None);
    }

    #[test]
    fn onboarding_rules() {
        use PermissionState::*;
        for done in [false, true] {
            assert!(!needs_onboarding(
                &perms(Granted, Granted, Granted),
                true,
                done,
                true
            ));
            assert!(!needs_onboarding(
                &perms(Granted, NotApplicable, NotApplicable),
                true,
                done,
                true
            ));
            assert!(needs_onboarding(
                &perms(Granted, Denied, Granted),
                false,
                done,
                true
            ));
            assert!(needs_onboarding(
                &perms(NotDetermined, Granted, Granted),
                false,
                done,
                true
            ));
            // Required for a modifier trigger, before or after Done.
            assert!(needs_onboarding(
                &perms(Granted, Granted, Denied),
                true,
                done,
                true
            ));
        }
        // Optional for a combo: shown until Done, then no longer opened automatically.
        assert!(needs_onboarding(
            &perms(Granted, Granted, Denied),
            false,
            false,
            true
        ));
        assert!(!needs_onboarding(
            &perms(Granted, Granted, Denied),
            false,
            true,
            true
        ));
        // No speech model: shown until Done.
        let ok = perms(Granted, Granted, Granted);
        assert!(needs_onboarding(&ok, false, false, false));
        assert!(!needs_onboarding(&ok, false, true, false));
        assert!(!needs_onboarding(&ok, false, false, true));
    }
}
