//! App state, startup, applying settings, and the UI updater thread.
//!
//! Threads and what they may do:
//! - main thread: Tauri event loop, tray menu, global-shortcut callbacks. Never locks
//!   [`AppState::hotkeys`] (registering shortcuts waits for the main thread).
//! - `aks-pipeline`: the pipeline worker; its events go into the UI channel, nothing else.
//! - `aks-ui`: owns the tray; applies [`UiMsg`]s to [`Status`], updates the tray and emits
//!   `pipeline` / `status` events to the windows.
//! - hook dispatcher / model loader / async commands: send commands or [`UiMsg`]s.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use aks_audio::EnergyVad;
use aks_core::{Command, Config, Pipeline, PipelineEvent, PipelineHandle, PipelineState};
use aks_platform::Inserter;
use aks_platform::permissions::{self, PermissionState, PermissionStatus};
use tauri::{AppHandle, Emitter, Manager};

use crate::hotkeys::{HotkeyCtx, Hotkeys};
use crate::mic::LazyMic;
use crate::settings::{self, Changes};
use crate::sound::{self, Cue};
use crate::status::{LastTranscript, ModelStatus, Status, StatusView};
use crate::tray::Tray;
use crate::{model, window};

/// How long a notice (secure input, errors, "no speech") stays in the status line.
const NOTICE_TTL: Duration = Duration::from_secs(6);

/// Messages for the UI updater thread.
pub enum UiMsg {
    /// An event from the pipeline worker.
    Pipeline(PipelineEvent),
    /// Show a short-lived notice.
    Notice(String),
    /// Clear notice `id` if it is still the one shown.
    ExpireNotice(u64),
    /// The microphone failed (`Some`) or recovered (`None`).
    MicError(Option<String>),
    /// Status changed elsewhere; re-render.
    Refresh,
}

/// Sender side of the UI channel (cheap to clone, usable from any thread).
pub type UiSender = Sender<UiMsg>;

/// Lock a mutex, recovering the data if a panicking thread poisoned it.
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Shared app state (`app.state::<AppState>()`).
pub struct AppState {
    pub config: Mutex<Config>,
    /// Where the config is saved; `None` when the OS has no config directory.
    pub config_path: Option<PathBuf>,
    pub pipeline: PipelineHandle,
    pub status: Mutex<Status>,
    pub hotkeys: Mutex<Hotkeys>,
    pub hotkey_ctx: Arc<HotkeyCtx>,
    /// Generation of the latest model load request.
    pub model_gen: Mutex<u64>,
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

    /// Start the key hook if it is not running (e.g. after Input Monitoring was granted).
    pub fn retry_hook(&self) {
        let mut hk = lock(&self.hotkeys);
        if hk.hook_running() {
            return;
        }
        let result = hk.ensure_hook();
        let needs = hk.needs_hook();
        drop(hk);
        if needs {
            self.update_status(|s| s.hotkey_error = result.err());
        }
    }
}

/// Whether to show onboarding: never completed, or a permission is missing.
pub fn needs_onboarding(cfg: &Config, perms: &PermissionStatus) -> bool {
    let missing =
        |p: PermissionState| matches!(p, PermissionState::Denied | PermissionState::NotDetermined);
    !cfg.ui.onboarding_done
        || missing(perms.microphone)
        || missing(perms.accessibility)
        || missing(perms.input_monitoring)
}

/// Tauri `setup`: load config, build the pipeline, tray and hotkeys, start the model load.
pub fn setup(app: &mut tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "macos")]
    app.set_activation_policy(tauri::ActivationPolicy::Accessory);
    let handle = app.handle().clone();

    let config_path = Config::default_path();
    let (mut config, warning) = match &config_path {
        Some(p) => Config::load_or_default(p),
        None => (
            Config::default(),
            Some("no config directory; settings cannot be saved".to_string()),
        ),
    };
    tracing::info!(path = ?config_path, "config loaded");
    if config.stt.model_path.is_none()
        && let Some(p) = model::find_default_model()
    {
        tracing::info!(path = %p.display(), "no model configured; using the dev default");
        config.stt.model_path = Some(p);
    }

    let (ui_tx, ui_rx) = mpsc::channel();
    if let Some(w) = warning {
        tracing::warn!("{w}");
        let _ = ui_tx.send(UiMsg::Notice(w));
    }
    let (mic, mic_error) = LazyMic::new(settings::mic_config(&config), ui_tx.clone());
    let events = ui_tx.clone();
    let pipeline = Pipeline::spawn(
        Box::new(mic),
        Box::new(EnergyVad::default()),
        Box::new(Inserter::new(settings::insert_options(&config))),
        settings::pipeline_options(&config),
        move |ev| {
            let _ = events.send(UiMsg::Pipeline(ev));
        },
    );
    tracing::info!("pipeline started");
    let hotkey_ctx = HotkeyCtx::new(pipeline.clone(), config.hotkey.mode, ui_tx.clone());
    let tray = Tray::build(&handle)?;

    let show_onboarding = needs_onboarding(&config, &permissions::status());
    let hotkey_cfg = config.hotkey.clone();
    let model_path = config.stt.model_path.clone();
    let use_gpu = config.stt.use_gpu;
    app.manage(AppState {
        config: Mutex::new(config),
        config_path,
        pipeline,
        status: Mutex::new(Status {
            mic_error,
            ..Status::default()
        }),
        hotkeys: Mutex::new(Hotkeys::new(handle.clone(), Arc::clone(&hotkey_ctx))),
        hotkey_ctx,
        model_gen: Mutex::new(0),
        ui: ui_tx.clone(),
    });

    let ui_handle = handle.clone();
    std::thread::Builder::new()
        .name("aks-ui".into())
        .spawn(move || run_ui_updater(&ui_handle, &ui_rx, &tray, &ui_tx))?;

    // Registering shortcuts waits for the main thread, so do it once the event loop runs.
    let start_handle = handle.clone();
    std::thread::Builder::new()
        .name("aks-startup".into())
        .spawn(move || {
            let Some(state) = start_handle.try_state::<AppState>() else {
                return;
            };
            let result = lock(&state.hotkeys).apply(&hotkey_cfg);
            if let Err(e) = &result {
                tracing::warn!("hotkey: {e}");
            }
            state.update_status(|s| s.hotkey_error = result.err());
            model::load_in_background(&start_handle, model_path, use_gpu);
        })?;

    if show_onboarding {
        window::open_onboarding_async(&handle);
    }
    Ok(())
}

/// Validate, persist and apply a new config. Returns non-fatal warnings for the UI.
pub fn apply_config(app: &AppHandle, new: Config) -> Result<Vec<String>, String> {
    let state = app.state::<AppState>();
    settings::validate(&new)?;
    let path = state
        .config_path
        .clone()
        .ok_or("no config directory on this system; cannot save")?;
    let changes = {
        let mut cfg = lock(&state.config);
        let changes = settings::diff(&cfg, &new);
        new.save(&path).map_err(|e| format!("{e:#}"))?;
        *cfg = new.clone();
        changes
    };
    tracing::info!(?changes, "settings saved");
    Ok(apply_changes(app, &state, &new, changes))
}

fn apply_changes(app: &AppHandle, state: &AppState, cfg: &Config, ch: Changes) -> Vec<String> {
    let mut warnings = Vec::new();
    if ch.options {
        state
            .pipeline
            .send(Command::SetOptions(settings::pipeline_options(cfg)));
    }
    if ch.sink {
        let sink = Inserter::new(settings::insert_options(cfg));
        state.pipeline.send(Command::ReplaceSink(Box::new(sink)));
    }
    if ch.audio {
        let (mic, err) = LazyMic::new(settings::mic_config(cfg), state.ui.clone());
        state.pipeline.send(Command::ReplaceAudio(Box::new(mic)));
        if let Some(e) = &err {
            warnings.push(format!("Microphone: {e}"));
        }
        state.update_status(|s| s.mic_error = err);
    }
    if ch.hotkey {
        let result = lock(&state.hotkeys).apply(&cfg.hotkey);
        if let Err(e) = &result {
            warnings.push(format!("Hotkey: {e}"));
        }
        state.update_status(|s| s.hotkey_error = result.err());
    }
    if ch.model {
        model::load_in_background(app, cfg.stt.model_path.clone(), cfg.stt.use_gpu);
    }
    warnings
}

/// Mark onboarding as done and save.
pub fn finish_onboarding(app: &AppHandle) -> Result<(), String> {
    let state = app.state::<AppState>();
    let mut cfg = lock(&state.config).clone();
    if !cfg.ui.onboarding_done {
        cfg.ui.onboarding_done = true;
        if let Some(path) = &state.config_path {
            cfg.save(path).map_err(|e| format!("{e:#}"))?;
        }
        lock(&state.config).ui.onboarding_done = true;
    }
    state.retry_hook();
    Ok(())
}

/// The UI updater loop: apply messages to the status, then render tray and windows.
fn run_ui_updater(app: &AppHandle, rx: &Receiver<UiMsg>, tray: &Tray, tx: &UiSender) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    let mut notice_seq = 0u64;
    for msg in rx {
        match msg {
            UiMsg::Pipeline(ev) => {
                on_pipeline_event(app, &state, &ev);
                let _ = app.emit("pipeline", &ev);
            }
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
            UiMsg::MicError(e) => lock(&state.status).mic_error = e,
            UiMsg::Refresh => {}
        }
        let (view, glyph) = {
            let s = lock(&state.status);
            (s.view(), s.glyph())
        };
        tray.update(&view.line, glyph);
        let _ = app.emit("status", &view);
    }
}

/// Apply one pipeline event to the status; play cues; manage the Escape fallback.
fn on_pipeline_event(app: &AppHandle, state: &AppState, ev: &PipelineEvent) {
    let cues = lock(&state.config).ui.sound_cues;
    match ev {
        PipelineEvent::State(new) => {
            let prev = {
                let mut s = lock(&state.status);
                let prev = std::mem::replace(&mut s.pipeline, new.clone());
                if *new == PipelineState::Recording {
                    s.notice = None;
                }
                prev
            };
            match new {
                PipelineState::Recording if cues => sound::play(app, Cue::Start),
                PipelineState::Transcribing if cues && prev == PipelineState::Recording => {
                    sound::play(app, Cue::Stop)
                }
                PipelineState::Error(m) => {
                    tracing::warn!("pipeline error: {m}");
                    let _ = state.ui.send(UiMsg::Notice(m.clone()));
                }
                _ => {}
            }
            let busy = matches!(
                new,
                PipelineState::Recording | PipelineState::Transcribing | PipelineState::Inserting
            );
            if busy
                != matches!(
                    prev,
                    PipelineState::Recording
                        | PipelineState::Transcribing
                        | PipelineState::Inserting
                )
            {
                lock(&state.hotkeys).set_escape_fallback(busy);
            }
        }
        PipelineEvent::Transcript {
            text,
            audio_ms,
            stt_ms,
            total_ms,
        } => {
            tracing::info!(
                chars = text.chars().count(),
                audio_ms,
                stt_ms,
                total_ms,
                "inserted"
            );
            lock(&state.status).last = Some(LastTranscript {
                chars: text.chars().count(),
                audio_ms: *audio_ms,
                stt_ms: *stt_ms,
                total_ms: *total_ms,
            });
        }
        PipelineEvent::NoSpeech => {
            let _ = state.ui.send(UiMsg::Notice("No speech detected".into()));
        }
        PipelineEvent::TooShort => tracing::debug!("recording too short; ignored"),
        PipelineEvent::ModelLoaded { name, load_ms } => {
            tracing::info!(%name, load_ms, "model ready");
            lock(&state.status).model = ModelStatus::Ready {
                name: name.clone(),
                load_ms: *load_ms,
            };
        }
        PipelineEvent::ModelError { message } => {
            tracing::error!("model error: {message}");
            lock(&state.status).model = ModelStatus::Failed {
                message: message.clone(),
            };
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
    fn onboarding_rules() {
        use PermissionState::*;
        let mut cfg = Config::default();
        let all = perms(Granted, Granted, Granted);
        assert!(needs_onboarding(&cfg, &all), "first launch");
        cfg.ui.onboarding_done = true;
        assert!(!needs_onboarding(&cfg, &all));
        assert!(!needs_onboarding(
            &cfg,
            &perms(Granted, NotApplicable, NotApplicable)
        ));
        assert!(needs_onboarding(&cfg, &perms(Granted, Denied, Granted)));
        assert!(needs_onboarding(
            &cfg,
            &perms(NotDetermined, Granted, Granted)
        ));
    }
}
