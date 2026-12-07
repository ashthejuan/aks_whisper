//! In-app updates: check the update manifest, download and install a signed bundle, relaunch.
//!
//! The tray and the Settings window share one [`UpdateState`] kept in [`Updater`]; every change
//! is pushed to the windows as the `update://state` event and the tray shows an
//! "Update App" item while a version is available. Checks (manual or automatic) never
//! install: only [`install`], called from the user's click, does. Nothing here may disturb
//! dictation: installs are refused while dictating and automatic checks skip that moment.
//! A failed install returns to `Available` (with an `error`) so it can be retried.
//!
//! The endpoints and the minisign public key live in `tauri.conf.json` (`plugins.updater`).
//! While the key is still the [`PLACEHOLDER_PUBKEY`] the updater reports
//! [`UpdateState::Unconfigured`] and never touches the network.

use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use aks_core::PipelineState;
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_updater::{Update, UpdaterExt};

use crate::app::{AppState, UiMsg, lock};
use crate::window;

/// Event carrying the new [`UpdateState`] to the windows.
pub const STATE_EVENT: &str = "update://state";
/// Public key value shipped until the maintainer pastes the real minisign key.
pub const PLACEHOLDER_PUBKEY: &str = "REPLACE_WITH_MINISIGN_PUBLIC_KEY";
/// First automatic check after launch.
const FIRST_CHECK_DELAY: Duration = Duration::from_secs(10);
/// Time between automatic checks.
const CHECK_EVERY: Duration = Duration::from_secs(6 * 60 * 60);
/// At most one download-progress event per this long (5 per second).
const PROGRESS_EVERY: Duration = Duration::from_millis(200);
/// Longest wait after the download for a running dictation to finish.
const DICTATION_WAIT: Duration = Duration::from_secs(120);
/// Shown when an install is refused because a dictation is running.
pub const FINISH_DICTATING: &str = "Finish dictating first";

/// What the update machinery is doing, as the UI sees it.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum UpdateState {
    /// Nothing checked yet.
    #[default]
    Idle,
    /// This build has no update signing key, so updates are off.
    Unconfigured,
    Checking,
    /// Newest version already installed; `checked_at` is Unix milliseconds.
    UpToDate {
        checked_at: u64,
    },
    /// A newer version is ready to install. `error` is why the last install attempt failed.
    Available {
        version: String,
        notes: Option<String>,
        pub_date: Option<String>,
        error: Option<String>,
    },
    /// Downloaded; waiting for a running dictation to finish before installing.
    WaitingForDictation,
    Downloading {
        downloaded: u64,
        total: Option<u64>,
    },
    Installing,
    Failed {
        message: String,
    },
}

impl UpdateState {
    /// A check or install is in flight; a second one must not start.
    pub fn is_busy(&self) -> bool {
        matches!(
            self,
            UpdateState::Checking
                | UpdateState::Downloading { .. }
                | UpdateState::WaitingForDictation
                | UpdateState::Installing
        )
    }

    /// Label of the tray's "Update App" item, `None` when it should be hidden.
    pub fn menu_label(&self) -> Option<String> {
        match self {
            UpdateState::Available { version, .. } => {
                Some(format!("Update App (v{version})\u{2026}"))
            }
            _ => None,
        }
    }
}

/// What the tray item should show after moving to `state`, given what it shows now. The item
/// stays through a check, download or install and goes away in every other state but `Available`.
fn tray_label(state: &UpdateState, current: &Option<String>) -> Option<String> {
    match state {
        UpdateState::Checking
        | UpdateState::Downloading { .. }
        | UpdateState::WaitingForDictation
        | UpdateState::Installing => current.clone(),
        other => other.menu_label(),
    }
}

/// State after a failed check: an automatic check that fails keeps showing an update that
/// an earlier check already found; anything else records the failure.
fn after_check_error(prev: &UpdateState, manual: bool, message: String) -> UpdateState {
    if !manual && matches!(prev, UpdateState::Available { .. }) {
        return prev.clone();
    }
    UpdateState::Failed { message }
}

/// Whether the key in the config is missing or still the placeholder.
pub fn pubkey_is_placeholder(pubkey: &str) -> bool {
    let k = pubkey.trim();
    k.is_empty() || k == PLACEHOLDER_PUBKEY
}

/// Whether a dictation is in progress (an install would kill it).
fn dictation_busy(p: &PipelineState) -> bool {
    matches!(
        p,
        PipelineState::Recording
            | PipelineState::Transcribing
            | PipelineState::Rewriting
            | PipelineState::Inserting
    )
}

/// Whether the background loop should check on this tick.
fn auto_check_wanted(auto_check: bool, release_build: bool, configured: bool) -> bool {
    auto_check && release_build && configured
}

/// Rate limiter for download-progress events.
#[derive(Debug, Default)]
struct ProgressThrottle {
    last: Option<Instant>,
}

impl ProgressThrottle {
    /// Whether an event may be sent at `now`; records it when so.
    fn allow(&mut self, now: Instant) -> bool {
        match self.last {
            Some(t) if now.duration_since(t) < PROGRESS_EVERY => false,
            _ => {
                self.last = Some(now);
                true
            }
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// The update runtime stored in [`AppState`].
pub struct Updater {
    inner: Mutex<Inner>,
}

struct Inner {
    state: UpdateState,
    /// The update found by the last check (not serialised).
    update: Option<Update>,
    /// Label last sent to the tray.
    menu: Option<String>,
}

impl Updater {
    pub fn new(initial: UpdateState) -> Self {
        Self {
            inner: Mutex::new(Inner {
                state: initial,
                update: None,
                menu: None,
            }),
        }
    }

    pub fn state(&self) -> UpdateState {
        lock(&self.inner).state.clone()
    }

    /// Move to `Checking` unless busy; returns the previous state when it started.
    fn begin_check(&self) -> Option<UpdateState> {
        let mut g = lock(&self.inner);
        if g.state.is_busy() {
            return None;
        }
        Some(std::mem::replace(&mut g.state, UpdateState::Checking))
    }

    /// Move from `Available` to `Downloading` and hand out the update to install.
    fn begin_install(&self) -> Option<Update> {
        let mut g = lock(&self.inner);
        if !matches!(g.state, UpdateState::Available { .. }) {
            return None;
        }
        let update = g.update.clone()?;
        g.state = UpdateState::Downloading {
            downloaded: 0,
            total: None,
        };
        Some(update)
    }

    /// Store `state` (and, when given, replace the update handle). Returns the new tray
    /// label if it changed.
    fn set(&self, state: UpdateState, update: Option<Option<Update>>) -> Option<Option<String>> {
        let mut g = lock(&self.inner);
        let label = tray_label(&state, &g.menu);
        g.state = state;
        if let Some(u) = update {
            g.update = u;
        }
        (label != g.menu).then(|| {
            g.menu = label.clone();
            label
        })
    }
}

/// Initial state for a new [`Updater`]: `Unconfigured` while the key is the placeholder.
pub fn initial_state(app: &AppHandle) -> UpdateState {
    if configured(app) {
        UpdateState::Idle
    } else {
        UpdateState::Unconfigured
    }
}

/// Whether `plugins.updater.pubkey` holds a real key.
fn configured(app: &AppHandle) -> bool {
    let key = app
        .config()
        .plugins
        .0
        .get("updater")
        .and_then(|v| v.get("pubkey"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    !pubkey_is_placeholder(key)
}

/// Store `state`, tell the windows, and update the tray item.
fn publish(app: &AppHandle, state: UpdateState, update: Option<Option<Update>>) {
    let Some(app_state) = app.try_state::<AppState>() else {
        return;
    };
    let menu_change = app_state.updater.set(state.clone(), update);
    let _ = app.emit_to(window::SETTINGS, STATE_EVENT, &state);
    if let Some(label) = menu_change {
        let _ = app_state.ui.send(UiMsg::UpdateMenu(label));
    }
}

/// Current state (for `update_status`).
pub fn status(app: &AppHandle) -> UpdateState {
    app.try_state::<AppState>()
        .map(|s| s.updater.state())
        .unwrap_or_default()
}

/// Whether a dictation is running right now.
fn dictating(app: &AppHandle) -> bool {
    app.try_state::<AppState>()
        .is_some_and(|s| dictation_busy(&s.view().pipeline))
}

/// State for a found update, with the reason the last install failed if any.
fn available_state(u: &Update, error: Option<String>) -> UpdateState {
    UpdateState::Available {
        version: u.version.clone(),
        notes: u.body.clone().filter(|b| !b.trim().is_empty()),
        pub_date: u.date.map(|d| d.date().to_string()),
        error,
    }
}

/// Resets the busy state to `fallback` if dropped while armed (a panic, or the task being
/// cancelled), so a crash cannot leave the updater stuck in `Checking` or `Downloading`.
struct BusyGuard<'a> {
    app: &'a AppHandle,
    fallback: Option<UpdateState>,
}

impl<'a> BusyGuard<'a> {
    fn new(app: &'a AppHandle, fallback: UpdateState) -> Self {
        Self {
            app,
            fallback: Some(fallback),
        }
    }

    /// The work finished and published its own state.
    fn disarm(&mut self) {
        self.fallback = None;
    }
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        if let Some(state) = self.fallback.take() {
            tracing::error!("update task ended abnormally; resetting state");
            if let Some(s) = self.app.try_state::<AppState>() {
                s.hotkey_ctx.set_blocked(false);
            }
            publish(self.app, state, None);
        }
    }
}

/// Ask the update server for a newer version and record the outcome. `manual` checks show a
/// `Checking` state and report failures; automatic ones are silent and skip while dictating.
/// A check that is already running, or an install in flight, makes this a no-op.
pub async fn check(app: &AppHandle, manual: bool) -> UpdateState {
    let Some(app_state) = app.try_state::<AppState>() else {
        return UpdateState::Idle;
    };
    if !configured(app) {
        publish(app, UpdateState::Unconfigured, Some(None));
        return UpdateState::Unconfigured;
    }
    if !manual && dictating(app) {
        return app_state.updater.state();
    }
    let Some(prev) = app_state.updater.begin_check() else {
        return app_state.updater.state();
    };
    let crashed = match &prev {
        UpdateState::Available { .. } => prev.clone(),
        _ => UpdateState::Failed {
            message: "Update check crashed".into(),
        },
    };
    let mut guard = BusyGuard::new(app, crashed);
    if manual {
        let _ = app.emit_to(window::SETTINGS, STATE_EVENT, UpdateState::Checking);
    }
    let result = find_update(app).await;
    guard.disarm();
    let next = match result {
        Ok(Some(u)) => {
            tracing::info!(version = %u.version, "update available");
            let state = available_state(&u, None);
            publish(app, state.clone(), Some(Some(u)));
            return state;
        }
        Ok(None) => UpdateState::UpToDate {
            checked_at: now_ms(),
        },
        Err(e) => {
            tracing::warn!("update check failed: {e:#}");
            after_check_error(&prev, manual, format!("{e:#}"))
        }
    };
    // Keep the previous update handle when a failed automatic check keeps `Available`.
    let keep_handle = matches!(next, UpdateState::Available { .. });
    publish(app, next.clone(), (!keep_handle).then_some(None));
    next
}

async fn find_update(app: &AppHandle) -> anyhow::Result<Option<Update>> {
    Ok(app.updater()?.check().await?)
}

/// Download and install the found update, then relaunch. Refuses while dictating and returns
/// the reason for the UI. A failure after that returns to `Available` with an `error`, so
/// "Update App" stays clickable; the found update is kept.
pub async fn install(app: &AppHandle) -> Result<(), String> {
    let app_state = app
        .try_state::<AppState>()
        .ok_or("The app is still starting")?;
    if dictating(app) {
        return Err(FINISH_DICTATING.into());
    }
    let update = app_state
        .updater
        .begin_install()
        .ok_or("No update is ready to install")?;
    let mut guard = BusyGuard::new(
        app,
        available_state(&update, Some("The update stopped unexpectedly".into())),
    );
    publish(
        app,
        UpdateState::Downloading {
            downloaded: 0,
            total: None,
        },
        None,
    );
    let result = download_and_install(app, &update).await;
    guard.disarm();
    match result {
        Ok(()) => {
            tracing::info!(version = %update.version, "update installed; restarting");
            // `restart` does not emit `RunEvent::Exit`; `download_and_install` already ran
            // `app::shutdown`.
            app.restart()
        }
        Err(message) => {
            tracing::warn!("update failed: {message}");
            app_state.hotkey_ctx.set_blocked(false);
            if crate::app::is_shutting_down(app) {
                // The app was already shut down (Windows runs the installer last): relaunch
                // so it is usable again.
                app.restart();
            }
            publish(app, available_state(&update, Some(message)), None);
            Ok(())
        }
    }
}

async fn download_and_install(app: &AppHandle, update: &Update) -> Result<(), String> {
    let mut downloaded = 0u64;
    let mut throttle = ProgressThrottle::default();
    let progress_app = app.clone();
    let bytes = update
        .download(
            move |chunk, total| {
                downloaded += chunk as u64;
                if throttle.allow(Instant::now()) {
                    let state = UpdateState::Downloading { downloaded, total };
                    publish(&progress_app, state, None);
                }
            },
            || {},
        )
        .await
        .map_err(|e| format!("Download failed: {e:#}"))?;

    // The installer replaces files (Windows cannot overwrite the in-use llama-server) and
    // the restart ends any dictation: block new ones, wait for a running one to finish, and
    // stop the sidecar.
    publish(app, UpdateState::WaitingForDictation, None);
    let prep_app = app.clone();
    tauri::async_runtime::spawn_blocking(move || prepare_for_install(&prep_app))
        .await
        .map_err(|e| e.to_string())??;
    publish(app, UpdateState::Installing, None);

    // `app::shutdown` (idempotent, so a later `RunEvent::Exit` is harmless) must run before
    // the process ends: `restart()` skips the exit event and the Windows installer kills us.
    // Windows: shut down first, the installer then takes over. macOS: swap the bundle, then
    // shut down before the caller restarts.
    let (app, update) = (app.clone(), update.clone());
    tauri::async_runtime::spawn_blocking(move || {
        if cfg!(windows) {
            crate::app::shutdown(&app);
        }
        update
            .install(bytes)
            .map_err(|e| format!("Install failed: {e:#}"))?;
        if !cfg!(windows) {
            crate::app::shutdown(&app);
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Block new dictations, wait (bounded) until a running one finishes, then stop the
/// rewrite server.
fn prepare_for_install(app: &AppHandle) -> Result<(), String> {
    let Some(state) = app.try_state::<AppState>() else {
        return Ok(());
    };
    // Block first so nothing can start between the wait ending and the install.
    state.hotkey_ctx.set_blocked(true);
    let deadline = Instant::now() + DICTATION_WAIT;
    while dictating(app) {
        if Instant::now() >= deadline {
            return Err(FINISH_DICTATING.into());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    state.llm.stop_sidecar();
    Ok(())
}

/// Start the background loop: a check 10 s after launch, then every 6 h, in release builds
/// with `updates.auto_check` on. Checks only; it never installs.
pub fn spawn_auto_check(app: &AppHandle) {
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-update".into())
        .spawn(move || {
            std::thread::sleep(FIRST_CHECK_DELAY);
            loop {
                let on = app
                    .try_state::<AppState>()
                    .is_some_and(|s| lock(&s.config).updates.auto_check);
                if auto_check_wanted(on, !cfg!(debug_assertions), configured(&app)) {
                    tauri::async_runtime::block_on(check(&app, false));
                }
                std::thread::sleep(CHECK_EVERY);
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("cannot start the update checker: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn available(v: &str) -> UpdateState {
        UpdateState::Available {
            version: v.into(),
            notes: None,
            pub_date: None,
            error: None,
        }
    }

    #[test]
    fn placeholder_key_is_detected() {
        assert!(pubkey_is_placeholder(PLACEHOLDER_PUBKEY));
        assert!(pubkey_is_placeholder(
            "  REPLACE_WITH_MINISIGN_PUBLIC_KEY\n"
        ));
        assert!(pubkey_is_placeholder(""));
        assert!(!pubkey_is_placeholder(
            "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWdu"
        ));
    }

    #[test]
    fn only_in_flight_states_are_busy() {
        assert!(UpdateState::Checking.is_busy());
        assert!(UpdateState::Installing.is_busy());
        assert!(UpdateState::WaitingForDictation.is_busy());
        assert!(
            UpdateState::Downloading {
                downloaded: 1,
                total: None
            }
            .is_busy()
        );
        for s in [
            UpdateState::Idle,
            UpdateState::Unconfigured,
            UpdateState::UpToDate { checked_at: 1 },
            available("0.2.0"),
            UpdateState::Failed {
                message: "x".into(),
            },
        ] {
            assert!(!s.is_busy(), "{s:?}");
        }
    }

    #[test]
    fn tray_label_only_when_available() {
        assert_eq!(
            available("0.2.0").menu_label().as_deref(),
            Some("Update App (v0.2.0)\u{2026}")
        );
        assert_eq!(UpdateState::Checking.menu_label(), None);
        assert_eq!(UpdateState::Installing.menu_label(), None);
    }

    #[test]
    fn tray_item_follows_availability() {
        let u = Updater::new(UpdateState::Idle);
        let label = Some("Update App (v0.2.0)\u{2026}".to_string());
        assert_eq!(u.set(available("0.2.0"), None), Some(label.clone()));
        // Same label again, and busy states, do not touch the tray.
        assert_eq!(u.set(available("0.2.0"), None), None);
        assert_eq!(u.set(UpdateState::Checking, None), None);
        assert_eq!(u.set(UpdateState::Installing, None), None);
        assert_eq!(
            u.set(
                UpdateState::Failed {
                    message: "x".into()
                },
                None
            ),
            Some(None)
        );
    }

    #[test]
    fn begin_check_is_not_reentrant() {
        let u = Updater::new(UpdateState::Idle);
        assert_eq!(u.begin_check(), Some(UpdateState::Idle));
        assert_eq!(u.state(), UpdateState::Checking);
        assert_eq!(u.begin_check(), None);
        u.set(UpdateState::UpToDate { checked_at: 5 }, None);
        assert!(u.begin_check().is_some());
    }

    #[test]
    fn install_needs_an_available_update() {
        let u = Updater::new(UpdateState::Idle);
        assert!(u.begin_install().is_none());
        // `Available` without a stored handle cannot install either.
        u.set(available("0.2.0"), None);
        assert!(u.begin_install().is_none());
        assert_eq!(u.state(), available("0.2.0"));
    }

    #[test]
    fn auto_check_error_keeps_a_found_update() {
        let prev = available("0.2.0");
        assert_eq!(after_check_error(&prev, false, "boom".into()), prev);
        assert_eq!(
            after_check_error(&prev, true, "boom".into()),
            UpdateState::Failed {
                message: "boom".into()
            }
        );
        assert_eq!(
            after_check_error(&UpdateState::Idle, false, "boom".into()),
            UpdateState::Failed {
                message: "boom".into()
            }
        );
    }

    #[test]
    fn dictation_states() {
        assert!(dictation_busy(&PipelineState::Recording));
        assert!(dictation_busy(&PipelineState::Transcribing));
        assert!(dictation_busy(&PipelineState::Rewriting));
        assert!(dictation_busy(&PipelineState::Inserting));
        assert!(!dictation_busy(&PipelineState::Idle));
        assert!(!dictation_busy(&PipelineState::Cancelled));
        assert!(!dictation_busy(&PipelineState::Error("x".into())));
    }

    #[test]
    fn auto_check_needs_all_three() {
        assert!(auto_check_wanted(true, true, true));
        assert!(!auto_check_wanted(false, true, true));
        assert!(!auto_check_wanted(true, false, true));
        assert!(!auto_check_wanted(true, true, false));
    }

    #[test]
    fn progress_is_throttled_to_five_per_second() {
        let t0 = Instant::now();
        let mut t = ProgressThrottle::default();
        assert!(t.allow(t0));
        assert!(!t.allow(t0 + Duration::from_millis(50)));
        assert!(!t.allow(t0 + Duration::from_millis(199)));
        assert!(t.allow(t0 + Duration::from_millis(200)));
        assert!(!t.allow(t0 + Duration::from_millis(250)));
    }

    #[test]
    fn state_serialises_tagged() {
        let v = serde_json::to_value(UpdateState::UpToDate { checked_at: 7 }).unwrap();
        assert_eq!(v, serde_json::json!({"state":"up_to_date","checked_at":7}));
        let v = serde_json::to_value(UpdateState::Unconfigured).unwrap();
        assert_eq!(v, serde_json::json!({"state":"unconfigured"}));
        let v = serde_json::to_value(UpdateState::Downloading {
            downloaded: 1,
            total: None,
        })
        .unwrap();
        assert_eq!(v["state"], "downloading");
    }
}
