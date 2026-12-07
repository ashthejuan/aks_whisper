//! Tauri commands invoked from the settings and onboarding windows.
//!
//! All are `async` so they run on the async runtime instead of the main thread (several
//! block briefly: device enumeration, opening the mic, registering shortcuts). Anything that
//! touches the network, the keychain or model files runs in `spawn_blocking`.
//!
//! The JSON shapes are documented in `context/phases/phase-2-design.md`, section
//! "App command contract".

use std::time::Duration;

use aks_core::history::HistoryEntry;
use aks_core::{
    AppRule, AppStylesConfig, Command, Config, HotkeyMode, ModelDescriptor, ModelRole, RewriteMode,
    VocabPrompt,
};
use aks_platform::permissions::{self, Permission, PermissionState};
use serde::Serialize;
use tauri::{AppHandle, Manager, State, WebviewWindow};
use tauri_plugin_clipboard_manager::ClipboardExt;
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_opener::OpenerExt;

use crate::app::{self, AppState, UiMsg, lock};
use crate::downloads::{self, DefaultView};
use crate::history::HistoryMsg;
use crate::llm::{self, RewriteStatusView};
use crate::models::{
    self, AddRequest, EntryView, ModelsView, RemoveResult, ScanResult, UpdateRequest,
};
use crate::status::StatusView;
use crate::updater::{self, UpdateState};
use crate::window;
use crate::{hotkeys, secrets, settings};

type CmdResult<T> = Result<T, String>;

/// Timeout for "Test connection".
const TEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Run blocking work off the async runtime's worker threads.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> CmdResult<T> + Send + 'static,
) -> CmdResult<T> {
    tauri::async_runtime::spawn_blocking(f)
        .await
        .map_err(|e| e.to_string())?
}

/// Longest we wait for the file picker to report a choice.
const PICKER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30 * 60);

/// Result of a settings save.
#[derive(Debug, Serialize)]
pub struct SaveResult {
    /// Problems applying parts of the config (it was still saved).
    pub warnings: Vec<String>,
}

/// Input devices for the microphone picker.
#[derive(Debug, Serialize)]
pub struct Devices {
    pub devices: Vec<String>,
    /// Current system default, if known.
    pub default: Option<String>,
}

/// Permission rows for the onboarding window.
#[derive(Debug, Serialize)]
pub struct Permissions {
    /// `"macos"`, `"windows"` or `"other"`.
    pub os: &'static str,
    pub microphone: PermissionState,
    pub accessibility: PermissionState,
    pub input_monitoring: PermissionState,
    pub secure_input: bool,
    /// Whether the low-level key hook is running.
    pub hook_running: bool,
    /// Whether the trigger is a single modifier, so the hook (Input Monitoring) is required.
    pub needs_hook: bool,
    /// A speech model is selected (an active entry, or the dev default).
    pub has_speech_model: bool,
}

/// Validated hotkey with a plain-language description.
#[derive(Debug, Serialize)]
pub struct HotkeyCheck {
    pub canonical: String,
    pub description: String,
}

fn os_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(windows) {
        "windows"
    } else {
        "other"
    }
}

fn parse_permission(name: &str) -> CmdResult<Permission> {
    match name {
        "microphone" => Ok(Permission::Microphone),
        "accessibility" => Ok(Permission::Accessibility),
        "input_monitoring" => Ok(Permission::InputMonitoring),
        other => Err(format!("unknown permission {other:?}")),
    }
}

/// The saved config. Models are listed with `list_models`; the settings form must not edit
/// `models` or `stt.model_path` (a save ignores both).
#[tauri::command]
pub async fn get_config(state: State<'_, AppState>) -> CmdResult<Config> {
    Ok(lock(&state.config).clone())
}

/// Save and apply settings. Runs on a blocking worker: applying waits for the main thread
/// (shortcut registration) and opens devices.
#[tauri::command]
pub async fn save_config(app: AppHandle, config: Config) -> CmdResult<SaveResult> {
    let warnings = tauri::async_runtime::spawn_blocking(move || app::apply_config(&app, &config))
        .await
        .map_err(|e| e.to_string())??;
    Ok(SaveResult { warnings })
}

#[tauri::command]
pub async fn validate_language(language: String) -> CmdResult<()> {
    settings::validate_language(&language)
}

#[tauri::command]
pub async fn validate_hotkey(hotkey: String, mode: Option<HotkeyMode>) -> CmdResult<HotkeyCheck> {
    let trigger = hotkeys::validate_trigger(&hotkey)?;
    Ok(HotkeyCheck {
        canonical: trigger.to_string(),
        description: hotkeys::describe(&trigger, mode.unwrap_or_default()),
    })
}

/// Pause (or resume) the hotkeys while the settings window records a new shortcut.
#[tauri::command]
pub async fn suspend_hotkeys(state: State<'_, AppState>, suspended: bool) -> CmdResult<()> {
    state.hotkey_ctx.set_suspended(suspended);
    Ok(())
}

#[tauri::command]
pub async fn list_devices() -> CmdResult<Devices> {
    let devices = aks_audio::list_input_devices().map_err(|e| format!("{e:#}"))?;
    Ok(Devices {
        devices,
        default: aks_audio::default_input_device_name(),
    })
}

#[tauri::command]
pub async fn permission_status(state: State<'_, AppState>) -> CmdResult<Permissions> {
    // Picks up a just-granted Input Monitoring (hook) or Microphone (mic rebuild).
    if state.periodic_checks() {
        let _ = state.ui.send(UiMsg::Refresh);
    }
    let p = permissions::status();
    Ok(Permissions {
        os: os_name(),
        microphone: p.microphone,
        accessibility: p.accessibility,
        input_monitoring: p.input_monitoring,
        secure_input: permissions::secure_input_enabled(),
        hook_running: lock(&state.hotkeys).hook_running(),
        needs_hook: state.trigger_is_modifier(),
        has_speech_model: state.has_speech_model(),
    })
}

#[tauri::command]
pub async fn request_permission(name: String) -> CmdResult<()> {
    permissions::request(parse_permission(&name)?);
    Ok(())
}

#[tauri::command]
pub async fn open_permission_settings(name: String) -> CmdResult<()> {
    permissions::open_settings(parse_permission(&name)?).map_err(|e| format!("{e:#}"))
}

/// Native picker for a model: a `.bin`/`.gguf` file, or (with `directory`) an ONNX model
/// folder. Parented to the calling window. `None` when cancelled.
#[tauri::command]
pub async fn pick_model_path(window: WebviewWindow, directory: bool) -> CmdResult<Option<String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    let dialog = window.app_handle().dialog().file().set_parent(&window);
    if directory {
        dialog
            .set_title("Choose a model folder")
            .pick_folder(move |path| {
                let _ = tx.send(path);
            });
    } else {
        dialog
            .set_title("Choose a model file")
            .add_filter("Models (ggml .bin, GGUF)", &["bin", "gguf"])
            .pick_file(move |path| {
                let _ = tx.send(path);
            });
    }
    // The callback always runs (with `None` on cancel) or is dropped, which closes the
    // channel; the timeout only guards against a dialog that never reports back.
    let picked = tauri::async_runtime::spawn_blocking(move || {
        rx.recv_timeout(PICKER_TIMEOUT).ok().flatten()
    })
    .await
    .map_err(|e| e.to_string())?;
    Ok(picked
        .and_then(|p| p.into_path().ok())
        .map(|p| p.display().to_string()))
}

/// Save the recent log files (not config or history) to a user-chosen text file. Returns the
/// saved path, `None` when the dialog is cancelled.
#[tauri::command]
pub async fn export_logs(window: WebviewWindow) -> CmdResult<Option<String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    window
        .app_handle()
        .dialog()
        .file()
        .set_parent(&window)
        .set_title("Export logs")
        .set_file_name("aks_whisper-logs.txt")
        .add_filter("Text", &["txt"])
        .save_file(move |path| {
            let _ = tx.send(path);
        });
    // No timeout: the user may leave the save dialog open; a dropped callback closes the channel.
    let picked = tauri::async_runtime::spawn_blocking(move || rx.recv().ok().flatten())
        .await
        .map_err(|e| e.to_string())?;
    let Some(dest) = picked.and_then(|p| p.into_path().ok()) else {
        return Ok(None);
    };
    blocking(move || crate::logs::export_to(&dest).map(|()| Some(dest.display().to_string()))).await
}

/// Registered models per role, with the active selection.
#[tauri::command]
pub async fn list_models(app: AppHandle) -> CmdResult<ModelsView> {
    blocking(move || models::list(&app)).await
}

/// Detect what a path or URL is, without registering it (no network access).
#[tauri::command]
pub async fn inspect_model(input: String, role: ModelRole) -> CmdResult<ModelDescriptor> {
    blocking(move || aks_stt::detect(&input, Some(role)).map_err(|e| e.to_string())).await
}

/// Detect and register a model (see the contract for the key and activation rules).
#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn add_model(
    app: AppHandle,
    input: String,
    role: ModelRole,
    remote_model: Option<String>,
    api_key: Option<String>,
    timeout_secs: Option<u64>,
    activate: bool,
) -> CmdResult<EntryView> {
    let req = AddRequest {
        input,
        role,
        remote_model,
        api_key,
        timeout_secs,
        activate,
    };
    blocking(move || models::add(&app, req)).await
}

/// Update a registered remote model's model name and/or API key; hot-swaps if active.
#[tauri::command]
pub async fn update_model(
    app: AppHandle,
    role: ModelRole,
    id: String,
    remote_model: Option<String>,
    api_key: Option<String>,
    clear_api_key: bool,
) -> CmdResult<EntryView> {
    let req = UpdateRequest {
        role,
        id,
        remote_model,
        api_key,
        clear_api_key,
    };
    blocking(move || models::update(&app, req)).await
}

/// Unregister a model; with `delete_file`, also delete a downloaded file from the models
/// folder.
#[tauri::command]
pub async fn remove_model(
    app: AppHandle,
    role: ModelRole,
    id: String,
    delete_file: bool,
) -> CmdResult<RemoveResult> {
    blocking(move || models::remove(&app, role, &id, delete_file)).await
}

/// Select the active model for a role (`null` clears it). Speech models hot-swap.
#[tauri::command]
pub async fn set_active_model(
    app: AppHandle,
    role: ModelRole,
    id: Option<String>,
) -> CmdResult<()> {
    blocking(move || models::set_active(&app, role, id)).await
}

/// List the models an OpenAI-compatible endpoint offers. Without `api_key`, the key stored
/// for `entry_id` is used, but only when `url` is that entry's endpoint.
#[tauri::command]
pub async fn test_endpoint(
    app: AppHandle,
    url: String,
    api_key: Option<String>,
    entry_id: Option<String>,
) -> CmdResult<Vec<String>> {
    blocking(move || {
        let base = aks_stt::openai::normalize_base_url(&url).map_err(|e| format!("{e:#}"))?;
        let key = match secrets::key_action(api_key.as_deref()) {
            secrets::KeyAction::Set(k) => Some(k),
            secrets::KeyAction::Keep => match entry_id {
                Some(id) if stored_key_allowed(&app, &id, &base) => secrets::get_api_key(&id)?,
                _ => None,
            },
        };
        aks_stt::list_models(&base, key.as_deref(), TEST_TIMEOUT).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// Whether entry `id` has a stored key and its endpoint is `base` (a stored key is never
/// sent anywhere else).
fn stored_key_allowed(app: &AppHandle, id: &str, base: &str) -> bool {
    let Some(state) = app.try_state::<AppState>() else {
        return false;
    };
    let cfg = lock(&state.config);
    [ModelRole::Stt, ModelRole::Llm]
        .into_iter()
        .filter_map(|r| cfg.models.get(r, id))
        .any(|e| e.has_api_key && e.source == base)
}

/// Find models in a folder (or the usual places when `dir` is null).
#[tauri::command]
pub async fn scan_models(app: AppHandle, dir: Option<String>) -> CmdResult<Vec<ScanResult>> {
    blocking(move || models::scan(&app, dir)).await
}

/// The built-in downloadable models with install and download state.
#[tauri::command]
pub async fn default_models(app: AppHandle) -> CmdResult<Vec<DefaultView>> {
    blocking(move || Ok(downloads::default_views(&app))).await
}

/// Start (or keep running) the download of default model `id`.
#[tauri::command]
pub async fn start_download(app: AppHandle, id: String, activate: bool) -> CmdResult<()> {
    downloads::start(&app, &id, activate)
}

/// Cancel a running download (the partial file is kept for resuming).
#[tauri::command]
pub async fn cancel_download(app: AppHandle, id: String) -> CmdResult<()> {
    downloads::cancel(&app, &id);
    Ok(())
}

#[tauri::command]
pub async fn pipeline_state(state: State<'_, AppState>) -> CmdResult<StatusView> {
    Ok(state.view())
}

/// Rewrite mode, model and server state, and the last rewrite outcome.
#[tauri::command]
pub async fn rewrite_status(app: AppHandle) -> CmdResult<RewriteStatusView> {
    blocking(move || llm::current_view(&app)).await
}

/// Switch the rewrite mode (same path as the tray's "Rewrite mode" items).
#[tauri::command]
pub async fn set_rewrite_mode(app: AppHandle, mode: RewriteMode) -> CmdResult<()> {
    blocking(move || llm::set_mode(&app, mode)).await
}

#[tauri::command]
pub async fn finish_onboarding(app: AppHandle) -> CmdResult<()> {
    app::finish_onboarding(&app)?;
    if let Some(win) = app.get_webview_window(window::ONBOARDING) {
        let _ = win.close();
    }
    Ok(())
}

#[tauri::command]
pub async fn open_settings(app: AppHandle) -> CmdResult<()> {
    window::open_settings(&app).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn open_history(app: AppHandle) -> CmdResult<()> {
    window::open_history(&app).map_err(|e| e.to_string())
}

/// History window payload.
#[derive(Debug, Serialize)]
pub struct HistoryView {
    pub entries: Vec<HistoryEntry>,
    pub enabled: bool,
    pub keep_audio: bool,
    /// Display name of the loaded speech model (what Re-transcribe would use).
    pub current_model: Option<String>,
}

/// Longest wait for a re-transcription.
const RETRANSCRIBE_TIMEOUT: Duration = Duration::from_secs(120);

#[tauri::command]
pub async fn history_list(state: State<'_, AppState>) -> CmdResult<HistoryView> {
    let (enabled, keep_audio) = {
        let cfg = lock(&state.config);
        (cfg.history.enabled, cfg.history.keep_audio)
    };
    let entries = state
        .history
        .with(|s| s.entries().to_vec())
        .unwrap_or_default();
    let current_model = lock(&state.model_gen)
        .running
        .as_ref()
        .map(|r| r.name.clone());
    Ok(HistoryView {
        entries,
        enabled,
        keep_audio,
        current_model,
    })
}

/// Copy an entry's text to the clipboard (the text never goes through the page).
#[tauri::command]
pub async fn history_copy(app: AppHandle, state: State<'_, AppState>, id: String) -> CmdResult<()> {
    let text = state
        .history
        .with(|s| s.get(&id).map(|e| e.text.clone()))
        .flatten()
        .ok_or("That entry no longer exists")?;
    app.clipboard().write_text(text).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn history_delete(state: State<'_, AppState>, id: String) -> CmdResult<()> {
    state.history.send(HistoryMsg::Delete(id));
    Ok(())
}

#[tauri::command]
pub async fn history_clear(state: State<'_, AppState>) -> CmdResult<()> {
    state.history.send(HistoryMsg::Clear);
    Ok(())
}

/// Transcribe an entry's kept audio again with the loaded model. Never pastes.
#[tauri::command]
pub async fn history_retranscribe(app: AppHandle, id: String) -> CmdResult<String> {
    blocking(move || {
        let state = app.state::<AppState>();
        let path = state
            .history
            .with(|s| s.get(&id).and_then(|e| s.audio_path(e)))
            .flatten()
            .ok_or("No audio was kept for this entry")?;
        let wav = aks_audio::wav::read_wav(&path).map_err(|e| format!("{e:#}"))?;
        if wav.sample_rate != aks_core::SAMPLE_RATE || wav.channels != 1 {
            return Err("The kept audio is not 16 kHz mono".to_string());
        }
        let (tx, rx) = std::sync::mpsc::channel();
        state.pipeline.send(Command::Retranscribe {
            pcm: wav.samples.into(),
            reply: tx,
        });
        match rx.recv_timeout(RETRANSCRIBE_TIMEOUT) {
            Ok(Ok(text)) if text.trim().is_empty() => Err("No speech recognized".to_string()),
            Ok(res) => res.map_err(|e| match e.as_str() {
                "busy" => "Busy with a dictation; try again in a moment".to_string(),
                _ => e,
            }),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err("Timed out".to_string()),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                Err("The speech engine is not available".to_string())
            }
        }
    })
    .await
}

/// App ids for the per-app rules' suggestions: seen in history, then named by rules.
#[tauri::command]
pub async fn recent_apps(state: State<'_, AppState>) -> CmdResult<Vec<String>> {
    let mut apps = state
        .history
        .with(|s| s.recent_apps(50))
        .unwrap_or_default();
    for r in &lock(&state.config).apps.rules {
        if !apps.iter().any(|a| a == &r.app) {
            apps.push(r.app.clone());
        }
    }
    Ok(apps)
}

/// The prompt the speech model will get for these (possibly unsaved) vocabulary inputs.
#[tauri::command]
pub async fn vocab_preview(initial_prompt: String, words: Vec<String>) -> CmdResult<VocabPrompt> {
    Ok(aks_core::build_prompt(&initial_prompt, &words))
}

/// The built-in per-app rules, for "Restore defaults".
#[tauri::command]
pub async fn default_app_rules() -> CmdResult<Vec<AppRule>> {
    Ok(AppStylesConfig::default().rules)
}

/// Whether the OS will start the app at login (the OS registration is the truth).
#[tauri::command]
pub async fn get_autostart(app: AppHandle) -> CmdResult<bool> {
    crate::autostart::is_enabled(&app)
}

#[tauri::command]
pub async fn set_autostart(app: AppHandle, enabled: bool) -> CmdResult<()> {
    crate::autostart::set_enabled(&app, enabled)
}

#[tauri::command]
pub async fn open_onboarding(app: AppHandle) -> CmdResult<()> {
    window::open_onboarding(&app).map_err(|e| e.to_string())
}

/// The running app's version (the workspace crate version).
#[tauri::command]
pub async fn app_version(app: AppHandle) -> CmdResult<String> {
    Ok(app.package_info().version.to_string())
}

/// Current update state (also pushed as the `update://state` event).
#[tauri::command]
pub async fn update_status(app: AppHandle) -> CmdResult<UpdateState> {
    Ok(updater::status(&app))
}

/// Check for a newer version now ("Check for updates"). Resolves with the resulting state.
#[tauri::command]
pub async fn check_for_update(app: AppHandle) -> CmdResult<UpdateState> {
    Ok(updater::check(&app, true).await)
}

/// Download and install the available update, then relaunch. Refuses during a dictation.
#[tauri::command]
pub async fn install_update(app: AppHandle) -> CmdResult<()> {
    updater::install(&app).await
}

/// Links the About chapter may open: `(host, path prefix)` over https, no userinfo or port.
const ALLOWED_LINKS: [(&str, &str); 2] = [
    ("aks-whisper.akshitdg-7564.workers.dev", "/"),
    ("github.com", "/ashthejuan/aks_whisper/releases"),
];

/// Whether `url` is https on an allowed host, under the allowed path (whole segments only),
/// with no userinfo and no explicit port.
fn link_allowed(url: &str) -> bool {
    let Ok(u) = tauri::Url::parse(url) else {
        return false;
    };
    if u.scheme() != "https"
        || !u.username().is_empty()
        || u.password().is_some()
        || u.port().is_some()
    {
        return false;
    }
    let Some(host) = u.host_str() else {
        return false;
    };
    ALLOWED_LINKS.iter().any(|(h, prefix)| {
        host == *h
            && (*prefix == "/"
                || u.path() == *prefix
                || u.path()
                    .strip_prefix(prefix)
                    .is_some_and(|r| r.starts_with('/')))
    })
}

/// Open an allow-listed link in the default browser.
#[tauri::command]
pub async fn open_external(app: AppHandle, url: String) -> CmdResult<()> {
    if !link_allowed(&url) {
        return Err("That link is not allowed".into());
    }
    app.opener()
        .open_url(url, None::<&str>)
        .map_err(|e| e.to_string())
}

/// The anchor a freshly opened settings page should scroll to, once.
#[tauri::command]
pub async fn take_settings_anchor() -> CmdResult<Option<String>> {
    Ok(window::take_pending_anchor())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_preview_shape() {
        let v = serde_json::to_value(aks_core::build_prompt("Hi.", &["Qwen".to_string()])).unwrap();
        assert_eq!(v["prompt"], "Hi. Qwen.");
        assert_eq!(v["dropped"], 0);
        assert!(v["chars"].is_u64());
        let none = serde_json::to_value(aks_core::build_prompt("", &[])).unwrap();
        assert!(none["prompt"].is_null());
    }

    #[test]
    fn history_view_shape() {
        let v = serde_json::to_value(HistoryView {
            entries: vec![],
            enabled: true,
            keep_audio: false,
            current_model: None,
        })
        .unwrap();
        assert_eq!(v["entries"], serde_json::json!([]));
        assert_eq!(v["enabled"], true);
        assert_eq!(v["keep_audio"], false);
        assert!(v["current_model"].is_null());
    }

    #[test]
    fn default_rules_serialize_as_app_mode() {
        let v = serde_json::to_value(AppStylesConfig::default().rules).unwrap();
        assert_eq!(v[0]["mode"], "raw");
        assert!(v[0]["app"].is_string());
    }

    #[test]
    fn permission_names() {
        assert_eq!(
            parse_permission("input_monitoring"),
            Ok(Permission::InputMonitoring)
        );
        assert!(parse_permission("camera").is_err());
    }
}

#[cfg(test)]
mod link_tests {
    use super::link_allowed;

    #[test]
    fn allowed_links() {
        assert!(link_allowed(
            "https://aks-whisper.akshitdg-7564.workers.dev"
        ));
        assert!(link_allowed(
            "https://aks-whisper.akshitdg-7564.workers.dev/docs?x=1"
        ));
        assert!(link_allowed(
            "https://github.com/ashthejuan/aks_whisper/releases"
        ));
        assert!(link_allowed(
            "https://github.com/ashthejuan/aks_whisper/releases/tag/v1.2.3"
        ));
    }

    #[test]
    fn rejected_links() {
        for url in [
            "https://github.com/ashthejuan/aks_whisper/releases.evil.com",
            "https://github.com/ashthejuan/aks_whisper/releases-x",
            "https://github.com/ashthejuan/aks_whisper",
            "https://aks-whisper.akshitdg-7564.workers.dev@evil.com/",
            "https://user:pw@aks-whisper.akshitdg-7564.workers.dev/",
            "https://evil.com/?https://aks-whisper.akshitdg-7564.workers.dev",
            "http://aks-whisper.akshitdg-7564.workers.dev/",
            "http://github.com/ashthejuan/aks_whisper/releases",
            "https://aks-whisper.akshitdg-7564.workers.dev:8443/",
            "https://aks-whisper.akshitdg-7564.workers.dev.evil.com",
            "file:///etc/passwd",
            "not a url",
        ] {
            assert!(!link_allowed(url), "{url}");
        }
    }
}
