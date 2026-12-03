//! Tauri commands invoked from the settings and onboarding windows.
//!
//! All are `async` so they run on the async runtime instead of the main thread (several
//! block briefly: device enumeration, opening the mic, registering shortcuts).

use aks_core::{Config, HotkeyMode};
use aks_platform::permissions::{self, Permission, PermissionState};
use serde::Serialize;
use tauri::{AppHandle, Manager, State};
use tauri_plugin_dialog::DialogExt;

use crate::app::{self, AppState, lock};
use crate::hotkeys;
use crate::status::StatusView;
use crate::window;

type CmdResult<T> = Result<T, String>;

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

#[tauri::command]
pub async fn get_config(state: State<'_, AppState>) -> CmdResult<Config> {
    Ok(lock(&state.config).clone())
}

#[tauri::command]
pub async fn save_config(app: AppHandle, config: Config) -> CmdResult<SaveResult> {
    let warnings = app::apply_config(&app, config)?;
    Ok(SaveResult { warnings })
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
    let p = permissions::status();
    // Input Monitoring may have just been granted: start the hook without a restart.
    if matches!(
        p.input_monitoring,
        PermissionState::Granted | PermissionState::NotApplicable
    ) {
        state.retry_hook();
    }
    Ok(Permissions {
        os: os_name(),
        microphone: p.microphone,
        accessibility: p.accessibility,
        input_monitoring: p.input_monitoring,
        secure_input: permissions::secure_input_enabled(),
        hook_running: lock(&state.hotkeys).hook_running(),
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

/// Native file picker for a model file. `None` when cancelled.
#[tauri::command]
pub async fn pick_model_file(app: AppHandle) -> CmdResult<Option<String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut dialog = app
        .dialog()
        .file()
        .set_title("Choose a Whisper model")
        .add_filter("Whisper model (ggml .bin)", &["bin"]);
    if let Some(win) = app.get_webview_window(window::SETTINGS) {
        dialog = dialog.set_parent(&win);
    }
    dialog.pick_file(move |path| {
        let _ = tx.send(path);
    });
    let picked = tauri::async_runtime::spawn_blocking(move || rx.recv().ok().flatten())
        .await
        .map_err(|e| e.to_string())?;
    Ok(picked
        .and_then(|p| p.into_path().ok())
        .map(|p| p.display().to_string()))
}

#[tauri::command]
pub async fn pipeline_state(state: State<'_, AppState>) -> CmdResult<StatusView> {
    Ok(state.view())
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
pub async fn open_onboarding(app: AppHandle) -> CmdResult<()> {
    window::open_onboarding(&app).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permission_names() {
        assert_eq!(
            parse_permission("input_monitoring"),
            Ok(Permission::InputMonitoring)
        );
        assert!(parse_permission("camera").is_err());
    }
}
