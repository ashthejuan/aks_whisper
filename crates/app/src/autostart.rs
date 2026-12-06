//! Start at login. The OS registration (LaunchAgent on macOS, Run key on Windows) is the
//! source of truth; nothing is stored in the config. Dev builds register the dev binary.

use tauri::{AppHandle, Wry};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt};

/// The plugin. A LaunchAgent avoids the Automation prompt AppleScript login items cause.
pub fn plugin() -> tauri::plugin::TauriPlugin<Wry> {
    tauri_plugin_autostart::init(MacosLauncher::LaunchAgent, None)
}

pub fn is_enabled(app: &AppHandle) -> Result<bool, String> {
    app.autolaunch().is_enabled().map_err(|e| e.to_string())
}

/// Register or unregister. Skips the OS call when it is already in the wanted state.
pub fn set_enabled(app: &AppHandle, enabled: bool) -> Result<(), String> {
    let manager = app.autolaunch();
    if manager.is_enabled().map_err(|e| e.to_string())? == enabled {
        return Ok(());
    }
    if enabled {
        manager.enable()
    } else {
        manager.disable()
    }
    .map_err(|e| e.to_string())
}
