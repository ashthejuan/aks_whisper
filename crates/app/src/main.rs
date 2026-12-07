//! aks_whisper desktop app: hold a hotkey, speak, release, and the transcript is pasted into
//! the focused field. Lives in the menu bar (macOS) / system tray (Windows).

// No console window on Windows release builds.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod autostart;
mod commands;
mod downloads;
mod history;
mod hotkeys;
mod llm;
mod logs;
mod mic;
mod model;
mod models;
mod overlay;
mod secrets;
mod settings;
mod sink;
mod sound;
mod status;
mod tray;
mod updater;
mod window;

use tauri::RunEvent;

fn run() -> tauri::Result<()> {
    let builder = tauri::Builder::default()
        // Must be first: a second launch focuses the running instance instead of installing
        // a second set of hooks.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            window::open_settings_async(app);
        }))
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(autostart::plugin())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_opener::init());
    // Non-activating panel for the recording overlay (see `overlay.rs`).
    #[cfg(target_os = "macos")]
    let builder = builder.plugin(tauri_nspanel::init());
    let app = builder
        .invoke_handler(tauri::generate_handler![
            commands::get_config,
            commands::save_config,
            commands::validate_language,
            commands::validate_hotkey,
            commands::suspend_hotkeys,
            commands::list_devices,
            commands::permission_status,
            commands::request_permission,
            commands::open_permission_settings,
            commands::pick_model_path,
            commands::list_models,
            commands::inspect_model,
            commands::add_model,
            commands::update_model,
            commands::remove_model,
            commands::set_active_model,
            commands::test_endpoint,
            commands::scan_models,
            commands::default_models,
            commands::start_download,
            commands::cancel_download,
            commands::pipeline_state,
            commands::rewrite_status,
            commands::set_rewrite_mode,
            commands::finish_onboarding,
            commands::open_settings,
            commands::open_onboarding,
            commands::export_logs,
            commands::history_list,
            commands::history_copy,
            commands::history_delete,
            commands::history_clear,
            commands::history_retranscribe,
            commands::recent_apps,
            commands::open_history,
            commands::vocab_preview,
            commands::default_app_rules,
            commands::get_autostart,
            commands::set_autostart,
            commands::app_version,
            commands::update_status,
            commands::check_for_update,
            commands::install_update,
            commands::open_external,
            commands::take_settings_anchor,
        ])
        .setup(app::setup)
        .build(tauri::generate_context!())?;

    app.run(|handle, event| match event {
        // Closing the last window must not quit a tray app; Quit from the tray stops the
        // pipeline first (see `app::quit`) and then exits with a code.
        RunEvent::ExitRequested {
            code: None, api, ..
        } => api.prevent_exit(),
        // Any exit (after the tray's Quit this is a no-op): stop the pipeline and the
        // llama-server so it isn't orphaned.
        RunEvent::Exit => app::shutdown(handle),
        _ => {}
    });
    Ok(())
}

fn main() {
    logs::init();
    run().expect("error while running aks_whisper");
}
