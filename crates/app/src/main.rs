//! aks_whisper desktop app: hold a hotkey, speak, release, and the transcript is pasted into
//! the focused field. Lives in the menu bar (macOS) / system tray (Windows).

// No console window on Windows release builds.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod commands;
mod downloads;
mod hotkeys;
mod llm;
mod mic;
mod model;
mod models;
mod secrets;
mod settings;
mod sink;
mod sound;
mod status;
mod tray;
mod window;

use tauri::RunEvent;

fn init_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}

fn run() -> tauri::Result<()> {
    let app = tauri::Builder::default()
        // Must be first: a second launch focuses the running instance instead of installing
        // a second set of hooks.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            window::open_settings_async(app);
        }))
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_clipboard_manager::init())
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
    init_logging();
    run().expect("error while running aks_whisper");
}
