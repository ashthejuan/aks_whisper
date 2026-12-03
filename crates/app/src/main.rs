//! aks_whisper desktop app: hold a hotkey, speak, release, and the transcript is pasted into
//! the focused field. Lives in the menu bar (macOS) / system tray (Windows).

// No console window on Windows release builds.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod commands;
mod hotkeys;
mod mic;
mod model;
mod settings;
mod sound;
mod status;
mod tray;
mod window;

use tauri::{Manager, RunEvent};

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
        .invoke_handler(tauri::generate_handler![
            commands::get_config,
            commands::save_config,
            commands::validate_hotkey,
            commands::suspend_hotkeys,
            commands::list_devices,
            commands::permission_status,
            commands::request_permission,
            commands::open_permission_settings,
            commands::pick_model_file,
            commands::pipeline_state,
            commands::finish_onboarding,
            commands::open_settings,
            commands::open_onboarding,
        ])
        .setup(app::setup)
        .build(tauri::generate_context!())?;

    app.run(|handle, event| match event {
        // Closing the last window must not quit a tray app; Quit from the tray passes a code.
        RunEvent::ExitRequested {
            code: None, api, ..
        } => api.prevent_exit(),
        RunEvent::Exit => {
            if let Some(state) = handle.try_state::<app::AppState>() {
                tracing::info!("shutting down pipeline");
                state.pipeline.clone().shutdown();
            }
        }
        _ => {}
    });
    Ok(())
}

fn main() {
    init_logging();
    run().expect("error while running aks_whisper");
}
