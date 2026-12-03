//! The settings and onboarding windows, created on demand and reused while open.
//!
//! These are ordinary focusable windows; the (future) dictation overlay is not one of them.

use tauri::{AppHandle, Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent};

use crate::app::AppState;

pub const SETTINGS: &str = "settings";
pub const ONBOARDING: &str = "onboarding";

/// Open (or focus) the settings window.
pub fn open_settings(app: &AppHandle) -> tauri::Result<()> {
    let (win, created) = open(
        app,
        SETTINGS,
        "aks_whisper Settings",
        "settings.html",
        560.0,
        640.0,
    )?;
    if !created {
        return Ok(());
    }
    // Recording a shortcut suspends the hotkeys; make sure closing the window resumes them.
    let handle = app.clone();
    win.on_window_event(move |ev| {
        if matches!(ev, WindowEvent::Destroyed)
            && let Some(state) = handle.try_state::<AppState>()
        {
            state.hotkey_ctx.set_suspended(false);
        }
    });
    Ok(())
}

/// Open (or focus) the onboarding / permissions window.
pub fn open_onboarding(app: &AppHandle) -> tauri::Result<()> {
    open(
        app,
        ONBOARDING,
        "Set up aks_whisper",
        "onboarding.html",
        560.0,
        600.0,
    )
    .map(|_| ())
}

/// Open settings without blocking the caller (window creation is async-safe off the main
/// thread; on Windows creating a webview inside a main-thread handler can deadlock).
pub fn open_settings_async(app: &AppHandle) {
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        if let Err(e) = open_settings(&app) {
            tracing::error!("cannot open settings: {e}");
        }
    });
}

/// Like [`open_settings_async`] for the onboarding window.
pub fn open_onboarding_async(app: &AppHandle) {
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        if let Err(e) = open_onboarding(&app) {
            tracing::error!("cannot open permissions window: {e}");
        }
    });
}

fn open(
    app: &AppHandle,
    label: &str,
    title: &str,
    page: &str,
    width: f64,
    height: f64,
) -> tauri::Result<(WebviewWindow, bool)> {
    if let Some(win) = app.get_webview_window(label) {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
        return Ok((win, false));
    }
    let win = WebviewWindowBuilder::new(app, label, WebviewUrl::App(page.into()))
        .title(title)
        .inner_size(width, height)
        .resizable(false)
        .maximizable(false)
        .minimizable(true)
        .center()
        .focused(true)
        .build()?;
    // Menu-bar apps are not frontmost by default; bring the new window forward.
    let _ = win.set_focus();
    Ok((win, true))
}
