//! The settings, onboarding and history windows, created on demand and reused while open.
//!
//! These are ordinary focusable windows; the recording overlay (`overlay.rs`) is not one of
//! them and never goes through [`open`].
//!
//! Both windows accept dropped model files/folders: the native drag-drop handler stays on
//! (Tauri's default) and [`forward_drops`] re-emits drops to the window's own page as
//! `model-drag` / `model-drop` events (see the app command contract).

use std::sync::Mutex;

use serde::Serialize;
use tauri::{
    AppHandle, DragDropEvent, Emitter, EventTarget, Manager, WebviewUrl, WebviewWindow,
    WebviewWindowBuilder, WindowEvent,
};

use crate::app::AppState;

/// Event sent to a window while files are dragged over it.
pub const MODEL_DRAG: &str = "model-drag";
/// Event sent to a window when files are dropped on it.
pub const MODEL_DROP: &str = "model-drop";

/// Payload of [`MODEL_DRAG`]: `"enter"` (with position) or `"leave"`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DragPayload {
    pub state: &'static str,
    /// Logical (CSS px) position inside the window; 0 for `leave`.
    pub x: f64,
    pub y: f64,
}

/// Payload of [`MODEL_DROP`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DropPayload {
    /// Absolute paths of the dropped files and folders.
    pub paths: Vec<String>,
    /// Logical (CSS px) drop position inside the window, for hit-testing drop zones.
    pub x: f64,
    pub y: f64,
}

pub const SETTINGS: &str = "settings";
pub const ONBOARDING: &str = "onboarding";
pub const HISTORY: &str = "history";

/// Anchor of the "About & updates" chapter in the settings page.
pub const ABOUT_ANCHOR: &str = "about-chapter";
/// Event telling an open settings page to scroll to an anchor.
const SCROLL_EVENT: &str = "settings-scroll";
/// Anchor a freshly created settings page should scroll to; taken once by the page.
static PENDING_ANCHOR: Mutex<Option<String>> = Mutex::new(None);

/// Take the anchor stored for a new settings page (see [`open_settings_at`]).
pub fn take_pending_anchor() -> Option<String> {
    PENDING_ANCHOR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
}

/// Open (or focus) the settings window and scroll it to `anchor` (an element id). A page that
/// is not open yet picks the anchor up once loaded; an open one gets an event.
pub fn open_settings_at(app: &AppHandle, anchor: &str) -> tauri::Result<()> {
    if app.get_webview_window(SETTINGS).is_some() {
        let r = open_settings(app);
        let _ = app.emit_to(SETTINGS, SCROLL_EVENT, anchor);
        return r;
    }
    *PENDING_ANCHOR.lock().unwrap_or_else(|e| e.into_inner()) = Some(anchor.to_string());
    open_settings(app)
}

/// Like [`open_settings_at`] without blocking the caller (see [`open_settings_async`]).
pub fn open_settings_at_async(app: &AppHandle, anchor: &'static str) {
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        if let Err(e) = open_settings_at(&app, anchor) {
            tracing::error!("cannot open settings: {e}");
        }
    });
}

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
    forward_drops(&win);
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
    let (win, created) = open(
        app,
        ONBOARDING,
        "Set up aks_whisper",
        "onboarding.html",
        560.0,
        600.0,
    )?;
    if created {
        forward_drops(&win);
    }
    Ok(())
}

/// Open (or focus) the history window.
pub fn open_history(app: &AppHandle) -> tauri::Result<()> {
    open(
        app,
        HISTORY,
        "aks_whisper History",
        "history.html",
        560.0,
        640.0,
    )
    .map(|_| ())
}

/// Like [`open_settings_async`] for the history window.
pub fn open_history_async(app: &AppHandle) {
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        if let Err(e) = open_history(&app) {
            tracing::error!("cannot open history: {e}");
        }
    });
}

/// Re-emit native drag-drop events to the window's own page in logical coordinates.
fn forward_drops(win: &WebviewWindow) {
    let target = EventTarget::webview_window(win.label());
    let handle = win.clone();
    win.on_window_event(move |ev| {
        let WindowEvent::DragDrop(dd) = ev else {
            return;
        };
        let scale = handle.scale_factor().unwrap_or(1.0);
        match dd {
            DragDropEvent::Enter { position, .. } => {
                let p = position.to_logical::<f64>(scale);
                let payload = DragPayload {
                    state: "enter",
                    x: p.x,
                    y: p.y,
                };
                let _ = handle.emit_to(target.clone(), MODEL_DRAG, payload);
            }
            DragDropEvent::Leave => {
                let payload = DragPayload {
                    state: "leave",
                    x: 0.0,
                    y: 0.0,
                };
                let _ = handle.emit_to(target.clone(), MODEL_DRAG, payload);
            }
            DragDropEvent::Drop { paths, position } => {
                let p = position.to_logical::<f64>(scale);
                let payload = DropPayload {
                    paths: paths.iter().map(|p| p.display().to_string()).collect(),
                    x: p.x,
                    y: p.y,
                };
                tracing::debug!(count = payload.paths.len(), "files dropped");
                let _ = handle.emit_to(target.clone(), MODEL_DROP, payload);
            }
            // `Over` fires on every mouse move; the page does not need it.
            _ => {}
        }
    });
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
