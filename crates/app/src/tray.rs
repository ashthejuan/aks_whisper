//! Menu-bar (macOS) / system-tray (Windows) icon and menu.

use std::sync::Mutex;

use tauri::image::Image;
use tauri::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tauri::tray::{TrayIcon, TrayIconBuilder};
use tauri::{AppHandle, Manager, Wry};
use tauri_plugin_clipboard_manager::ClipboardExt;

use crate::app::{self, AppState, UiMsg, lock};
use crate::status::Glyph;
use crate::window;

const ID_COPY: &str = "copy-last";
const ID_SETTINGS: &str = "settings";
const ID_PERMISSIONS: &str = "permissions";
const ID_QUIT: &str = "quit";

// macOS: black template glyphs (the system tints them). Windows: white glyph on a dark tile.
#[cfg(target_os = "macos")]
mod art {
    pub const IDLE: &[u8] = include_bytes!("../icons/tray-idle.png");
    pub const RECORDING: &[u8] = include_bytes!("../icons/tray-recording.png");
    pub const BUSY: &[u8] = include_bytes!("../icons/tray-busy.png");
    pub const ERROR: &[u8] = include_bytes!("../icons/tray-error.png");
}
#[cfg(not(target_os = "macos"))]
mod art {
    pub const IDLE: &[u8] = include_bytes!("../icons/tray-idle-win.png");
    pub const RECORDING: &[u8] = include_bytes!("../icons/tray-recording-win.png");
    pub const BUSY: &[u8] = include_bytes!("../icons/tray-busy-win.png");
    pub const ERROR: &[u8] = include_bytes!("../icons/tray-error-win.png");
}

fn image(glyph: Glyph) -> tauri::Result<Image<'static>> {
    Image::from_bytes(match glyph {
        Glyph::Idle => art::IDLE,
        Glyph::Recording => art::RECORDING,
        Glyph::Busy => art::BUSY,
        Glyph::Error => art::ERROR,
    })
}

/// What the tray currently shows, to skip redundant updates.
#[derive(Clone, PartialEq)]
struct Shown {
    line: String,
    glyph: Glyph,
    has_text: bool,
}

/// The tray icon plus the handles needed to update it.
pub struct Tray {
    icon: TrayIcon,
    status_item: MenuItem<Wry>,
    copy_item: MenuItem<Wry>,
    shown: Mutex<Option<Shown>>,
}

impl Tray {
    /// Create the tray icon and its menu.
    pub fn build(app: &AppHandle) -> tauri::Result<Tray> {
        let status_item = MenuItem::with_id(app, "status", "Starting…", false, None::<&str>)?;
        let copy_item =
            MenuItem::with_id(app, ID_COPY, "Copy last transcript", false, None::<&str>)?;
        let settings = MenuItem::with_id(app, ID_SETTINGS, "Settings…", true, None::<&str>)?;
        let quit = MenuItem::with_id(app, ID_QUIT, "Quit aks_whisper", true, None::<&str>)?;
        let menu = Menu::new(app)?;
        menu.append(&status_item)?;
        menu.append(&copy_item)?;
        menu.append(&PredefinedMenuItem::separator(app)?)?;
        menu.append(&settings)?;
        if cfg!(target_os = "macos") {
            let perms = MenuItem::with_id(app, ID_PERMISSIONS, "Permissions…", true, None::<&str>)?;
            menu.append(&perms)?;
        }
        menu.append(&PredefinedMenuItem::separator(app)?)?;
        menu.append(&quit)?;

        let icon = TrayIconBuilder::with_id("main")
            // Template on macOS (tinted by the system); a plain icon elsewhere.
            .icon_templated(image(Glyph::Idle)?)
            .tooltip("aks_whisper")
            .menu(&menu)
            .show_menu_on_left_click(true)
            .on_menu_event(on_menu_event)
            .build(app)?;
        Ok(Tray {
            icon,
            status_item,
            copy_item,
            shown: Mutex::new(None),
        })
    }

    /// Show `line` in the menu/tooltip, switch the icon to `glyph`, and enable "Copy last
    /// transcript" when there is one.
    pub fn update(&self, line: &str, glyph: Glyph, has_text: bool) {
        let next = Shown {
            line: line.to_string(),
            glyph,
            has_text,
        };
        let mut shown = lock(&self.shown);
        let old = shown.as_ref();
        if old.map(|s| s.glyph) != Some(glyph) {
            match image(glyph) {
                Ok(img) => {
                    if let Err(e) = self.icon.set_icon_templated(Some(img)) {
                        tracing::warn!("tray icon update failed: {e}");
                    }
                }
                Err(e) => tracing::warn!("tray image: {e}"),
            }
        }
        if old.map(|s| s.line.as_str()) != Some(line) {
            let _ = self.status_item.set_text(line);
            let _ = self.icon.set_tooltip(Some(format!("aks_whisper — {line}")));
        }
        if old.map(|s| s.has_text) != Some(has_text) {
            let _ = self.copy_item.set_enabled(has_text);
        }
        *shown = Some(next);
    }
}

/// Copy the last transcript (inserted or failed) to the clipboard.
fn copy_last(app: &AppHandle) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    let text = lock(&state.last_text).clone();
    let Some(text) = text else { return };
    match app.clipboard().write_text(text) {
        Ok(()) => {
            let _ = state
                .ui
                .send(UiMsg::Notice("Last transcript copied".into()));
        }
        Err(e) => {
            tracing::warn!("clipboard write failed: {e}");
            let _ = state.ui.send(UiMsg::Notice(format!("Could not copy: {e}")));
        }
    }
}

fn on_menu_event(app: &AppHandle, event: MenuEvent) {
    match event.id().as_ref() {
        ID_COPY => copy_last(app),
        ID_SETTINGS => window::open_settings_async(app),
        ID_PERMISSIONS => window::open_onboarding_async(app),
        ID_QUIT => {
            tracing::info!("quit from tray");
            app::quit(app);
        }
        _ => {}
    }
}
