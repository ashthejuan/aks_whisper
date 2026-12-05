//! Menu-bar (macOS) / system-tray (Windows) icon and menu.

use std::sync::Mutex;

use aks_core::RewriteMode;
use tauri::image::Image;
use tauri::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::{TrayIcon, TrayIconBuilder};
use tauri::{AppHandle, Manager, Wry};
use tauri_plugin_clipboard_manager::ClipboardExt;

use crate::app::{self, AppState, UiMsg, lock};
use crate::status::Glyph;
use crate::{llm, window};

const ID_COPY: &str = "copy-last";
const ID_SETTINGS: &str = "settings";
const ID_PERMISSIONS: &str = "permissions";
const ID_QUIT: &str = "quit";
const ID_MODE_RAW: &str = "mode-raw";
const ID_MODE_CLEAN: &str = "mode-clean";
const ID_MODE_STRUCTURED: &str = "mode-structured";

/// The rewrite mode a menu id selects.
fn mode_for_id(id: &str) -> Option<RewriteMode> {
    match id {
        ID_MODE_RAW => Some(RewriteMode::Raw),
        ID_MODE_CLEAN => Some(RewriteMode::Clean),
        ID_MODE_STRUCTURED => Some(RewriteMode::Structured),
        _ => None,
    }
}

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

/// The "Rewrite mode" check items; exactly one is checked.
pub struct ModeMenu {
    items: [(RewriteMode, CheckMenuItem<Wry>); 3],
}

impl ModeMenu {
    fn build(app: &AppHandle, current: RewriteMode) -> tauri::Result<Self> {
        let item = |id: &str, label: &str, mode: RewriteMode| {
            CheckMenuItem::with_id(app, id, label, true, mode == current, None::<&str>)
                .map(|i| (mode, i))
        };
        Ok(Self {
            items: [
                item(ID_MODE_RAW, "Raw", RewriteMode::Raw)?,
                item(ID_MODE_CLEAN, "Clean", RewriteMode::Clean)?,
                item(ID_MODE_STRUCTURED, "Structured", RewriteMode::Structured)?,
            ],
        })
    }

    /// Check `mode`'s item and uncheck the others.
    pub fn set(&self, mode: RewriteMode) {
        for (m, item) in &self.items {
            if let Err(e) = item.set_checked(*m == mode) {
                tracing::warn!("tray mode check update failed: {e}");
            }
        }
    }
}

/// The tray icon plus the handles needed to update it.
pub struct Tray {
    icon: TrayIcon,
    status_item: MenuItem<Wry>,
    copy_item: MenuItem<Wry>,
    shown: Mutex<Option<Shown>>,
}

impl Tray {
    /// Create the tray icon and its menu; also returns the rewrite-mode items (checked for
    /// `mode`), which other threads update.
    pub fn build(app: &AppHandle, mode: RewriteMode) -> tauri::Result<(Tray, ModeMenu)> {
        let status_item = MenuItem::with_id(app, "status", "Starting…", false, None::<&str>)?;
        let copy_item =
            MenuItem::with_id(app, ID_COPY, "Copy last transcript", false, None::<&str>)?;
        let settings = MenuItem::with_id(app, ID_SETTINGS, "Settings…", true, None::<&str>)?;
        let quit = MenuItem::with_id(app, ID_QUIT, "Quit aks_whisper", true, None::<&str>)?;
        let modes = ModeMenu::build(app, mode)?;
        let [(_, raw), (_, clean), (_, structured)] = &modes.items;
        let mode_menu = Submenu::with_items(app, "Rewrite mode", true, &[raw, clean, structured])?;
        let menu = Menu::new(app)?;
        menu.append(&status_item)?;
        menu.append(&copy_item)?;
        menu.append(&mode_menu)?;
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
        let tray = Tray {
            icon,
            status_item,
            copy_item,
            shown: Mutex::new(None),
        };
        Ok((tray, modes))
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

/// Switch the rewrite mode off the main thread (it saves the config).
fn select_mode(app: &AppHandle, mode: RewriteMode) {
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-mode".into())
        .spawn(move || {
            if let Err(e) = llm::set_mode(&app, mode)
                && let Some(state) = app.try_state::<AppState>()
            {
                tracing::warn!("rewrite mode switch failed: {e}");
                // The menu flipped the clicked item itself: show the saved mode again.
                let saved = lock(&state.config).rewrite.mode;
                state.mode_menu.set(saved);
                let _ = state
                    .ui
                    .send(UiMsg::Notice(format!("Could not switch mode: {e}")));
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("cannot start the mode switch: {e}");
    }
}

fn on_menu_event(app: &AppHandle, event: MenuEvent) {
    if let Some(mode) = mode_for_id(event.id().as_ref()) {
        select_mode(app, mode);
        return;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_ids() {
        assert_eq!(mode_for_id(ID_MODE_RAW), Some(RewriteMode::Raw));
        assert_eq!(mode_for_id(ID_MODE_CLEAN), Some(RewriteMode::Clean));
        assert_eq!(
            mode_for_id(ID_MODE_STRUCTURED),
            Some(RewriteMode::Structured)
        );
        assert_eq!(mode_for_id(ID_QUIT), None);
    }
}
