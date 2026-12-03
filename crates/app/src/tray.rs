//! Menu-bar (macOS) / system-tray (Windows) icon and menu.

use std::sync::Mutex;

use tauri::image::Image;
use tauri::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tauri::tray::{TrayIcon, TrayIconBuilder};
use tauri::{AppHandle, Wry};

use crate::app::lock;
use crate::status::Glyph;
use crate::window;

const ID_SETTINGS: &str = "settings";
const ID_PERMISSIONS: &str = "permissions";
const ID_QUIT: &str = "quit";

// macOS: black template glyphs (the system tints them). Windows: white glyph on a dark tile.
#[cfg(target_os = "macos")]
mod art {
    pub const IDLE: &[u8] = include_bytes!("../icons/tray-idle.png");
    pub const RECORDING: &[u8] = include_bytes!("../icons/tray-recording.png");
    pub const BUSY: &[u8] = include_bytes!("../icons/tray-busy.png");
}
#[cfg(not(target_os = "macos"))]
mod art {
    pub const IDLE: &[u8] = include_bytes!("../icons/tray-idle-win.png");
    pub const RECORDING: &[u8] = include_bytes!("../icons/tray-recording-win.png");
    pub const BUSY: &[u8] = include_bytes!("../icons/tray-busy-win.png");
}

fn image(glyph: Glyph) -> tauri::Result<Image<'static>> {
    Image::from_bytes(match glyph {
        Glyph::Idle => art::IDLE,
        Glyph::Recording => art::RECORDING,
        Glyph::Busy => art::BUSY,
    })
}

/// The tray icon plus the handles needed to update it.
pub struct Tray {
    icon: TrayIcon,
    status_item: MenuItem<Wry>,
    /// Last rendered (line, glyph), to skip redundant updates.
    shown: Mutex<Option<(String, Glyph)>>,
}

impl Tray {
    /// Create the tray icon and its menu.
    pub fn build(app: &AppHandle) -> tauri::Result<Tray> {
        let status_item = MenuItem::with_id(app, "status", "Starting…", false, None::<&str>)?;
        let settings = MenuItem::with_id(app, ID_SETTINGS, "Settings…", true, None::<&str>)?;
        let quit = MenuItem::with_id(app, ID_QUIT, "Quit aks_whisper", true, None::<&str>)?;
        let sep1 = PredefinedMenuItem::separator(app)?;
        let sep2 = PredefinedMenuItem::separator(app)?;
        let menu = Menu::new(app)?;
        menu.append(&status_item)?;
        menu.append(&sep1)?;
        menu.append(&settings)?;
        if cfg!(target_os = "macos") {
            let perms = MenuItem::with_id(app, ID_PERMISSIONS, "Permissions…", true, None::<&str>)?;
            menu.append(&perms)?;
        }
        menu.append(&sep2)?;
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
            shown: Mutex::new(None),
        })
    }

    /// Show `line` in the menu/tooltip and switch the icon to `glyph`.
    pub fn update(&self, line: &str, glyph: Glyph) {
        let mut shown = lock(&self.shown);
        let (old_line, old_glyph) = match shown.as_ref() {
            Some((l, g)) => (Some(l.as_str()), Some(*g)),
            None => (None, None),
        };
        if old_glyph != Some(glyph) {
            match image(glyph) {
                Ok(img) => {
                    if let Err(e) = self.icon.set_icon_templated(Some(img)) {
                        tracing::warn!("tray icon update failed: {e}");
                    }
                }
                Err(e) => tracing::warn!("tray image: {e}"),
            }
        }
        if old_line != Some(line) {
            let _ = self.status_item.set_text(line);
            let _ = self.icon.set_tooltip(Some(format!("aks_whisper — {line}")));
        }
        *shown = Some((line.to_string(), glyph));
    }
}

fn on_menu_event(app: &AppHandle, event: MenuEvent) {
    match event.id().as_ref() {
        ID_SETTINGS => window::open_settings_async(app),
        ID_PERMISSIONS => window::open_onboarding_async(app),
        ID_QUIT => {
            tracing::info!("quit from tray");
            app.exit(0);
        }
        _ => {}
    }
}
