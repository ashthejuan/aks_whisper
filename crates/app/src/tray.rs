//! Menu-bar (macOS) / system-tray (Windows) icon and menu.

use std::sync::Mutex;
use std::time::Duration;

use aks_core::{PipelineState, RewriteMode, TextSink};
use tauri::image::Image;
use tauri::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::{TrayIcon, TrayIconBuilder};
use tauri::{AppHandle, Manager, Wry};
use tauri_plugin_clipboard_manager::ClipboardExt;

use crate::app::{self, AppState, UiMsg, lock};
use crate::mic::{DeviceRow, MicChoice};
use crate::sink::AppSink;
use crate::status::Glyph;
use crate::{llm, settings, window};

const ID_COPY: &str = "copy-last";
const ID_SETTINGS: &str = "settings";
const ID_UPDATE: &str = "update-app";
const ID_HISTORY: &str = "history";
const ID_RECENT_PREFIX: &str = "recent:";
const ID_MIC_DEFAULT: &str = "mic:default";
const ID_MIC_PREFIX: &str = "mic:dev:";
/// Characters of a transcript shown in a Recent row.
const RECENT_LABEL_CHARS: usize = 40;
/// Wait for the tray menu to close before pasting.
const MENU_CLOSE_WAIT: Duration = Duration::from_millis(150);
const ID_PERMISSIONS: &str = "permissions";
const ID_QUIT: &str = "quit";
const ID_MODE_RAW: &str = "mode-raw";
const ID_MODE_CLEAN: &str = "mode-clean";
const ID_MODE_STRUCTURED: &str = "mode-structured";

/// Label for a Recent row: the first 40 characters on one line, with an ellipsis if cut.
pub fn recent_label(text: &str) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= RECENT_LABEL_CHARS {
        return flat;
    }
    let cut: String = flat.chars().take(RECENT_LABEL_CHARS).collect();
    format!("{}…", cut.trim_end())
}

/// The history entry id a menu id re-pastes.
fn recent_id(menu_id: &str) -> Option<&str> {
    menu_id.strip_prefix(ID_RECENT_PREFIX)
}

fn mic_menu_id(choice: &MicChoice) -> String {
    match choice {
        MicChoice::Default => ID_MIC_DEFAULT.to_string(),
        MicChoice::Named(n) => format!("{ID_MIC_PREFIX}{n}"),
    }
}

fn mic_choice_for_id(id: &str) -> Option<MicChoice> {
    if id == ID_MIC_DEFAULT {
        return Some(MicChoice::Default);
    }
    id.strip_prefix(ID_MIC_PREFIX)
        .map(|n| MicChoice::Named(n.to_string()))
}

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
    menu: Menu<Wry>,
    update_item: MenuItem<Wry>,
    update_shown: Mutex<bool>,
    status_item: MenuItem<Wry>,
    copy_item: MenuItem<Wry>,
    recent_menu: Submenu<Wry>,
    mic_menu: Submenu<Wry>,
    shown: Mutex<Option<Shown>>,
    shown_recent: Mutex<Option<Vec<(String, String)>>>,
    shown_mics: Mutex<Option<Vec<DeviceRow>>>,
}

impl Tray {
    /// Create the tray icon and its menu; also returns the rewrite-mode items (checked for
    /// `mode`), which other threads update.
    pub fn build(app: &AppHandle, mode: RewriteMode) -> tauri::Result<(Tray, ModeMenu)> {
        let status_item = MenuItem::with_id(app, "status", "Starting…", false, None::<&str>)?;
        let copy_item =
            MenuItem::with_id(app, ID_COPY, "Copy last transcript", false, None::<&str>)?;
        let settings = MenuItem::with_id(app, ID_SETTINGS, "Settings…", true, None::<&str>)?;
        let update_item = MenuItem::with_id(app, ID_UPDATE, "Update App", true, None::<&str>)?;
        let quit = MenuItem::with_id(app, ID_QUIT, "Quit aks_whisper", true, None::<&str>)?;
        let modes = ModeMenu::build(app, mode)?;
        let [(_, raw), (_, clean), (_, structured)] = &modes.items;
        let mode_menu = Submenu::with_items(app, "Rewrite mode", true, &[raw, clean, structured])?;
        let recent_menu = Submenu::with_id(app, "recent", "Recent", true)?;
        recent_menu.append(&empty_recent_item(app)?)?;
        let history = MenuItem::with_id(app, ID_HISTORY, "History…", true, None::<&str>)?;
        let mic_menu = Submenu::with_id(app, "microphone", "Microphone", true)?;
        mic_menu.append(&CheckMenuItem::with_id(
            app,
            ID_MIC_DEFAULT,
            "System default",
            true,
            true,
            None::<&str>,
        )?)?;
        let menu = Menu::new(app)?;
        menu.append(&status_item)?;
        menu.append(&copy_item)?;
        menu.append(&recent_menu)?;
        menu.append(&history)?;
        menu.append(&PredefinedMenuItem::separator(app)?)?;
        menu.append(&mode_menu)?;
        menu.append(&mic_menu)?;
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
            menu,
            update_item,
            update_shown: Mutex::new(false),
            status_item,
            copy_item,
            recent_menu,
            mic_menu,
            shown: Mutex::new(None),
            shown_recent: Mutex::new(None),
            shown_mics: Mutex::new(None),
        };
        Ok((tray, modes))
    }

    /// Show the "Update App (vX.Y.Z)…" item right above "Settings…" (`Some(label)`) or remove
    /// it (`None`).
    pub fn set_update_item(&self, label: Option<&str>) {
        let mut shown = lock(&self.update_shown);
        let result = match label {
            Some(text) => {
                let _ = self.update_item.set_text(text);
                if *shown {
                    Ok(())
                } else {
                    self.menu_position(ID_SETTINGS)
                        .map_or(Ok(()), |at| self.menu.insert(&self.update_item, at))
                        .map(|()| *shown = true)
                }
            }
            None if *shown => self.menu.remove(&self.update_item).map(|()| *shown = false),
            None => Ok(()),
        };
        if let Err(e) = result {
            tracing::warn!("tray update item failed: {e}");
        }
    }

    /// Index of the top-level menu item with `id`.
    fn menu_position(&self, id: &str) -> Option<usize> {
        let items = self.menu.items().ok()?;
        items.iter().position(|i| i.id().as_ref() == id)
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

fn empty_recent_item(app: &AppHandle) -> tauri::Result<MenuItem<Wry>> {
    MenuItem::with_id(
        app,
        "recent-empty",
        "No dictations yet",
        false,
        None::<&str>,
    )
}

/// Replace the items of `menu` on the main thread with those `build` makes.
fn rebuild_submenu<F>(app: &AppHandle, menu: &Submenu<Wry>, name: &'static str, build: F)
where
    F: FnOnce(&AppHandle) -> tauri::Result<Vec<Box<dyn tauri::menu::IsMenuItem<Wry>>>>
        + Send
        + 'static,
{
    let menu = menu.clone();
    let handle = app.clone();
    let queued = app.run_on_main_thread(move || {
        let result = (|| -> tauri::Result<()> {
            let items = build(&handle)?;
            for old in menu.items()? {
                menu.remove(&old)?;
            }
            for item in &items {
                menu.append(item.as_ref())?;
            }
            Ok(())
        })();
        if let Err(e) = result {
            tracing::warn!("tray {name} menu update failed: {e}");
        }
    });
    if let Err(e) = queued {
        tracing::warn!("tray {name} menu update not queued: {e}");
    }
}

impl Tray {
    /// Forget what the submenus show so the next sync rebuilds them (a click may have
    /// toggled a check item natively).
    pub fn invalidate_menus(&self) {
        *lock(&self.shown_recent) = None;
        *lock(&self.shown_mics) = None;
    }

    /// Show the newest dictations `(id, label)` in the Recent submenu; no-op when unchanged.
    pub fn sync_recent(&self, app: &AppHandle, items: Vec<(String, String)>) {
        {
            let mut shown = lock(&self.shown_recent);
            if shown.as_ref() == Some(&items) {
                return;
            }
            *shown = Some(items.clone());
        }
        rebuild_submenu(app, &self.recent_menu, "recent", move |app| {
            if items.is_empty() {
                return Ok(vec![Box::new(empty_recent_item(app)?) as Box<_>]);
            }
            items
                .iter()
                .map(|(id, label)| {
                    MenuItem::with_id(
                        app,
                        format!("{ID_RECENT_PREFIX}{id}"),
                        label,
                        true,
                        None::<&str>,
                    )
                    .map(|i| Box::new(i) as Box<dyn tauri::menu::IsMenuItem<Wry>>)
                })
                .collect()
        });
    }

    /// Show the microphone choices; no-op when unchanged.
    pub fn sync_mics(&self, app: &AppHandle, rows: Vec<DeviceRow>) {
        {
            let mut shown = lock(&self.shown_mics);
            if shown.as_ref() == Some(&rows) {
                return;
            }
            *shown = Some(rows.clone());
        }
        rebuild_submenu(app, &self.mic_menu, "microphone", move |app| {
            rows.iter()
                .map(|r| {
                    CheckMenuItem::with_id(
                        app,
                        mic_menu_id(&r.choice),
                        &r.label,
                        true,
                        r.checked,
                        None::<&str>,
                    )
                    .map(|i| Box::new(i) as Box<dyn tauri::menu::IsMenuItem<Wry>>)
                })
                .collect()
        });
    }
}

/// Switch the microphone off the main thread (it saves the config and rebuilds the mic).
fn select_mic(app: &AppHandle, choice: MicChoice) {
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-mic-switch".into())
        .spawn(move || {
            let device = match choice {
                MicChoice::Default => None,
                MicChoice::Named(n) => Some(n),
            };
            let result = app::update_config(&app, |c| c.audio.device = device);
            if let Some(state) = app.try_state::<AppState>() {
                if let Err(e) = result {
                    tracing::warn!("microphone switch failed: {e}");
                    let _ = state
                        .ui
                        .send(UiMsg::Notice(format!("Could not switch microphone: {e}")));
                }
                // The clicked item flipped itself: redraw from the saved config.
                let _ = state.ui.send(UiMsg::RebuildMenus);
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("cannot start the microphone switch: {e}");
    }
}

/// Paste history entry `id` into the app in front, or copy it when pasting cannot reach
/// another app (our own window is in front, the pipeline is busy, insertion fails).
fn repaste(app: &AppHandle, id: &str) {
    let app = app.clone();
    let id = id.to_string();
    let spawned = std::thread::Builder::new()
        .name("aks-repaste".into())
        .spawn(move || {
            let Some(state) = app.try_state::<AppState>() else {
                return;
            };
            let notice = |m: String| {
                let _ = state.ui.send(UiMsg::Notice(m));
            };
            let Some(text) = state
                .history
                .with(|h| h.get(&id).map(|e| e.text.clone()))
                .flatten()
            else {
                notice("That dictation is no longer in the history".into());
                return;
            };
            if state.pipeline.state() != PipelineState::Idle {
                notice("Busy — try again in a moment".into());
                return;
            }
            std::thread::sleep(MENU_CLOSE_WAIT);
            let copy_notice = format!("Copied — paste with {}", paste_hint());
            if aks_platform::frontmost_is_self() || state.pipeline.state() != PipelineState::Idle {
                copy_to_clipboard(&app, &state, text, &copy_notice);
                return;
            }
            let cfg = lock(&state.config).clone();
            let mut sink = AppSink::new(settings::insert_options(&cfg));
            match sink.insert(&text) {
                Ok(()) => tracing::info!(chars = text.chars().count(), "re-pasted from history"),
                Err(e) => {
                    tracing::warn!("re-paste failed: {e:#}");
                    copy_to_clipboard(&app, &state, text, &copy_notice);
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("cannot start the re-paste: {e}");
    }
}

fn paste_hint() -> &'static str {
    if cfg!(target_os = "macos") {
        "\u{2318}V"
    } else {
        "Ctrl+V"
    }
}

fn copy_to_clipboard(app: &AppHandle, state: &AppState, text: String, ok_notice: &str) {
    match app.clipboard().write_text(text) {
        Ok(()) => {
            let _ = state.ui.send(UiMsg::Notice(ok_notice.to_string()));
        }
        Err(e) => {
            tracing::warn!("clipboard write failed: {e}");
            let _ = state.ui.send(UiMsg::Notice(format!("Could not copy: {e}")));
        }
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
    if let Some(id) = recent_id(event.id().as_ref()) {
        repaste(app, id);
        return;
    }
    if let Some(choice) = mic_choice_for_id(event.id().as_ref()) {
        select_mic(app, choice);
        return;
    }
    match event.id().as_ref() {
        ID_COPY => copy_last(app),
        ID_HISTORY => window::open_history_async(app),
        ID_SETTINGS => window::open_settings_async(app),
        ID_UPDATE => window::open_settings_at_async(app, window::ABOUT_ANCHOR),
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
    fn recent_labels() {
        assert_eq!(recent_label("hello world"), "hello world");
        assert_eq!(
            recent_label("  line one\n\nline   two\t"),
            "line one line two"
        );
        let long = "word ".repeat(20);
        let l = recent_label(&long);
        assert!(l.ends_with('…') && l.chars().count() <= RECENT_LABEL_CHARS + 1);
        let exact = "a".repeat(RECENT_LABEL_CHARS);
        assert_eq!(recent_label(&exact), exact);
        assert_eq!(recent_label(&format!("{exact}b")), format!("{exact}…"));
        // Multi-byte characters are cut on character boundaries.
        assert!(recent_label(&"é".repeat(100)).starts_with("éé"));
        assert_eq!(recent_label(""), "");
    }

    #[test]
    fn menu_id_round_trips() {
        for c in [MicChoice::Default, MicChoice::Named("USB Mic: 2".into())] {
            assert_eq!(mic_choice_for_id(&mic_menu_id(&c)), Some(c));
        }
        assert_eq!(mic_choice_for_id(ID_QUIT), None);
        assert_eq!(recent_id("recent:abc-1"), Some("abc-1"));
        assert_eq!(recent_id(ID_COPY), None);
    }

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
