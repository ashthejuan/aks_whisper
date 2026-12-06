//! The recording overlay: a small always-on-top pill with a level meter and the pipeline
//! state (Listening / Transcribing / Cleaning up / Pasting).
//!
//! **It must never take focus**, or the paste lands in the wrong window:
//! - macOS: the window is converted to a non-activating `NSPanel` (`tauri-nspanel`) that can
//!   never become key or main, shown with `orderFrontRegardless` and hidden with `orderOut:`.
//! - Windows: tao keeps `WS_EX_NOACTIVATE` (`focusable(false)`), `WS_EX_TOPMOST` and the
//!   click-through bits; we OR in `WS_EX_TOOLWINDOW` (no taskbar / Alt-Tab entry) and re-apply
//!   all three before every show, then show with `SW_SHOWNOACTIVATE` +
//!   `SetWindowPos(HWND_TOPMOST, SWP_NOACTIVATE)`.
//! - Elsewhere the overlay is never created.
//!
//! Tauri's `WebviewWindow::show()` / `set_focus()` are never called on it. The window is
//! created hidden at startup (when enabled) so showing it costs no creation latency.
//!
//! [`OverlayCtl`] is the pure state machine (pipeline events + config → [`Action`]s);
//! [`Overlay`] performs the actions: events to the page, native show/hide on the main
//! thread, and the ~30 Hz level pump that runs only while recording.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aks_core::{Config, OverlayConfig, OverlayPosition, PipelineEvent, PipelineState, RewriteMode};
use serde::Serialize;
use tauri::{AppHandle, Emitter};

use crate::app::{AppState, lock};

/// Window label (also listed in `capabilities/overlay.json`).
pub const LABEL: &str = "overlay";
/// `overlay-state` → overlay page: an [`OverlayPayload`].
pub const STATE_EVENT: &str = "overlay-state";
/// `overlay-level` → overlay page: `f32` 0..1 while recording.
pub const LEVEL_EVENT: &str = "overlay-level";

/// Window size in logical px. Wider than the pill: the rest is transparent and click-through,
/// and leaves room for the mode chip and the pill's shadow.
pub const SIZE: (f64, f64) = (320.0, 56.0);
/// Gap between the window and the work area's bottom edge (bottom_center).
const BOTTOM_MARGIN: f64 = 24.0;
/// Gap between the window and the work area's top edge (top_center).
const TOP_MARGIN: f64 = 12.0;
/// Offset of the window's top-left corner from the cursor (near_cursor).
const CURSOR_OFFSET: (f64, f64) = (16.0, 20.0);
/// Level pump period (≈30 Hz).
const LEVEL_EVERY: Duration = Duration::from_millis(33);
/// The page fades out (120 ms) before the native window is hidden.
const HIDE_DELAY: Duration = Duration::from_millis(180);

/// Where the window's top-left corner goes, in physical px.
///
/// `work_area` is `(x, y, width, height)` of the target monitor's work area (menu bar, dock
/// and taskbar excluded), `cursor` the cursor in the same coordinate space, `scale` that
/// monitor's scale factor. The result is always inside the work area (or at its top-left
/// corner when the window is larger than it).
pub fn overlay_origin(
    pos: OverlayPosition,
    work_area: (i32, i32, u32, u32),
    scale: f64,
    cursor: (f64, f64),
    size_logical: (f64, f64),
) -> (i32, i32) {
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    let (wx, wy) = (f64::from(work_area.0), f64::from(work_area.1));
    let (ww, wh) = (f64::from(work_area.2), f64::from(work_area.3));
    let (w, h) = (
        (size_logical.0 * scale).round(),
        (size_logical.1 * scale).round(),
    );
    let centred_x = wx + ((ww - w) / 2.0).floor();
    let (x, y) = match pos {
        OverlayPosition::BottomCenter => (centred_x, wy + wh - h - BOTTOM_MARGIN * scale),
        OverlayPosition::TopCenter => (centred_x, wy + TOP_MARGIN * scale),
        OverlayPosition::NearCursor => (
            cursor.0 + CURSOR_OFFSET.0 * scale,
            cursor.1 + CURSOR_OFFSET.1 * scale,
        ),
    };
    let clamp = |v: f64, lo: f64, span: f64, size: f64| {
        let hi = (lo + span - size).max(lo);
        if v.is_finite() { v.clamp(lo, hi) } else { lo }
    };
    (
        clamp(x, wx, ww, w).round() as i32,
        clamp(y, wy, wh, h).round() as i32,
    )
}

/// A visible overlay state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Recording,
    Transcribing,
    Rewriting,
    Inserting,
}

impl Phase {
    /// The `state` field of [`OverlayPayload`].
    pub fn key(self) -> &'static str {
        match self {
            Phase::Recording => "recording",
            Phase::Transcribing => "transcribing",
            Phase::Rewriting => "rewriting",
            Phase::Inserting => "inserting",
        }
    }

    /// What the pill says.
    pub fn label(self) -> &'static str {
        match self {
            Phase::Recording => "Listening",
            Phase::Transcribing => "Transcribing",
            Phase::Rewriting => "Cleaning up",
            Phase::Inserting => "Pasting",
        }
    }
}

/// The overlay phase for a pipeline state; `None` = hidden (Idle, Cancelled, Error).
pub fn phase_of(s: &PipelineState) -> Option<Phase> {
    match s {
        PipelineState::Recording => Some(Phase::Recording),
        PipelineState::Transcribing => Some(Phase::Transcribing),
        PipelineState::Rewriting => Some(Phase::Rewriting),
        PipelineState::Inserting => Some(Phase::Inserting),
        PipelineState::Idle | PipelineState::Cancelled | PipelineState::Error(_) => None,
    }
}

/// Payload of [`STATE_EVENT`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OverlayPayload {
    /// `recording` | `transcribing` | `rewriting` | `inserting` | `hidden`.
    pub state: &'static str,
    /// Text shown in the pill ("" when hidden).
    pub label: &'static str,
    /// Resolved mode of this dictation.
    pub mode: RewriteMode,
    /// A per-app rule changed the mode (the page then shows the mode chip).
    pub mode_overridden: bool,
    /// Pill alignment inside the window: `start` (near cursor) or `center`.
    pub align: &'static str,
}

/// What the runtime should do.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// Position, send the state, and show natively.
    Show(OverlayPayload),
    /// Send a new state to the already visible pill.
    Update(OverlayPayload),
    /// Send `hidden`, then hide natively after the fade.
    Hide,
    StartPump,
    StopPump,
}

/// Pure overlay state machine.
#[derive(Debug, Default)]
pub struct OverlayCtl {
    /// Phase currently shown (`None` = hidden).
    shown: Option<Phase>,
    mode: RewriteMode,
    overridden: bool,
    pumping: bool,
}

impl OverlayCtl {
    /// A recording started: remember its resolved mode and show the pill.
    pub fn started(
        &mut self,
        cfg: &OverlayConfig,
        mode: RewriteMode,
        global: RewriteMode,
    ) -> Vec<Action> {
        self.mode = mode;
        self.overridden = mode != global;
        self.step(cfg, Some(Phase::Recording), false)
    }

    /// The pipeline state changed.
    pub fn state(&mut self, cfg: &OverlayConfig, s: &PipelineState) -> Vec<Action> {
        self.step(cfg, phase_of(s), false)
    }

    /// The overlay settings changed: hide when disabled, show (again, at the possibly new
    /// position) when enabled during a dictation.
    pub fn reconfigure(&mut self, cfg: &OverlayConfig, s: &PipelineState) -> Vec<Action> {
        self.step(cfg, phase_of(s), true)
    }

    /// Whether the level pump should be running.
    #[cfg(test)]
    pub fn pumping(&self) -> bool {
        self.pumping
    }

    fn payload(&self, cfg: &OverlayConfig, p: Phase) -> OverlayPayload {
        OverlayPayload {
            state: p.key(),
            label: p.label(),
            mode: self.mode,
            mode_overridden: self.overridden,
            align: align(cfg.position),
        }
    }

    fn step(&mut self, cfg: &OverlayConfig, phase: Option<Phase>, replace: bool) -> Vec<Action> {
        let want = phase.filter(|_| cfg.enabled);
        let mut out = Vec::new();
        let pump = want == Some(Phase::Recording);
        if !pump && self.pumping {
            out.push(Action::StopPump);
        }
        match (self.shown, want) {
            (None, Some(p)) => out.push(Action::Show(self.payload(cfg, p))),
            (Some(_), Some(p)) if replace => out.push(Action::Show(self.payload(cfg, p))),
            (Some(old), Some(p)) if old != p => out.push(Action::Update(self.payload(cfg, p))),
            (Some(_), None) => out.push(Action::Hide),
            _ => {}
        }
        if pump && !self.pumping {
            out.push(Action::StartPump);
        }
        self.shown = want;
        self.pumping = pump;
        out
    }
}

fn align(pos: OverlayPosition) -> &'static str {
    match pos {
        OverlayPosition::NearCursor => "start",
        OverlayPosition::TopCenter | OverlayPosition::BottomCenter => "center",
    }
}

fn hidden_payload() -> OverlayPayload {
    OverlayPayload {
        state: "hidden",
        label: "",
        mode: RewriteMode::default(),
        mode_overridden: false,
        align: "center",
    }
}

/// Runtime side of the overlay (lives in [`AppState`]).
#[derive(Default)]
pub struct Overlay {
    ctl: Mutex<OverlayCtl>,
    /// The native window exists and is configured (panel / ex-styles applied).
    created: AtomicBool,
    /// Generation of the running level pump (0 = stopped).
    pump_gen: Arc<AtomicU64>,
    next_gen: AtomicU64,
    /// Bumped by every show and hide, so a delayed hide never hides a newer show.
    vis_seq: Arc<AtomicU64>,
}

/// Create the overlay at startup when it is enabled. Runs on the main thread (Tauri setup).
/// A failure only disables the overlay; dictation is unaffected.
pub fn create_at_startup(app: &AppHandle, state: &AppState) {
    if !lock(&state.config).ui.overlay.enabled {
        tracing::info!("recording overlay disabled");
        return;
    }
    create_logged(app, state);
}

fn create_logged(app: &AppHandle, state: &AppState) {
    if state.overlay.created.load(Ordering::SeqCst) {
        return;
    }
    match native::create(app) {
        Ok(true) => {
            state.overlay.created.store(true, Ordering::SeqCst);
            tracing::info!("recording overlay ready");
        }
        Ok(false) => {}
        Err(e) => tracing::warn!("recording overlay unavailable: {e}"),
    }
}

/// Feed a pipeline event to the overlay (called from the UI thread).
pub fn on_event(app: &AppHandle, state: &AppState, ev: &PipelineEvent) {
    let (cfg, global) = {
        let c = lock(&state.config);
        (c.ui.overlay.clone(), c.rewrite.mode)
    };
    let actions = {
        let mut ctl = lock(&state.overlay.ctl);
        match ev {
            PipelineEvent::Started { mode, .. } => ctl.started(&cfg, *mode, global),
            PipelineEvent::State(s) => ctl.state(&cfg, s),
            _ => return,
        }
    };
    perform(app, state, &cfg, actions);
}

/// Apply changed overlay settings (from the settings save path). Blocking-safe: never
/// called on the main thread.
pub fn on_config(app: &AppHandle, state: &AppState, cfg: &Config) {
    let ov = cfg.ui.overlay.clone();
    if ov.enabled && !state.overlay.created.load(Ordering::SeqCst) {
        native::create_later(app);
    }
    let current = state.pipeline.state();
    let actions = lock(&state.overlay.ctl).reconfigure(&ov, &current);
    perform(app, state, &ov, actions);
}

fn perform(app: &AppHandle, state: &AppState, cfg: &OverlayConfig, actions: Vec<Action>) {
    let ov = &state.overlay;
    for action in actions {
        match action {
            Action::Show(p) => {
                if !ov.created.load(Ordering::SeqCst) {
                    continue;
                }
                let _ = app.emit_to(LABEL, STATE_EVENT, &p);
                ov.vis_seq.fetch_add(1, Ordering::SeqCst);
                let position = cfg.position;
                let handle = app.clone();
                if let Err(e) = app.run_on_main_thread(move || native::show(&handle, position)) {
                    tracing::warn!("cannot show the overlay: {e}");
                }
            }
            Action::Update(p) => {
                let _ = app.emit_to(LABEL, STATE_EVENT, &p);
            }
            Action::Hide => {
                let _ = app.emit_to(LABEL, STATE_EVENT, hidden_payload());
                let seq = ov.vis_seq.fetch_add(1, Ordering::SeqCst) + 1;
                schedule_hide(app, Arc::clone(&ov.vis_seq), seq);
            }
            Action::StartPump => {
                if ov.created.load(Ordering::SeqCst) {
                    start_pump(app, state);
                }
            }
            Action::StopPump => ov.pump_gen.store(0, Ordering::SeqCst),
        }
    }
}

/// Hide natively once the page has faded out, unless a newer show or hide happened since.
fn schedule_hide(app: &AppHandle, vis_seq: Arc<AtomicU64>, seq: u64) {
    let handle = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-overlay-hide".into())
        .spawn(move || {
            std::thread::sleep(HIDE_DELAY);
            if vis_seq.load(Ordering::SeqCst) != seq {
                return;
            }
            let h = handle.clone();
            let _ = handle.run_on_main_thread(move || {
                // Re-checked on the main thread, where shows also run.
                if vis_seq.load(Ordering::SeqCst) == seq {
                    native::hide(&h);
                }
            });
        });
    if let Err(e) = spawned {
        tracing::warn!("cannot schedule the overlay hide: {e}");
    }
}

/// Emit the mic level to the page every [`LEVEL_EVERY`] until the pump's generation ends.
fn start_pump(app: &AppHandle, state: &AppState) {
    let ov = &state.overlay;
    let generation = ov.next_gen.fetch_add(1, Ordering::SeqCst) + 1;
    ov.pump_gen.store(generation, Ordering::SeqCst);
    let current = Arc::clone(&ov.pump_gen);
    let probe = state.mic_probe.clone();
    // Drop whatever peak built up before this recording.
    let _ = probe.take_level();
    let handle = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-overlay-level".into())
        .spawn(move || {
            loop {
                std::thread::sleep(LEVEL_EVERY);
                if current.load(Ordering::SeqCst) != generation {
                    break;
                }
                let _ = handle.emit_to(LABEL, LEVEL_EVENT, probe.take_level());
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("cannot start the overlay level meter: {e}");
    }
}

#[cfg(any(target_os = "macos", windows))]
mod native {
    use aks_core::OverlayPosition;
    use tauri::{
        AppHandle, LogicalPosition, Manager, PhysicalPosition, Position, WebviewUrl,
        WebviewWindowBuilder,
    };

    use super::{LABEL, SIZE, overlay_origin};

    /// Build the hidden overlay window and make it non-activating. Must run where window
    /// creation is allowed: the main thread on macOS (setup or `run_on_main_thread`), any
    /// thread but a main-thread event handler on Windows.
    pub fn create(app: &AppHandle) -> Result<bool, String> {
        if app.get_webview_window(LABEL).is_some() {
            return Ok(true);
        }
        let win = WebviewWindowBuilder::new(app, LABEL, WebviewUrl::App("overlay.html".into()))
            .title("aks_whisper recording")
            .inner_size(SIZE.0, SIZE.1)
            .visible(false)
            .focused(false)
            .focusable(false)
            .decorations(false)
            .transparent(true)
            .shadow(false)
            .always_on_top(true)
            .skip_taskbar(true)
            .resizable(false)
            .maximizable(false)
            .minimizable(false)
            .closable(false)
            .visible_on_all_workspaces(true)
            .build()
            .map_err(|e| format!("cannot create the overlay window: {e}"))?;
        // Click-through: the pill has no controls.
        if let Err(e) = win.set_ignore_cursor_events(true) {
            tracing::warn!("overlay: cannot make it click-through: {e}");
        }
        if let Err(e) = platform::configure(&win) {
            // Never leave a window around that might take focus.
            let _ = win.destroy();
            return Err(e);
        }
        Ok(true)
    }

    /// Create from a non-main thread (settings save) when the overlay is enabled at runtime.
    pub fn create_later(app: &AppHandle) {
        #[cfg(target_os = "macos")]
        {
            let handle = app.clone();
            let _ = app.run_on_main_thread(move || mark_created(&handle));
        }
        #[cfg(windows)]
        mark_created(app);
    }

    fn mark_created(app: &AppHandle) {
        if let Some(state) = app.try_state::<crate::app::AppState>() {
            super::create_logged(app, &state);
        }
    }

    /// Position on the cursor's monitor and show without activating. Main thread.
    pub fn show(app: &AppHandle, pos: OverlayPosition) {
        let Some(win) = app.get_webview_window(LABEL) else {
            return;
        };
        if let Some(p) = target_position(app, pos)
            && let Err(e) = win.set_position(p)
        {
            tracing::debug!("overlay: cannot move: {e}");
        }
        platform::show(app, &win);
    }

    /// Hide natively. Main thread.
    pub fn hide(app: &AppHandle) {
        if let Some(win) = app.get_webview_window(LABEL) {
            platform::hide(app, &win);
        }
    }

    /// Where the window goes: the monitor under the cursor (else the primary one).
    ///
    /// Coordinate spaces differ: on macOS tao reports the cursor scaled by the *primary*
    /// monitor's factor, looks monitors up in points, and reports work areas scaled by each
    /// monitor's own factor; so the cursor is converted to points for the lookup and the
    /// result is set as a logical (point) position. On Windows everything is real physical
    /// pixels and the result is set as such.
    fn target_position(app: &AppHandle, pos: OverlayPosition) -> Option<Position> {
        let cursor = app.cursor_position().ok();
        let lookup_scale = if cfg!(target_os = "macos") {
            app.primary_monitor()
                .ok()
                .flatten()
                .map_or(1.0, |m| m.scale_factor())
        } else {
            1.0
        };
        let monitor = cursor
            .and_then(|c| {
                app.monitor_from_point(c.x / lookup_scale, c.y / lookup_scale)
                    .ok()
                    .flatten()
            })
            .or_else(|| app.primary_monitor().ok().flatten())?;
        let scale = monitor.scale_factor();
        let wa = *monitor.work_area();
        let area = (wa.position.x, wa.position.y, wa.size.width, wa.size.height);
        let to_monitor = if cfg!(target_os = "macos") {
            scale / lookup_scale
        } else {
            1.0
        };
        let cursor = cursor.map_or_else(
            || {
                (
                    f64::from(area.0) + f64::from(area.2) / 2.0,
                    f64::from(area.1) + f64::from(area.3) / 2.0,
                )
            },
            |c| (c.x * to_monitor, c.y * to_monitor),
        );
        let (x, y) = overlay_origin(pos, area, scale, cursor, SIZE);
        Some(if cfg!(target_os = "macos") {
            Position::Logical(LogicalPosition::new(
                f64::from(x) / scale,
                f64::from(y) / scale,
            ))
        } else {
            Position::Physical(PhysicalPosition::new(x, y))
        })
    }

    #[cfg(target_os = "macos")]
    mod platform {
        use tauri::{AppHandle, WebviewWindow, Wry};
        use tauri_nspanel::{
            CollectionBehavior, ManagerExt, PanelHandle, PanelLevel, StyleMask, WebviewWindowExt,
        };

        use super::LABEL;

        #[allow(dead_code)]
        mod class {
            tauri_nspanel::tauri_panel! {
                panel!(AksOverlayPanel {
                    config: {
                        can_become_key_window: false,
                        can_become_main_window: false,
                        is_floating_panel: true
                    }
                })
            }
        }

        /// Turn the window into a non-activating panel that floats on every Space and over
        /// full-screen apps. Main thread.
        pub fn configure(win: &WebviewWindow) -> Result<(), String> {
            let panel = win
                .to_panel::<class::AksOverlayPanel>()
                .map_err(|e| format!("cannot convert the overlay to a panel: {e}"))?;
            let configured = configure_panel(&panel);
            if configured.is_err() {
                // Unregister and restore the original window class before the caller
                // destroys the window, so tao closes the object it created.
                let _ = panel.to_window();
            }
            configured
        }

        fn configure_panel(panel: &PanelHandle<Wry>) -> Result<(), String> {
            let mask = StyleMask::empty()
                .borderless()
                .nonactivating_panel()
                .value();
            if let Err(e) = panel.set_style_mask(mask) {
                tracing::debug!("overlay: replacing the style mask failed ({e}); adding the flag");
                panel
                    .add_style_mask(StyleMask::empty().nonactivating_panel().value())
                    .map_err(|e| format!("cannot make the overlay non-activating: {e}"))?;
            }
            panel.set_level(PanelLevel::Status.value());
            panel.set_collection_behavior(
                CollectionBehavior::new()
                    .can_join_all_spaces()
                    .stationary()
                    .full_screen_auxiliary()
                    .ignores_cycle()
                    .value(),
            );
            panel.set_hides_on_deactivate(false);
            panel.set_ignores_mouse_events(true);
            panel.set_has_shadow(false);
            panel.set_transparent(true);
            if panel.can_become_key_window() {
                return Err("the overlay panel could become key".into());
            }
            Ok(())
        }

        /// `orderFrontRegardless`: visible without becoming key or activating the app.
        pub fn show(app: &AppHandle, _win: &WebviewWindow) {
            match app.get_webview_panel(LABEL) {
                Ok(panel) => panel.show(),
                Err(e) => tracing::warn!("overlay panel missing: {e:?}"),
            }
        }

        pub fn hide(app: &AppHandle, _win: &WebviewWindow) {
            if let Ok(panel) = app.get_webview_panel(LABEL) {
                panel.hide();
            }
        }
    }

    #[cfg(windows)]
    mod platform {
        use tauri::{AppHandle, WebviewWindow};
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{
            GWL_EXSTYLE, GetWindowLongPtrW, HWND_TOPMOST, SW_HIDE, SW_SHOWNOACTIVATE,
            SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetWindowLongPtrW, SetWindowPos, ShowWindow,
            WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
        };

        fn hwnd(win: &WebviewWindow) -> Option<HWND> {
            // Through the raw pointer, so a `windows` version mismatch with tauri's cannot
            // break the build.
            win.hwnd().ok().map(|h| HWND(h.0))
        }

        /// OR in the no-activate / topmost / tool-window bits. tao rewrites the ex-style on
        /// its own flag changes (dropping `WS_EX_TOOLWINDOW`), so this runs before every
        /// show. The layered/transparent click-through bits stay tao's.
        fn apply_ex_style(hwnd: HWND) {
            let want = (WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW).0 as isize;
            // SAFETY: plain Win32 calls on a window handle owned by this process.
            unsafe {
                let ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
                if ex & want != want {
                    SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex | want);
                }
            }
        }

        pub fn configure(win: &WebviewWindow) -> Result<(), String> {
            let hwnd = hwnd(win).ok_or("overlay: no window handle")?;
            apply_ex_style(hwnd);
            Ok(())
        }

        pub fn show(_app: &AppHandle, win: &WebviewWindow) {
            let Some(hwnd) = hwnd(win) else { return };
            apply_ex_style(hwnd);
            // SAFETY: as above.
            unsafe {
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                let _ = SetWindowPos(
                    hwnd,
                    Some(HWND_TOPMOST),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE,
                );
            }
        }

        pub fn hide(_app: &AppHandle, win: &WebviewWindow) {
            if let Some(hwnd) = hwnd(win) {
                // SAFETY: as above.
                unsafe {
                    let _ = ShowWindow(hwnd, SW_HIDE);
                }
            }
        }
    }
}

/// No overlay on other OSes.
#[cfg(not(any(target_os = "macos", windows)))]
mod native {
    use aks_core::OverlayPosition;
    use tauri::AppHandle;

    pub fn create(_app: &AppHandle) -> Result<bool, String> {
        Ok(false)
    }
    pub fn create_later(_app: &AppHandle) {}
    pub fn show(_app: &AppHandle, _pos: OverlayPosition) {}
    pub fn hide(_app: &AppHandle) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE_L: (f64, f64) = (320.0, 56.0);
    const AREA: (i32, i32, u32, u32) = (0, 25, 1440, 875);

    fn cfg(enabled: bool, position: OverlayPosition) -> OverlayConfig {
        OverlayConfig { enabled, position }
    }

    #[test]
    fn origin_bottom_and_top_center() {
        let (x, y) = overlay_origin(OverlayPosition::BottomCenter, AREA, 1.0, (0.0, 0.0), SIZE_L);
        assert_eq!(x, (1440 - 320) / 2);
        assert_eq!(y, 25 + 875 - 56 - 24);
        let (x, y) = overlay_origin(OverlayPosition::TopCenter, AREA, 1.0, (0.0, 0.0), SIZE_L);
        assert_eq!(x, 560);
        assert_eq!(y, 25 + 12);
    }

    #[test]
    fn origin_scales_with_the_monitor() {
        // A 2x monitor to the right of the primary one: physical work area 2880x1750 at x 2880.
        let area = (2880, 50, 2880, 1750);
        let (x, y) = overlay_origin(OverlayPosition::BottomCenter, area, 2.0, (0.0, 0.0), SIZE_L);
        assert_eq!(x, 2880 + (2880 - 640) / 2);
        assert_eq!(y, 50 + 1750 - 112 - 48);
        let (_, y) = overlay_origin(OverlayPosition::TopCenter, area, 2.0, (0.0, 0.0), SIZE_L);
        assert_eq!(y, 50 + 24);
        let (x, y) = overlay_origin(
            OverlayPosition::NearCursor,
            area,
            2.0,
            (3000.0, 400.0),
            SIZE_L,
        );
        assert_eq!((x, y), (3000 + 32, 400 + 40));
    }

    #[test]
    fn origin_near_cursor_is_clamped() {
        let near = |c| overlay_origin(OverlayPosition::NearCursor, AREA, 1.0, c, SIZE_L);
        assert_eq!(near((100.0, 200.0)), (116, 220));
        // Bottom-right corner: kept fully inside the work area.
        assert_eq!(near((1439.0, 899.0)), (1440 - 320, 25 + 875 - 56));
        // Above the work area (cursor on the menu bar): clamped to its top.
        assert_eq!(near((10.0, -10.0)), (26, 25));
        // Cursor off-screen to the left.
        assert_eq!(near((-500.0, 300.0)), (0, 320));
        // Non-finite input never panics or escapes the area.
        assert_eq!(near((f64::NAN, f64::INFINITY)), (0, 25));
    }

    #[test]
    fn origin_on_a_monitor_left_of_and_above_the_primary() {
        // Negative origin (a 1.5x monitor up and to the left): physical 1920x1080 at (-1920, -400).
        let area = (-1920, -400, 1920, 1080);
        let (x, y) = overlay_origin(OverlayPosition::BottomCenter, area, 1.5, (0.0, 0.0), SIZE_L);
        assert_eq!(x, -1920 + (1920 - 480) / 2);
        assert_eq!(y, -400 + 1080 - 84 - 36);
        let near = |c| overlay_origin(OverlayPosition::NearCursor, area, 1.5, c, SIZE_L);
        assert_eq!(near((-1000.0, -300.0)), (-1000 + 24, -300 + 30));
        // Near the right edge of that monitor: clamped so the window does not spill onto the primary.
        assert_eq!(near((-10.0, 0.0)), (-480, 30));
    }

    #[test]
    fn origin_window_larger_than_work_area() {
        let tiny = (10, 20, 200, 40);
        let (x, y) = overlay_origin(OverlayPosition::BottomCenter, tiny, 1.0, (0.0, 0.0), SIZE_L);
        assert_eq!((x, y), (10, 20));
        // A broken scale factor falls back to 1.
        let (x, _) = overlay_origin(OverlayPosition::TopCenter, AREA, 0.0, (0.0, 0.0), SIZE_L);
        assert_eq!(x, 560);
    }

    #[test]
    fn phase_mapping() {
        use PipelineState::*;
        assert_eq!(phase_of(&Recording), Some(Phase::Recording));
        assert_eq!(phase_of(&Transcribing), Some(Phase::Transcribing));
        assert_eq!(phase_of(&Rewriting), Some(Phase::Rewriting));
        assert_eq!(phase_of(&Inserting), Some(Phase::Inserting));
        for s in [Idle, Cancelled, Error("x".into())] {
            assert_eq!(phase_of(&s), None);
        }
        assert_eq!(Phase::Recording.label(), "Listening");
        assert_eq!(Phase::Transcribing.label(), "Transcribing");
        assert_eq!(Phase::Rewriting.label(), "Cleaning up");
        assert_eq!(Phase::Inserting.label(), "Pasting");
        assert_eq!(Phase::Rewriting.key(), "rewriting");
    }

    #[test]
    fn dictation_shows_updates_and_hides() {
        let c = cfg(true, OverlayPosition::BottomCenter);
        let mut ctl = OverlayCtl::default();
        let a = ctl.started(&c, RewriteMode::Raw, RewriteMode::Clean);
        let Action::Show(p) = &a[0] else {
            panic!("{a:?}")
        };
        assert_eq!(p.state, "recording");
        assert_eq!(p.label, "Listening");
        assert_eq!(p.mode, RewriteMode::Raw);
        assert!(p.mode_overridden);
        assert_eq!(p.align, "center");
        assert_eq!(a[1], Action::StartPump);
        assert!(ctl.pumping());
        // The Recording state right after Started changes nothing.
        assert!(ctl.state(&c, &PipelineState::Recording).is_empty());
        let a = ctl.state(&c, &PipelineState::Transcribing);
        assert_eq!(a[0], Action::StopPump);
        assert!(matches!(&a[1], Action::Update(p) if p.label == "Transcribing"));
        assert!(!ctl.pumping());
        let a = ctl.state(&c, &PipelineState::Rewriting);
        assert!(matches!(&a[..], [Action::Update(p)] if p.state == "rewriting"));
        let a = ctl.state(&c, &PipelineState::Inserting);
        assert!(matches!(&a[..], [Action::Update(p)] if p.state == "inserting"));
        assert_eq!(ctl.state(&c, &PipelineState::Idle), vec![Action::Hide]);
        assert!(ctl.state(&c, &PipelineState::Idle).is_empty());
    }

    #[test]
    fn cancel_while_recording_stops_the_pump_and_hides() {
        let c = cfg(true, OverlayPosition::TopCenter);
        let mut ctl = OverlayCtl::default();
        ctl.started(&c, RewriteMode::Clean, RewriteMode::Clean);
        assert_eq!(
            ctl.state(&c, &PipelineState::Cancelled),
            vec![Action::StopPump, Action::Hide]
        );
        // Same mode as the global one: no chip.
        let a = ctl.started(&c, RewriteMode::Clean, RewriteMode::Clean);
        assert!(matches!(&a[0], Action::Show(p) if !p.mode_overridden));
    }

    #[test]
    fn disabled_overlay_never_shows_or_pumps() {
        let c = cfg(false, OverlayPosition::BottomCenter);
        let mut ctl = OverlayCtl::default();
        assert!(
            ctl.started(&c, RewriteMode::Raw, RewriteMode::Raw)
                .is_empty()
        );
        assert!(!ctl.pumping());
        for s in [
            PipelineState::Recording,
            PipelineState::Transcribing,
            PipelineState::Idle,
        ] {
            assert!(ctl.state(&c, &s).is_empty());
        }
    }

    #[test]
    fn reconfigure_hides_or_shows_live() {
        let on = cfg(true, OverlayPosition::BottomCenter);
        let off = cfg(false, OverlayPosition::BottomCenter);
        let mut ctl = OverlayCtl::default();
        ctl.started(&on, RewriteMode::Raw, RewriteMode::Raw);
        // Disabled mid-recording: pump stops, pill hides.
        assert_eq!(
            ctl.reconfigure(&off, &PipelineState::Recording),
            vec![Action::StopPump, Action::Hide]
        );
        // Re-enabled with a new position mid-recording: shown again (aligned) and pumping.
        let near = cfg(true, OverlayPosition::NearCursor);
        let a = ctl.reconfigure(&near, &PipelineState::Recording);
        assert!(matches!(&a[0], Action::Show(p) if p.align == "start" && p.state == "recording"));
        assert_eq!(a[1], Action::StartPump);
        // Position change while visible re-shows (repositions) without restarting the pump.
        let a = ctl.reconfigure(&on, &PipelineState::Recording);
        assert!(matches!(&a[..], [Action::Show(p)] if p.align == "center"));
        // Changes while idle do nothing.
        ctl.state(&on, &PipelineState::Idle);
        assert!(ctl.reconfigure(&near, &PipelineState::Idle).is_empty());
    }

    #[test]
    fn payload_shape() {
        let c = cfg(true, OverlayPosition::BottomCenter);
        let mut ctl = OverlayCtl::default();
        let a = ctl.started(&c, RewriteMode::Structured, RewriteMode::Clean);
        let Action::Show(p) = &a[0] else { panic!() };
        let v = serde_json::to_value(p).unwrap();
        assert_eq!(
            v,
            serde_json::json!({
                "state": "recording",
                "label": "Listening",
                "mode": "structured",
                "mode_overridden": true,
                "align": "center",
            })
        );
        assert_eq!(
            serde_json::to_value(hidden_payload()).unwrap()["state"],
            "hidden"
        );
    }
}
