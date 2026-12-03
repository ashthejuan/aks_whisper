//! Hotkeys: modifier-only push-to-talk through the low-level [`KeyHook`], combos through
//! `tauri-plugin-global-shortcut`, and Escape to cancel.
//!
//! The callbacks only translate key events into pipeline commands (channel sends); they
//! never block on model loading or transcription.

use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use aks_core::{HotkeyConfig, HotkeyMode, ModifierKey, PipelineHandle, PipelineState, Trigger};
use aks_platform::{HookEvent, HookKey, KeyHook};
use tauri::AppHandle;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};

use crate::app::{UiMsg, UiSender, lock};

/// What a key event asks the pipeline to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Start,
    Stop,
    Toggle,
    Cancel,
}

/// Turns hook / shortcut events into [`Action`]s for the configured mode.
#[derive(Debug, Clone, Default)]
pub struct HookMapper {
    mode: HotkeyMode,
    /// Toggle mode: the current press started a recording (so a chord cancels it).
    started_this_press: bool,
}

impl HookMapper {
    pub fn new(mode: HotkeyMode) -> Self {
        Self {
            mode,
            started_this_press: false,
        }
    }

    /// Change the mode, forgetting any press in progress.
    pub fn set_mode(&mut self, mode: HotkeyMode) {
        *self = Self::new(mode);
    }

    /// Map a low-level hook event. `idle` is whether the pipeline is idle right now.
    pub fn on_hook(&mut self, ev: HookEvent, idle: bool) -> Option<Action> {
        use HookEvent::*;
        match (self.mode, ev) {
            (_, Escape) => (!idle).then_some(Action::Cancel),
            (HotkeyMode::PushToTalk, TriggerDown) => Some(Action::Start),
            (HotkeyMode::PushToTalk, TriggerUp) => Some(Action::Stop),
            // The trigger was part of a shortcut the user is typing, not dictation.
            (HotkeyMode::PushToTalk, OtherKeyWhileHeld) => Some(Action::Cancel),
            (HotkeyMode::Toggle, TriggerDown) => {
                self.started_this_press = idle;
                Some(Action::Toggle)
            }
            (HotkeyMode::Toggle, TriggerUp) => {
                self.started_this_press = false;
                None
            }
            (HotkeyMode::Toggle, OtherKeyWhileHeld) => {
                std::mem::take(&mut self.started_this_press).then_some(Action::Cancel)
            }
        }
    }

    /// Map a global-shortcut (combo) press or release.
    pub fn on_shortcut(&self, pressed: bool) -> Option<Action> {
        match (self.mode, pressed) {
            (HotkeyMode::PushToTalk, true) => Some(Action::Start),
            (HotkeyMode::PushToTalk, false) => Some(Action::Stop),
            (HotkeyMode::Toggle, true) => Some(Action::Toggle),
            (HotkeyMode::Toggle, false) => None,
        }
    }
}

/// Whether `action` would begin a recording when the pipeline is `idle`.
pub fn starts_recording(action: Action, idle: bool) -> bool {
    matches!(action, Action::Start) || (action == Action::Toggle && idle)
}

/// The hook key for a configured modifier.
pub fn hook_key(k: ModifierKey) -> HookKey {
    match k {
        ModifierKey::LeftCtrl => HookKey::LeftCtrl,
        ModifierKey::RightCtrl => HookKey::RightCtrl,
        ModifierKey::LeftShift => HookKey::LeftShift,
        ModifierKey::RightShift => HookKey::RightShift,
        ModifierKey::LeftAlt => HookKey::LeftAlt,
        ModifierKey::RightAlt => HookKey::RightAlt,
        ModifierKey::LeftMeta => HookKey::LeftMeta,
        ModifierKey::RightMeta => HookKey::RightMeta,
        ModifierKey::Fn => HookKey::Fn,
    }
}

/// Parse and check a trigger string: the core syntax, plus whether this OS can observe the
/// modifier, plus whether the global-shortcut plugin understands the combo.
pub fn validate_trigger(s: &str) -> Result<Trigger, String> {
    let trigger = Trigger::parse(s).map_err(|e| format!("{e:#}"))?;
    match &trigger {
        Trigger::Modifier(k) => {
            if !hook_key(*k).is_supported() {
                return Err(format!("{} is not available on this system", k.name()));
            }
        }
        Trigger::Combo(c) => {
            Shortcut::from_str(c).map_err(|e| format!("{c:?} is not a valid shortcut ({e})"))?;
        }
    }
    Ok(trigger)
}

/// Plain-language description of a trigger for the settings window.
pub fn describe(trigger: &Trigger, mode: HotkeyMode) -> String {
    let key = match trigger {
        Trigger::Modifier(k) => friendly_modifier(*k).to_string(),
        Trigger::Combo(c) => c.clone(),
    };
    match mode {
        HotkeyMode::PushToTalk => format!("Hold {key} to dictate, release to insert."),
        HotkeyMode::Toggle => format!("Press {key} to start, press again to insert."),
    }
}

fn friendly_modifier(k: ModifierKey) -> &'static str {
    let mac = cfg!(target_os = "macos");
    match k {
        ModifierKey::LeftCtrl => "Left Control",
        ModifierKey::RightCtrl => "Right Control",
        ModifierKey::LeftShift => "Left Shift",
        ModifierKey::RightShift => "Right Shift",
        ModifierKey::LeftAlt if mac => "Left Option",
        ModifierKey::RightAlt if mac => "Right Option",
        ModifierKey::LeftAlt => "Left Alt",
        ModifierKey::RightAlt => "Right Alt",
        ModifierKey::LeftMeta if mac => "Left Command",
        ModifierKey::RightMeta if mac => "Right Command",
        ModifierKey::LeftMeta => "Left Windows",
        ModifierKey::RightMeta => "Right Windows",
        ModifierKey::Fn => "Fn",
    }
}

/// Shared by the hook and shortcut callbacks. Never locks [`Hotkeys`].
pub struct HotkeyCtx {
    pipeline: PipelineHandle,
    mapper: Mutex<HookMapper>,
    ui: UiSender,
    /// Set while the settings window records a new shortcut, so pressing the current
    /// trigger there does not start a dictation.
    suspended: AtomicBool,
}

impl HotkeyCtx {
    pub fn new(pipeline: PipelineHandle, mode: HotkeyMode, ui: UiSender) -> Arc<Self> {
        Arc::new(Self {
            pipeline,
            mapper: Mutex::new(HookMapper::new(mode)),
            ui,
            suspended: AtomicBool::new(false),
        })
    }

    pub fn set_suspended(&self, on: bool) {
        self.suspended.store(on, Ordering::SeqCst);
    }

    fn idle(&self) -> bool {
        self.pipeline.state() == PipelineState::Idle
    }

    fn on_hook(&self, ev: HookEvent) {
        let idle = self.idle();
        let action = lock(&self.mapper).on_hook(ev, idle);
        self.dispatch(action, idle);
    }

    fn on_shortcut(&self, pressed: bool) {
        let action = lock(&self.mapper).on_shortcut(pressed);
        self.dispatch(action, self.idle());
    }

    fn on_escape(&self) {
        if !self.idle() {
            self.pipeline.cancel();
        }
    }

    fn dispatch(&self, action: Option<Action>, idle: bool) {
        let Some(action) = action else { return };
        if action != Action::Cancel && self.suspended.load(Ordering::SeqCst) {
            return;
        }
        if starts_recording(action, idle) && aks_platform::permissions::secure_input_enabled() {
            let _ = self.ui.send(UiMsg::Notice(
                "Secure input is on (password field?) — dictation paused".into(),
            ));
            return;
        }
        match action {
            Action::Start => self.pipeline.start(),
            Action::Stop => self.pipeline.stop(),
            Action::Toggle => self.pipeline.toggle(),
            Action::Cancel => self.pipeline.cancel(),
        }
    }
}

/// Owns the registered hotkeys. Lives in a `Mutex` in the app state; never lock it on the
/// main thread (registering a shortcut waits for the main thread).
pub struct Hotkeys {
    app: AppHandle,
    ctx: Arc<HotkeyCtx>,
    hook: Option<KeyHook>,
    /// Trigger key the hook should report (`None` = Escape only).
    hook_key: Option<HookKey>,
    /// The registered combo trigger, if any.
    combo: Option<Shortcut>,
    /// Whether Escape is currently grabbed through the global-shortcut fallback.
    esc_fallback: bool,
}

impl Hotkeys {
    pub fn new(app: AppHandle, ctx: Arc<HotkeyCtx>) -> Self {
        Self {
            app,
            ctx,
            hook: None,
            hook_key: None,
            combo: None,
            esc_fallback: false,
        }
    }

    /// Whether the low-level hook is running.
    pub fn hook_running(&self) -> bool {
        self.hook.is_some()
    }

    /// Whether the configured trigger is a modifier (which needs the hook).
    pub fn needs_hook(&self) -> bool {
        self.hook_key.is_some()
    }

    /// (Re-)register the trigger and mode. Returns the problem to show in the status line,
    /// if the hotkey cannot work.
    pub fn apply(&mut self, cfg: &HotkeyConfig) -> Result<(), String> {
        lock(&self.ctx.mapper).set_mode(cfg.mode);
        self.unregister_combo();
        let trigger = validate_trigger(&cfg.trigger)?;
        let combo = match trigger {
            Trigger::Modifier(k) => {
                self.hook_key = Some(hook_key(k));
                None
            }
            Trigger::Combo(c) => {
                self.hook_key = None;
                Some(Shortcut::from_str(&c).map_err(|e| format!("{e}"))?)
            }
        };
        let hook = self.ensure_hook();
        if let Some(shortcut) = combo {
            self.register_combo(shortcut)?;
            if let Err(e) = hook {
                tracing::info!("key hook unavailable ({e}); Escape uses the fallback shortcut");
            }
            return Ok(());
        }
        hook
    }

    /// Start the hook if it is not running, or point it at the current trigger.
    pub fn ensure_hook(&mut self) -> Result<(), String> {
        if let Some(h) = &self.hook {
            h.set_trigger(self.hook_key);
            return Ok(());
        }
        let ctx = Arc::clone(&self.ctx);
        match KeyHook::start(self.hook_key, move |ev| ctx.on_hook(ev)) {
            Ok(h) => {
                tracing::info!(trigger = ?self.hook_key, "key hook started");
                self.hook = Some(h);
                Ok(())
            }
            Err(e) => {
                tracing::warn!("key hook failed to start: {e:#}");
                Err(hook_error_message(&e))
            }
        }
    }

    fn register_combo(&mut self, shortcut: Shortcut) -> Result<(), String> {
        let ctx = Arc::clone(&self.ctx);
        self.app
            .global_shortcut()
            .on_shortcut(shortcut, move |_app, _sc, ev| {
                ctx.on_shortcut(ev.state == ShortcutState::Pressed);
            })
            .map_err(|e| format!("{shortcut} could not be registered (in use?): {e}"))?;
        tracing::info!(%shortcut, "global shortcut registered");
        self.combo = Some(shortcut);
        Ok(())
    }

    fn unregister_combo(&mut self) {
        if let Some(old) = self.combo.take()
            && let Err(e) = self.app.global_shortcut().unregister(old)
        {
            tracing::warn!("could not unregister {old}: {e}");
        }
    }

    /// While a recording or transcription runs and the hook is unavailable, grab Escape as a
    /// global shortcut so it can still cancel; release it when idle (it would otherwise
    /// swallow Escape system-wide).
    pub fn set_escape_fallback(&mut self, active: bool) {
        let want = active && self.hook.is_none();
        if want == self.esc_fallback {
            return;
        }
        let Ok(esc) = Shortcut::from_str("Escape") else {
            return;
        };
        let gs = self.app.global_shortcut();
        let result = if want {
            let ctx = Arc::clone(&self.ctx);
            gs.on_shortcut(esc, move |_app, _sc, ev| {
                if ev.state == ShortcutState::Pressed {
                    ctx.on_escape();
                }
            })
        } else {
            gs.unregister(esc)
        };
        match result {
            Ok(()) => self.esc_fallback = want,
            Err(e) => tracing::warn!("Escape fallback shortcut: {e}"),
        }
    }
}

/// Short, actionable text for a hook that failed to start.
fn hook_error_message(e: &anyhow::Error) -> String {
    if cfg!(target_os = "macos") {
        "grant Input Monitoring (Permissions…)".into()
    } else {
        format!("{e:#}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use HookEvent::*;

    #[test]
    fn push_to_talk_mapping() {
        let mut m = HookMapper::new(HotkeyMode::PushToTalk);
        assert_eq!(m.on_hook(TriggerDown, true), Some(Action::Start));
        assert_eq!(m.on_hook(TriggerUp, false), Some(Action::Stop));
        assert_eq!(m.on_hook(OtherKeyWhileHeld, false), Some(Action::Cancel));
        assert_eq!(m.on_hook(Escape, true), None, "Escape is ignored when idle");
        assert_eq!(m.on_hook(Escape, false), Some(Action::Cancel));
        assert_eq!(m.on_shortcut(true), Some(Action::Start));
        assert_eq!(m.on_shortcut(false), Some(Action::Stop));
    }

    #[test]
    fn toggle_mapping() {
        let mut m = HookMapper::new(HotkeyMode::Toggle);
        assert_eq!(m.on_hook(TriggerDown, true), Some(Action::Toggle));
        assert_eq!(m.on_hook(TriggerUp, false), None);
        // Second press stops; a chord during it must not cancel the stop.
        assert_eq!(m.on_hook(TriggerDown, false), Some(Action::Toggle));
        assert_eq!(m.on_hook(OtherKeyWhileHeld, false), None);
        assert_eq!(m.on_hook(TriggerUp, false), None);
        // A press that started recording and turns out to be a chord cancels once.
        assert_eq!(m.on_hook(TriggerDown, true), Some(Action::Toggle));
        assert_eq!(m.on_hook(OtherKeyWhileHeld, false), Some(Action::Cancel));
        assert_eq!(m.on_hook(OtherKeyWhileHeld, false), None);
        assert_eq!(m.on_shortcut(true), Some(Action::Toggle));
        assert_eq!(m.on_shortcut(false), None);
    }

    #[test]
    fn set_mode_resets_press_state() {
        let mut m = HookMapper::new(HotkeyMode::Toggle);
        m.on_hook(TriggerDown, true);
        m.set_mode(HotkeyMode::Toggle);
        assert_eq!(m.on_hook(OtherKeyWhileHeld, false), None);
        m.set_mode(HotkeyMode::PushToTalk);
        assert_eq!(m.on_hook(TriggerDown, true), Some(Action::Start));
    }

    #[test]
    fn starts_recording_rules() {
        assert!(starts_recording(Action::Start, false));
        assert!(starts_recording(Action::Toggle, true));
        assert!(!starts_recording(Action::Toggle, false));
        assert!(!starts_recording(Action::Stop, true));
        assert!(!starts_recording(Action::Cancel, true));
    }

    #[test]
    fn trigger_validation() {
        assert!(matches!(
            validate_trigger("Ctrl+Shift+Space"),
            Ok(Trigger::Combo(_))
        ));
        assert!(validate_trigger("Alt+F13").is_ok());
        assert!(validate_trigger("RightCtrl").is_ok());
        assert!(validate_trigger("Ctrl").is_err());
        // Valid core syntax that the shortcut plugin does not understand.
        let e = validate_trigger("Meta+K").unwrap_err();
        assert!(e.contains("not a valid shortcut"), "{e}");
        assert!(validate_trigger("Ctrl+Nope").is_err());
        assert_eq!(validate_trigger("Fn").is_ok(), cfg!(target_os = "macos"));
    }

    #[test]
    fn descriptions() {
        let t = Trigger::Combo("Ctrl+Space".into());
        assert_eq!(
            describe(&t, HotkeyMode::PushToTalk),
            "Hold Ctrl+Space to dictate, release to insert."
        );
        let t = Trigger::Modifier(ModifierKey::RightCtrl);
        assert!(describe(&t, HotkeyMode::Toggle).starts_with("Press Right Control"));
    }

    #[test]
    fn every_modifier_maps() {
        for k in [
            ModifierKey::LeftCtrl,
            ModifierKey::RightCtrl,
            ModifierKey::LeftShift,
            ModifierKey::RightShift,
            ModifierKey::LeftAlt,
            ModifierKey::RightAlt,
            ModifierKey::LeftMeta,
            ModifierKey::RightMeta,
            ModifierKey::Fn,
        ] {
            assert_eq!(format!("{:?}", hook_key(k)), k.name());
        }
    }
}
