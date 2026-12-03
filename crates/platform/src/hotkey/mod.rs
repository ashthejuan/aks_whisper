//! Low-level push-to-talk key hook.
//!
//! The OS hook (`CGEventTap` on macOS, `WH_KEYBOARD_LL` on Windows) runs on its own thread and
//! only translates OS events into [`RawKey`]s, which it forwards over a channel. A dispatcher
//! thread owns the platform-independent [`HookState`] and calls the user's callback, so a slow
//! callback can never stall the OS hook (macOS disables slow taps; Windows drops slow hooks).
//!
//! Notes:
//! - On macOS, holding Fn/Globe as the trigger may still open the emoji picker or switch input
//!   sources, depending on the "Press 🌐 key to" setting; the hook only listens.
//! - Dropping a [`KeyHook`] from inside its own callback cannot join the dispatcher thread (it
//!   is the current thread), so that thread is detached after the ~500 ms stop timeout.

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as backend;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use self::windows as backend;

#[cfg(not(any(target_os = "macos", windows)))]
mod unsupported;
#[cfg(not(any(target_os = "macos", windows)))]
use unsupported as backend;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

use crate::thread_util::BoundedThread;

/// How long `Drop` waits for each hook thread before detaching it.
const STOP_TIMEOUT: Duration = Duration::from_millis(500);

/// A modifier key usable as a push-to-talk trigger. Left and right variants are distinct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookKey {
    LeftCtrl,
    RightCtrl,
    LeftShift,
    RightShift,
    LeftAlt,
    RightAlt,
    /// Left Command (macOS) / left Windows key.
    LeftMeta,
    /// Right Command (macOS) / right Windows key.
    RightMeta,
    /// The Fn / Globe key. macOS only.
    Fn,
}

/// Every [`HookKey`], for resyncing.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) const ALL_KEYS: [HookKey; 9] = [
    HookKey::LeftCtrl,
    HookKey::RightCtrl,
    HookKey::LeftShift,
    HookKey::RightShift,
    HookKey::LeftAlt,
    HookKey::RightAlt,
    HookKey::LeftMeta,
    HookKey::RightMeta,
    HookKey::Fn,
];

impl HookKey {
    /// Whether this key can be used as a trigger on the current OS.
    pub fn is_supported(self) -> bool {
        backend::supports(self)
    }
}

/// What the hook reports to its callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookEvent {
    /// The trigger key went down (auto-repeat is suppressed).
    TriggerDown,
    /// The trigger key went up.
    TriggerUp,
    /// A non-modifier key was pressed while the trigger was held: the user is typing a chord,
    /// not dictating. Reported at most once per hold.
    OtherKeyWhileHeld,
    /// Escape was pressed (key-down only, no repeats). Reported even without a trigger.
    Escape,
}

/// A key event translated from the OS hook, before state tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RawKey {
    /// A modifier changed state.
    Modifier { key: HookKey, down: bool },
    /// Escape changed state. `repeat` is the OS auto-repeat flag where one exists.
    Escape { down: bool, repeat: bool },
    /// Any other (non-modifier) key went down.
    OtherDown,
    /// Resync hint: the OS reports this modifier as not held (e.g. after the hook was
    /// disabled and missed its key-up). Only ever ends a hold, never starts one.
    Released(HookKey),
}

/// Messages to the dispatcher thread.
pub(crate) enum Msg {
    Raw(RawKey),
    SetTrigger(Option<HookKey>),
    Stop,
}

/// Platform-independent hook state: trigger tracking, repeat suppression, chord detection.
#[derive(Debug, Default)]
pub(crate) struct HookState {
    trigger: Option<HookKey>,
    trigger_down: bool,
    chord_reported: bool,
    escape_down: bool,
}

impl HookState {
    pub(crate) fn new(trigger: Option<HookKey>) -> Self {
        Self {
            trigger,
            ..Self::default()
        }
    }

    /// Change the trigger. Any in-progress hold is forgotten without emitting `TriggerUp`.
    pub(crate) fn set_trigger(&mut self, trigger: Option<HookKey>) {
        self.trigger = trigger;
        self.trigger_down = false;
        self.chord_reported = false;
    }

    /// Feed one raw key event; returns the event to report, if any.
    pub(crate) fn handle(&mut self, raw: RawKey) -> Option<HookEvent> {
        match raw {
            RawKey::Modifier { key, down } => self.on_modifier(key, down),
            RawKey::Escape { down, repeat } => self.on_escape(down, repeat),
            RawKey::OtherDown => self.on_other_down(),
            RawKey::Released(key) => self.on_modifier(key, false),
        }
    }

    /// The trigger, if it is currently tracked as held.
    pub(crate) fn held_trigger(&self) -> Option<HookKey> {
        self.trigger.filter(|_| self.trigger_down)
    }

    fn on_modifier(&mut self, key: HookKey, down: bool) -> Option<HookEvent> {
        if self.trigger != Some(key) || down == self.trigger_down {
            return None;
        }
        self.trigger_down = down;
        self.chord_reported = false;
        Some(if down {
            HookEvent::TriggerDown
        } else {
            HookEvent::TriggerUp
        })
    }

    fn on_escape(&mut self, down: bool, repeat: bool) -> Option<HookEvent> {
        let was_down = std::mem::replace(&mut self.escape_down, down);
        (down && !repeat && !was_down).then_some(HookEvent::Escape)
    }

    fn on_other_down(&mut self) -> Option<HookEvent> {
        if !self.trigger_down || self.chord_reported {
            return None;
        }
        self.chord_reported = true;
        Some(HookEvent::OtherKeyWhileHeld)
    }
}

/// A running key hook. Dropping it stops the hook and joins its threads (bounded wait).
pub struct KeyHook {
    tx: Sender<Msg>,
    backend: Option<backend::Backend>,
    dispatcher: Option<BoundedThread>,
}

impl KeyHook {
    /// Install the hook and start reporting events to `on_event` (called on a dedicated
    /// dispatcher thread).
    ///
    /// `trigger: None` reports only [`HookEvent::Escape`]. Fails when the OS refuses the hook
    /// (on macOS: missing Input Monitoring permission) or `trigger` is unsupported on this OS.
    pub fn start(
        trigger: Option<HookKey>,
        on_event: impl Fn(HookEvent) + Send + 'static,
    ) -> anyhow::Result<KeyHook> {
        ensure_supported(trigger)?;
        let (tx, rx) = mpsc::channel();
        let dispatcher = BoundedThread::spawn("aks-hotkey-dispatch", move || {
            dispatch_loop(rx, trigger, backend::key_is_down, on_event)
        })?;
        let backend = match backend::Backend::start(tx.clone()) {
            Ok(b) => b,
            Err(e) => {
                let _ = tx.send(Msg::Stop);
                dispatcher.join_within(STOP_TIMEOUT);
                return Err(e);
            }
        };
        Ok(KeyHook {
            tx,
            backend: Some(backend),
            dispatcher: Some(dispatcher),
        })
    }

    /// Change the trigger key (`None` = Escape only). An unsupported key (e.g. `Fn` on
    /// Windows) is logged and treated as `None`; check [`HookKey::is_supported`] first.
    pub fn set_trigger(&self, trigger: Option<HookKey>) {
        let trigger = match ensure_supported(trigger) {
            Ok(()) => trigger,
            Err(e) => {
                tracing::warn!("{e:#}");
                None
            }
        };
        let _ = self.tx.send(Msg::SetTrigger(trigger));
    }
}

impl Drop for KeyHook {
    fn drop(&mut self) {
        let _ = self.tx.send(Msg::Stop);
        if let Some(backend) = self.backend.take() {
            backend.stop(STOP_TIMEOUT);
        }
        if let Some(dispatcher) = self.dispatcher.take() {
            dispatcher.join_within(STOP_TIMEOUT);
        }
    }
}

fn ensure_supported(trigger: Option<HookKey>) -> anyhow::Result<()> {
    match trigger {
        Some(key) if !key.is_supported() => {
            anyhow::bail!("{key:?} cannot be used as a push-to-talk key on this OS")
        }
        _ => Ok(()),
    }
}

/// Asks the OS whether a key is physically held; `None` when the backend can't tell.
type KeyProbe = fn(HookKey) -> Option<bool>;

fn dispatch_loop(
    rx: Receiver<Msg>,
    trigger: Option<HookKey>,
    probe: KeyProbe,
    on_event: impl Fn(HookEvent),
) {
    let mut state = HookState::new(trigger);
    let emit = |event: Option<HookEvent>| {
        if let Some(event) = event
            && catch_unwind(AssertUnwindSafe(|| on_event(event))).is_err()
        {
            tracing::error!(?event, "hotkey callback panicked");
        }
    };
    while let Ok(msg) = rx.recv() {
        let raw = match msg {
            Msg::Stop => break,
            Msg::SetTrigger(t) => {
                state.set_trigger(t);
                continue;
            }
            Msg::Raw(raw) => raw,
        };
        if let Some(key) = stale_trigger(&state, raw, probe) {
            tracing::debug!(?key, "trigger key-up was missed; resyncing");
            emit(state.handle(RawKey::Released(key)));
        }
        emit(state.handle(raw));
    }
}

/// The held trigger, if the OS says it is no longer down. Only checked on events that are not
/// about the trigger itself, so a stale hold ends before the next event is interpreted.
fn stale_trigger(state: &HookState, raw: RawKey, probe: KeyProbe) -> Option<HookKey> {
    let key = state.held_trigger()?;
    let about_trigger =
        matches!(raw, RawKey::Modifier { key: k, .. } | RawKey::Released(k) if k == key);
    (!about_trigger && probe(key) == Some(false)).then_some(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use HookEvent::*;

    fn modifier(key: HookKey, down: bool) -> RawKey {
        RawKey::Modifier { key, down }
    }

    fn esc(down: bool, repeat: bool) -> RawKey {
        RawKey::Escape { down, repeat }
    }

    fn run(state: &mut HookState, keys: &[RawKey]) -> Vec<HookEvent> {
        keys.iter().filter_map(|k| state.handle(*k)).collect()
    }

    #[test]
    fn trigger_down_up() {
        let mut s = HookState::new(Some(HookKey::RightAlt));
        let ev = run(
            &mut s,
            &[
                modifier(HookKey::RightAlt, true),
                modifier(HookKey::RightAlt, false),
            ],
        );
        assert_eq!(ev, vec![TriggerDown, TriggerUp]);
    }

    #[test]
    fn auto_repeat_is_suppressed() {
        let mut s = HookState::new(Some(HookKey::RightCtrl));
        let down = modifier(HookKey::RightCtrl, true);
        let ev = run(&mut s, &[down, down, down]);
        assert_eq!(ev, vec![TriggerDown]);
    }

    #[test]
    fn stray_up_is_ignored() {
        let mut s = HookState::new(Some(HookKey::RightCtrl));
        assert_eq!(run(&mut s, &[modifier(HookKey::RightCtrl, false)]), vec![]);
    }

    #[test]
    fn other_side_modifier_is_not_the_trigger() {
        let mut s = HookState::new(Some(HookKey::RightAlt));
        let ev = run(
            &mut s,
            &[
                modifier(HookKey::LeftAlt, true),
                modifier(HookKey::LeftAlt, false),
            ],
        );
        assert!(ev.is_empty());
    }

    #[test]
    fn chord_reported_once_per_hold() {
        let mut s = HookState::new(Some(HookKey::LeftMeta));
        let ev = run(
            &mut s,
            &[
                RawKey::OtherDown,
                modifier(HookKey::LeftMeta, true),
                RawKey::OtherDown,
                RawKey::OtherDown,
                modifier(HookKey::LeftMeta, false),
                modifier(HookKey::LeftMeta, true),
                RawKey::OtherDown,
            ],
        );
        assert_eq!(
            ev,
            vec![
                TriggerDown,
                OtherKeyWhileHeld,
                TriggerUp,
                TriggerDown,
                OtherKeyWhileHeld
            ]
        );
    }

    #[test]
    fn modifier_while_held_is_not_a_chord() {
        let mut s = HookState::new(Some(HookKey::RightAlt));
        let ev = run(
            &mut s,
            &[
                modifier(HookKey::RightAlt, true),
                modifier(HookKey::LeftShift, true),
            ],
        );
        assert_eq!(ev, vec![TriggerDown]);
    }

    #[test]
    fn escape_once_per_press() {
        let mut s = HookState::new(None);
        let ev = run(
            &mut s,
            &[
                esc(true, false),
                esc(true, false), // Windows-style repeat (no flag)
                esc(true, true),  // macOS-style repeat (flag set)
                esc(false, false),
                esc(true, false),
            ],
        );
        assert_eq!(ev, vec![Escape, Escape]);
    }

    #[test]
    fn escape_while_trigger_held_is_escape_not_chord() {
        let mut s = HookState::new(Some(HookKey::Fn));
        let ev = run(&mut s, &[modifier(HookKey::Fn, true), esc(true, false)]);
        assert_eq!(ev, vec![TriggerDown, Escape]);
    }

    #[test]
    fn no_trigger_reports_only_escape() {
        let mut s = HookState::new(None);
        let ev = run(
            &mut s,
            &[
                modifier(HookKey::RightAlt, true),
                RawKey::OtherDown,
                esc(true, false),
            ],
        );
        assert_eq!(ev, vec![Escape]);
    }

    #[test]
    fn set_trigger_resets_hold() {
        let mut s = HookState::new(Some(HookKey::RightAlt));
        assert_eq!(
            run(&mut s, &[modifier(HookKey::RightAlt, true)]),
            vec![TriggerDown]
        );
        s.set_trigger(Some(HookKey::RightCtrl));
        let ev = run(
            &mut s,
            &[
                RawKey::OtherDown,
                modifier(HookKey::RightAlt, false),
                modifier(HookKey::RightCtrl, true),
            ],
        );
        assert_eq!(ev, vec![TriggerDown]);
    }

    #[test]
    fn dispatcher_forwards_and_stops() {
        let (tx, rx) = mpsc::channel();
        let (out_tx, out_rx) = mpsc::channel();
        let t = BoundedThread::spawn("t-dispatch", move || {
            dispatch_loop(
                rx,
                Some(HookKey::RightAlt),
                |_| None,
                move |e| {
                    let _ = out_tx.send(e);
                },
            )
        })
        .unwrap();
        tx.send(Msg::Raw(modifier(HookKey::RightAlt, true)))
            .unwrap();
        tx.send(Msg::SetTrigger(None)).unwrap();
        tx.send(Msg::Raw(esc(true, false))).unwrap();
        tx.send(Msg::Stop).unwrap();
        t.join_within(Duration::from_secs(1));
        let got: Vec<_> = out_rx.try_iter().collect();
        assert_eq!(got, vec![TriggerDown, Escape]);
    }

    #[test]
    fn dispatcher_survives_callback_panic() {
        let (tx, rx) = mpsc::channel();
        let (out_tx, out_rx) = mpsc::channel();
        let t = BoundedThread::spawn("t-dispatch-panic", move || {
            dispatch_loop(
                rx,
                None,
                |_| None,
                move |e| {
                    let _ = out_tx.send(e);
                    panic!("boom");
                },
            )
        })
        .unwrap();
        tx.send(Msg::Raw(esc(true, false))).unwrap();
        tx.send(Msg::Raw(esc(false, false))).unwrap();
        tx.send(Msg::Raw(esc(true, false))).unwrap();
        tx.send(Msg::Stop).unwrap();
        t.join_within(Duration::from_secs(1));
        assert_eq!(out_rx.try_iter().count(), 2);
    }

    #[test]
    fn released_hint_ends_hold_but_never_starts_one() {
        let mut s = HookState::new(Some(HookKey::RightAlt));
        assert_eq!(run(&mut s, &[RawKey::Released(HookKey::RightAlt)]), vec![]);
        let ev = run(
            &mut s,
            &[
                modifier(HookKey::RightAlt, true),
                RawKey::Released(HookKey::LeftAlt),
                RawKey::Released(HookKey::RightAlt),
                modifier(HookKey::RightAlt, false),
            ],
        );
        assert_eq!(ev, vec![TriggerDown, TriggerUp]);
    }

    #[test]
    fn dispatcher_resyncs_stale_trigger_with_probe() {
        let (tx, rx) = mpsc::channel();
        let (out_tx, out_rx) = mpsc::channel();
        let t = BoundedThread::spawn("t-dispatch-probe", move || {
            dispatch_loop(
                rx,
                Some(HookKey::RightCtrl),
                |_| Some(false),
                move |e| {
                    let _ = out_tx.send(e);
                },
            )
        })
        .unwrap();
        tx.send(Msg::Raw(modifier(HookKey::RightCtrl, true)))
            .unwrap();
        // The key-up was missed; the next unrelated key reveals it.
        tx.send(Msg::Raw(RawKey::OtherDown)).unwrap();
        tx.send(Msg::Stop).unwrap();
        t.join_within(Duration::from_secs(1));
        let got: Vec<_> = out_rx.try_iter().collect();
        assert_eq!(got, vec![TriggerDown, TriggerUp]);
    }

    #[test]
    #[ignore = "installs a real OS key hook; needs Input Monitoring on macOS"]
    fn real_hook_starts_and_stops() {
        let hook = KeyHook::start(Some(HookKey::RightAlt), |_| {}).unwrap();
        hook.set_trigger(None);
        drop(hook);
    }
}
