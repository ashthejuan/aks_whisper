//! macOS backend: a listen-only `CGEventTap` on its own thread and `CFRunLoop`.

use std::cell::Cell;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::time::Duration;

use anyhow::{Context, anyhow};
use objc2_core_foundation::{CFMachPort, CFRetained, CFRunLoop, kCFRunLoopDefaultMode};
use objc2_core_graphics::{
    CGEvent, CGEventField, CGEventFlags, CGEventMask, CGEventSource, CGEventSourceStateID,
    CGEventTapLocation, CGEventTapOptions, CGEventTapPlacement, CGEventTapProxy, CGEventType,
};

use super::{ALL_KEYS, HookKey, Msg, RawKey};
use crate::thread_util::BoundedThread;

/// How long the run loop sleeps between checks of the stop flag (seconds).
const RUN_LOOP_SLICE_SECS: f64 = 0.1;
/// How long `start` waits for the tap thread to report success or failure.
const START_TIMEOUT: Duration = Duration::from_secs(3);

const KEYCODE_ESCAPE: u16 = 53;

// Device-dependent modifier bits (IOKit `NX_DEVICE*KEYMASK`): these distinguish left from right.
const NX_DEVICE_LCTL: u64 = 0x0000_0001;
const NX_DEVICE_LSHIFT: u64 = 0x0000_0002;
const NX_DEVICE_RSHIFT: u64 = 0x0000_0004;
const NX_DEVICE_LCMD: u64 = 0x0000_0008;
const NX_DEVICE_RCMD: u64 = 0x0000_0010;
const NX_DEVICE_LALT: u64 = 0x0000_0020;
const NX_DEVICE_RALT: u64 = 0x0000_0040;
const NX_DEVICE_RCTL: u64 = 0x0000_2000;
/// All device-dependent bits above. Some (virtual or remapped) keyboards set none of them.
const NX_DEVICE_ALL: u64 = NX_DEVICE_LCTL
    | NX_DEVICE_LSHIFT
    | NX_DEVICE_RSHIFT
    | NX_DEVICE_LCMD
    | NX_DEVICE_RCMD
    | NX_DEVICE_LALT
    | NX_DEVICE_RALT
    | NX_DEVICE_RCTL;

/// Every key can be a trigger on macOS.
pub(super) fn supports(_key: HookKey) -> bool {
    true
}

/// Map a `flagsChanged` keycode to its modifier.
fn modifier_for_keycode(keycode: u16) -> Option<HookKey> {
    let key = match keycode {
        59 => HookKey::LeftCtrl,
        62 => HookKey::RightCtrl,
        56 => HookKey::LeftShift,
        60 => HookKey::RightShift,
        58 => HookKey::LeftAlt,
        61 => HookKey::RightAlt,
        55 => HookKey::LeftMeta,
        54 => HookKey::RightMeta,
        63 => HookKey::Fn,
        _ => return None,
    };
    Some(key)
}

/// The device-dependent bit and the generic (either side) bit set while `key` is down.
fn flag_masks(key: HookKey) -> (u64, u64) {
    match key {
        HookKey::LeftCtrl => (NX_DEVICE_LCTL, CGEventFlags::MaskControl.0),
        HookKey::RightCtrl => (NX_DEVICE_RCTL, CGEventFlags::MaskControl.0),
        HookKey::LeftShift => (NX_DEVICE_LSHIFT, CGEventFlags::MaskShift.0),
        HookKey::RightShift => (NX_DEVICE_RSHIFT, CGEventFlags::MaskShift.0),
        HookKey::LeftAlt => (NX_DEVICE_LALT, CGEventFlags::MaskAlternate.0),
        HookKey::RightAlt => (NX_DEVICE_RALT, CGEventFlags::MaskAlternate.0),
        HookKey::LeftMeta => (NX_DEVICE_LCMD, CGEventFlags::MaskCommand.0),
        HookKey::RightMeta => (NX_DEVICE_RCMD, CGEventFlags::MaskCommand.0),
        HookKey::Fn => (
            CGEventFlags::MaskSecondaryFn.0,
            CGEventFlags::MaskSecondaryFn.0,
        ),
    }
}

/// Whether `key` is down according to `flags`. Uses the left/right device bits when the
/// keyboard reports any, else falls back to the generic modifier bit.
fn is_down_in(key: HookKey, flags: u64) -> bool {
    let (device, generic) = flag_masks(key);
    let mask = if flags & NX_DEVICE_ALL != 0 {
        device
    } else {
        generic
    };
    flags & mask != 0
}

/// Current modifier flags of the whole login session (hardware and posted events).
fn session_flags() -> u64 {
    CGEventSource::flags_state(CGEventSourceStateID::CombinedSessionState).0
}

/// Whether `key` is currently held, per the session's modifier state.
pub(super) fn key_is_down(key: HookKey) -> Option<bool> {
    Some(is_down_in(key, session_flags()))
}

/// Translate a tap event into a [`RawKey`]. Pure, so it is unit-testable.
fn translate(
    event_type: CGEventType,
    keycode: u16,
    flags: u64,
    autorepeat: bool,
) -> Option<RawKey> {
    match event_type {
        CGEventType::FlagsChanged => modifier_for_keycode(keycode).map(|key| RawKey::Modifier {
            key,
            down: is_down_in(key, flags),
        }),
        CGEventType::KeyDown if keycode == KEYCODE_ESCAPE => Some(RawKey::Escape {
            down: true,
            repeat: autorepeat,
        }),
        CGEventType::KeyUp if keycode == KEYCODE_ESCAPE => Some(RawKey::Escape {
            down: false,
            repeat: false,
        }),
        CGEventType::KeyDown => Some(RawKey::OtherDown),
        _ => None,
    }
}

/// State shared with the C callback. Only touched on the tap thread.
struct TapContext {
    tx: Sender<Msg>,
    /// The tap itself, so the callback can re-enable it after a timeout.
    tap: Cell<Option<NonNull<CFMachPort>>>,
    own_pid: i64,
}

/// The running tap thread.
pub(super) struct Backend {
    stop: Arc<AtomicBool>,
    thread: BoundedThread,
}

impl Backend {
    /// Spawn the tap thread and wait until the tap is installed (or fails).
    pub(super) fn start(tx: Sender<Msg>) -> anyhow::Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = mpsc::channel();
        let thread_stop = Arc::clone(&stop);
        let thread = BoundedThread::spawn("aks-hotkey-tap", move || {
            run_tap_thread(tx, &thread_stop, &ready_tx)
        })?;
        let ready = ready_rx
            .recv_timeout(START_TIMEOUT)
            .map_err(|_| anyhow!("key hook thread did not start"))
            .and_then(|r| r);
        if let Err(e) = ready {
            stop.store(true, Ordering::SeqCst);
            thread.join_within(START_TIMEOUT);
            return Err(e);
        }
        Ok(Self { stop, thread })
    }

    /// Stop the run loop and join the tap thread (bounded).
    pub(super) fn stop(self, timeout: Duration) {
        self.stop.store(true, Ordering::SeqCst);
        self.thread.join_within(timeout);
    }
}

fn event_mask() -> CGEventMask {
    [
        CGEventType::KeyDown,
        CGEventType::KeyUp,
        CGEventType::FlagsChanged,
    ]
    .iter()
    .fold(0, |mask, t| mask | (1 << t.0))
}

/// Create the tap. Fails without the Input Monitoring permission.
fn create_tap(ctx: &TapContext) -> anyhow::Result<CFRetained<CFMachPort>> {
    let user_info = ctx as *const TapContext as *mut c_void;
    // SAFETY: `tap_callback` has the signature CoreGraphics expects, and `user_info` points to
    // a `TapContext` that the caller keeps alive until after the tap is invalidated.
    unsafe {
        CGEvent::tap_create(
            CGEventTapLocation::SessionEventTap,
            CGEventTapPlacement::HeadInsertEventTap,
            CGEventTapOptions::ListenOnly,
            event_mask(),
            Some(tap_callback),
            user_info,
        )
    }
    .context(
        "could not create the keyboard event tap: grant Input Monitoring (and Accessibility) \
         to this app in System Settings > Privacy & Security, then restart it",
    )
}

fn run_tap_thread(tx: Sender<Msg>, stop: &AtomicBool, ready: &Sender<anyhow::Result<()>>) {
    let ctx = Box::new(TapContext {
        tx,
        tap: Cell::new(None),
        own_pid: i64::from(std::process::id()),
    });
    let tap = match create_tap(&ctx) {
        Ok(tap) => tap,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    ctx.tap.set(Some(NonNull::from(&*tap)));
    let Some(source) = CFMachPort::new_run_loop_source(None, Some(&tap), 0) else {
        let _ = ready.send(Err(anyhow!(
            "could not create a run loop source for the event tap"
        )));
        tap.invalidate();
        return;
    };
    let Some(run_loop) = CFRunLoop::current() else {
        let _ = ready.send(Err(anyhow!("no CFRunLoop for the event tap thread")));
        tap.invalidate();
        return;
    };
    // SAFETY: reading an immutable framework constant.
    let mode = unsafe { kCFRunLoopDefaultMode };
    run_loop.add_source(Some(&source), mode);
    CGEvent::tap_enable(&tap, true);
    let _ = ready.send(Ok(()));

    while !stop.load(Ordering::SeqCst) {
        CFRunLoop::run_in_mode(mode, RUN_LOOP_SLICE_SECS, false);
    }

    CGEvent::tap_enable(&tap, false);
    source.invalidate();
    tap.invalidate();
    ctx.tap.set(None);
    drop(source);
    drop(tap);
    drop(ctx);
}

/// CoreGraphics callback. Must be fast and must not unwind.
unsafe extern "C-unwind" fn tap_callback(
    _proxy: CGEventTapProxy,
    event_type: CGEventType,
    event: NonNull<CGEvent>,
    user_info: *mut c_void,
) -> *mut CGEvent {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user_info` is the `TapContext` passed to `tap_create`; it outlives the tap
        // and is only accessed on this (the tap's) thread.
        let ctx = unsafe { &*(user_info as *const TapContext) };
        // SAFETY: CoreGraphics guarantees `event` is valid for the duration of the callback.
        let event = unsafe { event.as_ref() };
        handle_event(ctx, event_type, event);
    }));
    // Listen-only tap: the return value is ignored, but pass the event through unchanged.
    event.as_ptr()
}

fn handle_event(ctx: &TapContext, event_type: CGEventType, event: &CGEvent) {
    if event_type == CGEventType::TapDisabledByTimeout
        || event_type == CGEventType::TapDisabledByUserInput
    {
        reenable(ctx);
        return;
    }
    let field = |f: CGEventField| CGEvent::integer_value_field(Some(event), f);
    // Ignore events we synthesized ourselves (the ⌘V paste, enigo typing).
    if field(CGEventField::EventSourceUnixProcessID) == ctx.own_pid {
        return;
    }
    let keycode = u16::try_from(field(CGEventField::KeyboardEventKeycode)).unwrap_or(u16::MAX);
    let autorepeat = field(CGEventField::KeyboardEventAutorepeat) != 0;
    let flags = CGEvent::flags(Some(event)).0;
    if let Some(raw) = translate(event_type, keycode, flags, autorepeat) {
        let _ = ctx.tx.send(Msg::Raw(raw));
    }
}

fn reenable(ctx: &TapContext) {
    if let Some(tap) = ctx.tap.get() {
        tracing::warn!("event tap was disabled by the system; re-enabling");
        // SAFETY: the pointer is set from the live `CFRetained<CFMachPort>` owned by the tap
        // thread and cleared before that is dropped; callbacks only run on that thread.
        CGEvent::tap_enable(unsafe { tap.as_ref() }, true);
    }
    resync(ctx);
}

/// After the tap was disabled it may have missed key-ups: report every modifier that is no
/// longer held so the dispatcher can end a stale hold.
fn resync(ctx: &TapContext) {
    let flags = session_flags();
    for key in ALL_KEYS.into_iter().filter(|k| !is_down_in(*k, flags)) {
        let _ = ctx.tx.send(Msg::Raw(RawKey::Released(key)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn right_option_down_and_up() {
        let down = translate(
            CGEventType::FlagsChanged,
            61,
            NX_DEVICE_RALT | 0x80000,
            false,
        );
        assert_eq!(
            down,
            Some(RawKey::Modifier {
                key: HookKey::RightAlt,
                down: true
            })
        );
        // Left option still held, right released: generic Alternate flag remains set.
        let up = translate(
            CGEventType::FlagsChanged,
            61,
            NX_DEVICE_LALT | 0x80000,
            false,
        );
        assert_eq!(
            up,
            Some(RawKey::Modifier {
                key: HookKey::RightAlt,
                down: false
            })
        );
    }

    #[test]
    fn falls_back_to_generic_flags_without_device_bits() {
        let alt = CGEventFlags::MaskAlternate.0;
        assert_eq!(
            translate(CGEventType::FlagsChanged, 61, alt, false),
            Some(RawKey::Modifier {
                key: HookKey::RightAlt,
                down: true
            })
        );
        assert_eq!(
            translate(CGEventType::FlagsChanged, 61, 0, false),
            Some(RawKey::Modifier {
                key: HookKey::RightAlt,
                down: false
            })
        );
    }

    #[test]
    fn fn_key_uses_secondary_fn_flag() {
        let down = translate(CGEventType::FlagsChanged, 63, 0x80_0000, false);
        assert_eq!(
            down,
            Some(RawKey::Modifier {
                key: HookKey::Fn,
                down: true
            })
        );
    }

    #[test]
    fn escape_and_other_keys() {
        assert_eq!(
            translate(CGEventType::KeyDown, 53, 0, true),
            Some(RawKey::Escape {
                down: true,
                repeat: true
            })
        );
        assert_eq!(
            translate(CGEventType::KeyUp, 53, 0, false),
            Some(RawKey::Escape {
                down: false,
                repeat: false
            })
        );
        assert_eq!(
            translate(CGEventType::KeyDown, 0, 0, false),
            Some(RawKey::OtherDown)
        );
        assert_eq!(translate(CGEventType::KeyUp, 0, 0, false), None);
        assert_eq!(translate(CGEventType::FlagsChanged, 57, 0, false), None); // caps lock
    }

    #[test]
    fn mask_covers_key_events() {
        assert_eq!(event_mask(), (1 << 10) | (1 << 11) | (1 << 12));
    }
}
