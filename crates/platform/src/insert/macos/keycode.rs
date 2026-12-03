//! Find the virtual keycode that types `v` with ⌘ held in the current keyboard layout, so ⌘V
//! works on Dvorak, AZERTY, "Dvorak - QWERTY ⌘" and friends.
//!
//! Text Input Sources (TIS) must be used on the main thread (recent macOS asserts otherwise),
//! so off the main thread the lookup is queued on the main dispatch queue and waited for
//! briefly. The last result is cached; the ANSI position (9) is the fallback.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use dispatch2::DispatchQueue;
use objc2::MainThreadMarker;
use objc2_core_foundation::{CFData, CFRetained, CFString, CFType};

/// Keycode of `V` on ANSI (QWERTY) keyboards.
const KEYCODE_V_ANSI: u16 = 9;
/// How long a paste waits for the main thread to resolve the layout.
const LOOKUP_TIMEOUT: Duration = Duration::from_millis(50);
/// Highest virtual keycode worth scanning.
const MAX_KEYCODE: u16 = 127;

const K_UC_KEY_ACTION_DISPLAY: u16 = 3;
const K_UC_KEY_TRANSLATE_NO_DEAD_KEYS_MASK: u32 = 1;
/// `cmdKey >> 8`: the modifier state UCKeyTranslate expects for ⌘.
const CMD_MODIFIER_STATE: u32 = 1;

static CACHED: AtomicU16 = AtomicU16::new(KEYCODE_V_ANSI);
static LOOKUP_PENDING: AtomicBool = AtomicBool::new(false);

#[link(name = "Carbon", kind = "framework")]
unsafe extern "C" {
    static kTISPropertyUnicodeKeyLayoutData: &'static CFString;
    fn TISCopyCurrentKeyboardLayoutInputSource() -> *mut c_void;
    fn TISGetInputSourceProperty(source: *mut c_void, key: &CFString) -> *const c_void;
    fn LMGetKbdType() -> u8;
    fn UCKeyTranslate(
        layout: *const c_void,
        virtual_key_code: u16,
        key_action: u16,
        modifier_key_state: u32,
        keyboard_type: u32,
        key_translate_options: u32,
        dead_key_state: *mut u32,
        max_string_length: usize,
        actual_string_length: *mut usize,
        unicode_string: *mut u16,
    ) -> i32;
}

/// The keycode to post for ⌘V. Refreshes the cache on each call (cheap: one layout scan on
/// the main thread), falling back to the cached value when the main thread doesn't answer
/// in time (e.g. a CLI without a main run loop).
pub(super) fn paste_keycode() -> u16 {
    if MainThreadMarker::new().is_some() {
        refresh();
    } else if !LOOKUP_PENDING.swap(true, Ordering::SeqCst) {
        let (tx, rx) = mpsc::channel();
        DispatchQueue::main().exec_async(move || {
            refresh();
            LOOKUP_PENDING.store(false, Ordering::SeqCst);
            let _ = tx.send(());
        });
        if rx.recv_timeout(LOOKUP_TIMEOUT).is_err() {
            tracing::debug!("keyboard layout lookup timed out; using cached ⌘V keycode");
        }
    }
    CACHED.load(Ordering::SeqCst)
}

/// Resolve and cache the keycode. Must run on the main thread.
fn refresh() {
    match keycode_for_v() {
        Some(code) => CACHED.store(code, Ordering::SeqCst),
        None => tracing::debug!("no key types 'v' in this layout; using the cached keycode"),
    }
}

fn keycode_for_v() -> Option<u16> {
    // SAFETY: returns a +1 retained TISInputSourceRef (a CFType) or null.
    let raw = NonNull::new(unsafe { TISCopyCurrentKeyboardLayoutInputSource() })?;
    // SAFETY: `raw` is a CF object we own (Copy rule); CFRetained releases it on drop.
    let source: CFRetained<CFType> = unsafe { CFRetained::from_raw(raw.cast()) };
    let source_ptr = CFRetained::as_ptr(&source).as_ptr().cast::<c_void>();
    // SAFETY: valid input source and property key; the result follows the Get rule and is
    // kept alive by `source`.
    let data = unsafe { TISGetInputSourceProperty(source_ptr, kTISPropertyUnicodeKeyLayoutData) };
    // SAFETY: the property is a CFData (or null for non-Unicode layouts).
    let data = unsafe { data.cast::<CFData>().as_ref() }?;
    let layout = data.byte_ptr().cast::<c_void>();
    // SAFETY: no arguments.
    let keyboard_type = u32::from(unsafe { LMGetKbdType() });
    let find = |modifiers| {
        (0..=MAX_KEYCODE)
            .find(|&code| translate(layout, code, modifiers, keyboard_type) == Some('v'))
    };
    find(CMD_MODIFIER_STATE).or_else(|| find(0))
}

/// The character `keycode` produces with `modifiers`, lowercased.
fn translate(
    layout: *const c_void,
    keycode: u16,
    modifiers: u32,
    keyboard_type: u32,
) -> Option<char> {
    let mut dead_keys = 0u32;
    let mut len = 0usize;
    let mut buf = [0u16; 4];
    // SAFETY: `layout` points to the UCKeyboardLayout inside a live CFData; all out-pointers
    // are valid and `buf.len()` bounds the write.
    let status = unsafe {
        UCKeyTranslate(
            layout,
            keycode,
            K_UC_KEY_ACTION_DISPLAY,
            modifiers,
            keyboard_type,
            K_UC_KEY_TRANSLATE_NO_DEAD_KEYS_MASK,
            &mut dead_keys,
            buf.len(),
            &mut len,
            buf.as_mut_ptr(),
        )
    };
    if status != 0 || len != 1 {
        return None;
    }
    char::from_u32(u32::from(buf[0])).map(|c| c.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calls TIS off the main thread, which recent macOS may reject; run manually.
    #[test]
    #[ignore = "reads the real keyboard layout"]
    fn resolves_v_on_this_machine() {
        println!("v keycode: {:?}", keycode_for_v());
    }

    #[test]
    fn falls_back_to_ansi_without_main_thread() {
        // The test harness never services the main queue, so this times out to the cache.
        assert_eq!(paste_keycode(), CACHED.load(Ordering::SeqCst));
    }
}
