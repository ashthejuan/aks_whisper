//! OS integration for aks_whisper.
//!
//! - [`hotkey`]: low-level push-to-talk key hook (`CGEventTap` on macOS, `WH_KEYBOARD_LL` on
//!   Windows) running on its own thread.
//! - [`insert`]: put text into the focused field (clipboard paste with restore, or typing).
//! - [`frontmost`]: identify the app that currently has focus.
//! - [`permissions`]: query and request the OS permissions the app needs.
//!
//! Windows note (UIPI): synthetic input (`SendInput`, used for both paste and typing) cannot
//! reach windows of elevated (administrator) processes unless this process is elevated too.
//! Windows gives no error in that case; the text simply does not arrive.

pub mod frontmost;
pub mod hotkey;
pub mod insert;
pub mod permissions;
mod thread_util;

/// `dwExtraInfo` tag on every Windows input event we inject (paste and typing), so our own
/// key hook can tell them apart from real or other software's input.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const INJECTED_MARKER: usize = 0x414B_5357; // "AKSW"

pub use frontmost::{frontmost_app, frontmost_is_self};
pub use hotkey::{HookEvent, HookKey, KeyHook};
pub use insert::{
    DEFAULT_RESTORE_DELAY, InsertError, InsertMethod, InsertOptions, Inserter, paste_text,
    type_text,
};
pub use permissions::{Permission, PermissionState, PermissionStatus};
