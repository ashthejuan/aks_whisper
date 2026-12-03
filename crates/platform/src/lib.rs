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

pub use frontmost::frontmost_app;
pub use hotkey::{HookEvent, HookKey, KeyHook};
pub use insert::{
    DEFAULT_RESTORE_DELAY, InsertMethod, InsertOptions, Inserter, paste_text, type_text,
};
pub use permissions::{Permission, PermissionState, PermissionStatus};
