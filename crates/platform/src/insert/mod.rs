//! Text insertion into the focused field.
//!
//! The default is a clipboard paste: save the clipboard, put the text on it, send Cmd/Ctrl+V,
//! wait, then restore the saved clipboard unless something else changed it in the meantime.
//! Typing (via `enigo`) is the fallback, and is used directly for apps that block paste.

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as backend;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use self::windows as backend;

#[cfg(not(any(target_os = "macos", windows)))]
mod backend {
    use std::time::Duration;

    pub(super) fn paste_text(_text: &str, _restore_delay: Duration) -> anyhow::Result<()> {
        anyhow::bail!("clipboard paste is only supported on macOS and Windows")
    }
}

use std::time::Duration;

use anyhow::anyhow;
use enigo::{Enigo, Keyboard, Settings};

use crate::frontmost::frontmost_app;

/// Default wait between sending the paste shortcut and restoring the clipboard.
pub const DEFAULT_RESTORE_DELAY: Duration = Duration::from_millis(150);

/// How text gets into the focused field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InsertMethod {
    /// Clipboard + Cmd/Ctrl+V, then restore the clipboard. Falls back to typing on error.
    #[default]
    Paste,
    /// Synthesize keystrokes for each character.
    Type,
}

/// Insertion settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsertOptions {
    /// Preferred method.
    pub method: InsertMethod,
    /// Wait after Cmd/Ctrl+V before restoring the clipboard.
    pub restore_delay: Duration,
    /// Apps that always get [`InsertMethod::Type`]: bundle ids on macOS, exe names on Windows.
    /// Compared case-insensitively.
    pub type_apps: Vec<String>,
}

impl Default for InsertOptions {
    fn default() -> Self {
        Self {
            method: InsertMethod::Paste,
            restore_delay: DEFAULT_RESTORE_DELAY,
            type_apps: Vec::new(),
        }
    }
}

impl InsertOptions {
    /// The method to use when `frontmost` (bundle id / exe name) has focus.
    pub fn method_for(&self, frontmost: Option<&str>) -> InsertMethod {
        let forced = frontmost.is_some_and(|app| {
            self.type_apps
                .iter()
                .any(|listed| listed.eq_ignore_ascii_case(app))
        });
        if forced {
            InsertMethod::Type
        } else {
            self.method
        }
    }
}

/// Inserts text into whatever field has focus. Implements [`aks_core::TextSink`].
#[derive(Debug, Clone, Default)]
pub struct Inserter {
    opts: InsertOptions,
}

impl Inserter {
    /// Create an inserter with the given options.
    pub fn new(opts: InsertOptions) -> Self {
        Self { opts }
    }

    /// Replace the options (e.g. after the user changes settings).
    pub fn set_options(&mut self, opts: InsertOptions) {
        self.opts = opts;
    }

    /// The current options.
    pub fn options(&self) -> &InsertOptions {
        &self.opts
    }
}

impl aks_core::TextSink for Inserter {
    fn insert(&mut self, text: &str) -> anyhow::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let app = frontmost_app();
        match self.opts.method_for(app.as_deref()) {
            InsertMethod::Type => type_text(text),
            InsertMethod::Paste => paste_text(text, self.opts.restore_delay).or_else(|e| {
                tracing::warn!("paste failed ({e:#}); typing instead");
                type_text(text)
            }),
        }
    }
}

/// Paste `text` via the clipboard and restore the previous clipboard after `restore_delay`.
///
/// The restore is skipped when the clipboard changed after we wrote to it (the user or a
/// clipboard manager copied something). An `Err` means the paste shortcut was **not** sent,
/// so falling back to typing cannot insert the text twice. On macOS, posting ⌘V needs the
/// Accessibility permission; without it the OS drops the event silently.
pub fn paste_text(text: &str, restore_delay: Duration) -> anyhow::Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    backend::paste_text(text, restore_delay)
}

/// Type `text` as synthesized keystrokes (slower than paste, but works where paste is blocked).
pub fn type_text(text: &str) -> anyhow::Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    let mut enigo =
        Enigo::new(&Settings::default()).map_err(|e| anyhow!("could not start typing: {e}"))?;
    enigo
        .text(text)
        .map_err(|e| anyhow!("typing the text failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aks_core::TextSink;

    #[test]
    fn default_options() {
        let o = InsertOptions::default();
        assert_eq!(o.method, InsertMethod::Paste);
        assert_eq!(o.restore_delay, Duration::from_millis(150));
        assert!(o.type_apps.is_empty());
    }

    #[test]
    fn type_apps_force_typing_case_insensitively() {
        let o = InsertOptions {
            type_apps: vec!["com.Example.Terminal".into(), "putty.exe".into()],
            ..InsertOptions::default()
        };
        assert_eq!(
            o.method_for(Some("com.example.terminal")),
            InsertMethod::Type
        );
        assert_eq!(o.method_for(Some("PuTTY.EXE")), InsertMethod::Type);
        assert_eq!(o.method_for(Some("com.apple.Notes")), InsertMethod::Paste);
        assert_eq!(o.method_for(None), InsertMethod::Paste);
    }

    #[test]
    fn type_method_applies_everywhere() {
        let o = InsertOptions {
            method: InsertMethod::Type,
            ..InsertOptions::default()
        };
        assert_eq!(o.method_for(Some("anything")), InsertMethod::Type);
    }

    #[test]
    fn set_options_replaces() {
        let mut i = Inserter::default();
        i.set_options(InsertOptions {
            method: InsertMethod::Type,
            ..InsertOptions::default()
        });
        assert_eq!(i.options().method, InsertMethod::Type);
    }

    #[test]
    fn empty_text_is_a_no_op() {
        let mut i = Inserter::default();
        assert!(i.insert("").is_ok());
        assert!(paste_text("", DEFAULT_RESTORE_DELAY).is_ok());
        assert!(type_text("").is_ok());
    }
}
