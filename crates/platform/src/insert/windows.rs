//! Windows paste: `arboard` snapshot (text or image), set text, `SendInput` Ctrl+V, restore.
//!
//! Limitation: only plain text and images are restored; other formats (HTML, RTF) that were on
//! the clipboard alongside them are lost. If the clipboard held only formats we can't read
//! (e.g. copied files), it is left holding our text rather than being cleared. Input into
//! elevated windows is blocked by UIPI without error.

use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use arboard::{Clipboard, ImageData, SetExtWindows};
use windows::Win32::System::DataExchange::{CountClipboardFormats, GetClipboardSequenceNumber};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBD_EVENT_FLAGS, KEYBDINPUT,
    KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, MAPVK_VK_TO_VSC, MapVirtualKeyW, SendInput,
    VIRTUAL_KEY, VK_CONTROL, VK_LMENU, VK_LSHIFT, VK_LWIN, VK_RCONTROL, VK_RMENU, VK_RSHIFT,
    VK_RWIN, VK_V,
};

use super::InsertError;
use crate::INJECTED_MARKER;

/// Modifiers that would turn Ctrl+V into another shortcut if physically held.
const LEAKY_MODIFIERS: [VIRTUAL_KEY; 6] =
    [VK_LSHIFT, VK_RSHIFT, VK_LMENU, VK_RMENU, VK_LWIN, VK_RWIN];
/// How long to wait for the user to let go of those modifiers before releasing them for them.
const MODIFIER_RELEASE_WAIT: Duration = Duration::from_millis(300);
const MODIFIER_POLL: Duration = Duration::from_millis(10);

/// What was on the clipboard before we wrote to it.
enum Saved {
    Text(String),
    Image(ImageData<'static>),
    /// The clipboard was empty: clear it again afterwards.
    Empty,
    /// Something we can't read (files, custom formats): leave the clipboard alone afterwards.
    Unreadable,
}

impl Saved {
    fn capture(clipboard: &mut Clipboard) -> Self {
        if let Ok(text) = clipboard.get_text() {
            return Saved::Text(text);
        }
        if let Ok(image) = clipboard.get_image() {
            return Saved::Image(image);
        }
        // SAFETY: no arguments; counts formats on the clipboard.
        if unsafe { CountClipboardFormats() } == 0 {
            Saved::Empty
        } else {
            Saved::Unreadable
        }
    }

    fn restore(self, clipboard: &mut Clipboard) {
        let result = match self {
            Saved::Text(text) => private_set(clipboard).text(text),
            Saved::Image(image) => private_set(clipboard).image(image),
            Saved::Empty => clipboard.clear(),
            Saved::Unreadable => {
                tracing::debug!("previous clipboard format is unreadable; not restoring");
                Ok(())
            }
        };
        if let Err(e) = result {
            tracing::warn!("could not restore the previous clipboard contents: {e}");
        }
    }
}

/// A clipboard write excluded from Windows clipboard history, cloud sync and monitoring apps.
fn private_set(clipboard: &mut Clipboard) -> arboard::Set<'_> {
    clipboard
        .set()
        .exclude_from_history()
        .exclude_from_cloud()
        .exclude_from_monitoring()
}

/// Nothing to check on Windows (UIPI failures are silent).
pub(super) fn preflight() -> Result<(), InsertError> {
    Ok(())
}

pub(super) fn paste_text(text: &str, restore_delay: Duration) -> anyhow::Result<()> {
    let mut clipboard = Clipboard::new().context("could not open the clipboard")?;
    let saved = Saved::capture(&mut clipboard);
    private_set(&mut clipboard)
        .text(text)
        .context("could not write the text to the clipboard")?;
    // arboard doesn't expose the sequence number of its own write; read it right away.
    let ours = sequence_number();
    if let Err(e) = send_ctrl_v() {
        restore_if_unchanged(&mut clipboard, ours, saved);
        return Err(e);
    }
    std::thread::sleep(restore_delay);
    restore_if_unchanged(&mut clipboard, ours, saved);
    Ok(())
}

fn sequence_number() -> u32 {
    // SAFETY: no arguments; reads a global counter.
    unsafe { GetClipboardSequenceNumber() }
}

fn restore_if_unchanged(clipboard: &mut Clipboard, ours: u32, saved: Saved) {
    if sequence_number() == ours {
        saved.restore(clipboard);
    } else {
        tracing::debug!("clipboard changed after our write; not restoring");
    }
}

fn is_held(vk: VIRTUAL_KEY) -> bool {
    // SAFETY: plain Win32 call with a valid virtual-key code.
    unsafe { GetAsyncKeyState(i32::from(vk.0)) < 0 }
}

/// Wait briefly for leaky modifiers to be released; return the ones still held.
fn wait_for_modifier_release() -> Vec<VIRTUAL_KEY> {
    let deadline = Instant::now() + MODIFIER_RELEASE_WAIT;
    loop {
        let held: Vec<_> = LEAKY_MODIFIERS
            .into_iter()
            .filter(|vk| is_held(*vk))
            .collect();
        if held.is_empty() || Instant::now() >= deadline {
            return held;
        }
        std::thread::sleep(MODIFIER_POLL);
    }
}

fn is_extended(vk: VIRTUAL_KEY) -> bool {
    matches!(vk, VK_RCONTROL | VK_RMENU | VK_LWIN | VK_RWIN)
}

fn key_input(vk: VIRTUAL_KEY, up: bool) -> INPUT {
    let mut flags = if up {
        KEYEVENTF_KEYUP
    } else {
        KEYBD_EVENT_FLAGS(0)
    };
    if is_extended(vk) {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    // SAFETY: plain Win32 call; returns 0 for keys without a scan code.
    let scan = unsafe { MapVirtualKeyW(u32::from(vk.0), MAPVK_VK_TO_VSC) };
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: u16::try_from(scan).unwrap_or(0),
                dwFlags: flags,
                time: 0,
                dwExtraInfo: INJECTED_MARKER,
            },
        },
    }
}

/// Ctrl down, synthetic key-ups for modifiers the user still holds (after Ctrl, so releasing
/// Alt/Win doesn't open a menu or Start), then V down/up and Ctrl up.
fn paste_sequence(still_held: &[VIRTUAL_KEY]) -> Vec<INPUT> {
    let mut inputs = vec![key_input(VK_CONTROL, false)];
    inputs.extend(still_held.iter().map(|vk| key_input(*vk, true)));
    inputs.extend([
        key_input(VK_V, false),
        key_input(VK_V, true),
        key_input(VK_CONTROL, true),
    ]);
    inputs
}

fn send(inputs: &[INPUT]) -> anyhow::Result<usize> {
    let size = i32::try_from(std::mem::size_of::<INPUT>()).context("INPUT size overflow")?;
    // SAFETY: `inputs` is a valid slice of initialized INPUT structs and `size` is their size.
    let sent = unsafe { SendInput(inputs, size) };
    Ok(sent as usize)
}

fn send_ctrl_v() -> anyhow::Result<()> {
    let held = wait_for_modifier_release();
    if !held.is_empty() {
        tracing::debug!(?held, "modifiers still held; releasing them for the paste");
    }
    let inputs = paste_sequence(&held);
    let sent = send(&inputs)?;
    // Nothing sent: safe to fall back to typing.
    if sent == 0 {
        bail!("SendInput was blocked; no key events were sent");
    }
    // Partially sent: the paste may have happened, so report success rather than risk
    // inserting twice, but make sure V and Ctrl are not left stuck down.
    if sent < inputs.len() {
        tracing::warn!("SendInput sent only {sent} of {} key events", inputs.len());
        let _ = send(&[key_input(VK_V, true), key_input(VK_CONTROL, true)]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // SAFETY (tests): reading the `ki` arm of INPUTs built as keyboard input.
    fn keys(inputs: &[INPUT]) -> Vec<(u16, bool)> {
        inputs
            .iter()
            .map(|i| {
                let ki = unsafe { i.Anonymous.ki };
                (ki.wVk.0, ki.dwFlags.contains(KEYEVENTF_KEYUP))
            })
            .collect()
    }

    #[test]
    fn sequence_releases_held_modifiers_after_ctrl() {
        let seq = paste_sequence(&[VK_RMENU]);
        assert_eq!(
            keys(&seq),
            vec![
                (VK_CONTROL.0, false),
                (VK_RMENU.0, true),
                (VK_V.0, false),
                (VK_V.0, true),
                (VK_CONTROL.0, true),
            ]
        );
    }

    #[test]
    fn inputs_carry_marker_and_extended_flag() {
        let input = key_input(VK_RMENU, true);
        let ki = unsafe { input.Anonymous.ki };
        assert_eq!(ki.dwExtraInfo, INJECTED_MARKER);
        assert!(ki.dwFlags.contains(KEYEVENTF_EXTENDEDKEY));
    }
}
