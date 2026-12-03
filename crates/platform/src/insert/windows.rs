//! Windows paste: `arboard` snapshot (text or image), set text, `SendInput` Ctrl+V, restore.
//!
//! Limitation: only plain text and images are restored; other formats (files, HTML, RTF) that
//! were on the clipboard are lost. Input into elevated windows is blocked by UIPI without error.

use std::time::Duration;

use anyhow::{Context, bail};
use arboard::{Clipboard, ImageData};
use windows::Win32::System::DataExchange::GetClipboardSequenceNumber;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    INPUT, INPUT_0, INPUT_KEYBOARD, KEYBD_EVENT_FLAGS, KEYBDINPUT, KEYEVENTF_KEYUP, SendInput,
    VIRTUAL_KEY, VK_CONTROL, VK_V,
};

/// What was on the clipboard before we wrote to it.
enum Saved {
    Text(String),
    Image(ImageData<'static>),
    Empty,
}

impl Saved {
    fn capture(clipboard: &mut Clipboard) -> Self {
        if let Ok(text) = clipboard.get_text() {
            return Saved::Text(text);
        }
        match clipboard.get_image() {
            Ok(image) => Saved::Image(image),
            Err(_) => Saved::Empty,
        }
    }

    fn restore(self, clipboard: &mut Clipboard) {
        let result = match self {
            Saved::Text(text) => clipboard.set_text(text),
            Saved::Image(image) => clipboard.set_image(image),
            Saved::Empty => clipboard.clear(),
        };
        if let Err(e) = result {
            tracing::warn!("could not restore the previous clipboard contents: {e}");
        }
    }
}

pub(super) fn paste_text(text: &str, restore_delay: Duration) -> anyhow::Result<()> {
    let mut clipboard = Clipboard::new().context("could not open the clipboard")?;
    let saved = Saved::capture(&mut clipboard);
    clipboard
        .set_text(text)
        .context("could not write the text to the clipboard")?;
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

fn key_input(vk: VIRTUAL_KEY, up: bool) -> INPUT {
    let flags = if up {
        KEYEVENTF_KEYUP
    } else {
        KEYBD_EVENT_FLAGS(0)
    };
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn send_ctrl_v() -> anyhow::Result<()> {
    let inputs = [
        key_input(VK_CONTROL, false),
        key_input(VK_V, false),
        key_input(VK_V, true),
        key_input(VK_CONTROL, true),
    ];
    let size = i32::try_from(std::mem::size_of::<INPUT>()).context("INPUT size overflow")?;
    // SAFETY: `inputs` is a valid slice of initialized INPUT structs and `size` is their size.
    let sent = unsafe { SendInput(&inputs, size) };
    // Nothing sent: safe to fall back to typing. Partially sent: the paste may have happened,
    // so report success rather than risk inserting the text twice.
    if sent == 0 {
        bail!("SendInput was blocked; no key events were sent");
    }
    if sent as usize != inputs.len() {
        tracing::warn!("SendInput sent only {sent} of {} key events", inputs.len());
    }
    Ok(())
}
