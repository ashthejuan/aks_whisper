//! macOS paste: snapshot every `NSPasteboard` item, write the text, post ⌘V, restore.

use std::time::Duration;

use anyhow::{Context, bail};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_app_kit::{
    NSPasteboard, NSPasteboardItem, NSPasteboardType, NSPasteboardTypeString, NSPasteboardWriting,
};
use objc2_core_graphics::{
    CGEvent, CGEventFlags, CGEventSource, CGEventSourceStateID, CGEventTapLocation,
};
use objc2_foundation::{NSArray, NSData, NSString};

/// Virtual keycode of the `V` key (ANSI position).
const KEYCODE_V: u16 = 9;

/// Every type and its bytes, for each pasteboard item.
type Snapshot = Vec<Vec<(Retained<NSPasteboardType>, Retained<NSData>)>>;

pub(super) fn paste_text(text: &str, restore_delay: Duration) -> anyhow::Result<()> {
    autoreleasepool(|_| paste_in_pool(text, restore_delay))
}

fn paste_in_pool(text: &str, restore_delay: Duration) -> anyhow::Result<()> {
    let pasteboard = NSPasteboard::generalPasteboard();
    let saved = snapshot(&pasteboard);
    if let Err(e) = write_text(&pasteboard, text) {
        restore(&pasteboard, &saved);
        return Err(e);
    }
    let ours = pasteboard.changeCount();
    if let Err(e) = post_cmd_v() {
        restore_if_unchanged(&pasteboard, ours, &saved);
        return Err(e);
    }
    std::thread::sleep(restore_delay);
    restore_if_unchanged(&pasteboard, ours, &saved);
    Ok(())
}

/// Copy every type/data pair of every item currently on the pasteboard.
fn snapshot(pasteboard: &NSPasteboard) -> Snapshot {
    let Some(items) = pasteboard.pasteboardItems() else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| {
            item.types()
                .iter()
                .filter_map(|ty| item.dataForType(&ty).map(|data| (ty, data)))
                .collect()
        })
        .collect()
}

fn write_text(pasteboard: &NSPasteboard, text: &str) -> anyhow::Result<()> {
    pasteboard.clearContents();
    // SAFETY: reading an immutable AppKit constant.
    let string_type = unsafe { NSPasteboardTypeString };
    if !pasteboard.setString_forType(&NSString::from_str(text), string_type) {
        bail!("could not write the text to the pasteboard");
    }
    Ok(())
}

/// Restore `saved` only if nobody wrote to the pasteboard since our write.
fn restore_if_unchanged(pasteboard: &NSPasteboard, ours: isize, saved: &Snapshot) {
    if pasteboard.changeCount() == ours {
        restore(pasteboard, saved);
    } else {
        tracing::debug!("pasteboard changed after our write; not restoring");
    }
}

fn restore(pasteboard: &NSPasteboard, saved: &Snapshot) {
    pasteboard.clearContents();
    if saved.is_empty() {
        return;
    }
    let items: Vec<Retained<ProtocolObject<dyn NSPasteboardWriting>>> = saved
        .iter()
        .map(|entries| ProtocolObject::from_retained(rebuild_item(entries)))
        .collect();
    if !pasteboard.writeObjects(&NSArray::from_retained_slice(&items)) {
        tracing::warn!("could not restore the previous pasteboard contents");
    }
}

fn rebuild_item(
    entries: &[(Retained<NSPasteboardType>, Retained<NSData>)],
) -> Retained<NSPasteboardItem> {
    let item = NSPasteboardItem::new();
    for (ty, data) in entries {
        item.setData_forType(data, ty);
    }
    item
}

/// Post ⌘V from a private event source, so physically held modifiers (e.g. the push-to-talk
/// key) don't leak into the shortcut.
fn post_cmd_v() -> anyhow::Result<()> {
    let source = CGEventSource::new(CGEventSourceStateID::Private)
        .context("could not create a keyboard event source")?;
    let down = CGEvent::new_keyboard_event(Some(&source), KEYCODE_V, true)
        .context("could not create the ⌘V key-down event")?;
    let up = CGEvent::new_keyboard_event(Some(&source), KEYCODE_V, false)
        .context("could not create the ⌘V key-up event")?;
    for event in [&down, &up] {
        CGEvent::set_flags(Some(event), CGEventFlags::MaskCommand);
        CGEvent::post(CGEventTapLocation::HIDEventTap, Some(event));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flatten(s: &Snapshot) -> Vec<Vec<(String, Vec<u8>)>> {
        s.iter()
            .map(|item| {
                item.iter()
                    .map(|(ty, data)| (ty.to_string(), data.to_vec()))
                    .collect()
            })
            .collect()
    }

    /// Writes to the real clipboard, then restores it. Posts no key events.
    #[test]
    #[ignore = "touches the real system clipboard"]
    fn snapshot_write_restore_roundtrip() {
        autoreleasepool(|_| {
            let pb = NSPasteboard::generalPasteboard();
            let before = snapshot(&pb);
            write_text(&pb, "aks_whisper clipboard test").unwrap();
            let ours = pb.changeCount();
            restore_if_unchanged(&pb, ours, &before);
            assert_eq!(flatten(&snapshot(&pb)), flatten(&before));
        });
    }
}
