//! Windows backend: `WH_KEYBOARD_LL` on a dedicated thread with a `GetMessageW` loop.

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, Sender};
use std::time::Duration;

use anyhow::anyhow;
use windows::Win32::Foundation::{HINSTANCE, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    VIRTUAL_KEY, VK_CONTROL, VK_ESCAPE, VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_LWIN, VK_MENU,
    VK_RCONTROL, VK_RMENU, VK_RSHIFT, VK_RWIN, VK_SHIFT,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetMessageW, HC_ACTION, KBDLLHOOKSTRUCT, LLKHF_EXTENDED,
    LLKHF_INJECTED, MSG, PM_NOREMOVE, PeekMessageW, PostThreadMessageW, SetWindowsHookExW,
    UnhookWindowsHookEx, WH_KEYBOARD_LL, WM_KEYDOWN, WM_KEYUP, WM_QUIT, WM_SYSKEYDOWN, WM_SYSKEYUP,
    WM_USER,
};

use super::{HookKey, Msg, RawKey};
use crate::thread_util::BoundedThread;

const START_TIMEOUT: Duration = Duration::from_secs(3);
/// Scan code of the right Shift key (the generic `VK_SHIFT` does not say which side).
const SCAN_RSHIFT: u32 = 0x36;

thread_local! {
    /// The dispatcher channel, set on the hook thread (the LL hook runs on the installing thread).
    static HOOK_TX: RefCell<Option<Sender<Msg>>> = const { RefCell::new(None) };
}

/// `Fn` is handled by keyboard firmware on Windows and never reaches the OS.
pub(super) fn supports(key: HookKey) -> bool {
    key != HookKey::Fn
}

/// The running hook thread.
pub(super) struct Backend {
    thread_id: u32,
    thread: BoundedThread,
}

impl Backend {
    /// Spawn the hook thread and wait until the hook is installed (or fails).
    pub(super) fn start(tx: Sender<Msg>) -> anyhow::Result<Self> {
        let (ready_tx, ready_rx) = mpsc::channel();
        let thread =
            BoundedThread::spawn("aks-hotkey-hook", move || run_hook_thread(tx, &ready_tx))?;
        let ready = ready_rx
            .recv_timeout(START_TIMEOUT)
            .map_err(|_| anyhow!("key hook thread did not start"))
            .and_then(|r| r);
        match ready {
            Ok(thread_id) => Ok(Self { thread_id, thread }),
            Err(e) => {
                thread.join_within(START_TIMEOUT);
                Err(e)
            }
        }
    }

    /// Post `WM_QUIT` to the hook thread and join it (bounded).
    pub(super) fn stop(self, timeout: Duration) {
        // SAFETY: plain Win32 call with a thread id we obtained from that thread.
        let posted = unsafe { PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0)) };
        if let Err(e) = posted {
            tracing::warn!("could not stop the key hook thread: {e}");
        }
        self.thread.join_within(timeout);
    }
}

fn run_hook_thread(tx: Sender<Msg>, ready: &Sender<anyhow::Result<u32>>) {
    let mut msg = MSG::default();
    // SAFETY: plain Win32 calls; `msg` is a valid out-pointer. PeekMessageW forces this thread's
    // message queue to exist so PostThreadMessageW(WM_QUIT) cannot be lost.
    let thread_id = unsafe {
        let _ = PeekMessageW(&mut msg, None, WM_USER, WM_USER, PM_NOREMOVE);
        GetCurrentThreadId()
    };
    HOOK_TX.with(|cell| *cell.borrow_mut() = Some(tx));
    // SAFETY: `ll_keyboard_proc` has the HOOKPROC signature; the module handle is our own exe.
    let hook = unsafe {
        let module = GetModuleHandleW(None).ok().map(|m| HINSTANCE(m.0));
        SetWindowsHookExW(WH_KEYBOARD_LL, Some(ll_keyboard_proc), module, 0)
    };
    let hook = match hook {
        Ok(hook) => hook,
        Err(e) => {
            let _ = ready.send(Err(anyhow!("could not install the keyboard hook: {e}")));
            return;
        }
    };
    let _ = ready.send(Ok(thread_id));
    // SAFETY: standard message loop on the thread that owns the hook; `msg` is valid.
    unsafe {
        while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
            DispatchMessageW(&msg);
        }
        if let Err(e) = UnhookWindowsHookEx(hook) {
            tracing::warn!("UnhookWindowsHookEx failed: {e}");
        }
    }
    HOOK_TX.with(|cell| cell.borrow_mut().take());
}

/// Low-level keyboard hook procedure. Must be fast and must not unwind.
unsafe extern "system" fn ll_keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: for HC_ACTION, `lparam` points to a valid KBDLLHOOKSTRUCT.
            let kb = unsafe { &*(lparam.0 as *const KBDLLHOOKSTRUCT) };
            if let Some(raw) = translate(kb.vkCode, kb.scanCode, kb.flags.0, wparam.0 as u32) {
                HOOK_TX.with(|cell| {
                    if let Some(tx) = cell.borrow().as_ref() {
                        let _ = tx.send(Msg::Raw(raw));
                    }
                });
            }
        }));
    }
    // SAFETY: always pass the event on; the hook handle argument is ignored by modern Windows.
    unsafe { CallNextHookEx(None, code, wparam, lparam) }
}

/// Translate a hook event into a [`RawKey`]. Pure, so it is unit-testable.
fn translate(vk_code: u32, scan_code: u32, flags: u32, message: u32) -> Option<RawKey> {
    // Ignore injected input, including our own SendInput paste and enigo typing.
    if flags & LLKHF_INJECTED.0 != 0 {
        return None;
    }
    let down = match message {
        WM_KEYDOWN | WM_SYSKEYDOWN => true,
        WM_KEYUP | WM_SYSKEYUP => false,
        _ => return None,
    };
    let vk = VIRTUAL_KEY(u16::try_from(vk_code).ok()?);
    if vk == VK_ESCAPE {
        return Some(RawKey::Escape {
            down,
            repeat: false,
        });
    }
    let extended = flags & LLKHF_EXTENDED.0 != 0;
    match modifier_for_vk(vk, scan_code, extended) {
        Some(key) => Some(RawKey::Modifier { key, down }),
        None => down.then_some(RawKey::OtherDown),
    }
}

fn modifier_for_vk(vk: VIRTUAL_KEY, scan_code: u32, extended: bool) -> Option<HookKey> {
    let key = match vk {
        VK_LCONTROL => HookKey::LeftCtrl,
        VK_RCONTROL => HookKey::RightCtrl,
        VK_LSHIFT => HookKey::LeftShift,
        VK_RSHIFT => HookKey::RightShift,
        VK_LMENU => HookKey::LeftAlt,
        VK_RMENU => HookKey::RightAlt,
        VK_LWIN => HookKey::LeftMeta,
        VK_RWIN => HookKey::RightMeta,
        // Generic codes (rare in LL hooks): the side comes from the extended flag / scan code.
        VK_CONTROL if extended => HookKey::RightCtrl,
        VK_CONTROL => HookKey::LeftCtrl,
        VK_MENU if extended => HookKey::RightAlt,
        VK_MENU => HookKey::LeftAlt,
        VK_SHIFT if scan_code == SCAN_RSHIFT => HookKey::RightShift,
        VK_SHIFT => HookKey::LeftShift,
        _ => return None,
    };
    Some(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn right_alt_down_up() {
        let vk = u32::from(VK_RMENU.0);
        assert_eq!(
            translate(vk, 0x38, LLKHF_EXTENDED.0, WM_SYSKEYDOWN),
            Some(RawKey::Modifier {
                key: HookKey::RightAlt,
                down: true
            })
        );
        assert_eq!(
            translate(vk, 0x38, LLKHF_EXTENDED.0, WM_KEYUP),
            Some(RawKey::Modifier {
                key: HookKey::RightAlt,
                down: false
            })
        );
    }

    #[test]
    fn injected_events_are_ignored() {
        let vk = u32::from(VK_RCONTROL.0);
        assert_eq!(translate(vk, 0, LLKHF_INJECTED.0, WM_KEYDOWN), None);
    }

    #[test]
    fn escape_and_other_keys() {
        assert_eq!(
            translate(u32::from(VK_ESCAPE.0), 1, 0, WM_KEYDOWN),
            Some(RawKey::Escape {
                down: true,
                repeat: false
            })
        );
        assert_eq!(
            translate(0x41, 0x1E, 0, WM_KEYDOWN),
            Some(RawKey::OtherDown)
        );
        assert_eq!(translate(0x41, 0x1E, 0, WM_KEYUP), None);
    }

    #[test]
    fn fn_is_unsupported() {
        assert!(!supports(HookKey::Fn));
        assert!(supports(HookKey::RightAlt));
    }
}
