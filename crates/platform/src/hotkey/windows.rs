//! Windows backend: `WH_KEYBOARD_LL` on a dedicated thread with a `GetMessageW` loop.

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{self, Sender};
use std::time::Duration;

use anyhow::anyhow;
use windows::Win32::Foundation::{HINSTANCE, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VIRTUAL_KEY, VK_CONTROL, VK_ESCAPE, VK_LCONTROL, VK_LMENU, VK_LSHIFT,
    VK_LWIN, VK_MENU, VK_RCONTROL, VK_RMENU, VK_RSHIFT, VK_RWIN, VK_SHIFT,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetMessageW, HC_ACTION, KBDLLHOOKSTRUCT, LLKHF_EXTENDED,
    LLKHF_INJECTED, MSG, PM_NOREMOVE, PeekMessageW, PostThreadMessageW, SetWindowsHookExW,
    UnhookWindowsHookEx, WH_KEYBOARD_LL, WM_KEYDOWN, WM_KEYUP, WM_QUIT, WM_SYSKEYDOWN, WM_SYSKEYUP,
    WM_USER,
};

use super::{HookKey, Msg, RawKey};
use crate::INJECTED_MARKER;
use crate::thread_util::BoundedThread;

const START_TIMEOUT: Duration = Duration::from_secs(3);
/// Scan code of the right Shift key (the generic `VK_SHIFT` does not say which side).
const SCAN_RSHIFT: u32 = 0x36;
/// AltGr sends a fake left Ctrl with this scan-code bit set before the right Alt.
const SCAN_ALTGR_FAKE_CTRL_BIT: u32 = 0x200;

thread_local! {
    /// The dispatcher channel, set on the hook thread (the LL hook runs on the installing thread).
    static HOOK_TX: RefCell<Option<Sender<Msg>>> = const { RefCell::new(None) };
}

/// `Fn` is handled by keyboard firmware on Windows and never reaches the OS.
pub(super) fn supports(key: HookKey) -> bool {
    key != HookKey::Fn
}

/// Whether `key` is physically held, per `GetAsyncKeyState`.
pub(super) fn key_is_down(key: HookKey) -> Option<bool> {
    let vk = vk_for_key(key)?;
    // SAFETY: plain Win32 call with a valid virtual-key code.
    let state = unsafe { GetAsyncKeyState(i32::from(vk.0)) };
    Some(state < 0) // high bit set = down
}

fn vk_for_key(key: HookKey) -> Option<VIRTUAL_KEY> {
    let vk = match key {
        HookKey::LeftCtrl => VK_LCONTROL,
        HookKey::RightCtrl => VK_RCONTROL,
        HookKey::LeftShift => VK_LSHIFT,
        HookKey::RightShift => VK_RSHIFT,
        HookKey::LeftAlt => VK_LMENU,
        HookKey::RightAlt => VK_RMENU,
        HookKey::LeftMeta => VK_LWIN,
        HookKey::RightMeta => VK_RWIN,
        HookKey::Fn => return None,
    };
    Some(vk)
}

/// The running hook thread.
pub(super) struct Backend {
    /// Set by the hook thread before it installs the hook; 0 until then.
    thread_id: Arc<AtomicU32>,
    thread: BoundedThread,
}

impl Backend {
    /// Spawn the hook thread and wait until the hook is installed (or fails).
    pub(super) fn start(tx: Sender<Msg>) -> anyhow::Result<Self> {
        let (ready_tx, ready_rx) = mpsc::channel();
        let thread_id = Arc::new(AtomicU32::new(0));
        let id_slot = Arc::clone(&thread_id);
        let thread = BoundedThread::spawn("aks-hotkey-hook", move || {
            run_hook_thread(tx, &id_slot, &ready_tx)
        })?;
        let backend = Self { thread_id, thread };
        let ready = ready_rx
            .recv_timeout(START_TIMEOUT)
            .map_err(|_| anyhow!("key hook thread did not start"))
            .and_then(|r| r);
        match ready {
            Ok(()) => Ok(backend),
            Err(e) => {
                backend.stop(START_TIMEOUT);
                Err(e)
            }
        }
    }

    /// Post `WM_QUIT` to the hook thread (if it got far enough to have a queue) and join it
    /// (bounded).
    pub(super) fn stop(self, timeout: Duration) {
        let thread_id = self.thread_id.load(Ordering::SeqCst);
        if thread_id != 0 {
            // SAFETY: plain Win32 call with a thread id published by that thread.
            let posted = unsafe { PostThreadMessageW(thread_id, WM_QUIT, WPARAM(0), LPARAM(0)) };
            if let Err(e) = posted {
                tracing::warn!("could not stop the key hook thread: {e}");
            }
        }
        self.thread.join_within(timeout);
    }
}

fn run_hook_thread(tx: Sender<Msg>, id_slot: &AtomicU32, ready: &Sender<anyhow::Result<()>>) {
    let mut msg = MSG::default();
    // SAFETY: plain Win32 calls; `msg` is a valid out-pointer. PeekMessageW forces this thread's
    // message queue to exist so PostThreadMessageW(WM_QUIT) cannot be lost.
    let thread_id = unsafe {
        let _ = PeekMessageW(&mut msg, None, WM_USER, WM_USER, PM_NOREMOVE);
        GetCurrentThreadId()
    };
    id_slot.store(thread_id, Ordering::SeqCst);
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
    let _ = ready.send(Ok(()));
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
            let event = HookInput {
                vk_code: kb.vkCode,
                scan_code: kb.scanCode,
                flags: kb.flags.0,
                extra_info: kb.dwExtraInfo,
                message: wparam.0 as u32,
            };
            if let Some(raw) = translate(event) {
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

/// The fields of a low-level keyboard event that matter here.
#[derive(Debug, Clone, Copy, Default)]
struct HookInput {
    vk_code: u32,
    scan_code: u32,
    flags: u32,
    extra_info: usize,
    message: u32,
}

/// Translate a hook event into a [`RawKey`]. Pure, so it is unit-testable.
fn translate(e: HookInput) -> Option<RawKey> {
    let HookInput {
        vk_code,
        scan_code,
        flags,
        extra_info,
        message,
    } = e;
    // Ignore only the input we inject ourselves (paste and typing carry our marker); other
    // injected input (remote desktop, automation tools) is treated like real keys.
    if flags & LLKHF_INJECTED.0 != 0 && extra_info == INJECTED_MARKER {
        return None;
    }
    let down = match message {
        WM_KEYDOWN | WM_SYSKEYDOWN => true,
        WM_KEYUP | WM_SYSKEYUP => false,
        _ => return None,
    };
    let vk = VIRTUAL_KEY(u16::try_from(vk_code).ok()?);
    if vk == VK_LCONTROL && scan_code & SCAN_ALTGR_FAKE_CTRL_BIT != 0 {
        return None; // AltGr's synthetic left Ctrl, not a real key press
    }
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

    fn input(vk: VIRTUAL_KEY, scan: u32, flags: u32, message: u32) -> HookInput {
        HookInput {
            vk_code: u32::from(vk.0),
            scan_code: scan,
            flags,
            extra_info: 0,
            message,
        }
    }

    #[test]
    fn right_alt_down_up() {
        assert_eq!(
            translate(input(VK_RMENU, 0x38, LLKHF_EXTENDED.0, WM_SYSKEYDOWN)),
            Some(RawKey::Modifier {
                key: HookKey::RightAlt,
                down: true
            })
        );
        assert_eq!(
            translate(input(VK_RMENU, 0x38, LLKHF_EXTENDED.0, WM_KEYUP)),
            Some(RawKey::Modifier {
                key: HookKey::RightAlt,
                down: false
            })
        );
    }

    #[test]
    fn only_our_injected_events_are_ignored() {
        let mut ours = input(VK_RCONTROL, 0, LLKHF_INJECTED.0, WM_KEYDOWN);
        ours.extra_info = INJECTED_MARKER;
        assert_eq!(translate(ours), None);
        let foreign = input(VK_RCONTROL, 0, LLKHF_INJECTED.0, WM_KEYDOWN);
        assert_eq!(
            translate(foreign),
            Some(RawKey::Modifier {
                key: HookKey::RightCtrl,
                down: true
            })
        );
    }

    #[test]
    fn altgr_fake_left_ctrl_is_ignored() {
        assert_eq!(translate(input(VK_LCONTROL, 0x21D, 0, WM_KEYDOWN)), None);
        assert_eq!(
            translate(input(VK_LCONTROL, 0x1D, 0, WM_KEYDOWN)),
            Some(RawKey::Modifier {
                key: HookKey::LeftCtrl,
                down: true
            })
        );
    }

    #[test]
    fn escape_and_other_keys() {
        assert_eq!(
            translate(input(VK_ESCAPE, 1, 0, WM_KEYDOWN)),
            Some(RawKey::Escape {
                down: true,
                repeat: false
            })
        );
        let a = VIRTUAL_KEY(0x41);
        assert_eq!(
            translate(input(a, 0x1E, 0, WM_KEYDOWN)),
            Some(RawKey::OtherDown)
        );
        assert_eq!(translate(input(a, 0x1E, 0, WM_KEYUP)), None);
    }

    #[test]
    fn fn_is_unsupported() {
        assert!(!supports(HookKey::Fn));
        assert!(supports(HookKey::RightAlt));
        assert_eq!(key_is_down(HookKey::Fn), None);
    }
}
