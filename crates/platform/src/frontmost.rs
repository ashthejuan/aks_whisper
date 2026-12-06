//! Identify the app that currently has keyboard focus.

/// The frontmost app: its bundle identifier on macOS (e.g. `com.apple.Notes`) or its exe file
/// name on Windows (e.g. `notepad.exe`). `None` when it cannot be determined.
///
/// On macOS the answer comes from `NSWorkspace`, which is kept current by the main run loop;
/// in a GUI app (Tauri) that loop is always running.
pub fn frontmost_app() -> Option<String> {
    imp::frontmost_app()
}

/// Whether this process owns the frontmost window (e.g. the tray menu or our own window has
/// focus), so a paste would not reach another app.
pub fn frontmost_is_self() -> bool {
    imp::frontmost_is_self()
}

#[cfg(target_os = "macos")]
mod imp {
    use objc2::rc::autoreleasepool;
    use objc2_app_kit::NSWorkspace;

    pub(super) fn frontmost_app() -> Option<String> {
        autoreleasepool(|_| {
            let app = NSWorkspace::sharedWorkspace().frontmostApplication()?;
            app.bundleIdentifier().map(|id| id.to_string())
        })
    }

    pub(super) fn frontmost_is_self() -> bool {
        autoreleasepool(|_| {
            NSWorkspace::sharedWorkspace()
                .frontmostApplication()
                .is_some_and(|app| {
                    u32::try_from(app.processIdentifier()).is_ok_and(|p| p == std::process::id())
                })
        })
    }
}

#[cfg(windows)]
mod imp {
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::Threading::{
        GetCurrentProcessId, OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
        QueryFullProcessImageNameW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    use windows::core::PWSTR;

    /// Long enough for any Win32 path (the extended-length limit).
    const MAX_PATH_CHARS: usize = 32_768;

    pub(super) fn frontmost_app() -> Option<String> {
        let pid = foreground_pid()?;
        let path = process_image_path(pid)?;
        file_name(&path)
    }

    pub(super) fn frontmost_is_self() -> bool {
        // SAFETY: plain Win32 call with no arguments.
        foreground_pid().is_some_and(|pid| pid == unsafe { GetCurrentProcessId() })
    }

    fn foreground_pid() -> Option<u32> {
        let mut pid = 0u32;
        // SAFETY: plain Win32 calls; `pid` is a valid out-pointer.
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_invalid() {
                return None;
            }
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
        }
        (pid != 0).then_some(pid)
    }

    fn process_image_path(pid: u32) -> Option<String> {
        // SAFETY: plain Win32 call; the handle is closed below.
        let handle: HANDLE =
            unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }.ok()?;
        let mut buf = vec![0u16; MAX_PATH_CHARS];
        let mut len = u32::try_from(buf.len()).ok()?;
        // SAFETY: `buf` has `len` writable u16s; `len` receives the written length.
        let queried = unsafe {
            QueryFullProcessImageNameW(
                handle,
                PROCESS_NAME_WIN32,
                PWSTR(buf.as_mut_ptr()),
                &mut len,
            )
        };
        // SAFETY: `handle` came from OpenProcess and is closed exactly once.
        let _ = unsafe { CloseHandle(handle) };
        queried.ok()?;
        let len = usize::try_from(len).ok()?;
        Some(String::from_utf16_lossy(buf.get(..len)?))
    }

    fn file_name(path: &str) -> Option<String> {
        path.rsplit(['\\', '/'])
            .next()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn file_name_from_path() {
            assert_eq!(
                super::file_name(r"C:\Windows\System32\notepad.exe").as_deref(),
                Some("notepad.exe")
            );
        }
    }
}

#[cfg(not(any(target_os = "macos", windows)))]
mod imp {
    pub(super) fn frontmost_app() -> Option<String> {
        None
    }

    pub(super) fn frontmost_is_self() -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "queries the real window server"]
    fn frontmost_app_is_reported() {
        println!("frontmost: {:?}", super::frontmost_app());
    }
}
