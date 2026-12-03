//! Optional start/stop sound cues, using the OS's built-in sounds (no audio dependencies).
//! Playing never blocks the caller.

use tauri::AppHandle;

/// Which cue to play.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cue {
    Start,
    Stop,
}

/// Play `cue` asynchronously.
pub fn play(app: &AppHandle, cue: Cue) {
    imp::play(app, cue);
}

#[cfg(target_os = "macos")]
mod imp {
    use objc2_app_kit::NSSound;
    use objc2_foundation::NSString;
    use tauri::AppHandle;

    use super::Cue;

    pub fn play(app: &AppHandle, cue: Cue) {
        let name = match cue {
            Cue::Start => "Tink",
            Cue::Stop => "Pop",
        };
        // AppKit objects are created and played on the main thread; this only posts a task.
        let _ = app.run_on_main_thread(move || {
            if let Some(sound) = NSSound::soundNamed(&NSString::from_str(name)) {
                // `soundNamed` returns a cached instance that stays alive while playing.
                let _ = sound.play();
            }
        });
    }
}

#[cfg(windows)]
mod imp {
    use tauri::AppHandle;
    use windows::Win32::UI::WindowsAndMessaging::{MB_ICONASTERISK, MB_OK, MessageBeep};

    use super::Cue;

    pub fn play(_app: &AppHandle, cue: Cue) {
        let kind = match cue {
            Cue::Start => MB_OK,
            Cue::Stop => MB_ICONASTERISK,
        };
        // SAFETY: MessageBeep queues a system sound and returns immediately.
        let _ = unsafe { MessageBeep(kind) };
    }
}

#[cfg(not(any(target_os = "macos", windows)))]
mod imp {
    use tauri::AppHandle;

    use super::Cue;

    pub fn play(_app: &AppHandle, _cue: Cue) {}
}
