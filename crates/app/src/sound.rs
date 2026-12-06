//! Optional start/stop sound cues, using the OS's built-in sounds (no audio dependencies).
//! Playing never blocks the caller.
//!
//! The start cue plays as recording begins, so the microphone can pick it up. It is played
//! quietly on macOS, and while cues are on the VAD needs a longer speech run (see
//! `settings::vad_config`), so a cue alone counts as "no speech" rather than a transcript.
//! The stop cue plays after the recording has ended and is never captured.

use tauri::AppHandle;

/// Which cue to play.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cue {
    Start,
    Stop,
}

/// Play `cue` asynchronously at `volume` (0-100, clamped). Windows ignores the volume:
/// `MessageBeep` follows the system sound volume and has no per-sound level.
pub fn play(app: &AppHandle, cue: Cue, volume: u8) {
    imp::play(app, cue, volume);
}

/// Map the 0-100 setting to an `NSSound` volume (0.0-1.0).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn gain(volume: u8) -> f32 {
    f32::from(volume.min(100)) / 100.0
}

#[cfg(target_os = "macos")]
mod imp {
    use objc2_app_kit::NSSound;
    use objc2_foundation::NSString;
    use tauri::AppHandle;

    use super::Cue;

    pub fn play(app: &AppHandle, cue: Cue, volume: u8) {
        let gain = super::gain(volume);
        let name = match cue {
            Cue::Start => "Tink",
            Cue::Stop => "Pop",
        };
        // AppKit objects are created and played on the main thread; this only posts a task.
        let _ = app.run_on_main_thread(move || {
            if let Some(sound) = NSSound::soundNamed(&NSString::from_str(name)) {
                // `soundNamed` returns a cached instance that stays alive while playing.
                sound.setVolume(gain);
                let _ = sound.play();
            }
        });
    }
}

#[cfg(windows)]
mod imp {
    use tauri::AppHandle;
    use windows::Win32::System::Diagnostics::Debug::MessageBeep;
    use windows::Win32::UI::WindowsAndMessaging::{MB_ICONASTERISK, MB_OK};

    use super::Cue;

    pub fn play(_app: &AppHandle, cue: Cue, _volume: u8) {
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

    pub fn play(_app: &AppHandle, _cue: Cue, _volume: u8) {}
}

#[cfg(test)]
mod tests {
    use super::gain;

    #[test]
    fn volume_maps_and_clamps() {
        assert_eq!(gain(0), 0.0);
        assert!((gain(35) - 0.35).abs() < 1e-6);
        assert_eq!(gain(100), 1.0);
        assert_eq!(gain(255), 1.0);
    }
}
