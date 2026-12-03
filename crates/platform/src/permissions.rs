//! OS permissions the app needs, and the Secure Input check.
//!
//! macOS needs Microphone, Accessibility (posting ⌘V / typing) and Input Monitoring (the key
//! hook). Windows has no equivalent prompts; see the crate docs for the UIPI limitation.

use serde::Serialize;

/// State of one permission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionState {
    Granted,
    Denied,
    /// The user has not been asked yet (only reported where the OS distinguishes it).
    NotDetermined,
    /// The permission does not exist on this OS.
    NotApplicable,
}

/// State of every permission the app needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PermissionStatus {
    pub microphone: PermissionState,
    pub accessibility: PermissionState,
    pub input_monitoring: PermissionState,
}

/// A permission that can be requested or opened in System Settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Permission {
    Microphone,
    Accessibility,
    InputMonitoring,
}

/// Current state of every permission. Never prompts.
pub fn status() -> PermissionStatus {
    PermissionStatus {
        microphone: imp::microphone(),
        accessibility: imp::accessibility(),
        input_monitoring: imp::input_monitoring(),
    }
}

/// Ask the OS for `p`, showing its prompt where one exists. Returns immediately; poll
/// [`status`] to see the outcome. Note that macOS only prompts once per app; afterwards the
/// user must change it in System Settings (see [`open_settings`]).
pub fn request(p: Permission) {
    imp::request(p);
}

/// Open the System Settings pane where the user can grant `p`.
pub fn open_settings(p: Permission) -> anyhow::Result<()> {
    imp::open_settings(p)
}

/// Whether macOS Secure Input is on (a password field or app has it enabled). While it is,
/// the key hook receives nothing and pasting is blocked. Always `false` on other OSes.
pub fn secure_input_enabled() -> bool {
    imp::secure_input_enabled()
}

#[cfg(target_os = "macos")]
mod imp {
    use std::process::Command;

    use anyhow::{Context, bail};
    use block2::RcBlock;
    use objc2::runtime::Bool;
    use objc2_av_foundation::{AVAuthorizationStatus, AVCaptureDevice, AVMediaTypeAudio};
    use objc2_core_foundation::{CFBoolean, CFDictionary, CFString};
    use objc2_core_graphics::{CGPreflightListenEventAccess, CGRequestListenEventAccess};

    use super::{Permission, PermissionState};

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        static kAXTrustedCheckOptionPrompt: &'static CFString;
        fn AXIsProcessTrustedWithOptions(options: Option<&CFDictionary>) -> u8;
    }

    #[link(name = "Carbon", kind = "framework")]
    unsafe extern "C" {
        fn IsSecureEventInputEnabled() -> u8;
    }

    fn granted_or_denied(granted: bool) -> PermissionState {
        if granted {
            PermissionState::Granted
        } else {
            PermissionState::Denied
        }
    }

    pub(super) fn microphone() -> PermissionState {
        // SAFETY: reading an immutable framework constant.
        let Some(audio) = (unsafe { AVMediaTypeAudio }) else {
            return PermissionState::NotDetermined;
        };
        // SAFETY: `audio` is AVMediaTypeAudio, one of the two media types this method accepts.
        let status = unsafe { AVCaptureDevice::authorizationStatusForMediaType(audio) };
        match status {
            AVAuthorizationStatus::Authorized => PermissionState::Granted,
            AVAuthorizationStatus::NotDetermined => PermissionState::NotDetermined,
            _ => PermissionState::Denied,
        }
    }

    pub(super) fn accessibility() -> PermissionState {
        // SAFETY: a null options dictionary is allowed and means "don't prompt".
        granted_or_denied(unsafe { AXIsProcessTrustedWithOptions(None) } != 0)
    }

    pub(super) fn input_monitoring() -> PermissionState {
        granted_or_denied(CGPreflightListenEventAccess())
    }

    pub(super) fn request(p: Permission) {
        match p {
            Permission::Microphone => request_microphone(),
            Permission::Accessibility => request_accessibility(),
            Permission::InputMonitoring => {
                let _ = CGRequestListenEventAccess();
            }
        }
    }

    fn request_microphone() {
        // SAFETY: reading an immutable framework constant.
        let Some(audio) = (unsafe { AVMediaTypeAudio }) else {
            return;
        };
        let handler = RcBlock::new(|granted: Bool| {
            tracing::info!(
                granted = granted.as_bool(),
                "microphone permission answered"
            );
        });
        // SAFETY: valid media type; the block is retained by AVFoundation until it runs.
        unsafe { AVCaptureDevice::requestAccessForMediaType_completionHandler(audio, &handler) };
    }

    fn request_accessibility() {
        // SAFETY: reading an immutable framework constant.
        let key: &CFString = unsafe { kAXTrustedCheckOptionPrompt };
        let options = CFDictionary::from_slices(&[key], &[CFBoolean::new(true)]);
        // SAFETY: `options` is a valid CFDictionary with the documented prompt key.
        let _ = unsafe { AXIsProcessTrustedWithOptions(Some(options.as_opaque())) };
    }

    pub(super) fn open_settings(p: Permission) -> anyhow::Result<()> {
        let pane = match p {
            Permission::Microphone => "Privacy_Microphone",
            Permission::Accessibility => "Privacy_Accessibility",
            Permission::InputMonitoring => "Privacy_ListenEvent",
        };
        let url = format!("x-apple.systempreferences:com.apple.preference.security?{pane}");
        let status = Command::new("/usr/bin/open")
            .arg(&url)
            .status()
            .context("could not run /usr/bin/open")?;
        if !status.success() {
            bail!("/usr/bin/open {url} failed ({status})");
        }
        Ok(())
    }

    pub(super) fn secure_input_enabled() -> bool {
        // SAFETY: no arguments; reads global state.
        unsafe { IsSecureEventInputEnabled() != 0 }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::{Permission, PermissionState};

    /// Windows privacy toggles are not simply queryable; assume granted (best effort).
    pub(super) fn microphone() -> PermissionState {
        if cfg!(windows) {
            PermissionState::Granted
        } else {
            PermissionState::NotApplicable
        }
    }

    pub(super) fn accessibility() -> PermissionState {
        PermissionState::NotApplicable
    }

    pub(super) fn input_monitoring() -> PermissionState {
        PermissionState::NotApplicable
    }

    /// No prompts exist; nothing to do.
    pub(super) fn request(_p: Permission) {}

    #[cfg(windows)]
    pub(super) fn open_settings(p: Permission) -> anyhow::Result<()> {
        use anyhow::Context;
        match p {
            Permission::Microphone => {
                std::process::Command::new("cmd")
                    .args(["/C", "start", "", "ms-settings:privacy-microphone"])
                    .spawn()
                    .context("could not open Windows Settings")?;
                Ok(())
            }
            Permission::Accessibility | Permission::InputMonitoring => {
                anyhow::bail!("{p:?} has no settings page on Windows")
            }
        }
    }

    #[cfg(not(windows))]
    pub(super) fn open_settings(p: Permission) -> anyhow::Result<()> {
        anyhow::bail!("{p:?} settings are not available on this OS")
    }

    pub(super) fn secure_input_enabled() -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_serializes_snake_case() {
        let s = PermissionStatus {
            microphone: PermissionState::Granted,
            accessibility: PermissionState::NotDetermined,
            input_monitoring: PermissionState::NotApplicable,
        };
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(
            json,
            r#"{"microphone":"granted","accessibility":"not_determined","input_monitoring":"not_applicable"}"#
        );
    }

    #[test]
    #[ignore = "queries real OS permission state"]
    fn status_does_not_prompt() {
        println!("{:?} secure_input={}", status(), secure_input_enabled());
    }
}
