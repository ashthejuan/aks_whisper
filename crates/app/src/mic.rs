//! A microphone that tolerates failure: if the device cannot be opened now, the app keeps
//! running and the next recording attempt tries again.

use aks_audio::{MicConfig, MicDevice, Microphone};
use aks_core::AudioSource;
use anyhow::{Result, anyhow};

use crate::app::{UiMsg, UiSender};

/// [`AudioSource`] wrapping an optional [`Microphone`], reopened lazily on `start`.
pub struct LazyMic {
    cfg: MicConfig,
    mic: Option<Microphone>,
    ui: UiSender,
}

impl LazyMic {
    /// Try to open the microphone now. On failure the error is returned alongside a mic
    /// that retries on the next `start`.
    pub fn new(cfg: MicConfig, ui: UiSender) -> (Self, Option<String>) {
        let (mic, err) = match Microphone::new(cfg.clone()) {
            Ok(m) => {
                tracing::info!(device = ?m.device_name(), "microphone ready");
                (Some(m), None)
            }
            Err(e) => {
                tracing::warn!("microphone unavailable: {e:#}");
                (None, Some(format!("{e:#}")))
            }
        };
        (Self { cfg, mic, ui }, err)
    }
}

impl AudioSource for LazyMic {
    fn start(&mut self) -> Result<()> {
        if self.mic.is_none() {
            match Microphone::new(self.cfg.clone()) {
                Ok(m) => {
                    self.mic = Some(m);
                    let _ = self.ui.send(UiMsg::MicError(None));
                }
                Err(e) => {
                    let _ = self.ui.send(UiMsg::MicError(Some(format!("{e:#}"))));
                    return Err(e);
                }
            }
        }
        match self.mic.as_mut() {
            Some(m) => m.start(),
            None => Err(anyhow!("no microphone")),
        }
    }

    fn stop(&mut self) -> Result<Vec<f32>> {
        match self.mic.as_mut() {
            Some(m) => m.stop(),
            None => Err(anyhow!("no microphone")),
        }
    }

    fn abort(&mut self) {
        if let Some(m) = self.mic.as_mut() {
            m.abort();
        }
    }
}

/// What a row of the tray's Microphone submenu selects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MicChoice {
    /// Follow the system default (`audio.device = None`).
    Default,
    Named(String),
}

/// One row of the Microphone submenu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceRow {
    pub choice: MicChoice,
    pub label: String,
    pub checked: bool,
}

/// The Microphone submenu: "System default", then every connected input device. The
/// configured device stays listed, marked "(not connected)", while it is missing.
pub fn device_rows(devices: &[String], configured: Option<&str>) -> Vec<DeviceRow> {
    let configured = configured.map(str::trim).filter(|d| !d.is_empty());
    let mut rows = vec![DeviceRow {
        choice: MicChoice::Default,
        label: "System default".into(),
        checked: configured.is_none(),
    }];
    for name in devices {
        if rows
            .iter()
            .any(|r| r.choice == MicChoice::Named(name.clone()))
        {
            continue;
        }
        rows.push(DeviceRow {
            choice: MicChoice::Named(name.clone()),
            label: name.clone(),
            checked: configured == Some(name.as_str()),
        });
    }
    if let Some(c) = configured
        && !devices.iter().any(|d| d == c)
    {
        rows.push(DeviceRow {
            choice: MicChoice::Named(c.to_string()),
            label: format!("{c} (not connected)"),
            checked: true,
        });
    }
    rows
}

/// Tells the user once when a configured microphone is missing and again when it is back.
#[derive(Debug, Default)]
pub struct FallbackTracker {
    /// The configured device the app fell back from, once announced.
    announced: Option<String>,
}

impl FallbackTracker {
    /// Observe the stream's device and the configured name; returns a notice to show.
    pub fn observe(
        &mut self,
        device: Option<&MicDevice>,
        configured: Option<&str>,
    ) -> Option<String> {
        let device = device?;
        let configured = configured.map(str::trim).filter(|d| !d.is_empty());
        // A report from a mic built for an earlier choice (the new one is not installed
        // yet, or a recording deferred the swap) says nothing about the current choice.
        if device.requested.as_deref().map(str::trim) != configured {
            return None;
        }
        if device.fallback {
            let wanted = configured?;
            if self.announced.as_deref() == Some(wanted) {
                return None;
            }
            self.announced = Some(wanted.to_string());
            return Some(format!(
                "\u{201c}{wanted}\u{201d} not found \u{2014} using \u{201c}{}\u{201d}",
                device.name
            ));
        }
        let announced = self.announced.take()?;
        // A different choice (or the system default) cleared it silently.
        (configured == Some(announced.as_str()))
            .then(|| format!("Using \u{201c}{announced}\u{201d} again"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// A stream report for a mic configured with `requested`.
    fn dev(name: &str, fallback: bool, requested: &str) -> MicDevice {
        MicDevice {
            name: name.into(),
            fallback,
            requested: Some(requested.into()),
        }
    }

    #[test]
    fn default_is_checked_when_unset() {
        let rows = device_rows(&names(&["A", "B"]), None);
        assert_eq!(rows.len(), 3);
        assert!(rows[0].checked && rows[0].choice == MicChoice::Default);
        assert!(rows[1..].iter().all(|r| !r.checked));
        // Blank counts as unset.
        assert!(device_rows(&names(&["A"]), Some("  "))[0].checked);
    }

    #[test]
    fn configured_device_is_checked() {
        let rows = device_rows(&names(&["A", "B"]), Some("B"));
        assert!(!rows[0].checked && !rows[1].checked && rows[2].checked);
        assert_eq!(rows[2].choice, MicChoice::Named("B".into()));
    }

    #[test]
    fn missing_configured_device_stays_listed() {
        let rows = device_rows(&names(&["A"]), Some("USB"));
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[2].label, "USB (not connected)");
        assert_eq!(rows[2].choice, MicChoice::Named("USB".into()));
        assert!(rows[2].checked && !rows[0].checked);
    }

    #[test]
    fn duplicate_device_names_are_listed_once() {
        assert_eq!(device_rows(&names(&["A", "A"]), None).len(), 2);
    }

    #[test]
    fn fallback_notice_once_then_recovery() {
        let mut t = FallbackTracker::default();
        assert_eq!(t.observe(None, Some("USB")), None);
        assert_eq!(
            t.observe(Some(&dev("USB", false, "USB")), Some("USB")),
            None
        );
        let n = t.observe(Some(&dev("Built-in", true, "USB")), Some("USB"));
        assert!(
            n.as_deref()
                .is_some_and(|n| n.contains("USB") && n.contains("Built-in"))
        );
        assert_eq!(
            t.observe(Some(&dev("Built-in", true, "USB")), Some("USB")),
            None
        );
        let back = t.observe(Some(&dev("USB", false, "USB")), Some("USB"));
        assert_eq!(back.as_deref(), Some("Using \u{201c}USB\u{201d} again"));
        assert_eq!(
            t.observe(Some(&dev("USB", false, "USB")), Some("USB")),
            None
        );
    }

    #[test]
    fn switching_away_during_fallback_is_silent() {
        let mut t = FallbackTracker::default();
        assert!(
            t.observe(Some(&dev("Built-in", true, "USB")), Some("USB"))
                .is_some()
        );
        assert_eq!(
            t.observe(Some(&dev("Other", false, "Other")), Some("Other")),
            None
        );
        // A later fallback from a different device is announced again.
        assert!(
            t.observe(Some(&dev("Built-in", true, "Other")), Some("Other"))
                .is_some()
        );
    }

    #[test]
    fn stale_report_from_previous_choice_is_ignored() {
        let mut t = FallbackTracker::default();
        assert!(
            t.observe(Some(&dev("Built-in", true, "USB")), Some("USB"))
                .is_some()
        );
        // Switched to "Other"; the probe still holds the old mic's fallback report.
        assert_eq!(
            t.observe(Some(&dev("Built-in", true, "USB")), Some("Other")),
            None
        );
        // Switched to the system default; same stale report.
        assert_eq!(t.observe(Some(&dev("Built-in", true, "USB")), None), None);
        let default = MicDevice {
            name: "Built-in".into(),
            fallback: false,
            requested: None,
        };
        // The new mic reports in: the earlier announcement is cleared silently.
        assert_eq!(t.observe(Some(&default), None), None);
        assert_eq!(
            t.observe(Some(&dev("USB", false, "USB")), Some("USB")),
            None
        );
    }
}
