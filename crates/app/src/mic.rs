//! A microphone that tolerates failure: if the device cannot be opened now, the app keeps
//! running and the next recording attempt tries again.

use aks_audio::{MicConfig, Microphone};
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
