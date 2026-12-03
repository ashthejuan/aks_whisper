//! Turning a [`Config`] into runtime pieces, and working out what a settings save changed.
//!
//! Everything here is pure so it can be unit-tested; `app.rs` performs the side effects.

use std::time::Duration;

use aks_audio::MicConfig;
use aks_core::{Config, PipelineOptions};
use aks_platform::{InsertMethod as SinkMethod, InsertOptions};

use crate::hotkeys;

/// Upper bounds for numeric settings, so a typo cannot make the app unusable.
const MAX_RESTORE_DELAY_MS: u64 = 5_000;
const MAX_MIN_DURATION_MS: u64 = 5_000;
const MAX_PREROLL_MS: u32 = 2_000;

/// Which subsystems a settings save has to touch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Changes {
    /// Reload the STT model (path or GPU flag changed).
    pub model: bool,
    /// Rebuild the microphone.
    pub audio: bool,
    /// Rebuild the text inserter.
    pub sink: bool,
    /// Send new [`PipelineOptions`].
    pub options: bool,
    /// Re-register the hotkey.
    pub hotkey: bool,
}

/// Compare two configs and report what must be re-applied.
pub fn diff(old: &Config, new: &Config) -> Changes {
    Changes {
        model: old.stt.model_path != new.stt.model_path || old.stt.use_gpu != new.stt.use_gpu,
        audio: old.audio != new.audio,
        sink: old.insertion.method != new.insertion.method
            || old.insertion.restore_delay_ms != new.insertion.restore_delay_ms
            || old.insertion.type_apps != new.insertion.type_apps,
        options: old.stt.language != new.stt.language
            || old.stt.initial_prompt != new.stt.initial_prompt
            || old.pipeline != new.pipeline
            || old.insertion.trailing_space != new.insertion.trailing_space,
        hotkey: old.hotkey != new.hotkey,
    }
}

/// Reject configs the app cannot apply. Messages are shown next to the Save button.
pub fn validate(cfg: &Config) -> Result<(), String> {
    hotkeys::validate_trigger(&cfg.hotkey.trigger).map_err(|e| format!("Hotkey: {e}"))?;
    if cfg.insertion.restore_delay_ms > MAX_RESTORE_DELAY_MS {
        return Err(format!(
            "Clipboard restore delay must be at most {MAX_RESTORE_DELAY_MS} ms"
        ));
    }
    if cfg.pipeline.min_duration_ms > MAX_MIN_DURATION_MS {
        return Err(format!(
            "Minimum recording length must be at most {MAX_MIN_DURATION_MS} ms"
        ));
    }
    if cfg.audio.preroll_ms > MAX_PREROLL_MS {
        return Err(format!("Pre-roll must be at most {MAX_PREROLL_MS} ms"));
    }
    Ok(())
}

/// Runtime pipeline options from the config.
pub fn pipeline_options(cfg: &Config) -> PipelineOptions {
    PipelineOptions {
        stt: cfg.stt_opts(),
        min_duration: Duration::from_millis(cfg.pipeline.min_duration_ms),
        trailing_space: cfg.insertion.trailing_space,
        ..PipelineOptions::default()
    }
}

/// Text inserter options from the config.
pub fn insert_options(cfg: &Config) -> InsertOptions {
    InsertOptions {
        method: match cfg.insertion.method {
            aks_core::InsertMethod::Paste => SinkMethod::Paste,
            aks_core::InsertMethod::Type => SinkMethod::Type,
        },
        restore_delay: Duration::from_millis(cfg.insertion.restore_delay_ms),
        type_apps: cfg.insertion.type_apps.clone(),
    }
}

/// Microphone options from the config.
pub fn mic_config(cfg: &Config) -> MicConfig {
    MicConfig {
        device: cfg
            .audio
            .device
            .as_ref()
            .filter(|d| !d.trim().is_empty())
            .cloned(),
        preroll_ms: cfg.audio.preroll_ms,
        keep_open: cfg.audio.keep_mic_open,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aks_core::{HotkeyMode, InsertMethod};

    #[test]
    fn identical_configs_change_nothing() {
        let c = Config::default();
        assert_eq!(diff(&c, &c.clone()), Changes::default());
    }

    #[test]
    fn each_field_maps_to_its_subsystem() {
        let base = Config::default();
        let check = |f: &dyn Fn(&mut Config), want: Changes| {
            let mut c = base.clone();
            f(&mut c);
            assert_eq!(diff(&base, &c), want);
        };
        check(
            &|c| c.stt.model_path = Some("/m.bin".into()),
            Changes {
                model: true,
                ..Changes::default()
            },
        );
        check(
            &|c| c.stt.use_gpu = false,
            Changes {
                model: true,
                ..Changes::default()
            },
        );
        check(
            &|c| c.stt.language = "de".into(),
            Changes {
                options: true,
                ..Changes::default()
            },
        );
        check(
            &|c| c.pipeline.min_duration_ms = 400,
            Changes {
                options: true,
                ..Changes::default()
            },
        );
        check(
            &|c| c.insertion.trailing_space = true,
            Changes {
                options: true,
                ..Changes::default()
            },
        );
        check(
            &|c| c.insertion.method = InsertMethod::Type,
            Changes {
                sink: true,
                ..Changes::default()
            },
        );
        check(
            &|c| c.insertion.restore_delay_ms = 300,
            Changes {
                sink: true,
                ..Changes::default()
            },
        );
        check(
            &|c| c.audio.device = Some("USB".into()),
            Changes {
                audio: true,
                ..Changes::default()
            },
        );
        check(
            &|c| c.audio.keep_mic_open = false,
            Changes {
                audio: true,
                ..Changes::default()
            },
        );
        check(
            &|c| c.hotkey.mode = HotkeyMode::Toggle,
            Changes {
                hotkey: true,
                ..Changes::default()
            },
        );
        // UI-only settings need no runtime changes.
        check(&|c| c.ui.sound_cues = true, Changes::default());
        check(&|c| c.ui.onboarding_done = true, Changes::default());
    }

    #[test]
    fn validation() {
        let mut c = Config::default();
        assert!(validate(&c).is_ok());
        c.hotkey.trigger = "Ctrl".into();
        assert!(validate(&c).unwrap_err().starts_with("Hotkey:"));
        c.hotkey.trigger = "Ctrl+Shift+Space".into();
        assert!(validate(&c).is_ok());
        c.insertion.restore_delay_ms = 60_000;
        assert!(validate(&c).is_err());
    }

    #[test]
    fn builders() {
        let mut c = Config::default();
        c.stt.language = "auto".into();
        c.pipeline.min_duration_ms = 400;
        c.insertion.trailing_space = true;
        c.insertion.method = InsertMethod::Type;
        c.insertion.restore_delay_ms = 220;
        c.audio.device = Some("  ".into());
        let o = pipeline_options(&c);
        assert!(o.stt.language.is_none());
        assert_eq!(o.min_duration, Duration::from_millis(400));
        assert!(o.trailing_space);
        let i = insert_options(&c);
        assert_eq!(i.method, SinkMethod::Type);
        assert_eq!(i.restore_delay, Duration::from_millis(220));
        let m = mic_config(&c);
        assert!(m.device.is_none(), "blank device name means system default");
        assert_eq!(m.preroll_ms, 300);
    }
}
