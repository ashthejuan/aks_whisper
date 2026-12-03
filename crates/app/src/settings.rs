//! Turning a [`Config`] into runtime pieces, and working out what a settings save changed.
//!
//! Everything here is pure so it can be unit-tested; `app.rs` performs the side effects.

use std::path::Path;
use std::time::Duration;

use aks_audio::{MicConfig, VadConfig};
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
    /// Rebuild the VAD (its settings depend on sound cues).
    pub vad: bool,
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
        vad: old.ui.sound_cues != new.ui.sound_cues,
    }
}

/// Language codes whisper.cpp understands (`g_lang` in whisper.cpp), plus `auto`.
const WHISPER_LANGUAGES: [&str; 100] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su", "yue",
];

/// Language used when the field is left empty (matches the settings placeholder).
pub const DEFAULT_LANGUAGE: &str = "en";

/// Normalise a language field: trimmed, lower-case, empty means [`DEFAULT_LANGUAGE`].
pub fn normalize_language(s: &str) -> String {
    let s = s.trim().to_ascii_lowercase();
    if s.is_empty() {
        DEFAULT_LANGUAGE.to_string()
    } else {
        s
    }
}

/// Check a language code against whisper's list (`auto` is allowed).
pub fn validate_language(s: &str) -> Result<(), String> {
    let s = normalize_language(s);
    if s == "auto" || WHISPER_LANGUAGES.contains(&s.as_str()) {
        Ok(())
    } else {
        Err(format!(
            "{s:?} is not a language code Whisper knows (try en, de, fr… or auto)"
        ))
    }
}

/// The config with only the fields the settings window edits taken from `incoming`; the
/// rest (onboarding flag, initial prompt, pre-roll, type-apps list) stay as they are in
/// `current`, so a window holding a stale copy cannot reset them.
pub fn merge_owned(current: &Config, incoming: &Config) -> Config {
    let mut out = current.clone();
    out.stt.model_path = incoming.stt.model_path.clone();
    out.stt.use_gpu = incoming.stt.use_gpu;
    out.stt.language = normalize_language(&incoming.stt.language);
    out.hotkey = incoming.hotkey.clone();
    out.audio.device = incoming.audio.device.clone();
    out.audio.keep_mic_open = incoming.audio.keep_mic_open;
    out.pipeline.min_duration_ms = incoming.pipeline.min_duration_ms;
    out.insertion.method = incoming.insertion.method;
    out.insertion.restore_delay_ms = incoming.insertion.restore_delay_ms;
    out.insertion.trailing_space = incoming.insertion.trailing_space;
    out.ui.sound_cues = incoming.ui.sound_cues;
    out
}

/// The config as the app uses it: with the in-memory dev-default model filled in when none
/// is configured. The dev default is never written to disk unless the user saves settings.
pub fn effective(cfg: &Config, dev_model: Option<&Path>) -> Config {
    let mut out = cfg.clone();
    if out.stt.model_path.is_none() {
        out.stt.model_path = dev_model.map(Path::to_path_buf);
    }
    out
}

/// Reject configs the app cannot apply. Messages are shown next to the Save button.
pub fn validate(cfg: &Config) -> Result<(), String> {
    hotkeys::validate_trigger(&cfg.hotkey.trigger).map_err(|e| format!("Hotkey: {e}"))?;
    validate_language(&cfg.stt.language).map_err(|e| format!("Language: {e}"))?;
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

/// Shortest speech run the VAD accepts while sound cues are on. The start cue is played as
/// recording begins, so the microphone (and the pre-roll) can pick it up. Cues are played
/// quietly, and a burst shorter than this is not treated as speech, so a cue alone yields
/// "no speech" instead of a transcript. Real utterances run well past this.
const MIN_SPEECH_MS_WITH_CUES: u32 = 250;

/// VAD settings from the config.
pub fn vad_config(cfg: &Config) -> VadConfig {
    let base = VadConfig::default();
    if cfg.ui.sound_cues {
        VadConfig {
            min_speech_ms: base.min_speech_ms.max(MIN_SPEECH_MS_WITH_CUES),
            ..base
        }
    } else {
        base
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
        check(
            &|c| c.ui.sound_cues = true,
            Changes {
                vad: true,
                ..Changes::default()
            },
        );
        // UI-only settings need no runtime changes.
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
    fn merge_keeps_fields_the_window_does_not_own() {
        let mut current = Config::default();
        current.ui.onboarding_done = true;
        current.stt.initial_prompt = "Kubernetes".into();
        current.insertion.type_apps = vec!["com.x".into()];
        current.audio.preroll_ms = 500;
        let mut stale = Config::default();
        stale.hotkey.trigger = "RightCtrl".into();
        stale.stt.language = "  ".into();
        stale.ui.sound_cues = true;
        let m = merge_owned(&current, &stale);
        assert!(m.ui.onboarding_done);
        assert_eq!(m.stt.initial_prompt, "Kubernetes");
        assert_eq!(m.insertion.type_apps, ["com.x"]);
        assert_eq!(m.audio.preroll_ms, 500);
        assert_eq!(m.hotkey.trigger, "RightCtrl");
        assert_eq!(m.stt.language, "en", "empty language means en");
        assert!(m.ui.sound_cues);
    }

    #[test]
    fn languages() {
        for ok in ["en", "DE", " auto ", "", "yue", "haw"] {
            assert!(validate_language(ok).is_ok(), "{ok}");
        }
        for bad in ["english", "xx", "en-US"] {
            assert!(validate_language(bad).is_err(), "{bad}");
        }
        let mut c = Config::default();
        c.stt.language = "klingon".into();
        assert!(validate(&c).unwrap_err().starts_with("Language:"));
    }

    #[test]
    fn effective_fills_only_a_missing_model() {
        let dev = Path::new("/dev/model.bin");
        let mut c = Config::default();
        assert_eq!(
            effective(&c, Some(dev)).stt.model_path.as_deref(),
            Some(dev)
        );
        c.stt.model_path = Some("/mine.bin".into());
        assert_eq!(
            effective(&c, Some(dev)).stt.model_path.as_deref(),
            Some(Path::new("/mine.bin"))
        );
        assert!(effective(&Config::default(), None).stt.model_path.is_none());
    }

    #[test]
    fn cues_lengthen_min_speech() {
        let mut c = Config::default();
        let off = vad_config(&c).min_speech_ms;
        c.ui.sound_cues = true;
        assert!(vad_config(&c).min_speech_ms >= MIN_SPEECH_MS_WITH_CUES);
        assert!(off < MIN_SPEECH_MS_WITH_CUES);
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
