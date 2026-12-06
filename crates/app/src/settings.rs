//! Turning a [`Config`] into runtime pieces, and working out what a settings save changed.
//!
//! Everything here is pure so it can be unit-tested; `app.rs` performs the side effects.

use std::path::Path;
use std::time::Duration;

use aks_audio::{MicConfig, MicProbe, VadConfig};
use aks_core::config::REWRITE_BUDGET_MS_RANGE;
use aks_core::{Config, ModelBackend, ModelEntry, ModelRole, PipelineOptions};
use aks_platform::{InsertMethod as SinkMethod, InsertOptions};

use crate::hotkeys;

/// Upper bounds for numeric settings, so a typo cannot make the app unusable.
const MAX_RESTORE_DELAY_MS: u64 = 5_000;
const MAX_MIN_DURATION_MS: u64 = 5_000;
const MAX_PREROLL_MS: u32 = 2_000;

/// Which subsystems a settings save has to touch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Changes {
    /// Reload the STT model (effective active entry or GPU flag changed).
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
    /// Rebuild the LLM rewrite engine (active LLM entry, sidecar or pre-pass settings).
    pub llm: bool,
    /// The rewrite mode changed (update the tray checks).
    pub mode: bool,
    /// History retention, enabled or keep-audio changed (re-prune).
    pub history: bool,
    /// The recording overlay was turned on/off or moved.
    pub overlay: bool,
}

/// Id shown for the in-memory dev-default model (never persisted).
pub const DEV_DEFAULT_ID: &str = "dev-default";

/// Registry entry standing in for the dev-default model file.
pub fn dev_entry(path: &Path) -> ModelEntry {
    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    ModelEntry {
        id: DEV_DEFAULT_ID.into(),
        backend: ModelBackend::WhisperCpp,
        name,
        source: path.display().to_string(),
        size_bytes: None,
        language: None,
        info: Some("Development default (not saved)".into()),
        remote_model: None,
        has_api_key: false,
        timeout_secs: None,
        downloaded: false,
    }
}

/// The speech model the app runs: the active registered STT entry, else the in-memory
/// dev default (if one was found), else none.
pub fn effective_stt(cfg: &Config, dev_model: Option<&Path>) -> Option<ModelEntry> {
    cfg.models
        .active(ModelRole::Stt)
        .cloned()
        .or_else(|| dev_model.map(dev_entry))
}

/// Whether switching from `old` to `new` needs a model reload: a different entry, or the
/// same entry with a changed backend, source, remote model, timeout or API-key flag. Display
/// fields (name, info, size) do not count. Used for both roles.
pub fn entry_changed(old: Option<&ModelEntry>, new: Option<&ModelEntry>) -> bool {
    let key = |e: &ModelEntry| {
        (
            e.id.clone(),
            e.backend,
            e.source.clone(),
            e.remote_model.clone(),
            e.timeout_secs,
            e.has_api_key,
        )
    };
    old.map(key) != new.map(key)
}

/// Compare two configs and report what must be re-applied. `dev_model` is the in-memory
/// dev default, so both sides are compared as the app actually runs them.
pub fn diff(old: &Config, new: &Config, dev_model: Option<&Path>) -> Changes {
    Changes {
        model: entry_changed(
            effective_stt(old, dev_model).as_ref(),
            effective_stt(new, dev_model).as_ref(),
        ) || old.stt.use_gpu != new.stt.use_gpu,
        audio: old.audio != new.audio,
        sink: old.insertion.method != new.insertion.method
            || old.insertion.restore_delay_ms != new.insertion.restore_delay_ms
            || old.insertion.type_apps != new.insertion.type_apps,
        options: old.stt.language != new.stt.language
            || old.stt.initial_prompt != new.stt.initial_prompt
            || old.pipeline != new.pipeline
            || old.insertion.trailing_space != new.insertion.trailing_space
            || old.rewrite.mode != new.rewrite.mode
            || old.rewrite.budget_ms != new.rewrite.budget_ms
            || old.rewrite.remove_fillers != new.rewrite.remove_fillers
            || old.rewrite.dictionary != new.rewrite.dictionary
            || old.vocabulary != new.vocabulary
            || old.apps != new.apps
            || keeps_audio(old) != keeps_audio(new),
        hotkey: old.hotkey != new.hotkey,
        vad: old.ui.sound_cues != new.ui.sound_cues,
        llm: llm_changed(old, new),
        mode: old.rewrite.mode != new.rewrite.mode,
        history: old.history != new.history,
        overlay: old.ui.overlay != new.ui.overlay,
    }
}

/// Whether the pipeline attaches recorded speech to its events (history on and keeping audio).
fn keeps_audio(cfg: &Config) -> bool {
    cfg.history.enabled && cfg.history.keep_audio
}

/// Whether the rewrite engine must be rebuilt: the active LLM entry (see [`entry_changed`]),
/// the local server's settings, or anything the engine's own pre-pass depends on.
fn llm_changed(old: &Config, new: &Config) -> bool {
    let (a, b) = (&old.rewrite, &new.rewrite);
    entry_changed(
        old.models.active(ModelRole::Llm),
        new.models.active(ModelRole::Llm),
    ) || a.use_gpu != b.use_gpu
        || a.ctx_size != b.ctx_size
        || a.keep_loaded_mins != b.keep_loaded_mins
        || a.remove_fillers != b.remove_fillers
        || a.dictionary != b.dictionary
        || old.stt.language != new.stt.language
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
/// rest (onboarding flag, pre-roll, type-apps list, the model registry and
/// the legacy `stt.model_path`) stay as they are in `current`, so a window holding a stale
/// copy cannot reset them. Models change only through the model commands.
pub fn merge_owned(current: &Config, incoming: &Config) -> Config {
    let mut out = current.clone();
    out.stt.use_gpu = incoming.stt.use_gpu;
    out.stt.language = normalize_language(&incoming.stt.language);
    out.stt.initial_prompt = incoming.stt.initial_prompt.clone();
    out.hotkey = incoming.hotkey.clone();
    out.audio.device = incoming.audio.device.clone();
    out.audio.keep_mic_open = incoming.audio.keep_mic_open;
    out.pipeline.min_duration_ms = incoming.pipeline.min_duration_ms;
    out.insertion.method = incoming.insertion.method;
    out.insertion.restore_delay_ms = incoming.insertion.restore_delay_ms;
    out.insertion.trailing_space = incoming.insertion.trailing_space;
    out.ui.sound_cues = incoming.ui.sound_cues;
    out.ui.sound_volume = incoming.ui.sound_volume;
    out.ui.overlay = incoming.ui.overlay.clone();
    out.vocabulary = incoming.vocabulary.clone();
    out.apps = incoming.apps.clone();
    out.history = incoming.history.clone();
    out.rewrite = incoming.rewrite.clone();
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
    cfg.rewrite.validate()?;
    cfg.validate_polish()?;
    Ok(())
}

/// Runtime pipeline options from the config.
pub fn pipeline_options(cfg: &Config) -> PipelineOptions {
    PipelineOptions {
        stt: cfg.stt_opts(),
        min_duration: Duration::from_millis(cfg.pipeline.min_duration_ms),
        trailing_space: cfg.insertion.trailing_space,
        prepass: cfg.rewrite.prepass_options(&cfg.stt.language, false),
        rewrite_mode: cfg.rewrite.mode,
        // Clamped: a hand-edited config skips `validate`.
        rewrite_budget: Duration::from_millis(cfg.rewrite.budget_ms.clamp(
            *REWRITE_BUDGET_MS_RANGE.start(),
            *REWRITE_BUDGET_MS_RANGE.end(),
        )),
        apps: cfg.apps.clone(),
        keep_audio: keeps_audio(cfg),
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
pub fn mic_config(cfg: &Config, probe: &MicProbe) -> MicConfig {
    MicConfig {
        device: cfg
            .audio
            .device
            .as_ref()
            .filter(|d| !d.trim().is_empty())
            .cloned(),
        preroll_ms: cfg.audio.preroll_ms,
        keep_open: cfg.audio.keep_mic_open,
        probe: Some(probe.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aks_core::{HotkeyMode, InsertMethod, Replacement, RewriteMode};

    #[test]
    fn identical_configs_change_nothing() {
        let c = Config::default();
        assert_eq!(diff(&c, &c.clone(), None), Changes::default());
    }

    #[test]
    fn each_field_maps_to_its_subsystem() {
        let base = Config::default();
        let check = |f: &dyn Fn(&mut Config), want: Changes| {
            let mut c = base.clone();
            f(&mut c);
            assert_eq!(diff(&base, &c, None), want);
        };
        check(
            &|c| {
                let id = c.models.add(ModelRole::Stt, entry("/m.bin"));
                c.models.active_stt = Some(id);
            },
            Changes {
                model: true,
                ..Changes::default()
            },
        );
        // Registering a model without activating it changes nothing at runtime.
        check(
            &|c| {
                c.models.add(ModelRole::Stt, entry("/m.bin"));
            },
            Changes::default(),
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
                llm: true,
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
        current.insertion.type_apps = vec!["com.x".into()];
        current.audio.preroll_ms = 500;
        let mut stale = Config::default();
        stale.hotkey.trigger = "RightCtrl".into();
        stale.stt.language = "  ".into();
        stale.ui.sound_cues = true;
        let m = merge_owned(&current, &stale);
        assert!(m.ui.onboarding_done);
        assert_eq!(m.insertion.type_apps, ["com.x"]);
        assert_eq!(m.audio.preroll_ms, 500);
        assert_eq!(m.hotkey.trigger, "RightCtrl");
        assert_eq!(m.stt.language, "en", "empty language means en");
        assert!(m.ui.sound_cues);
    }

    #[test]
    fn merge_never_takes_models_from_the_window() {
        let mut current = Config::default();
        let id = current.models.add(ModelRole::Stt, entry("/a.bin"));
        current.models.active_stt = Some(id.clone());
        let mut stale = Config::default();
        stale.stt.model_path = Some("/legacy.bin".into());
        stale.stt.use_gpu = false;
        let m = merge_owned(&current, &stale);
        assert_eq!(m.models, current.models);
        assert_eq!(m.models.active_stt.as_deref(), Some(id.as_str()));
        assert!(m.stt.model_path.is_none(), "legacy path is ignored");
        assert!(!m.stt.use_gpu, "GPU flag is still owned by the window");
    }

    #[test]
    fn rewrite_fields_map_to_llm_and_options() {
        let base = Config::default();
        let diff_of = |f: &dyn Fn(&mut Config)| {
            let mut c = base.clone();
            f(&mut c);
            diff(&base, &c, None)
        };
        let options_only = Changes {
            options: true,
            ..Changes::default()
        };
        let llm_only = Changes {
            llm: true,
            ..Changes::default()
        };
        let both = Changes {
            options: true,
            llm: true,
            ..Changes::default()
        };
        assert_eq!(
            diff_of(&|c| c.rewrite.mode = RewriteMode::Raw),
            Changes {
                options: true,
                mode: true,
                ..Changes::default()
            }
        );
        assert_eq!(diff_of(&|c| c.rewrite.budget_ms = 900), options_only);
        assert_eq!(diff_of(&|c| c.rewrite.use_gpu = false), llm_only);
        assert_eq!(diff_of(&|c| c.rewrite.ctx_size = 8192), llm_only);
        assert_eq!(diff_of(&|c| c.rewrite.keep_loaded_mins = 0), llm_only);
        assert_eq!(diff_of(&|c| c.rewrite.remove_fillers = false), both);
        assert_eq!(
            diff_of(&|c| c.rewrite.dictionary = vec![Replacement {
                from: "a".into(),
                to: "b".into(),
            }]),
            both
        );
    }

    #[test]
    fn llm_entry_changes_rebuild_only_the_rewrite_engine() {
        let mut base = Config::default();
        let mut e = entry("/q.gguf");
        e.backend = ModelBackend::LlamaServer;
        let id = base.models.add(ModelRole::Llm, e);
        // Registered but not active: nothing to rebuild.
        assert_eq!(diff(&Config::default(), &base, None), Changes::default());
        let mut active = base.clone();
        active.models.active_llm = Some(id.clone());
        let llm_only = Changes {
            llm: true,
            ..Changes::default()
        };
        assert_eq!(diff(&base, &active, None), llm_only);
        assert_eq!(diff(&active, &base, None), llm_only);
        // Display fields do not count; the API-key flag does.
        let mut renamed = active.clone();
        renamed.models.llm[0].name = "Qwen".into();
        assert_eq!(diff(&active, &renamed, None), Changes::default());
        let mut keyed = active.clone();
        keyed.models.llm[0].has_api_key = true;
        assert_eq!(diff(&active, &keyed, None), llm_only);
    }

    #[test]
    fn merge_takes_rewrite_but_not_models() {
        let mut current = Config::default();
        let id = current.models.add(ModelRole::Llm, entry("/q.gguf"));
        current.models.active_llm = Some(id);
        let mut incoming = Config::default();
        incoming.rewrite.mode = RewriteMode::Structured;
        incoming.rewrite.budget_ms = 1500;
        incoming.rewrite.keep_loaded_mins = 0;
        incoming.rewrite.use_gpu = false;
        incoming.rewrite.ctx_size = 2048;
        incoming.rewrite.remove_fillers = false;
        incoming.rewrite.dictionary = vec![Replacement {
            from: "k8s".into(),
            to: "Kubernetes".into(),
        }];
        let m = merge_owned(&current, &incoming);
        assert_eq!(m.rewrite, incoming.rewrite);
        assert_eq!(m.models, current.models);
    }

    #[test]
    fn validation_checks_rewrite() {
        let mut c = Config::default();
        c.rewrite.budget_ms = 50;
        assert!(validate(&c).unwrap_err().contains("time limit"));
        c.rewrite.budget_ms = 2000;
        c.rewrite.ctx_size = 10;
        assert!(validate(&c).is_err());
        c.rewrite.ctx_size = 4096;
        c.rewrite.keep_loaded_mins = 5000;
        assert!(validate(&c).is_err());
        c.rewrite.keep_loaded_mins = 0;
        assert!(validate(&c).is_ok());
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

    fn entry(source: &str) -> ModelEntry {
        ModelEntry {
            id: aks_core::new_model_id(),
            backend: ModelBackend::WhisperCpp,
            name: "x".into(),
            source: source.into(),
            size_bytes: None,
            language: None,
            info: None,
            remote_model: None,
            has_api_key: false,
            timeout_secs: None,
            downloaded: false,
        }
    }

    #[test]
    fn effective_stt_prefers_the_active_entry() {
        let dev = Path::new("/dev/model.bin");
        let mut c = Config::default();
        let e = effective_stt(&c, Some(dev)).expect("dev default");
        assert_eq!(e.id, DEV_DEFAULT_ID);
        assert_eq!(e.source, "/dev/model.bin");
        assert_eq!(e.name, "model.bin");
        let id = c.models.add(ModelRole::Stt, entry("/mine.bin"));
        // Registered but inactive: still the dev default.
        assert_eq!(
            effective_stt(&c, Some(dev)).map(|e| e.id),
            Some(DEV_DEFAULT_ID.into())
        );
        c.models.active_stt = Some(id.clone());
        assert_eq!(effective_stt(&c, Some(dev)).map(|e| e.id), Some(id));
        assert!(effective_stt(&Config::default(), None).is_none());
    }

    #[test]
    fn model_change_rules() {
        let a = entry("/a.bin");
        let mut b = a.clone();
        assert!(!entry_changed(Some(&a), Some(&b)));
        b.name = "renamed".into();
        b.info = Some("detected".into());
        b.size_bytes = Some(5);
        assert!(!entry_changed(Some(&a), Some(&b)), "display fields only");
        for f in [
            |e: &mut ModelEntry| e.source = "/other.bin".into(),
            |e: &mut ModelEntry| e.remote_model = Some("whisper-1".into()),
            |e: &mut ModelEntry| e.timeout_secs = Some(9),
            |e: &mut ModelEntry| e.has_api_key = true,
            |e: &mut ModelEntry| e.id = "m-other".into(),
        ] {
            let mut c = a.clone();
            f(&mut c);
            assert!(entry_changed(Some(&a), Some(&c)));
        }
        assert!(entry_changed(None, Some(&a)));
        assert!(entry_changed(Some(&a), None));
        assert!(!entry_changed(None, None));
    }

    #[test]
    fn diff_compares_effective_models() {
        let dev = Path::new("/dev/model.bin");
        let mut with = Config::default();
        let id = with.models.add(ModelRole::Stt, entry("/a.bin"));
        with.models.active_stt = Some(id);
        // No entry -> dev default -> entry: reload both ways.
        assert!(diff(&Config::default(), &with, Some(dev)).model);
        assert!(diff(&with, &Config::default(), Some(dev)).model);
        // Same dev default on both sides: nothing to reload.
        assert!(!diff(&Config::default(), &Config::default(), Some(dev)).model);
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
    fn hand_edited_budget_is_clamped() {
        let mut c = Config::default();
        c.rewrite.budget_ms = u64::MAX;
        assert_eq!(pipeline_options(&c).rewrite_budget, Duration::from_secs(10));
        c.rewrite.budget_ms = 0;
        assert_eq!(
            pipeline_options(&c).rewrite_budget,
            Duration::from_millis(300)
        );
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
        c.rewrite.mode = RewriteMode::Structured;
        c.rewrite.budget_ms = 1200;
        c.rewrite.remove_fillers = false;
        let o = pipeline_options(&c);
        assert!(o.stt.language.is_none());
        assert_eq!(o.rewrite_mode, RewriteMode::Structured);
        assert_eq!(o.rewrite_budget, Duration::from_millis(1200));
        assert!(!o.prepass.remove_fillers && !o.prepass.english);
        assert!(
            !o.prepass.strip_discourse_markers,
            "the pipeline keeps discourse markers; only the engine strips them"
        );
        assert_eq!(o.min_duration, Duration::from_millis(400));
        assert!(o.trailing_space);
        let i = insert_options(&c);
        assert_eq!(i.method, SinkMethod::Type);
        assert_eq!(i.restore_delay, Duration::from_millis(220));
        let m = mic_config(&c, &MicProbe::new());
        assert!(m.device.is_none(), "blank device name means system default");
        assert_eq!(m.preroll_ms, 300);
    }

    #[test]
    fn polish_fields_map_to_subsystems() {
        use aks_core::{AppRule, OverlayPosition};
        let base = Config::default();
        let check = |f: &dyn Fn(&mut Config), want: Changes| {
            let mut c = base.clone();
            f(&mut c);
            assert_eq!(diff(&base, &c, None), want);
        };
        let opts = Changes {
            options: true,
            ..Changes::default()
        };
        check(&|c| c.vocabulary.words = vec!["Qwen".into()], opts);
        check(
            &|c| {
                c.apps.rules.push(AppRule {
                    app: "x".into(),
                    mode: RewriteMode::Clean,
                })
            },
            opts,
        );
        check(&|c| c.apps.enabled = false, opts);
        check(&|c| c.stt.initial_prompt = "hi".into(), opts);
        check(
            &|c| c.history.keep_audio = true,
            Changes {
                options: true,
                history: true,
                ..Changes::default()
            },
        );
        let hist = Changes {
            history: true,
            ..Changes::default()
        };
        check(&|c| c.history.enabled = false, hist);
        // Turning history off while keeping audio stops the pipeline attaching speech.
        let mut keeping = base.clone();
        keeping.history.keep_audio = true;
        let mut off = keeping.clone();
        off.history.enabled = false;
        assert_eq!(
            diff(&keeping, &off, None),
            Changes {
                options: true,
                history: true,
                ..Changes::default()
            }
        );
        check(&|c| c.history.max_entries = 5, hist);
        check(&|c| c.history.max_days = 0, hist);
        check(&|c| c.ui.sound_volume = 80, Changes::default());
        let overlay = Changes {
            overlay: true,
            ..Changes::default()
        };
        check(
            &|c| c.ui.overlay.position = OverlayPosition::TopCenter,
            overlay,
        );
        check(&|c| c.ui.overlay.enabled = false, overlay);
    }

    #[test]
    fn merge_takes_polish_fields() {
        use aks_core::{AppRule, OverlayPosition};
        let mut current = Config::default();
        current.ui.onboarding_done = true;
        let mut inc = Config::default();
        inc.stt.initial_prompt = "Dev notes.".into();
        inc.vocabulary.words = vec!["Qwen".into()];
        inc.apps.enabled = false;
        inc.apps.rules = vec![AppRule {
            app: "a".into(),
            mode: RewriteMode::Structured,
        }];
        inc.history.max_entries = 9;
        inc.history.keep_audio = true;
        inc.ui.sound_volume = 12;
        inc.ui.overlay.enabled = false;
        inc.ui.overlay.position = OverlayPosition::NearCursor;
        let m = merge_owned(&current, &inc);
        assert!(m.ui.onboarding_done);
        assert_eq!(m.stt.initial_prompt, "Dev notes.");
        assert_eq!(m.vocabulary, inc.vocabulary);
        assert_eq!(m.apps, inc.apps);
        assert_eq!(m.history, inc.history);
        assert_eq!(m.ui.sound_volume, 12);
        assert_eq!(m.ui.overlay, inc.ui.overlay);
    }

    #[test]
    fn validation_checks_polish() {
        let mut c = Config::default();
        c.history.max_entries = 0;
        assert!(validate(&c).is_err());
        c.history.max_entries = 10;
        c.ui.sound_volume = 101;
        assert!(validate(&c).is_err());
        c.ui.sound_volume = 100;
        assert!(validate(&c).is_ok());
    }
}
