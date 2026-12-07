//! User configuration persisted as TOML in the OS app-data directory.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

use crate::SttOpts;
use crate::apps::DEFAULT_APP_RULES;
use crate::cleanup::{PrepassOptions, Replacement};
use crate::llm::RewriteMode;
use crate::models::{ModelBackend, ModelEntry, ModelRole, ModelsConfig};

/// Whole application config. Every field has a default so partial files load.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub stt: SttConfig,
    pub hotkey: HotkeyConfig,
    pub audio: AudioConfig,
    pub insertion: InsertionConfig,
    pub ui: UiConfig,
    pub pipeline: PipelineConfig,
    /// Pre-pass and LLM rewrite settings.
    pub rewrite: RewriteConfig,
    /// Registered models and the active selection.
    pub models: ModelsConfig,
    /// Custom words that bias the speech recognizer.
    pub vocabulary: VocabularyConfig,
    /// Per-app rewrite modes.
    pub apps: AppStylesConfig,
    /// Local dictation history.
    pub history: HistoryConfig,
    /// In-app update checks.
    pub updates: UpdatesConfig,
}

/// Speech-to-text settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SttConfig {
    /// Legacy single-model path; [`Config::migrate`] moves it into `models`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_path: Option<PathBuf>,
    pub use_gpu: bool,
    /// ISO code, or `"auto"` to detect.
    pub language: String,
    pub initial_prompt: String,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            use_gpu: true,
            language: "en".into(),
            initial_prompt: String::new(),
        }
    }
}

/// Whether the hotkey is held or tapped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotkeyMode {
    #[default]
    PushToTalk,
    Toggle,
}

/// Hotkey settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HotkeyConfig {
    /// Trigger string, see [`crate::Trigger::parse`].
    pub trigger: String,
    pub mode: HotkeyMode,
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        let trigger = if cfg!(target_os = "macos") {
            "RightOption"
        } else {
            "RightCtrl"
        };
        Self {
            trigger: trigger.into(),
            mode: HotkeyMode::default(),
        }
    }
}

/// Microphone settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    /// Input device name; `None` = system default.
    pub device: Option<String>,
    pub preroll_ms: u32,
    pub keep_mic_open: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            device: None,
            preroll_ms: 300,
            keep_mic_open: true,
        }
    }
}

/// How text reaches the focused field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InsertMethod {
    #[default]
    Paste,
    Type,
}

/// Text insertion settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InsertionConfig {
    pub method: InsertMethod,
    pub restore_delay_ms: u64,
    pub trailing_space: bool,
    /// Bundle ids / exe names that are always typed instead of pasted.
    pub type_apps: Vec<String>,
}

impl Default for InsertionConfig {
    fn default() -> Self {
        Self {
            method: InsertMethod::default(),
            restore_delay_ms: 150,
            trailing_space: false,
            type_apps: Vec::new(),
        }
    }
}

/// UI preferences.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub sound_cues: bool,
    pub onboarding_done: bool,
    /// Sound cue volume, 0-100.
    pub sound_volume: u8,
    /// The recording pill.
    pub overlay: OverlayConfig,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            sound_cues: false,
            onboarding_done: false,
            sound_volume: 35,
            overlay: OverlayConfig::default(),
        }
    }
}

/// Where the recording pill appears.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayPosition {
    TopCenter,
    #[default]
    BottomCenter,
    NearCursor,
}

/// Recording pill settings (`[ui.overlay]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OverlayConfig {
    pub enabled: bool,
    pub position: OverlayPosition,
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            position: OverlayPosition::default(),
        }
    }
}

/// Custom vocabulary (`[vocabulary]`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VocabularyConfig {
    /// Names and jargon fed to the recognizer as a prompt.
    pub words: Vec<String>,
}

/// Per-app rewrite modes (`[apps]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppStylesConfig {
    pub enabled: bool,
    /// Ordered; the first matching rule wins.
    pub rules: Vec<AppRule>,
}

impl Default for AppStylesConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            rules: DEFAULT_APP_RULES
                .iter()
                .map(|app| AppRule {
                    app: (*app).to_string(),
                    mode: RewriteMode::Raw,
                })
                .collect(),
        }
    }
}

/// One per-app rule: a bundle id / exe name (a trailing `*` is a prefix match) and its mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppRule {
    pub app: String,
    pub mode: RewriteMode,
}

/// Local history (`[history]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HistoryConfig {
    pub enabled: bool,
    /// Entries kept (oldest are pruned).
    pub max_entries: u32,
    /// Entries older than this many days are pruned; 0 = no age limit.
    pub max_days: u32,
    /// Keep each dictation's audio for re-transcription.
    pub keep_audio: bool,
}

impl Default for HistoryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_entries: 100,
            max_days: 30,
            keep_audio: false,
        }
    }
}

/// In-app update settings (`[updates]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UpdatesConfig {
    /// Check for a new version shortly after launch and every few hours (release builds).
    /// Checking never installs anything by itself.
    pub auto_check: bool,
}

impl Default for UpdatesConfig {
    fn default() -> Self {
        Self { auto_check: true }
    }
}

/// Limits checked by [`Config::validate_polish`].
pub const VOCAB_MAX_WORDS: usize = 200;
pub const VOCAB_WORD_MAX_CHARS: usize = 64;
pub const APP_RULES_MAX: usize = 200;
pub const APP_ID_MAX_CHARS: usize = 256;
pub const HISTORY_MAX_ENTRIES: std::ops::RangeInclusive<u32> = 1..=1000;
pub const HISTORY_MAX_DAYS: u32 = 3650;

/// Pipeline tuning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineConfig {
    /// Recordings shorter than this are treated as accidental taps.
    pub min_duration_ms: u64,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            min_duration_ms: 250,
        }
    }
}

/// Allowed range of [`RewriteConfig::budget_ms`].
pub const REWRITE_BUDGET_MS_RANGE: std::ops::RangeInclusive<u64> = 300..=10_000;
/// Largest allowed [`RewriteConfig::keep_loaded_mins`] (24 h).
pub const REWRITE_KEEP_LOADED_MAX_MINS: u32 = 1440;
/// Allowed range of [`RewriteConfig::ctx_size`].
pub const REWRITE_CTX_SIZE_RANGE: std::ops::RangeInclusive<u32> = 1024..=32_768;

/// Pre-pass and LLM rewrite settings (`[rewrite]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RewriteConfig {
    /// Raw (no LLM), Clean or Structured.
    pub mode: RewriteMode,
    /// Time allowed for one rewrite, in milliseconds.
    pub budget_ms: u64,
    /// Minutes of idleness before the local LLM server is stopped; 0 = never unload.
    pub keep_loaded_mins: u32,
    /// Offload the local LLM to the GPU (`false` = CPU only).
    pub use_gpu: bool,
    /// Context window of the local LLM server.
    pub ctx_size: u32,
    /// Remove spoken fillers in the deterministic pre-pass.
    pub remove_fillers: bool,
    /// Personal dictionary applied by the pre-pass.
    pub dictionary: Vec<Replacement>,
}

impl Default for RewriteConfig {
    fn default() -> Self {
        Self {
            mode: RewriteMode::Clean,
            budget_ms: 2000,
            keep_loaded_mins: 10,
            use_gpu: true,
            ctx_size: 4096,
            remove_fillers: true,
            dictionary: Vec::new(),
        }
    }
}

impl RewriteConfig {
    /// Check the numeric settings; the message is meant for the user.
    pub fn validate(&self) -> Result<(), String> {
        if !REWRITE_BUDGET_MS_RANGE.contains(&self.budget_ms) {
            return Err(format!(
                "Rewrite time limit must be between {} and {} ms.",
                REWRITE_BUDGET_MS_RANGE.start(),
                REWRITE_BUDGET_MS_RANGE.end()
            ));
        }
        if self.keep_loaded_mins > REWRITE_KEEP_LOADED_MAX_MINS {
            return Err(format!(
                "Keep-loaded time must be at most {REWRITE_KEEP_LOADED_MAX_MINS} minutes (0 = never unload)."
            ));
        }
        if !REWRITE_CTX_SIZE_RANGE.contains(&self.ctx_size) {
            return Err(format!(
                "Context size must be between {} and {} tokens.",
                REWRITE_CTX_SIZE_RANGE.start(),
                REWRITE_CTX_SIZE_RANGE.end()
            ));
        }
        Ok(())
    }

    /// Pre-pass options for a transcript in `language` (an `stt.language` value).
    pub fn prepass_options(&self, language: &str, strip_discourse_markers: bool) -> PrepassOptions {
        PrepassOptions {
            remove_fillers: self.remove_fillers,
            english: is_english(language),
            strip_discourse_markers,
            dictionary: self.dictionary.clone(),
        }
    }
}

/// Whether an `stt.language` value means English: `en`, `en-*` or `en_*`, case-insensitive.
/// `auto` and other languages are not.
pub fn is_english(language: &str) -> bool {
    let l = language.trim().to_ascii_lowercase();
    l == "en" || l.starts_with("en-") || l.starts_with("en_")
}

/// The app's data directory (OS app-data dir for `dev.aks.aks_whisper`).
pub fn data_dir() -> Option<PathBuf> {
    ProjectDirs::from("dev", "aks", "aks_whisper").map(|d| d.data_dir().to_path_buf())
}

/// Directory for the app's log files: `$AKS_LOG_DIR` if set and non-empty, else
/// `~/Library/Logs/aks_whisper` on macOS, else `<data_local_dir>/logs`.
pub fn log_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("AKS_LOG_DIR").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(d));
    }
    #[cfg(target_os = "macos")]
    if let Some(b) = directories::BaseDirs::new() {
        return Some(b.home_dir().join("Library/Logs/aks_whisper"));
    }
    ProjectDirs::from("dev", "aks", "aks_whisper").map(|d| d.data_local_dir().join("logs"))
}

/// Directory where the app stores downloaded models (`<data_dir>/models`).
pub fn models_dir() -> Option<PathBuf> {
    data_dir().map(|d| d.join("models"))
}

/// Deterministic model id (`m-` + 12 hex of FNV-1a 64) so repeated migrations of the same
/// legacy path agree. `DefaultHasher` is not stable across Rust versions, hence FNV by hand.
fn stable_model_id(source: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in source.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("m-{:012x}", h & 0xffff_ffff_ffff)
}

impl Config {
    /// Default config file location (`<config_dir>/config.toml`).
    pub fn default_path() -> Option<PathBuf> {
        ProjectDirs::from("dev", "aks", "aks_whisper").map(|d| d.config_dir().join("config.toml"))
    }

    /// Upgrade older config layouts in place. A legacy `stt.model_path` becomes a registered
    /// whisper.cpp entry (made active if nothing is) and is cleared. Returns whether anything
    /// changed, so the caller can save.
    pub fn migrate(&mut self) -> bool {
        let Some(legacy) = self.stt.model_path.take() else {
            return false;
        };
        let path = std::path::absolute(&legacy).unwrap_or(legacy);
        let source = path.to_string_lossy().into_owned();
        let id = match self
            .models
            .stt
            .iter()
            .find(|e| e.source == source && e.remote_model.is_none())
        {
            Some(existing) => existing.id.clone(),
            None => {
                let name = path
                    .file_name()
                    .map_or_else(|| path.to_string_lossy(), |n| n.to_string_lossy())
                    .into_owned();
                let id = stable_model_id(&source);
                self.models.stt.push(ModelEntry {
                    id: id.clone(),
                    backend: ModelBackend::WhisperCpp,
                    name,
                    source,
                    size_bytes: None,
                    language: None,
                    info: None,
                    remote_model: None,
                    has_api_key: false,
                    timeout_secs: None,
                    downloaded: false,
                });
                id
            }
        };
        if self.models.active(ModelRole::Stt).is_none() {
            self.models.active_stt = Some(id);
        }
        true
    }

    /// Load from `path`; a missing file yields the defaults. Strict: any other error is
    /// returned.
    pub fn load(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(text) => {
                let mut c: Self = toml::from_str(&text)
                    .with_context(|| format!("invalid config file {}", path.display()))?;
                c.migrate();
                Ok(c)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("cannot read {}", path.display())),
        }
    }

    /// Like [`Config::load`] but never fails: on a parse/type error the file is renamed to
    /// `<name>.corrupt` and defaults are returned with a warning for the UI/log. Other I/O
    /// errors return defaults with a warning and leave the file alone.
    pub fn load_or_default(path: &Path) -> (Self, Option<String>) {
        let (c, warning, _) = Self::load_or_default_migrated(path);
        (c, warning)
    }

    /// Like [`Config::load_or_default`], also reporting whether [`Config::migrate`] changed
    /// the loaded file (so the caller can save the upgraded layout once).
    pub fn load_or_default_migrated(path: &Path) -> (Self, Option<String>, bool) {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return (Self::default(), None, false);
            }
            Err(e) => {
                let w = format!("cannot read config {}: {e}; using defaults", path.display());
                return (Self::default(), Some(w), false);
            }
        };
        match toml::from_str::<Self>(&text) {
            Ok(mut c) => {
                let migrated = Self::migrate(&mut c);
                (c, None, migrated)
            }
            Err(e) => {
                let mut bad = path.as_os_str().to_owned();
                bad.push(".corrupt");
                let bad = PathBuf::from(bad);
                let moved = match std::fs::rename(path, &bad) {
                    Ok(()) => format!("moved to {}", bad.display()),
                    Err(re) => format!("could not be moved aside ({re})"),
                };
                let w = format!(
                    "invalid config {} ({}); {moved}; using defaults",
                    path.display(),
                    e.message()
                );
                (Self::default(), Some(w), false)
            }
        }
    }

    /// Durably and atomically write to `path` (see [`crate::fsutil::write_atomic`]).
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = toml::to_string_pretty(self).context("cannot serialize config")?;
        crate::fsutil::write_atomic(path, text.as_bytes())
    }

    /// Check the vocabulary, per-app, history and sound settings; the message is meant for
    /// the user.
    pub fn validate_polish(&self) -> Result<(), String> {
        let words = &self.vocabulary.words;
        if words.len() > VOCAB_MAX_WORDS {
            return Err(format!(
                "Vocabulary can have at most {VOCAB_MAX_WORDS} words."
            ));
        }
        for w in words {
            let n = w.chars().count();
            if n == 0 || n > VOCAB_WORD_MAX_CHARS {
                return Err(format!(
                    "Each vocabulary word must be 1 to {VOCAB_WORD_MAX_CHARS} characters."
                ));
            }
            if w.chars().any(char::is_control) {
                return Err("Vocabulary words cannot contain control characters.".into());
            }
        }
        let rules = &self.apps.rules;
        if rules.len() > APP_RULES_MAX {
            return Err(format!(
                "There can be at most {APP_RULES_MAX} per-app rules."
            ));
        }
        for r in rules {
            let n = r.app.chars().count();
            if n == 0 || n > APP_ID_MAX_CHARS {
                return Err(format!(
                    "An app id must be 1 to {APP_ID_MAX_CHARS} characters."
                ));
            }
            if r.app.chars().any(|c| c.is_whitespace() || c.is_control()) {
                return Err(format!("App id {:?} cannot contain spaces.", r.app));
            }
        }
        if !HISTORY_MAX_ENTRIES.contains(&self.history.max_entries) {
            return Err(format!(
                "History size must be between {} and {} entries.",
                HISTORY_MAX_ENTRIES.start(),
                HISTORY_MAX_ENTRIES.end()
            ));
        }
        if self.history.max_days > HISTORY_MAX_DAYS {
            return Err(format!(
                "History age limit must be at most {HISTORY_MAX_DAYS} days (0 = no limit)."
            ));
        }
        if self.ui.sound_volume > 100 {
            return Err("Sound volume must be between 0 and 100.".into());
        }
        Ok(())
    }

    /// STT options derived from this config (`"auto"` language and empty prompt become `None`).
    pub fn stt_opts(&self) -> SttOpts {
        let lang = self.stt.language.trim();
        let language =
            (!lang.is_empty() && !lang.eq_ignore_ascii_case("auto")).then(|| lang.to_string());
        let prompt =
            crate::vocabulary::build_prompt(&self.stt.initial_prompt, &self.vocabulary.words);
        SttOpts {
            language,
            initial_prompt: prompt.prompt,
            ..SttOpts::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_dir_honours_env() {
        // Only test that touches AKS_LOG_DIR.
        let key = "AKS_LOG_DIR";
        let prev = std::env::var_os(key);
        unsafe { std::env::set_var(key, "/private/tmp/aks-log-test") };
        assert_eq!(log_dir(), Some(PathBuf::from("/private/tmp/aks-log-test")));
        unsafe { std::env::remove_var(key) };
        assert!(log_dir().is_some_and(|d| d.to_string_lossy().contains("aks_whisper")));
        if let Some(v) = prev {
            unsafe { std::env::set_var(key, v) };
        }
    }

    #[test]
    fn updates_config_round_trips_and_defaults_for_old_files() {
        assert!(UpdatesConfig::default().auto_check);
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("old.toml");
        std::fs::write(&p, "[stt]\nlanguage = \"en\"\n").unwrap();
        assert!(Config::load(&p).unwrap().updates.auto_check);
        let mut cfg = Config::default();
        cfg.updates.auto_check = false;
        let text = toml::to_string(&cfg).unwrap();
        assert!(text.contains("[updates]"));
        let back: Config = toml::from_str(&text).unwrap();
        assert!(!back.updates.auto_check);
    }

    #[test]
    fn rewrite_defaults_and_old_config() {
        let r = RewriteConfig::default();
        assert_eq!(r.mode, RewriteMode::Clean);
        assert_eq!(
            (r.budget_ms, r.keep_loaded_mins, r.ctx_size),
            (2000, 10, 4096)
        );
        assert!(r.use_gpu && r.remove_fillers && r.dictionary.is_empty());
        assert!(r.validate().is_ok());
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("old.toml");
        std::fs::write(&p, "[stt]\nlanguage = \"en\"\n").unwrap();
        assert_eq!(Config::load(&p).unwrap().rewrite, r);
        std::fs::write(
            &p,
            "[rewrite]\nmode = \"raw\"\n[[rewrite.dictionary]]\nfrom = \"a\"\nto = \"b\"\n",
        )
        .unwrap();
        let c = Config::load(&p).unwrap();
        assert_eq!(c.rewrite.mode, RewriteMode::Raw);
        assert_eq!(c.rewrite.budget_ms, 2000);
        assert_eq!(c.rewrite.dictionary.len(), 1);
    }

    #[test]
    fn rewrite_validate_bounds() {
        let ok = RewriteConfig::default();
        let bad = |f: &dyn Fn(&mut RewriteConfig)| {
            let mut r = ok.clone();
            f(&mut r);
            r.validate().is_err()
        };
        assert!(bad(&|r| r.budget_ms = 299));
        assert!(bad(&|r| r.budget_ms = 10_001));
        assert!(!bad(&|r| r.budget_ms = 300));
        assert!(!bad(&|r| r.budget_ms = 10_000));
        assert!(bad(&|r| r.keep_loaded_mins = 1441));
        assert!(!bad(&|r| r.keep_loaded_mins = 0));
        assert!(!bad(&|r| r.keep_loaded_mins = 1440));
        assert!(bad(&|r| r.ctx_size = 1023));
        assert!(bad(&|r| r.ctx_size = 32_769));
        assert!(!bad(&|r| r.ctx_size = 1024));
        assert!(!bad(&|r| r.ctx_size = 32_768));
    }

    #[test]
    fn english_detection_and_prepass_options() {
        for l in ["en", "EN", " en-US ", "en_GB"] {
            assert!(is_english(l), "{l}");
        }
        for l in ["auto", "de", "", "eng", "es-en"] {
            assert!(!is_english(l), "{l}");
        }
        let r = RewriteConfig {
            remove_fillers: false,
            dictionary: vec![Replacement {
                from: "x".into(),
                to: "y".into(),
            }],
            ..RewriteConfig::default()
        };
        let p = r.prepass_options("auto", true);
        assert!(!p.remove_fillers && !p.english && p.strip_discourse_markers);
        assert_eq!(p.dictionary, r.dictionary);
        assert!(r.prepass_options("en", false).english);
    }

    #[test]
    fn missing_file_is_default() {
        let dir = tempfile::tempdir().unwrap();
        let c = Config::load(&dir.path().join("nope.toml")).unwrap();
        assert_eq!(c, Config::default());
        assert!(c.stt.use_gpu && c.audio.keep_mic_open);
    }

    #[test]
    fn partial_and_unknown_keys() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.toml");
        std::fs::write(
            &p,
            "mystery = 1\n[stt]\nlanguage = \"de\"\nfoo = true\n[hotkey]\nmode = \"toggle\"\n",
        )
        .unwrap();
        let c = Config::load(&p).unwrap();
        assert_eq!(c.stt.language, "de");
        assert!(c.stt.use_gpu);
        assert_eq!(c.hotkey.mode, HotkeyMode::Toggle);
        assert_eq!(c.pipeline.min_duration_ms, 250);
    }

    #[test]
    fn save_load_round_trip_creates_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a/b/config.toml");
        let mut c = Config::default();
        c.insertion.method = InsertMethod::Type;
        c.insertion.type_apps = vec!["com.foo".into()];
        c.save(&p).unwrap();
        let names: Vec<_> = std::fs::read_dir(p.parent().unwrap()).unwrap().collect();
        assert_eq!(names.len(), 1, "temp file left behind");
        assert_eq!(Config::load(&p).unwrap(), c);
    }

    #[test]
    fn invalid_toml_errors() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.toml");
        std::fs::write(&p, "[stt\n").unwrap();
        assert!(Config::load(&p).is_err());
    }

    #[test]
    fn stt_opts_mapping() {
        let mut c = Config::default();
        let o = c.stt_opts();
        assert_eq!(o.language.as_deref(), Some("en"));
        assert!(o.initial_prompt.is_none());
        c.stt.language = "auto".into();
        c.stt.initial_prompt = "Kubernetes".into();
        let o = c.stt_opts();
        assert!(o.language.is_none());
        assert_eq!(o.initial_prompt.as_deref(), Some("Kubernetes"));
    }

    #[test]
    fn load_or_default_quarantines_corrupt_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("config.toml");
        std::fs::write(&p, "[stt\n").unwrap();
        let (c, warn) = Config::load_or_default(&p);
        assert_eq!(c, Config::default());
        assert!(warn.unwrap().contains("corrupt"));
        assert!(!p.exists());
        assert!(dir.path().join("config.toml.corrupt").exists());
        // Wrong type is also corrupt.
        std::fs::write(&p, "[audio]\npreroll_ms = \"x\"\n").unwrap();
        assert!(Config::load_or_default(&p).1.is_some());
    }

    #[test]
    fn load_or_default_missing_and_unreadable() {
        let dir = tempfile::tempdir().unwrap();
        let (c, w) = Config::load_or_default(&dir.path().join("none.toml"));
        assert!(w.is_none() && c == Config::default());
        // A directory is an I/O error, not a parse error: no rename.
        let (_, w) = Config::load_or_default(dir.path());
        assert!(w.is_some());
        assert!(dir.path().exists());
    }

    #[test]
    fn models_toml_round_trip() {
        let mut c = Config::default();
        let mut e = ModelEntry::from_descriptor(&crate::ModelDescriptor {
            role: ModelRole::Stt,
            backend: ModelBackend::WhisperCpp,
            name: "Whisper".into(),
            source: "/m/x.bin".into(),
            size_bytes: Some(42),
            language: Some("en".into()),
            info: None,
            architecture: None,
            context_length: None,
        });
        e.downloaded = true;
        let id = c.models.add(ModelRole::Stt, e);
        c.models.set_active(ModelRole::Stt, Some(&id)).unwrap();
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("[[models.stt]]"), "{text}");
        assert!(!text.contains("model_path"));
        let back: Config = toml::from_str(&text).unwrap();
        assert_eq!(back, c);
    }

    #[test]
    fn migrate_legacy_model_path() {
        let mut c: Config = toml::from_str("[stt]\nmodel_path = \"/m/ggml-x.bin\"\n").unwrap();
        assert!(c.migrate());
        assert!(c.stt.model_path.is_none());
        let a = c.models.active(ModelRole::Stt).unwrap();
        assert_eq!(a.name, "ggml-x.bin");
        assert_eq!(
            a.source,
            std::path::absolute("/m/ggml-x.bin")
                .unwrap()
                .to_string_lossy()
        );
        assert_eq!(a.backend, ModelBackend::WhisperCpp);
        assert!(!c.migrate());
        assert_eq!(c.models.stt.len(), 1);
    }

    #[test]
    fn migrate_is_idempotent_across_loads() {
        let text = "[stt]\nmodel_path = \"/m/z.bin\"\n";
        let mut a: Config = toml::from_str(text).unwrap();
        let mut b: Config = toml::from_str(text).unwrap();
        a.migrate();
        b.migrate();
        assert_eq!(a.models, b.models);
        assert_eq!(a.models.stt.len(), 1);
        // An existing entry with the same source is not overwritten.
        let id = a.models.stt[0].id.clone();
        a.models.stt[0].has_api_key = true;
        a.stt.model_path = Some("/m/z.bin".into());
        assert!(a.migrate());
        assert_eq!(a.models.stt.len(), 1);
        assert_eq!(a.models.stt[0].id, id);
        assert!(a.models.stt[0].has_api_key);
    }

    #[test]
    fn migrate_keeps_existing_active() {
        let mut c = Config::default();
        let first = c.models.add(
            ModelRole::Stt,
            ModelEntry::from_descriptor(&crate::ModelDescriptor {
                role: ModelRole::Stt,
                backend: ModelBackend::WhisperCpp,
                name: "a".into(),
                source: "/a.bin".into(),
                size_bytes: None,
                language: None,
                info: None,
                architecture: None,
                context_length: None,
            }),
        );
        c.models.set_active(ModelRole::Stt, Some(&first)).unwrap();
        c.stt.model_path = Some("/b.bin".into());
        assert!(c.migrate());
        assert_eq!(c.models.stt.len(), 2);
        assert_eq!(c.models.active_stt.as_deref(), Some(first.as_str()));
    }

    #[test]
    fn load_paths_migrate() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.toml");
        std::fs::write(&p, "[stt]\nmodel_path = \"/m/y.bin\"\n").unwrap();
        assert_eq!(Config::load(&p).unwrap().models.stt.len(), 1);
        let (c, w) = Config::load_or_default(&p);
        assert!(w.is_none());
        assert!(c.stt.model_path.is_none() && c.models.active(ModelRole::Stt).is_some());
        let (_, _, migrated) = Config::load_or_default_migrated(&p);
        assert!(migrated);
        c.save(&p).unwrap();
        let (_, _, migrated) = Config::load_or_default_migrated(&p);
        assert!(
            !migrated,
            "a saved migrated config needs no further migration"
        );
        let (_, _, migrated) = Config::load_or_default_migrated(&dir.path().join("none.toml"));
        assert!(!migrated);
    }

    #[test]
    fn old_config_gets_polish_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("old.toml");
        std::fs::write(&p, "[ui]\nsound_cues = true\n[stt]\nlanguage = \"en\"\n").unwrap();
        let c = Config::load(&p).unwrap();
        assert!(c.ui.sound_cues);
        assert_eq!(c.ui.sound_volume, 35);
        assert_eq!(c.ui.overlay, OverlayConfig::default());
        assert!(c.ui.overlay.enabled);
        assert_eq!(c.ui.overlay.position, OverlayPosition::BottomCenter);
        assert!(c.vocabulary.words.is_empty());
        assert!(c.apps.enabled);
        assert_eq!(c.apps.rules.len(), DEFAULT_APP_RULES.len());
        assert!(c.apps.rules.iter().all(|r| r.mode == RewriteMode::Raw));
        assert_eq!(
            c.history,
            HistoryConfig {
                enabled: true,
                max_entries: 100,
                max_days: 30,
                keep_audio: false
            }
        );
        assert!(c.validate_polish().is_ok());
    }

    #[test]
    fn polish_sections_round_trip() {
        let mut c = Config::default();
        c.vocabulary.words = vec!["Kubernetes".into(), "Qwen".into()];
        c.apps = AppStylesConfig {
            enabled: false,
            rules: vec![
                AppRule {
                    app: "com.apple.Terminal".into(),
                    mode: RewriteMode::Raw,
                },
                AppRule {
                    app: "com.tinyspeck.*".into(),
                    mode: RewriteMode::Structured,
                },
            ],
        };
        c.history = HistoryConfig {
            enabled: false,
            max_entries: 7,
            max_days: 0,
            keep_audio: true,
        };
        c.ui.sound_volume = 80;
        c.ui.overlay = OverlayConfig {
            enabled: false,
            position: OverlayPosition::NearCursor,
        };
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("[[apps.rules]]"), "{text}");
        assert!(text.contains("position = \"near_cursor\""), "{text}");
        assert_eq!(toml::from_str::<Config>(&text).unwrap(), c);
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.toml");
        c.save(&p).unwrap();
        assert_eq!(Config::load(&p).unwrap(), c);
        // An explicit empty rule list stays empty (not replaced by the defaults).
        let e: Config = toml::from_str("[apps]\nenabled = true\nrules = []\n").unwrap();
        assert!(e.apps.rules.is_empty());
    }

    #[test]
    fn validate_polish_bounds() {
        let ok = Config::default();
        let bad = |f: &dyn Fn(&mut Config)| {
            let mut c = ok.clone();
            f(&mut c);
            c.validate_polish().is_err()
        };
        assert!(!bad(&|c| c.vocabulary.words = vec!["x".repeat(64); 200]));
        assert!(bad(&|c| c.vocabulary.words = vec!["x".into(); 201]));
        assert!(bad(&|c| c.vocabulary.words = vec!["x".repeat(65)]));
        assert!(bad(&|c| c.vocabulary.words = vec![String::new()]));
        assert!(bad(&|c| c.vocabulary.words = vec!["a\nb".into()]));
        let rule = |a: &str| AppRule {
            app: a.into(),
            mode: RewriteMode::Raw,
        };
        assert!(bad(&|c| c.apps.rules = vec![rule("")]));
        assert!(bad(&|c| c.apps.rules = vec![rule("a b")]));
        assert!(bad(&|c| c.apps.rules = vec![rule("a\t")]));
        assert!(bad(&|c| c.apps.rules = vec![rule(&"a".repeat(257))]));
        assert!(!bad(&|c| c.apps.rules = vec![rule(&"a".repeat(256))]));
        assert!(bad(&|c| c.apps.rules = vec![rule("a"); 201]));
        assert!(!bad(&|c| c.apps.rules = vec![rule("a"); 200]));
        assert!(bad(&|c| c.history.max_entries = 0));
        assert!(!bad(&|c| c.history.max_entries = 1));
        assert!(!bad(&|c| c.history.max_entries = 1000));
        assert!(bad(&|c| c.history.max_entries = 1001));
        assert!(!bad(&|c| c.history.max_days = 0));
        assert!(!bad(&|c| c.history.max_days = 3650));
        assert!(bad(&|c| c.history.max_days = 3651));
        assert!(!bad(&|c| c.ui.sound_volume = 100));
        assert!(bad(&|c| c.ui.sound_volume = 101));
    }

    #[test]
    fn stt_opts_uses_vocabulary() {
        let mut c = Config::default();
        c.stt.initial_prompt = "Dev notes.".into();
        c.vocabulary.words = vec!["Kubernetes".into(), "kubernetes".into(), "Qwen".into()];
        assert_eq!(
            c.stt_opts().initial_prompt.as_deref(),
            Some("Dev notes. Kubernetes, Qwen.")
        );
        c.stt.initial_prompt.clear();
        assert_eq!(
            c.stt_opts().initial_prompt.as_deref(),
            Some("Kubernetes, Qwen.")
        );
    }
}
