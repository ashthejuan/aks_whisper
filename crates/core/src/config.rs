//! User configuration persisted as TOML in the OS app-data directory.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

use crate::SttOpts;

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
}

/// Speech-to-text settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SttConfig {
    /// Path to the model; `None` until the user picks one.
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
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub sound_cues: bool,
    pub onboarding_done: bool,
}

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

impl Config {
    /// Default config file location (`<config_dir>/config.toml`).
    pub fn default_path() -> Option<PathBuf> {
        ProjectDirs::from("dev", "aks", "aks_whisper").map(|d| d.config_dir().join("config.toml"))
    }

    /// Load from `path`; a missing file yields the defaults.
    pub fn load(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(text) => toml::from_str(&text)
                .with_context(|| format!("invalid config file {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("cannot read {}", path.display())),
        }
    }

    /// Atomically write to `path` (temp file in the same directory, then rename).
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = toml::to_string_pretty(self).context("cannot serialize config")?;
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("cannot create {}", dir.display()))?;
        }
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        std::fs::write(&tmp, text).with_context(|| format!("cannot write {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("cannot replace {}", path.display()))
    }

    /// STT options derived from this config (`"auto"` language and empty prompt become `None`).
    pub fn stt_opts(&self) -> SttOpts {
        let lang = self.stt.language.trim();
        let language =
            (!lang.is_empty() && !lang.eq_ignore_ascii_case("auto")).then(|| lang.to_string());
        let prompt = self.stt.initial_prompt.trim();
        SttOpts {
            language,
            initial_prompt: (!prompt.is_empty()).then(|| prompt.to_string()),
            ..SttOpts::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        c.stt.model_path = Some("/m/x.bin".into());
        c.insertion.method = InsertMethod::Type;
        c.insertion.type_apps = vec!["com.foo".into()];
        c.save(&p).unwrap();
        assert!(!p.with_extension("toml.tmp").exists());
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
}
