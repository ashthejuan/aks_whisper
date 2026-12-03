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

    /// Load from `path`; a missing file yields the defaults. Strict: any other error is
    /// returned.
    pub fn load(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(text) => toml::from_str(&text)
                .with_context(|| format!("invalid config file {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("cannot read {}", path.display())),
        }
    }

    /// Like [`Config::load`] but never fails: on a parse/type error the file is renamed to
    /// `<name>.corrupt` and defaults are returned with a warning for the UI/log. Other I/O
    /// errors return defaults with a warning and leave the file alone.
    pub fn load_or_default(path: &Path) -> (Self, Option<String>) {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (Self::default(), None),
            Err(e) => {
                let w = format!("cannot read config {}: {e}; using defaults", path.display());
                return (Self::default(), Some(w));
            }
        };
        match toml::from_str(&text) {
            Ok(c) => (c, None),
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
                (Self::default(), Some(w))
            }
        }
    }

    /// Durably and atomically write to `path`: unique temp file in the same directory,
    /// `sync_all`, then rename over the target.
    pub fn save(&self, path: &Path) -> Result<()> {
        use std::io::Write;
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);

        let text = toml::to_string_pretty(self).context("cannot serialize config")?;
        let dir = path
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        let name = path.file_name().map_or_else(
            || "config".to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        let tmp = dir.join(format!(
            ".{name}.{}.{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let write = || -> std::io::Result<()> {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(text.as_bytes())?;
            f.sync_all()
        };
        let result = write()
            .and_then(|()| std::fs::rename(&tmp, path))
            .with_context(|| format!("cannot write {}", path.display()));
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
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
}
