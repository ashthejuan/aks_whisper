//! Local dictation history: one JSON file plus optional WAVs, rewritten atomically.
//!
//! Plaintext and local only (same trust level as the config). Never log entry text above
//! `debug`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::{HistoryConfig, data_dir};
use crate::fsutil::{create_private_dir_all, write_atomic};
use crate::llm::RewriteMode;

const FILE_NAME: &str = "history.json";
const AUDIO_DIR: &str = "audio";
const DAY_MS: u64 = 86_400_000;

/// One recorded dictation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryEntry {
    /// `format!("{unix_ms:x}-{seq}")`.
    pub id: String,
    /// Unix milliseconds.
    pub at_ms: u64,
    /// After `clean_transcript`, before the pre-pass.
    pub raw: String,
    /// What was inserted (or offered, if insertion failed).
    pub text: String,
    pub app: Option<String>,
    /// The resolved mode.
    pub mode: RewriteMode,
    /// `"off" | "no_model" | "rewritten" | "fallback"`.
    pub rewrite: String,
    pub inserted: bool,
    pub audio_ms: u64,
    /// File name in `audio/` (`None` = not kept).
    #[serde(default)]
    pub audio: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct FileFormat {
    version: u32,
    entries: Vec<HistoryEntry>,
}

/// The entries (newest first) and where they live.
#[derive(Debug)]
pub struct HistoryStore {
    dir: PathBuf,
    entries: Vec<HistoryEntry>,
}

impl HistoryStore {
    /// Load `dir/history.json`. A missing file is an empty history; a corrupt one is renamed
    /// to `history.json.corrupt` and the history starts empty.
    pub fn open(dir: PathBuf) -> Self {
        let path = dir.join(FILE_NAME);
        let entries = match std::fs::read(&path) {
            Ok(bytes) => match serde_json::from_slice::<FileFormat>(&bytes) {
                Ok(f) => f.entries,
                Err(e) => {
                    tracing::warn!("history file is corrupt ({e}); starting empty");
                    let _ = std::fs::rename(&path, dir.join(format!("{FILE_NAME}.corrupt")));
                    Vec::new()
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => {
                tracing::warn!("cannot read history: {e}");
                Vec::new()
            }
        };
        Self { dir, entries }
    }

    /// Newest first.
    pub fn entries(&self) -> &[HistoryEntry] {
        &self.entries
    }

    pub fn get(&self, id: &str) -> Option<&HistoryEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// Directory the WAVs live in.
    pub fn audio_dir(&self) -> PathBuf {
        self.dir.join(AUDIO_DIR)
    }

    /// Path of the entry's WAV, when it has one that exists.
    pub fn audio_path(&self, e: &HistoryEntry) -> Option<PathBuf> {
        let name = e.audio.as_deref()?;
        // Only plain file names: the file is user-writable, never follow a path out of audio/.
        if name.is_empty() || name.contains(['/', '\\', ':']) || name == ".." || name == "." {
            return None;
        }
        let p = self.audio_dir().join(name);
        p.is_file().then_some(p)
    }

    /// A fresh id; unique within the process even inside one millisecond.
    pub fn new_id(now_ms: u64) -> String {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        format!("{now_ms:x}-{}", SEQ.fetch_add(1, Ordering::Relaxed))
    }

    /// Add an entry (newest first), apply retention and save.
    pub fn push(&mut self, e: HistoryEntry, cfg: &HistoryConfig, now_ms: u64) -> Result<()> {
        self.entries.insert(0, e);
        self.prune_in_memory(cfg, now_ms);
        self.remove_orphans();
        self.save()
    }

    /// Delete one entry (and its WAV). Returns whether it existed.
    pub fn remove(&mut self, id: &str) -> Result<bool> {
        let Some(pos) = self.entries.iter().position(|e| e.id == id) else {
            return Ok(false);
        };
        let e = self.entries.remove(pos);
        self.delete_audio(&e);
        self.save()?;
        Ok(true)
    }

    /// Delete everything, including `audio/`.
    pub fn clear(&mut self) -> Result<()> {
        self.entries.clear();
        let _ = std::fs::remove_dir_all(self.audio_dir());
        self.save()
    }

    /// Enforce retention and remove orphan WAVs. Returns whether entries were removed.
    pub fn prune(&mut self, cfg: &HistoryConfig, now_ms: u64) -> Result<bool> {
        let changed = self.prune_in_memory(cfg, now_ms);
        self.remove_orphans();
        if changed {
            self.save()?;
        }
        Ok(changed)
    }

    /// Distinct app ids, newest first, at most `limit`.
    pub fn recent_apps(&self, limit: usize) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for app in self.entries.iter().filter_map(|e| e.app.as_deref()) {
            if out.len() >= limit {
                break;
            }
            if !out.iter().any(|a| a == app) {
                out.push(app.to_string());
            }
        }
        out
    }

    fn prune_in_memory(&mut self, cfg: &HistoryConfig, now_ms: u64) -> bool {
        let mut removed = Vec::new();
        if cfg.max_days > 0 {
            let cutoff = now_ms.saturating_sub(u64::from(cfg.max_days) * DAY_MS);
            let (keep, old): (Vec<_>, Vec<_>) = std::mem::take(&mut self.entries)
                .into_iter()
                .partition(|e| e.at_ms >= cutoff);
            self.entries = keep;
            removed.extend(old);
        }
        let max = cfg.max_entries as usize;
        if self.entries.len() > max {
            removed.extend(self.entries.split_off(max));
        }
        for e in &removed {
            self.delete_audio(e);
        }
        !removed.is_empty()
    }

    fn delete_audio(&self, e: &HistoryEntry) {
        if let Some(p) = self.audio_path(e) {
            let _ = std::fs::remove_file(p);
        }
    }

    /// Delete WAVs that no entry references.
    fn remove_orphans(&self) {
        let Ok(rd) = std::fs::read_dir(self.audio_dir()) else {
            return;
        };
        for f in rd.flatten() {
            let name = f.file_name().to_string_lossy().into_owned();
            let used = self
                .entries
                .iter()
                .any(|e| e.audio.as_deref() == Some(&name));
            if !used && f.path().is_file() {
                let _ = std::fs::remove_file(f.path());
            }
        }
    }

    fn save(&self) -> Result<()> {
        let bytes = serde_json::to_vec(&FileFormat {
            version: 1,
            entries: self.entries.clone(),
        })
        .context("cannot encode history")?;
        let _ = create_private_dir_all(&self.dir);
        write_atomic(&self.dir.join(FILE_NAME), &bytes)
    }
}

/// History location: `$AKS_HISTORY_DIR` if set and non-empty, else `<data dir>/history`.
pub fn history_dir() -> Option<PathBuf> {
    match std::env::var_os("AKS_HISTORY_DIR") {
        Some(d) if !d.is_empty() => Some(PathBuf::from(d)),
        _ => data_dir().map(|d| d.join("history")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(max_entries: u32, max_days: u32) -> HistoryConfig {
        HistoryConfig {
            max_entries,
            max_days,
            ..HistoryConfig::default()
        }
    }

    fn entry(id: &str, at_ms: u64, app: Option<&str>, audio: Option<&str>) -> HistoryEntry {
        HistoryEntry {
            id: id.into(),
            at_ms,
            raw: "raw".into(),
            text: format!("text {id}"),
            app: app.map(Into::into),
            mode: RewriteMode::Clean,
            rewrite: "off".into(),
            inserted: true,
            audio_ms: 1000,
            audio: audio.map(Into::into),
        }
    }

    fn wav(store: &HistoryStore, name: &str) {
        std::fs::create_dir_all(store.audio_dir()).unwrap();
        std::fs::write(store.audio_dir().join(name), b"x").unwrap();
    }

    #[test]
    fn push_orders_newest_first_and_persists() {
        let d = tempfile::tempdir().unwrap();
        let mut s = HistoryStore::open(d.path().to_path_buf());
        s.push(entry("a", 1, None, None), &cfg(10, 0), 10).unwrap();
        s.push(entry("b", 2, None, None), &cfg(10, 0), 10).unwrap();
        assert_eq!(s.entries()[0].id, "b");
        let again = HistoryStore::open(d.path().to_path_buf());
        assert_eq!(again.entries(), s.entries());
        assert!(again.get("a").is_some() && again.get("zz").is_none());
    }

    #[test]
    fn prune_by_count_deletes_wavs() {
        let d = tempfile::tempdir().unwrap();
        let mut s = HistoryStore::open(d.path().to_path_buf());
        wav(&s, "a.wav");
        s.push(entry("a", 1, None, Some("a.wav")), &cfg(2, 0), 10)
            .unwrap();
        wav(&s, "b.wav");
        s.push(entry("b", 2, None, Some("b.wav")), &cfg(2, 0), 10)
            .unwrap();
        wav(&s, "c.wav");
        s.push(entry("c", 3, None, Some("c.wav")), &cfg(2, 0), 10)
            .unwrap();
        assert_eq!(s.entries().len(), 2);
        assert!(!s.audio_dir().join("a.wav").exists());
        assert!(s.audio_dir().join("b.wav").exists());
        // Shrinking retention prunes on demand.
        assert!(s.prune(&cfg(1, 0), 10).unwrap());
        assert_eq!(s.entries().len(), 1);
        assert!(!s.audio_dir().join("b.wav").exists());
        assert!(!s.prune(&cfg(1, 0), 10).unwrap());
    }

    #[test]
    fn prune_by_age() {
        let d = tempfile::tempdir().unwrap();
        let mut s = HistoryStore::open(d.path().to_path_buf());
        let now = 100 * DAY_MS;
        wav(&s, "old.wav");
        s.push(
            entry("old", now - 31 * DAY_MS, None, Some("old.wav")),
            &cfg(10, 0),
            now,
        )
        .unwrap();
        s.push(entry("new", now - DAY_MS, None, None), &cfg(10, 0), now)
            .unwrap();
        assert_eq!(s.entries().len(), 2, "0 = no age limit");
        assert!(s.prune(&cfg(10, 30), now).unwrap());
        assert_eq!(s.entries().len(), 1);
        assert_eq!(s.entries()[0].id, "new");
        assert!(!s.audio_dir().join("old.wav").exists());
    }

    #[test]
    fn orphan_wavs_are_removed() {
        let d = tempfile::tempdir().unwrap();
        let mut s = HistoryStore::open(d.path().to_path_buf());
        wav(&s, "orphan.wav");
        wav(&s, "kept.wav");
        s.push(entry("k", 1, None, Some("kept.wav")), &cfg(10, 0), 10)
            .unwrap();
        assert!(!s.audio_dir().join("orphan.wav").exists());
        assert!(s.audio_dir().join("kept.wav").exists());
        wav(&s, "orphan2.wav");
        s.prune(&cfg(10, 0), 10).unwrap();
        assert!(!s.audio_dir().join("orphan2.wav").exists());
    }

    #[test]
    fn remove_and_clear() {
        let d = tempfile::tempdir().unwrap();
        let mut s = HistoryStore::open(d.path().to_path_buf());
        wav(&s, "a.wav");
        s.push(entry("a", 1, None, Some("a.wav")), &cfg(10, 0), 10)
            .unwrap();
        s.push(entry("b", 2, None, None), &cfg(10, 0), 10).unwrap();
        assert!(s.remove("a").unwrap());
        assert!(!s.remove("a").unwrap());
        assert!(!s.audio_dir().join("a.wav").exists());
        wav(&s, "stray.wav");
        s.clear().unwrap();
        assert!(s.entries().is_empty());
        assert!(!s.audio_dir().exists());
        assert!(
            HistoryStore::open(d.path().to_path_buf())
                .entries()
                .is_empty()
        );
    }

    #[test]
    fn corrupt_file_is_quarantined() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join(FILE_NAME), b"{ not json").unwrap();
        let s = HistoryStore::open(d.path().to_path_buf());
        assert!(s.entries().is_empty());
        assert!(d.path().join("history.json.corrupt").is_file());
        assert!(!d.path().join(FILE_NAME).exists());
    }

    #[test]
    fn ids_are_unique_within_a_millisecond() {
        let a = HistoryStore::new_id(5);
        let b = HistoryStore::new_id(5);
        assert_ne!(a, b);
        assert!(a.starts_with("5-"));
    }

    #[test]
    fn recent_apps_distinct_newest_first() {
        let d = tempfile::tempdir().unwrap();
        let mut s = HistoryStore::open(d.path().to_path_buf());
        for (i, app) in [Some("x"), None, Some("y"), Some("x"), Some("z")]
            .into_iter()
            .enumerate()
        {
            s.push(entry(&i.to_string(), i as u64, app, None), &cfg(10, 0), 10)
                .unwrap();
        }
        // Newest first: z, x, y, (None), x
        assert_eq!(s.recent_apps(10), ["z", "x", "y"]);
        assert_eq!(s.recent_apps(2), ["z", "x"]);
    }

    #[test]
    fn audio_path_rejects_traversal() {
        let d = tempfile::tempdir().unwrap();
        let s = HistoryStore::open(d.path().to_path_buf());
        wav(&s, "ok.wav");
        let ok = entry("a", 1, None, Some("ok.wav"));
        assert!(s.audio_path(&ok).is_some());
        let bad = entry("b", 1, None, Some("../history.json"));
        assert!(s.audio_path(&bad).is_none());
        let drive = entry("c", 1, None, Some("C:ok.wav"));
        assert!(s.audio_path(&drive).is_none());
    }
}
