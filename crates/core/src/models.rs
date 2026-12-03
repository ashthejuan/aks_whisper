//! Registered models (speech-to-text and rewrite) persisted in the config.

use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// What a model is used for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    /// Speech-to-text.
    Stt,
    /// Text rewrite (language model).
    Llm,
}

/// How a model is run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelBackend {
    /// A ggml `.bin` through whisper.cpp, in process.
    WhisperCpp,
    /// A `.gguf` served by a `llama-server` sidecar.
    LlamaServer,
    /// An ONNX folder through sherpa-onnx.
    SherpaOnnx,
    /// An OpenAI-compatible HTTP endpoint.
    OpenAi,
}

/// Output of detection. Serializable (sent to the UI).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub role: ModelRole,
    pub backend: ModelBackend,
    /// Display name, e.g. "Whisper large-v3-turbo (q5_0)".
    pub name: String,
    /// Absolute path, or the normalized base URL for [`ModelBackend::OpenAi`].
    pub source: String,
    /// File size, or sum of folder files; `None` for URLs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Whisper: `"multilingual"` or `"en"`; `None` if unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// One-line details, e.g. "large-v3-turbo · q5_0 · Core ML encoder".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub info: Option<String>,
    /// GGUF `general.architecture`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    /// GGUF `<arch>.context_length`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
}

/// A registered model (persisted in `config.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Unique, stable id (`m-` plus 12 hex chars).
    pub id: String,
    pub backend: ModelBackend,
    pub name: String,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub info: Option<String>,
    /// OpenAi: model name sent in requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_model: Option<String>,
    /// OpenAi: an API key is stored in the OS keychain under `id`.
    #[serde(default)]
    pub has_api_key: bool,
    /// OpenAi request timeout in seconds (default 30 s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// The file lives in the app's models dir (removing may delete it).
    #[serde(default)]
    pub downloaded: bool,
}

impl ModelEntry {
    /// Update in place from a re-added `new` entry: keeps the id and the API-key and
    /// downloaded flags, takes the timeout as given, and detection fields only when set.
    fn merge_update(&mut self, new: ModelEntry) {
        self.backend = new.backend;
        if !new.name.is_empty() {
            self.name = new.name;
        }
        self.size_bytes = new.size_bytes.or(self.size_bytes);
        self.language = new.language.or_else(|| self.language.take());
        self.info = new.info.or_else(|| self.info.take());
        self.has_api_key |= new.has_api_key;
        self.downloaded |= new.downloaded;
        // Taken as given: re-adding without a timeout resets it to the default.
        self.timeout_secs = new.timeout_secs;
    }

    /// Build a new entry (with a fresh id) from a detection result.
    pub fn from_descriptor(d: &ModelDescriptor) -> Self {
        Self {
            id: new_model_id(),
            backend: d.backend,
            name: d.name.clone(),
            source: d.source.clone(),
            size_bytes: d.size_bytes,
            language: d.language.clone(),
            info: d.info.clone(),
            remote_model: None,
            has_api_key: false,
            timeout_secs: None,
            downloaded: false,
        }
    }
}

/// Registered models and which one is active per role.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelsConfig {
    pub stt: Vec<ModelEntry>,
    pub llm: Vec<ModelEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_stt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_llm: Option<String>,
}

impl ModelsConfig {
    /// Entries registered for `role`.
    pub fn entries(&self, role: ModelRole) -> &[ModelEntry] {
        match role {
            ModelRole::Stt => &self.stt,
            ModelRole::Llm => &self.llm,
        }
    }

    fn entries_mut(&mut self, role: ModelRole) -> &mut Vec<ModelEntry> {
        match role {
            ModelRole::Stt => &mut self.stt,
            ModelRole::Llm => &mut self.llm,
        }
    }

    fn active_id_mut(&mut self, role: ModelRole) -> &mut Option<String> {
        match role {
            ModelRole::Stt => &mut self.active_stt,
            ModelRole::Llm => &mut self.active_llm,
        }
    }

    /// The active entry for `role`, if one is set and still registered.
    pub fn active(&self, role: ModelRole) -> Option<&ModelEntry> {
        let id = match role {
            ModelRole::Stt => self.active_stt.as_deref(),
            ModelRole::Llm => self.active_llm.as_deref(),
        }?;
        self.get(role, id)
    }

    /// Look up an entry by id.
    pub fn get(&self, role: ModelRole, id: &str) -> Option<&ModelEntry> {
        self.entries(role).iter().find(|e| e.id == id)
    }

    /// Register `entry`, returning its id. An existing entry with the same `source` and
    /// `remote_model` is replaced in place (keeping its id) instead of duplicated.
    pub fn add(&mut self, role: ModelRole, entry: ModelEntry) -> String {
        let list = self.entries_mut(role);
        if let Some(existing) = list
            .iter_mut()
            .find(|e| e.source == entry.source && e.remote_model == entry.remote_model)
        {
            let id = existing.id.clone();
            existing.merge_update(entry);
            return id;
        }
        let id = entry.id.clone();
        list.push(entry);
        id
    }

    /// Remove an entry, clearing the active id if it pointed there.
    pub fn remove(&mut self, role: ModelRole, id: &str) -> Option<ModelEntry> {
        let list = self.entries_mut(role);
        let pos = list.iter().position(|e| e.id == id)?;
        let removed = list.remove(pos);
        let active = self.active_id_mut(role);
        if active.as_deref() == Some(id) {
            *active = None;
        }
        Some(removed)
    }

    /// Set (or clear, with `None`) the active entry. An unknown id is an error.
    pub fn set_active(&mut self, role: ModelRole, id: Option<&str>) -> Result<()> {
        if let Some(id) = id
            && self.get(role, id).is_none()
        {
            bail!("no registered {role:?} model with id `{id}`");
        }
        *self.active_id_mut(role) = id.map(str::to_string);
        Ok(())
    }
}

/// A fresh model id: `m-` plus 12 hex chars, hashed from the clock, a counter and the pid.
pub fn new_model_id() -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mut h = std::hash::RandomState::new().build_hasher();
    h.write_u128(nanos);
    h.write_u64(SEQ.fetch_add(1, Ordering::Relaxed));
    h.write_u32(std::process::id());
    format!("m-{:012x}", h.finish() & 0xffff_ffff_ffff)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(source: &str) -> ModelEntry {
        ModelEntry {
            id: new_model_id(),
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
    fn ids_are_unique_and_formatted() {
        let ids: std::collections::HashSet<_> = (0..1000).map(|_| new_model_id()).collect();
        assert_eq!(ids.len(), 1000);
        assert!(ids.iter().all(|i| i.len() == 14
            && i.starts_with("m-")
            && i[2..].bytes().all(|b| b.is_ascii_hexdigit())));
    }

    #[test]
    fn add_dedupes_by_source_and_remote_model() {
        let mut m = ModelsConfig::default();
        let a = m.add(ModelRole::Stt, entry("/a.bin"));
        let mut again = entry("/a.bin");
        again.name = "renamed".into();
        assert_eq!(m.add(ModelRole::Stt, again), a);
        assert_eq!(m.stt.len(), 1);
        assert_eq!(m.stt[0].name, "renamed");
        assert_eq!(m.stt[0].id, a);
        // Same URL, different remote model is a different entry.
        let mut r1 = entry("http://h/v1");
        r1.remote_model = Some("m1".into());
        let mut r2 = entry("http://h/v1");
        r2.remote_model = Some("m2".into());
        m.add(ModelRole::Stt, r1);
        m.add(ModelRole::Stt, r2);
        assert_eq!(m.stt.len(), 3);
    }

    #[test]
    fn add_update_preserves_user_fields() {
        let mut m = ModelsConfig::default();
        let mut first = entry("/a.bin");
        first.has_api_key = true;
        first.downloaded = true;
        first.timeout_secs = Some(99);
        first.info = Some("old info".into());
        first.size_bytes = Some(10);
        first.language = Some("en".into());
        let id = m.add(ModelRole::Stt, first);
        let mut again = entry("/a.bin");
        again.name = String::new();
        again.size_bytes = Some(20);
        let id2 = m.add(ModelRole::Stt, again);
        assert_eq!(id, id2);
        let e = &m.stt[0];
        assert!(e.has_api_key && e.downloaded);
        assert_eq!(
            e.timeout_secs, None,
            "re-adding without a timeout resets it"
        );
        assert_eq!(e.name, "x");
        assert_eq!(e.info.as_deref(), Some("old info"));
        assert_eq!(e.language.as_deref(), Some("en"));
        assert_eq!(e.size_bytes, Some(20));
        let mut third = entry("/a.bin");
        third.timeout_secs = Some(5);
        third.info = Some("new info".into());
        m.add(ModelRole::Stt, third);
        assert_eq!(m.stt[0].timeout_secs, Some(5));
        assert_eq!(m.stt[0].info.as_deref(), Some("new info"));
    }

    #[test]
    fn remove_clears_active() {
        let mut m = ModelsConfig::default();
        let a = m.add(ModelRole::Llm, entry("/a.gguf"));
        let b = m.add(ModelRole::Llm, entry("/b.gguf"));
        m.set_active(ModelRole::Llm, Some(&a)).unwrap();
        assert_eq!(m.active(ModelRole::Llm).unwrap().id, a);
        assert!(m.remove(ModelRole::Llm, &b).is_some());
        assert_eq!(m.active_llm.as_deref(), Some(a.as_str()));
        assert!(m.remove(ModelRole::Llm, &a).is_some());
        assert!(m.active_llm.is_none() && m.active(ModelRole::Llm).is_none());
        assert!(m.remove(ModelRole::Llm, &a).is_none());
    }

    #[test]
    fn set_active_unknown_id_errors() {
        let mut m = ModelsConfig::default();
        let a = m.add(ModelRole::Stt, entry("/a.bin"));
        assert!(m.set_active(ModelRole::Stt, Some("nope")).is_err());
        // An id from the other role is unknown too.
        assert!(m.set_active(ModelRole::Llm, Some(&a)).is_err());
        assert!(m.set_active(ModelRole::Stt, None).is_ok());
    }

    #[test]
    fn from_descriptor_copies_fields() {
        let d = ModelDescriptor {
            role: ModelRole::Stt,
            backend: ModelBackend::WhisperCpp,
            name: "n".into(),
            source: "/s".into(),
            size_bytes: Some(5),
            language: Some("en".into()),
            info: Some("i".into()),
            architecture: None,
            context_length: None,
        };
        let e = ModelEntry::from_descriptor(&d);
        assert!(e.id.starts_with("m-"));
        assert_eq!((e.name.as_str(), e.source.as_str()), ("n", "/s"));
        assert_eq!(e.size_bytes, Some(5));
        assert!(!e.has_api_key && !e.downloaded);
    }
}
