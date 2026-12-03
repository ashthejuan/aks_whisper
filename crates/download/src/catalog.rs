//! Built-in default models that can be downloaded with one click.

use std::path::Path;

use aks_core::ModelRole;

use crate::DownloadSpec;

/// A model the app knows how to download out of the box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DefaultModel {
    /// Stable identifier, e.g. `whisper-large-v3-turbo-q5_0`.
    pub id: &'static str,
    /// Whether this is a speech-to-text or a language model.
    pub role: ModelRole,
    /// Human-friendly name.
    pub name: &'static str,
    /// File name inside the models directory.
    pub file_name: &'static str,
    /// Download URL.
    pub url: &'static str,
    /// Expected sha256 (lowercase hex).
    pub sha256: &'static str,
    /// Expected size in bytes.
    pub size: u64,
}

/// The models shipped as defaults.
pub const DEFAULTS: &[DefaultModel] = &[
    DefaultModel {
        id: "whisper-large-v3-turbo-q5_0",
        role: ModelRole::Stt,
        name: "Whisper large-v3-turbo (q5_0)",
        file_name: "ggml-large-v3-turbo-q5_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        size: 574_041_195,
    },
    DefaultModel {
        id: "qwen3-1.7b-q4_k_m",
        role: ModelRole::Llm,
        name: "Qwen3 1.7B (Q4_K_M)",
        file_name: "Qwen3-1.7B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
        sha256: "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        size: 1_107_409_472,
    },
];

impl DefaultModel {
    /// Build the download spec that places this model inside `models_dir`.
    pub fn spec(&self, models_dir: &Path) -> DownloadSpec {
        DownloadSpec {
            url: self.url.to_string(),
            dest: models_dir.join(self.file_name),
            sha256: Some(self.sha256.to_string()),
            size: Some(self.size),
        }
    }

    /// Look up a default model by id.
    pub fn find(id: &str) -> Option<&'static DefaultModel> {
        DEFAULTS.iter().find(|m| m.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_and_spec() {
        let m = DefaultModel::find("qwen3-1.7b-q4_k_m").expect("present");
        let s = m.spec(Path::new("/m"));
        assert_eq!(s.dest, Path::new("/m/Qwen3-1.7B-Q4_K_M.gguf"));
        assert_eq!(s.size, Some(1_107_409_472));
        assert!(DefaultModel::find("nope").is_none());
    }
}
