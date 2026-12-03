//! Model detection: decide what a file, folder or URL is, without loading it.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use aks_core::{ModelBackend, ModelDescriptor, ModelRole};

use crate::{gguf, openai};

const WHISPER_MAGIC: [u8; 4] = *b"lmgg";
const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const WHISPER_HPARAMS: usize = 11;
/// Folder-size walk limits (bounded so a huge tree cannot stall detection).
const SIZE_MAX_DEPTH: usize = 4;
const SIZE_MAX_ENTRIES: usize = 10_000;

/// Why detection failed. `Display` is a user-facing message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetectError {
    /// The path does not exist.
    NotFound(String),
    /// The input is not a supported model format.
    Unsupported(String),
    /// The file looks like a model but is invalid or unreadable.
    Invalid(String),
    /// The model is valid but belongs under the other role.
    RoleMismatch(String),
}

impl fmt::Display for DetectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::NotFound(m) | Self::Unsupported(m) | Self::Invalid(m) | Self::RoleMismatch(m)) =
            self;
        f.write_str(m)
    }
}

impl std::error::Error for DetectError {}

/// Detect what `input` (a file, folder or http(s) URL) is. `role` is an optional hint; a
/// model that belongs to the other role is an error. No network access happens.
pub fn detect(input: &str, role: Option<ModelRole>) -> Result<ModelDescriptor, DetectError> {
    let input = input.trim();
    let lower = input.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return detect_url(input, role);
    }
    let path = Path::new(input);
    if !path.exists() {
        return Err(DetectError::NotFound(format!(
            "No file or folder at {}",
            path.display()
        )));
    }
    let desc = if path.is_dir() {
        detect_dir(path)?
    } else {
        detect_file(path)?
    };
    check_role(&desc, role)?;
    Ok(desc)
}

fn detect_url(input: &str, role: Option<ModelRole>) -> Result<ModelDescriptor, DetectError> {
    let base = openai::normalize_base_url(input)
        .map_err(|e| DetectError::Invalid(format!("Invalid endpoint URL: {e}")))?;
    let host = openai::host_port(&base);
    Ok(ModelDescriptor {
        role: role.unwrap_or(ModelRole::Stt),
        backend: ModelBackend::OpenAi,
        name: host,
        source: base,
        size_bytes: None,
        language: None,
        info: Some("OpenAI-compatible endpoint".into()),
        architecture: None,
        context_length: None,
    })
}

fn check_role(desc: &ModelDescriptor, role: Option<ModelRole>) -> Result<(), DetectError> {
    let Some(role) = role else { return Ok(()) };
    if role == desc.role {
        return Ok(());
    }
    let msg = match desc.role {
        ModelRole::Llm => "This is a language model (GGUF). Add it under Rewrite model.",
        ModelRole::Stt => "This is a speech-to-text model. Add it under Speech model.",
    };
    Err(DetectError::RoleMismatch(msg.into()))
}

fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

fn detect_file(path: &Path) -> Result<ModelDescriptor, DetectError> {
    let mut f = File::open(path)
        .map_err(|e| DetectError::Invalid(format!("Cannot read {}: {e}", path.display())))?;
    let mut magic = [0u8; 4];
    let size = f.metadata().ok().map(|m| m.len());
    if f.read_exact(&mut magic).is_err() {
        return Err(unsupported(path));
    }
    if magic == WHISPER_MAGIC {
        detect_whisper(path, &mut f, size)
    } else if magic == GGUF_MAGIC {
        detect_gguf(path, size)
    } else {
        Err(unsupported(path))
    }
}

fn unsupported(path: &Path) -> DetectError {
    DetectError::Unsupported(format!(
        "{} is not a supported model. Supported: a Whisper ggml .bin, a .gguf language model, \
         a sherpa-onnx folder, or an http(s) URL.",
        path.display()
    ))
}

// ---- Whisper ----

/// Whisper header fields (the 11 `i32`s after the magic).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WhisperHparams {
    n_vocab: i32,
    n_audio_state: i32,
    n_audio_layer: i32,
    n_text_layer: i32,
    n_mels: i32,
    ftype: i32,
}

fn parse_whisper_hparams(raw: &[i32; WHISPER_HPARAMS]) -> Option<WhisperHparams> {
    let [
        n_vocab,
        n_audio_ctx,
        n_audio_state,
        n_audio_head,
        n_audio_layer,
        n_text_ctx,
        n_text_state,
        n_text_head,
        n_text_layer,
        n_mels,
        ftype,
    ] = *raw;
    let ok = (1_000..=200_000).contains(&n_vocab)
        && (1..=16_384).contains(&n_audio_ctx)
        && (1..=8_192).contains(&n_audio_state)
        && (1..=128).contains(&n_audio_head)
        && (1..=128).contains(&n_audio_layer)
        && (1..=16_384).contains(&n_text_ctx)
        && (1..=8_192).contains(&n_text_state)
        && (1..=128).contains(&n_text_head)
        && (1..=128).contains(&n_text_layer)
        && (1..=512).contains(&n_mels)
        && ftype >= 0;
    ok.then_some(WhisperHparams {
        n_vocab,
        n_audio_state,
        n_audio_layer,
        n_text_layer,
        n_mels,
        ftype: ftype % 1000,
    })
}

/// Model size label (`tiny`, `large-v3-turbo`, ...), or `None` for an unknown layout.
fn whisper_size(h: &WhisperHparams) -> Option<String> {
    let fixed = match h.n_audio_layer {
        4 => "tiny",
        6 => "base",
        12 => "small",
        24 => "medium",
        32 => {
            let base = if h.n_mels >= 128 { "large-v3" } else { "large" };
            return Some(match (h.n_mels >= 128, h.n_text_layer) {
                (true, 4) => "large-v3-turbo".to_string(),
                (_, 32) => base.to_string(),
                (_, n) => format!("{base} ({n} decoder layers)"),
            });
        }
        _ => return None,
    };
    Some(fixed.to_string())
}

fn ftype_name(ftype: i32) -> Option<&'static str> {
    Some(match ftype {
        0 => "f32",
        1 => "f16",
        2 => "q4_0",
        3 => "q4_1",
        7 => "q8_0",
        8 => "q5_0",
        9 => "q5_1",
        10 => "q2_k",
        11 => "q3_k",
        12 => "q4_k",
        13 => "q5_k",
        14 => "q6_k",
        _ => return None,
    })
}

fn detect_whisper(
    path: &Path,
    f: &mut File,
    size: Option<u64>,
) -> Result<ModelDescriptor, DetectError> {
    let invalid = || DetectError::Invalid("Not a valid Whisper model".into());
    let mut buf = [0u8; WHISPER_HPARAMS * 4];
    f.read_exact(&mut buf).map_err(|_| invalid())?;
    let mut raw = [0i32; WHISPER_HPARAMS];
    for (i, v) in raw.iter_mut().enumerate() {
        *v = i32::from_le_bytes([buf[i * 4], buf[i * 4 + 1], buf[i * 4 + 2], buf[i * 4 + 3]]);
    }
    let h = parse_whisper_hparams(&raw).ok_or_else(invalid)?;
    let english = h.n_vocab < 51_865;
    let size_name = whisper_size(&h);
    let model = match (size_name, english) {
        (Some(s), true) => format!("{s}.en"),
        (Some(s), false) => s.to_string(),
        (None, _) => format!(
            "custom ({} layers, {} wide)",
            h.n_audio_layer, h.n_audio_state
        ),
    };
    let quant = ftype_name(h.ftype);
    let name = match quant {
        Some(q) => format!("Whisper {model} ({q})"),
        None => format!("Whisper {model}"),
    };
    let mut info = vec![model, quant.unwrap_or("unknown quantization").to_string()];
    if has_coreml_encoder(path) {
        info.push("Core ML encoder".into());
    }
    Ok(ModelDescriptor {
        role: ModelRole::Stt,
        backend: ModelBackend::WhisperCpp,
        name,
        source: absolute(path).to_string_lossy().into_owned(),
        size_bytes: size,
        language: Some(if english { "en" } else { "multilingual" }.into()),
        info: Some(info.join(" · ")),
        architecture: None,
        context_length: None,
    })
}

/// Name of the Core ML encoder folder that pairs with a ggml file
/// (`ggml-x-q5_0.bin` -> `ggml-x-encoder.mlmodelc`).
fn coreml_sibling_name(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?;
    let base = match stem.rfind("-q") {
        Some(i)
            if stem[i + 2..]
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && stem.len() > i + 2 =>
        {
            &stem[..i]
        }
        _ => stem,
    };
    Some(format!("{base}-encoder.mlmodelc"))
}

fn has_coreml_encoder(path: &Path) -> bool {
    if !cfg!(target_os = "macos") {
        return false;
    }
    match (path.parent(), coreml_sibling_name(path)) {
        (Some(dir), Some(name)) => dir.join(name).is_dir(),
        _ => false,
    }
}

// ---- GGUF ----

fn detect_gguf(path: &Path, size: Option<u64>) -> Result<ModelDescriptor, DetectError> {
    let g = gguf::read_info(path)
        .map_err(|e| DetectError::Invalid(format!("Not a valid GGUF file: {e}")))?;
    let name = g.name.clone().unwrap_or_else(|| {
        path.file_stem()
            .map_or_else(|| "model".into(), |s| s.to_string_lossy().into_owned())
    });
    let mut info = Vec::new();
    if let Some(a) = &g.architecture {
        info.push(a.clone());
    }
    if let Some(c) = g.context_length {
        info.push(format!("{c} ctx"));
    }
    Ok(ModelDescriptor {
        role: ModelRole::Llm,
        backend: ModelBackend::LlamaServer,
        name,
        source: absolute(path).to_string_lossy().into_owned(),
        size_bytes: size,
        language: None,
        info: (!info.is_empty()).then(|| info.join(" · ")),
        architecture: g.architecture,
        context_length: g.context_length,
    })
}

// ---- sherpa-onnx folder ----

fn is_onnx_folder(dir: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return false;
    };
    let (mut onnx, mut tokens) = (false, false);
    for e in rd.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        if name == "tokens.txt" {
            tokens = true;
        } else if name.to_ascii_lowercase().ends_with(".onnx") {
            onnx = true;
        }
    }
    onnx && tokens
}

fn dir_size(dir: &Path, depth: usize, budget: &mut usize) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0;
    for e in rd.flatten() {
        if *budget == 0 {
            break;
        }
        *budget -= 1;
        let Ok(ft) = e.file_type() else { continue };
        if ft.is_dir() {
            if depth < SIZE_MAX_DEPTH {
                total += dir_size(&e.path(), depth + 1, budget);
            }
        } else if let Ok(m) = e.metadata() {
            total += m.len();
        }
    }
    total
}

fn detect_dir(path: &Path) -> Result<ModelDescriptor, DetectError> {
    if !is_onnx_folder(path) {
        return Err(DetectError::Unsupported(format!(
            "{} is a folder, but not a sherpa-onnx model (needs a .onnx file and tokens.txt). \
             Supported: a Whisper ggml .bin, a .gguf language model, a sherpa-onnx folder, or an \
             http(s) URL.",
            path.display()
        )));
    }
    let abs = absolute(path);
    let name = abs
        .file_name()
        .map_or_else(|| "onnx model".into(), |n| n.to_string_lossy().into_owned());
    let mut budget = SIZE_MAX_ENTRIES;
    Ok(ModelDescriptor {
        role: ModelRole::Stt,
        backend: ModelBackend::SherpaOnnx,
        name,
        source: abs.to_string_lossy().into_owned(),
        size_bytes: Some(dir_size(path, 0, &mut budget)),
        language: None,
        info: Some("sherpa-onnx folder".into()),
        architecture: None,
        context_length: None,
    })
}

// ---- Scanning ----

/// Detect every `.bin`, `.gguf` and sherpa-onnx folder under `dir`, descending at most
/// `max_depth` levels. Entries that fail detection are skipped. Sorted by name.
pub fn scan_folder(dir: &Path, max_depth: usize) -> Vec<ModelDescriptor> {
    let mut out = Vec::new();
    scan_into(dir, max_depth, &mut out);
    out.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.source.cmp(&b.source))
    });
    out
}

fn scan_into(dir: &Path, levels_left: usize, out: &mut Vec<ModelDescriptor>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let path = e.path();
        let Ok(ft) = e.file_type() else { continue };
        if ft.is_dir() {
            if let Ok(d) = detect_dir(&path) {
                out.push(d);
            } else if levels_left > 0 && path.extension().is_none_or(|x| x != "mlmodelc") {
                scan_into(&path, levels_left - 1, out);
            }
        } else if path.is_file() {
            let ext = path
                .extension()
                .map(|x| x.to_string_lossy().to_ascii_lowercase());
            if matches!(ext.as_deref(), Some("bin" | "gguf"))
                && let Ok(d) = detect_file(&path)
            {
                out.push(d);
            }
        }
    }
}

/// Existing directories that commonly hold models from other apps (best effort). The
/// app's own models dir is not included.
pub fn known_model_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(base) = directories::BaseDirs::new() {
        dirs.push(base.data_dir().join("com.pais.handy").join("models"));
    }
    dirs.retain(|d| d.is_dir());
    dirs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn whisper_header(raw: [i32; WHISPER_HPARAMS]) -> Vec<u8> {
        let mut b = WHISPER_MAGIC.to_vec();
        for v in raw {
            b.extend(v.to_le_bytes());
        }
        b.extend([0u8; 64]);
        b
    }

    fn tiny_en() -> Vec<u8> {
        whisper_header([51864, 1500, 384, 6, 4, 448, 384, 6, 4, 80, 1])
    }

    fn turbo_q5() -> Vec<u8> {
        whisper_header([51866, 1500, 1280, 20, 32, 448, 1280, 20, 4, 128, 8])
    }

    fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    fn gguf_bytes() -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        for (k, v) in [
            ("general.architecture", "qwen3"),
            ("general.name", "Qwen3 1.7B"),
        ] {
            b.extend((k.len() as u64).to_le_bytes());
            b.extend(k.as_bytes());
            b.extend(8u32.to_le_bytes());
            b.extend((v.len() as u64).to_le_bytes());
            b.extend(v.as_bytes());
        }
        b
    }

    fn det(p: &Path, role: Option<ModelRole>) -> Result<ModelDescriptor, DetectError> {
        detect(p.to_str().unwrap(), role)
    }

    #[test]
    fn whisper_tiny_en() {
        let d = tempfile::tempdir().unwrap();
        let p = write(d.path(), "ggml-tiny.en.bin", &tiny_en());
        let m = det(&p, None).unwrap();
        assert_eq!(m.role, ModelRole::Stt);
        assert_eq!(m.backend, ModelBackend::WhisperCpp);
        assert_eq!(m.name, "Whisper tiny.en (f16)");
        assert_eq!(m.language.as_deref(), Some("en"));
        assert_eq!(m.size_bytes, Some(4 + 44 + 64));
        assert!(m.info.unwrap().contains("tiny.en · f16"));
    }

    #[test]
    fn whisper_large_v3_turbo_q5() {
        let d = tempfile::tempdir().unwrap();
        let p = write(d.path(), "ggml-large-v3-turbo-q5_0.bin", &turbo_q5());
        let m = det(&p, Some(ModelRole::Stt)).unwrap();
        assert_eq!(m.name, "Whisper large-v3-turbo (q5_0)");
        assert_eq!(m.language.as_deref(), Some("multilingual"));
        assert!(!m.info.as_ref().unwrap().contains("Core ML"));
    }

    #[test]
    fn whisper_size_rules() {
        let h = |layers, text, mels| WhisperHparams {
            n_vocab: 51866,
            n_audio_state: 1280,
            n_audio_layer: layers,
            n_text_layer: text,
            n_mels: mels,
            ftype: 1,
        };
        assert_eq!(whisper_size(&h(32, 4, 128)).unwrap(), "large-v3-turbo");
        assert_eq!(whisper_size(&h(32, 32, 128)).unwrap(), "large-v3");
        assert_eq!(whisper_size(&h(32, 32, 80)).unwrap(), "large");
        assert_eq!(
            whisper_size(&h(32, 2, 128)).unwrap(),
            "large-v3 (2 decoder layers)"
        );
        assert!(whisper_size(&h(7, 4, 80)).is_none());
    }

    #[test]
    fn whisper_large_variants() {
        let d = tempfile::tempdir().unwrap();
        let v3 = write(
            d.path(),
            "a.bin",
            &whisper_header([51866, 1500, 1280, 20, 32, 448, 1280, 20, 32, 128, 1]),
        );
        assert_eq!(det(&v3, None).unwrap().name, "Whisper large-v3 (f16)");
        let v2 = write(
            d.path(),
            "b.bin",
            &whisper_header([51865, 1500, 1280, 20, 32, 448, 1280, 20, 32, 80, 1001]),
        );
        assert_eq!(det(&v2, None).unwrap().name, "Whisper large (f16)");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn coreml_sibling_detected() {
        let d = tempfile::tempdir().unwrap();
        let p = write(d.path(), "ggml-large-v3-turbo-q5_0.bin", &turbo_q5());
        std::fs::create_dir(d.path().join("ggml-large-v3-turbo-encoder.mlmodelc")).unwrap();
        let m = det(&p, None).unwrap();
        assert!(m.info.unwrap().ends_with("Core ML encoder"));
    }

    #[test]
    fn coreml_sibling_names() {
        let n = |s: &str| coreml_sibling_name(Path::new(s)).unwrap();
        assert_eq!(
            n("ggml-large-v3-turbo-q5_0.bin"),
            "ggml-large-v3-turbo-encoder.mlmodelc"
        );
        assert_eq!(n("ggml-base.en.bin"), "ggml-base.en-encoder.mlmodelc");
    }

    #[test]
    fn invalid_whisper_header() {
        let d = tempfile::tempdir().unwrap();
        let bad = write(d.path(), "bad.bin", &whisper_header([0; WHISPER_HPARAMS]));
        assert!(matches!(det(&bad, None), Err(DetectError::Invalid(_))));
        let short = write(d.path(), "short.bin", b"lmgg\x01\x00");
        assert!(det(&short, None).is_err());
    }

    #[test]
    fn gguf_detected_as_llm() {
        let d = tempfile::tempdir().unwrap();
        let p = write(d.path(), "q.gguf", &gguf_bytes());
        let m = det(&p, Some(ModelRole::Llm)).unwrap();
        assert_eq!(m.role, ModelRole::Llm);
        assert_eq!(m.backend, ModelBackend::LlamaServer);
        assert_eq!(m.name, "Qwen3 1.7B");
        assert_eq!(m.architecture.as_deref(), Some("qwen3"));
    }

    #[test]
    fn gguf_in_stt_role_is_mismatch() {
        let d = tempfile::tempdir().unwrap();
        let p = write(d.path(), "q.gguf", &gguf_bytes());
        let e = det(&p, Some(ModelRole::Stt)).unwrap_err();
        assert!(matches!(e, DetectError::RoleMismatch(_)));
        assert!(e.to_string().contains("Rewrite model"));
    }

    #[test]
    fn whisper_in_llm_role_is_mismatch() {
        let d = tempfile::tempdir().unwrap();
        let p = write(d.path(), "w.bin", &tiny_en());
        let e = det(&p, Some(ModelRole::Llm)).unwrap_err();
        assert!(e.to_string().contains("Speech model"));
    }

    #[test]
    fn truncated_gguf_is_invalid() {
        let d = tempfile::tempdir().unwrap();
        let p = write(d.path(), "t.gguf", &gguf_bytes()[..20]);
        assert!(matches!(det(&p, None), Err(DetectError::Invalid(_))));
    }

    #[test]
    fn onnx_folder() {
        let d = tempfile::tempdir().unwrap();
        let sub = d.path().join("sherpa-zip");
        std::fs::create_dir(&sub).unwrap();
        write(&sub, "model.onnx", &[0u8; 100]);
        write(&sub, "tokens.txt", &[0u8; 20]);
        let m = det(&sub, None).unwrap();
        assert_eq!(m.backend, ModelBackend::SherpaOnnx);
        assert_eq!(m.role, ModelRole::Stt);
        assert_eq!(m.size_bytes, Some(120));
        assert_eq!(m.name, "sherpa-zip");
        // A folder without tokens.txt is not a model.
        std::fs::remove_file(sub.join("tokens.txt")).unwrap();
        assert!(matches!(det(&sub, None), Err(DetectError::Unsupported(_))));
    }

    #[test]
    fn unknown_and_missing() {
        let d = tempfile::tempdir().unwrap();
        let p = write(d.path(), "notes.txt", b"hello world, not a model");
        let e = det(&p, None).unwrap_err();
        assert!(matches!(e, DetectError::Unsupported(_)));
        assert!(e.to_string().contains("Supported"));
        let empty = write(d.path(), "empty.bin", b"");
        assert!(det(&empty, None).is_err());
        let e = det(&d.path().join("nope.bin"), None).unwrap_err();
        assert!(matches!(e, DetectError::NotFound(_)));
        assert!(e.to_string().starts_with("No file or folder at"));
    }

    #[test]
    fn url_detection() {
        let m = detect("https://api.example.com:8443/openai", None).unwrap();
        assert_eq!(m.backend, ModelBackend::OpenAi);
        assert_eq!(m.role, ModelRole::Stt);
        assert_eq!(m.source, "https://api.example.com:8443/openai/v1");
        assert_eq!(m.name, "api.example.com:8443");
        assert!(m.size_bytes.is_none());
        let m = detect("http://localhost:8080/v1", Some(ModelRole::Llm)).unwrap();
        assert_eq!(m.role, ModelRole::Llm);
        assert!(detect("http://", None).is_err());
        assert!(detect("https://x.io/v1?k=1", None).is_err());
    }

    #[test]
    fn scan_finds_models_sorted_and_respects_depth() {
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "zeta.bin", &tiny_en());
        write(d.path(), "alpha.gguf", &gguf_bytes());
        write(d.path(), "junk.bin", b"nothing");
        write(d.path(), "readme.txt", b"hi");
        let deep = d.path().join("a/b");
        std::fs::create_dir_all(&deep).unwrap();
        write(&deep, "deep.bin", &turbo_q5());
        let sherpa = d.path().join("sherpa");
        std::fs::create_dir(&sherpa).unwrap();
        write(&sherpa, "m.onnx", b"x");
        write(&sherpa, "tokens.txt", b"x");

        let shallow = scan_folder(d.path(), 1);
        let names: Vec<_> = shallow.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["Qwen3 1.7B", "sherpa", "Whisper tiny.en (f16)"]);
        let deeper = scan_folder(d.path(), 2);
        assert_eq!(deeper.len(), 4);
        assert!(scan_folder(&d.path().join("missing"), 2).is_empty());
    }

    #[test]
    fn known_dirs_exist() {
        assert!(known_model_dirs().iter().all(|d| d.is_dir()));
    }

    #[test]
    fn real_large_v3_turbo_model() {
        let p =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/ggml-large-v3-turbo-q5_0.bin");
        if !p.exists() {
            eprintln!("skipping: {} not found", p.display());
            return;
        }
        let m = det(&p, Some(ModelRole::Stt)).unwrap();
        assert!(m.name.contains("large-v3-turbo"), "{}", m.name);
        assert!(m.name.contains("q5_0"), "{}", m.name);
        assert_eq!(m.language.as_deref(), Some("multilingual"));
    }
}
