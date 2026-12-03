//! Build a boxed [`SttEngine`] from a backend-agnostic spec.

use std::path::PathBuf;
use std::time::Duration;

use aks_core::{ModelBackend, ModelEntry, SttEngine};
use anyhow::{Result, anyhow, bail};

use crate::openai::{
    ListFailure, OpenAiConfig, OpenAiSttEngine, host_port, list_models_classified,
    probe_transcriptions,
};
use crate::whisper::{WhisperConfig, WhisperCppEngine};

/// Longest time the load-time model-list probe may take.
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
/// Longest time the load-time transcription probe may take.
const TRANSCRIBE_PROBE_TIMEOUT: Duration = Duration::from_secs(15);
/// Default OpenAI request timeout when the entry sets none.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// What to load. `Debug` never prints the API key.
#[derive(Debug, Clone)]
pub enum SttSpec {
    /// A local ggml model through whisper.cpp.
    Whisper {
        /// Path to the `.bin` file.
        path: PathBuf,
        /// Use the compiled GPU backend if any.
        use_gpu: bool,
    },
    /// An OpenAI-compatible endpoint.
    OpenAi(OpenAiConfig),
}

/// Load an engine.
///
/// Blocking (the OpenAi probe does network I/O and Whisper loads a model): callers in an
/// async context must use `spawn_blocking` or a plain thread.
///
/// For OpenAi the endpoint is probed with `GET /models`. Unreachable, timed-out or
/// key-rejected (401/403) endpoints fail the load. A 404, an unparseable list, or a
/// configured model missing from the list only logs a warning and loads anyway, since many
/// compatible servers do not implement `/models` faithfully. Then a silent clip is posted to
/// `/audio/transcriptions`: 404/405/501 (no speech route), connection errors and 401/403 fail
/// the load; any other answer passes.
pub fn load_engine(spec: SttSpec) -> Result<Box<dyn SttEngine>> {
    match spec {
        SttSpec::Whisper { path, use_gpu } => Ok(Box::new(WhisperCppEngine::load(
            &path,
            WhisperConfig::new(use_gpu),
        )?)),
        SttSpec::OpenAi(config) => {
            let timeout = config.timeout.min(PROBE_TIMEOUT);
            match list_models_classified(&config.base_url, config.api_key.as_deref(), timeout) {
                Ok(models) => {
                    if !models.is_empty() && !models.contains(&config.model) {
                        let shown: Vec<&str> = models.iter().take(10).map(String::as_str).collect();
                        tracing::warn!(
                            "Model {} not offered by {}; available: {}",
                            config.model,
                            host_port(&config.base_url),
                            shown.join(", ")
                        );
                    }
                }
                Err(ListFailure::Soft(e)) => {
                    tracing::warn!("model list probe failed, loading anyway: {e}");
                }
                Err(ListFailure::Hard(e)) => return Err(e),
            }
            // A server that lists models may still lack the speech route (Ollama, LM Studio).
            probe_transcriptions(
                &config.base_url,
                &config.model,
                config.api_key.as_deref(),
                config.timeout.min(TRANSCRIBE_PROBE_TIMEOUT),
            )?;
            Ok(Box::new(OpenAiSttEngine::new(config)?))
        }
    }
}

/// Map a registry entry to a loadable spec.
///
/// For whisper, `entry.source` is used as the file path and must be absolute.
/// A `timeout_secs` of 0 means the default (30 s).
pub fn spec_for_entry(
    entry: &ModelEntry,
    use_gpu: bool,
    api_key: Option<String>,
) -> Result<SttSpec> {
    match entry.backend {
        ModelBackend::WhisperCpp => Ok(SttSpec::Whisper {
            path: PathBuf::from(&entry.source),
            use_gpu,
        }),
        ModelBackend::OpenAi => {
            let model = entry
                .remote_model
                .clone()
                .filter(|m| !m.trim().is_empty())
                .ok_or_else(|| anyhow!("Pick a model for this endpoint"))?;
            Ok(SttSpec::OpenAi(OpenAiConfig {
                base_url: entry.source.clone(),
                model,
                api_key,
                timeout: entry
                    .timeout_secs
                    .filter(|&t| t > 0)
                    .map_or(DEFAULT_TIMEOUT, Duration::from_secs),
            }))
        }
        ModelBackend::SherpaOnnx => {
            bail!("ONNX (sherpa-onnx) models are recognised but not supported yet")
        }
        ModelBackend::LlamaServer => {
            bail!("{} is a language model, not a speech model", entry.name)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{Reply, serve};

    fn entry(backend: ModelBackend) -> ModelEntry {
        ModelEntry {
            id: "m-1".into(),
            backend,
            name: "N".into(),
            source: "http://h:1/v1".into(),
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
    fn spec_mapping() {
        match spec_for_entry(&entry(ModelBackend::WhisperCpp), true, None).unwrap() {
            SttSpec::Whisper { path, use_gpu } => {
                assert_eq!(path, PathBuf::from("http://h:1/v1"));
                assert!(use_gpu);
            }
            s => panic!("{s:?}"),
        }
        let e = spec_for_entry(&entry(ModelBackend::OpenAi), false, None).unwrap_err();
        assert!(e.to_string().contains("Pick a model"));
        let mut oa = entry(ModelBackend::OpenAi);
        oa.remote_model = Some("whisper-1".into());
        oa.timeout_secs = Some(5);
        match spec_for_entry(&oa, false, Some("sekret".into())).unwrap() {
            SttSpec::OpenAi(c) => {
                assert_eq!(c.model, "whisper-1");
                assert_eq!(c.timeout, Duration::from_secs(5));
                assert!(!format!("{c:?}").contains("sekret"));
            }
            s => panic!("{s:?}"),
        }
        oa.timeout_secs = Some(0);
        match spec_for_entry(&oa, false, None).unwrap() {
            SttSpec::OpenAi(c) => assert_eq!(c.timeout, Duration::from_secs(30)),
            s => panic!("{s:?}"),
        }
        oa.timeout_secs = None;
        match spec_for_entry(&oa, false, None).unwrap() {
            SttSpec::OpenAi(c) => assert_eq!(c.timeout, Duration::from_secs(30)),
            s => panic!("{s:?}"),
        }
        let e = spec_for_entry(&entry(ModelBackend::SherpaOnnx), false, None).unwrap_err();
        assert!(e.to_string().contains("not supported yet"));
        let e = spec_for_entry(&entry(ModelBackend::LlamaServer), false, None).unwrap_err();
        assert!(e.to_string().contains("language model, not a speech model"));
    }

    #[test]
    fn load_openai_probe_policy() {
        let cfg = |url: &str, model: &str| OpenAiConfig {
            base_url: url.to_string(),
            model: model.into(),
            api_key: None,
            timeout: Duration::from_secs(5),
        };
        // Model missing from the list: warn and load.
        let (url, _) = serve(|_| Reply::json(200, r#"{"data":[{"id":"a"},{"id":"b"}]}"#));
        let e = load_engine(SttSpec::OpenAi(cfg(&url, "zzz"))).expect("loads anyway");
        assert!(e.name().starts_with("openai:zzz@127.0.0.1:"));
        // Models 404 (transcriptions fine) and invalid body: load.
        let (url, _) = serve(|r| {
            if r.head.starts_with("GET") {
                Reply::json(404, "nope")
            } else {
                Reply::json(200, r#"{"text":""}"#)
            }
        });
        assert!(load_engine(SttSpec::OpenAi(cfg(&url, "a"))).is_ok());
        let (url, _) = serve(|_| Reply::json(200, "<html>"));
        assert!(load_engine(SttSpec::OpenAi(cfg(&url, "a"))).is_ok());
        // 401 fails.
        let (url, _) = serve(|_| Reply::json(401, "{}"));
        let err = load_engine(SttSpec::OpenAi(cfg(&url, "a")))
            .err()
            .expect("fails");
        assert!(err.to_string().contains("rejected the API key"));
        // Unreachable fails.
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            l.local_addr().expect("addr").port()
        };
        let err = load_engine(SttSpec::OpenAi(cfg(
            &format!("http://127.0.0.1:{port}"),
            "a",
        )))
        .err()
        .expect("fails");
        assert!(err.to_string().contains("is the server running?"));
    }

    #[test]
    fn load_openai_transcription_probe() {
        let cfg = |url: &str| OpenAiConfig {
            base_url: url.to_string(),
            model: "a".into(),
            api_key: None,
            timeout: Duration::from_secs(5),
        };
        let models = r#"{"data":[{"id":"a"}]}"#;
        let with_transcribe = move |status: u16| {
            serve(move |r| {
                if r.head.starts_with("GET") {
                    Reply::json(200, models)
                } else {
                    Reply::json(status, "{}")
                }
            })
        };
        for status in [404, 405, 501] {
            let (url, _) = with_transcribe(status);
            let err = load_engine(SttSpec::OpenAi(cfg(&url)))
                .err()
                .expect("fails");
            assert!(
                err.to_string().contains("can't transcribe speech"),
                "{status}: {err}"
            );
        }
        let (url, _) = with_transcribe(401);
        let err = load_engine(SttSpec::OpenAi(cfg(&url)))
            .err()
            .expect("fails");
        assert!(err.to_string().contains("rejected the API key"));
        for status in [200, 400, 422, 500] {
            let (url, seen) = with_transcribe(status);
            assert!(load_engine(SttSpec::OpenAi(cfg(&url))).is_ok(), "{status}");
            let req = seen.lock().expect("lock")[1].clone();
            assert!(req.head.starts_with("POST /v1/audio/transcriptions"));
        }
    }
}
