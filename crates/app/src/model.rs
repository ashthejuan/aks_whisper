//! Loading the speech model off the main and pipeline threads.
//!
//! The first Core ML load can take ~16 s, so loads run on their own thread and the result is
//! handed to the pipeline with [`Command::SetEngine`]. A generation counter drops results of
//! loads that were superseded by a newer settings save.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::Instant;

use aks_core::Command;
use aks_stt::{WhisperConfig, WhisperCppEngine};
use tauri::{AppHandle, Manager};

use crate::app::{AppState, UiMsg, lock};
use crate::status::ModelStatus;

/// File name of the default model (Whisper large-v3-turbo, q5_0).
pub const DEFAULT_MODEL_FILE: &str = "ggml-large-v3-turbo-q5_0.bin";

/// Places a dev build looks for the default model when none is configured:
/// `./models/` and, in debug builds, the workspace's `models/`.
pub fn default_model_candidates(cwd: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(cwd) = cwd {
        out.push(cwd.join("models").join(DEFAULT_MODEL_FILE));
    }
    if cfg!(debug_assertions) {
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        out.push(workspace.join("models").join(DEFAULT_MODEL_FILE));
    }
    out
}

/// First existing default model, for dev convenience.
pub fn find_default_model() -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok();
    default_model_candidates(cwd.as_deref())
        .into_iter()
        .find(|p| p.is_file())
        .map(|p| p.canonicalize().unwrap_or(p))
}

/// Load `path` in the background and hand it to the pipeline; `None` unloads the model.
pub fn load_in_background(app: &AppHandle, path: Option<PathBuf>, use_gpu: bool) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    let Some(path) = path else {
        let mut g = lock(&state.model_gen);
        g.requested += 1;
        g.handed = g.requested;
        g.loaded = None;
        state.pipeline.send(Command::UnloadModel);
        drop(g);
        state.set_model(ModelStatus::Missing);
        return;
    };
    let generation = {
        let mut g = lock(&state.model_gen);
        g.requested += 1;
        g.requested
    };
    state.set_model(ModelStatus::Loading {
        path: path.display().to_string(),
    });
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-model-load".into())
        .spawn(move || load_and_hand_over(&app, &path, use_gpu, generation));
    if let Err(e) = spawned {
        state.set_model(ModelStatus::Failed {
            message: format!("cannot start loader thread: {e}"),
        });
    }
}

fn load_and_hand_over(app: &AppHandle, path: &Path, use_gpu: bool, generation: u64) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    tracing::info!(path = %path.display(), use_gpu, "loading model");
    let started = Instant::now();
    let result = if path.is_file() {
        catch_unwind(AssertUnwindSafe(|| {
            WhisperCppEngine::load(path, WhisperConfig::new(use_gpu))
        }))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("model loader panicked")))
    } else {
        Err(anyhow::anyhow!("file not found: {}", path.display()))
    };
    let load_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    // Hold the generation lock while handing over so a newer load cannot interleave.
    let mut current = lock(&state.model_gen);
    if current.requested != generation {
        tracing::info!(path = %path.display(), "discarding superseded model load");
        return;
    }
    match result {
        Ok(engine) => {
            tracing::info!(path = %path.display(), load_ms, "model loaded");
            // The pipeline emits ModelLoaded, which marks the model Ready (only while no
            // newer load is in flight, see `ModelGen`).
            current.handed = generation;
            state
                .pipeline
                .send(Command::SetEngine(Box::new(engine), load_ms));
        }
        Err(e) => {
            tracing::error!("model load failed: {e:#}");
            // Nothing is in flight any more.
            current.handed = generation;
            let previous = current.loaded.clone();
            drop(current);
            match previous {
                // The pipeline keeps the old engine: say so instead of showing an error.
                Some((name, load_ms)) => {
                    let file = path.file_name().map_or_else(
                        || path.display().to_string(),
                        |n| n.to_string_lossy().into_owned(),
                    );
                    state.set_model(ModelStatus::Ready {
                        name: name.clone(),
                        load_ms,
                    });
                    let _ = state
                        .ui
                        .send(UiMsg::Notice(failed_notice(&file, &e, &name)));
                }
                None => state.set_model(ModelStatus::Failed {
                    message: format!("{e:#}"),
                }),
            }
        }
    }
}

/// Notice shown when a new model fails to load but the previous one keeps working.
fn failed_notice(file: &str, err: &anyhow::Error, still_using: &str) -> String {
    format!("Couldn't load {file}: {err:#}; still using {still_using}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_load_notice_names_both_models() {
        let e = anyhow::anyhow!("bad magic");
        assert_eq!(
            failed_notice("new.bin", &e, "whisper.cpp:old.bin"),
            "Couldn't load new.bin: bad magic; still using whisper.cpp:old.bin"
        );
    }

    #[test]
    fn candidates_start_with_cwd() {
        let c = default_model_candidates(Some(Path::new("/tmp/x")));
        assert_eq!(
            c.first().map(PathBuf::as_path),
            Some(Path::new("/tmp/x/models/ggml-large-v3-turbo-q5_0.bin"))
        );
        assert_eq!(c.len(), if cfg!(debug_assertions) { 2 } else { 1 });
        assert!(default_model_candidates(None).len() <= 1);
    }
}
