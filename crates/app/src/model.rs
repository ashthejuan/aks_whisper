//! Loading the speech model off the main and pipeline threads (hot swap).
//!
//! The first Core ML load can take ~16 s and a remote endpoint is probed over the network, so
//! loads run on their own thread and the result is handed to the pipeline with
//! [`Command::SetEngine`]. A generation counter drops results of loads that were superseded
//! by a newer request. A failed load keeps the previous engine and rolls the registry's
//! active selection back to it.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::Instant;

use aks_core::{Command, ModelEntry, ModelRole, SttEngine};
use aks_stt::{SttSpec, load_engine, spec_for_entry};
use tauri::{AppHandle, Manager};

use crate::app::{AppState, Running, UiMsg, lock};
use crate::settings::DEV_DEFAULT_ID;
use crate::status::ModelStatus;
use crate::{models, secrets};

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

/// Load `target` (the effective active STT entry) in the background and hand it to the
/// pipeline; `None` unloads the model. Only spawns a thread: safe on any thread.
pub fn load_in_background(app: &AppHandle, target: Option<ModelEntry>, use_gpu: bool) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    let Some(entry) = target else {
        let mut g = lock(&state.model_gen);
        g.unload();
        state.pipeline.send(Command::UnloadModel);
        drop(g);
        state.set_model(ModelStatus::Missing);
        return;
    };
    let generation = lock(&state.model_gen).request();
    state.set_model(ModelStatus::Loading {
        name: entry.name.clone(),
    });
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-model-load".into())
        .spawn(move || load_and_hand_over(&app, &entry, use_gpu, generation));
    if let Err(e) = spawned {
        state.set_model(ModelStatus::Failed {
            message: format!("cannot start loader thread: {e}"),
        });
    }
}

/// Build the engine for `entry`: fetch the API key (if any), map to a spec, load. Blocking.
fn build_engine(entry: &ModelEntry, use_gpu: bool) -> anyhow::Result<Box<dyn SttEngine>> {
    let api_key = if entry.has_api_key {
        let key = secrets::get_api_key(&entry.id).map_err(|e| anyhow::anyhow!(e))?;
        if key.is_none() {
            tracing::warn!(id = %entry.id, "API key flagged but not in the keychain; sending none");
        }
        key
    } else {
        None
    };
    let spec = spec_for_entry(entry, use_gpu, api_key)?;
    if let SttSpec::Whisper { path, .. } = &spec
        && !path.is_file()
    {
        anyhow::bail!("file not found: {}", path.display());
    }
    catch_unwind(AssertUnwindSafe(|| load_engine(spec)))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("model loader panicked")))
}

fn load_and_hand_over(app: &AppHandle, entry: &ModelEntry, use_gpu: bool, generation: u64) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    tracing::info!(id = %entry.id, name = %entry.name, backend = ?entry.backend, use_gpu, "loading model");
    let started = Instant::now();
    let result = build_engine(entry, use_gpu);
    let load_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    // Hold the generation lock while handing over so a newer load cannot interleave.
    let mut current = lock(&state.model_gen);
    if current.requested != generation {
        tracing::info!(name = %entry.name, "discarding superseded model load");
        return;
    }
    match result {
        Ok(engine) => {
            tracing::info!(name = %entry.name, load_ms, "model loaded");
            // The pipeline emits ModelLoaded, which marks the model Ready (only while no
            // newer load is in flight, see `ModelGen`).
            current.hand_over(generation, &entry.id, &entry.name);
            state.pipeline.send(Command::SetEngine(engine, load_ms));
        }
        Err(e) => {
            tracing::error!(name = %entry.name, "model load failed: {e:#}");
            // Nothing is in flight any more.
            current.handed = generation;
            let previous = current.running.clone();
            let previous_ms = current.load_ms;
            drop(current);
            on_load_failed(app, &state, entry, &e, previous, previous_ms, generation);
        }
    }
}

/// After a failed load: keep the previous engine (notice + registry rollback) if it is
/// still registered; otherwise (it was removed) unload it and show the failure.
fn on_load_failed(
    app: &AppHandle,
    state: &AppState,
    entry: &ModelEntry,
    err: &anyhow::Error,
    previous: Option<Running>,
    previous_ms: Option<u64>,
    generation: u64,
) {
    let failed = ModelStatus::Failed {
        message: format!("{err:#}"),
    };
    let Some(prev) = previous else {
        state.set_model(failed);
        return;
    };
    let still_registered = prev.id == DEV_DEFAULT_ID
        || lock(&state.config)
            .models
            .get(ModelRole::Stt, &prev.id)
            .is_some();
    if !still_registered {
        // E.g. the running model was removed and its fallback failed: do not keep running
        // an engine the registry no longer has.
        let mut g = lock(&state.model_gen);
        if g.requested != generation {
            return;
        }
        g.running = None;
        g.load_ms = None;
        state.pipeline.send(Command::UnloadModel);
        drop(g);
        tracing::info!(removed = %prev.name, "unloading a removed model after a failed load");
        state.set_model(failed);
        return;
    }
    // The pipeline keeps the old engine: say so instead of showing an error, and point the
    // registry back at the model that is still running.
    state.set_model(ModelStatus::Ready {
        name: prev.name.clone(),
        load_ms: previous_ms.unwrap_or(0),
    });
    let _ = state
        .ui
        .send(UiMsg::Notice(failed_notice(&entry.name, err, &prev.name)));
    models::rollback_active(app, &entry.id, &prev.id, generation);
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
