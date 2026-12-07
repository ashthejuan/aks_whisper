//! The model registry as the app manages it: listing, adding, removing and activating
//! models, persisting the config and triggering hot swaps.
//!
//! Not to be confused with `model.rs`, which loads engines. Pure helpers come first (unit
//! tested); the side-effecting functions below them take the app handle, run blocking work
//! (detection, keychain, file I/O) and must be called off the main thread and outside async
//! tasks.
//!
//! Locking order: `apply_lock` → `config` → `model_gen` (same as settings saves).

use std::path::{Path, PathBuf};

use aks_core::config::models_dir;
use aks_core::{Config, ModelBackend, ModelDescriptor, ModelEntry, ModelRole, ModelsConfig};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};

use crate::app::{AppState, ModelGen, lock};
use crate::settings::{self, DEV_DEFAULT_ID};
use crate::{llm, model, secrets};

/// App event sent (no payload) to all windows whenever the registry changes.
pub const MODELS_CHANGED: &str = "models-changed";

/// One registered model as the UI sees it. Never contains the API key.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EntryView {
    #[serde(flatten)]
    pub entry: ModelEntry,
    /// The file or folder exists (always true for URLs). Computed on listing.
    pub exists: bool,
    /// This is the model the app uses for its role.
    pub active: bool,
    /// The in-memory development default (not registered; cannot be removed).
    pub dev_default: bool,
}

/// Everything the models UI shows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModelsView {
    pub stt: Vec<EntryView>,
    pub llm: Vec<EntryView>,
    /// Id of the speech model in use (`"dev-default"` for the development default).
    pub active_stt: Option<String>,
    pub active_llm: Option<String>,
    /// The app's own models directory (downloads go here).
    pub models_dir: Option<String>,
}

/// A detection result from a folder scan, flagged when already registered.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScanResult {
    #[serde(flatten)]
    pub descriptor: ModelDescriptor,
    pub registered: bool,
}

/// Outcome of removing a model.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RemoveResult {
    /// The model file was deleted from disk.
    pub file_deleted: bool,
    /// Things that did not work (the entry itself was removed).
    pub warnings: Vec<String>,
}

// ---------- pure helpers ----------

/// Whether the entry's file or folder exists (URLs always "exist").
pub fn entry_exists(e: &ModelEntry) -> bool {
    e.backend == ModelBackend::OpenAi || Path::new(&e.source).exists()
}

fn view(entry: &ModelEntry, active: bool, dev_default: bool) -> EntryView {
    EntryView {
        entry: entry.clone(),
        exists: entry_exists(entry),
        active,
        dev_default,
    }
}

/// Build the list view. The dev default is listed (and active) only while no STT entry is.
pub fn list_view(cfg: &Config, dev_model: Option<&Path>, dir: Option<&Path>) -> ModelsView {
    let m = &cfg.models;
    let active_stt = m.active(ModelRole::Stt).map(|e| e.id.clone());
    let active_llm = m.active(ModelRole::Llm).map(|e| e.id.clone());
    let mut stt: Vec<EntryView> = m
        .stt
        .iter()
        .map(|e| view(e, active_stt.as_deref() == Some(e.id.as_str()), false))
        .collect();
    let mut effective_stt = active_stt;
    if effective_stt.is_none()
        && let Some(dev) = dev_model
    {
        stt.push(view(&settings::dev_entry(dev), true, true));
        effective_stt = Some(DEV_DEFAULT_ID.into());
    }
    let llm = m
        .llm
        .iter()
        .map(|e| view(e, active_llm.as_deref() == Some(e.id.as_str()), false))
        .collect();
    ModelsView {
        stt,
        llm,
        active_stt: effective_stt,
        active_llm,
        models_dir: dir.map(|d| d.display().to_string()),
    }
}

/// `path` resolved (`..` and symlinks followed), if it lies strictly inside `dir` (also
/// resolved). `None` when either cannot be resolved or it is outside.
pub fn resolve_inside(path: &Path, dir: &Path) -> Option<PathBuf> {
    let p = path.canonicalize().ok()?;
    let d = dir.canonicalize().ok()?;
    (p != d && p.starts_with(&d)).then_some(p)
}

/// The resolved file to delete for a removed entry: only a downloaded model file that lives
/// inside the app's models dir. Anything else is refused with a user-facing reason. The
/// returned (canonical) path is the one checked, so it is the one to delete.
pub fn deletable_path(entry: &ModelEntry, dir: Option<&Path>) -> Result<PathBuf, String> {
    if !entry.downloaded || entry.backend == ModelBackend::OpenAi {
        return Err("Only downloaded models are deleted from disk; the file was kept.".into());
    }
    let path = PathBuf::from(&entry.source);
    let dir = dir.ok_or("No models folder on this system; the file was kept.")?;
    if path.is_dir() {
        return Err(format!(
            "Model folders aren't deleted; {} was kept.",
            path.display()
        ));
    }
    if !path.is_file() {
        return Err(format!("{} no longer exists.", path.display()));
    }
    let resolved = resolve_inside(&path, dir).ok_or_else(|| {
        format!(
            "{} is outside the app's models folder; the file was kept.",
            path.display()
        )
    })?;
    if !resolved.is_file() {
        return Err(format!(
            "Only model files are deleted; {} was kept.",
            path.display()
        ));
    }
    Ok(resolved)
}

/// Turn a detection result into a new entry, applying the endpoint options.
/// Speech endpoints need a remote model name.
pub fn prepare_entry(
    desc: &ModelDescriptor,
    remote_model: Option<&str>,
    timeout_secs: Option<u64>,
    dir: Option<&Path>,
) -> Result<ModelEntry, String> {
    let mut e = ModelEntry::from_descriptor(desc);
    if desc.backend == ModelBackend::OpenAi {
        let rm = remote_model
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(str::to_string);
        if desc.role == ModelRole::Stt && rm.is_none() {
            return Err(
                "Pick a model for this endpoint (use Test connection to list them).".into(),
            );
        }
        e.remote_model = rm;
        e.timeout_secs = timeout_secs.filter(|&t| t > 0);
    } else {
        e.downloaded = in_models_dir(&desc.source, dir);
    }
    Ok(e)
}

/// Id of an entry already registered for the same source and remote model (what
/// [`ModelsConfig::add`] would update in place).
pub fn existing_id(m: &ModelsConfig, role: ModelRole, e: &ModelEntry) -> Option<String> {
    m.entries(role)
        .iter()
        .find(|x| x.source == e.source && x.remote_model == e.remote_model)
        .map(|x| x.id.clone())
}

/// Add `entry` and make it active when asked or when nothing is active for the role.
pub fn register(
    m: &mut ModelsConfig,
    role: ModelRole,
    entry: ModelEntry,
    activate: bool,
) -> String {
    let id = m.add(role, entry);
    if activate || m.active(role).is_none() {
        // The id was just added, so this cannot fail.
        let _ = m.set_active(role, Some(&id));
    }
    id
}

/// After a failed hot swap, point the active STT selection back at the engine that is still
/// running. Only when the failed entry is still the active one. Returns whether it changed.
pub fn rollback_selection(m: &mut ModelsConfig, failed_id: &str, running_id: &str) -> bool {
    if m.active_stt.as_deref() != Some(failed_id) || failed_id == running_id {
        return false;
    }
    if running_id == DEV_DEFAULT_ID {
        m.active_stt = None;
        return true;
    }
    if m.get(ModelRole::Stt, running_id).is_some() {
        m.active_stt = Some(running_id.to_string());
        return true;
    }
    false
}

/// Entries migrated from older configs lack detection details; re-detect those (files only).
/// A failed attempt stores a "Not recognised" info (see [`failed_info`]), so it is not
/// retried on every launch.
pub fn needs_redetect(e: &ModelEntry) -> bool {
    e.backend != ModelBackend::OpenAi && e.info.is_none()
}

/// The `info` stored when re-detection fails: a short reason.
pub fn failed_info(reason: &str) -> String {
    let short: String = reason
        .lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(80)
        .collect();
    format!("Not recognised: {short}")
}

/// Whether `source` is a file or folder inside the app's models dir (as a download would be).
fn in_models_dir(source: &str, dir: Option<&Path>) -> bool {
    dir.is_some_and(|d| resolve_inside(Path::new(source), d).is_some())
}

/// Copy display details from a fresh detection; never the id, backend, source or flags
/// (so a re-detection cannot trigger a reload).
pub fn apply_detection(e: &mut ModelEntry, d: &ModelDescriptor) {
    if !d.name.is_empty() {
        e.name = d.name.clone();
    }
    e.size_bytes = d.size_bytes.or(e.size_bytes);
    e.language = d.language.clone().or_else(|| e.language.take());
    e.info = d.info.clone().or_else(|| e.info.take());
}

fn entries_mut(m: &mut ModelsConfig, role: ModelRole) -> &mut Vec<ModelEntry> {
    match role {
        ModelRole::Stt => &mut m.stt,
        ModelRole::Llm => &mut m.llm,
    }
}

/// Scan results with the `registered` flag, deduplicated by source.
pub fn mark_registered(m: &ModelsConfig, found: Vec<ModelDescriptor>) -> Vec<ScanResult> {
    let mut seen = std::collections::HashSet::new();
    found
        .into_iter()
        .filter(|d| seen.insert(d.source.clone()))
        .map(|d| {
            let registered = m
                .entries(d.role)
                .iter()
                .any(|e| e.source == d.source && e.remote_model.is_none());
            ScanResult {
                descriptor: d,
                registered,
            }
        })
        .collect()
}

// ---------- side effects ----------

/// Tell every window to refresh its models list.
pub fn emit_changed(app: &AppHandle) {
    let _ = app.emit(MODELS_CHANGED, ());
}

fn state(app: &AppHandle) -> Result<tauri::State<'_, AppState>, String> {
    app.try_state::<AppState>()
        .ok_or_else(|| "the app is not ready yet".to_string())
}

/// Current list view.
pub fn list(app: &AppHandle) -> Result<ModelsView, String> {
    let st = state(app)?;
    let cfg = lock(&st.config).clone();
    let dir = models_dir();
    Ok(list_view(&cfg, st.dev_model.as_deref(), dir.as_deref()))
}

/// When to reload the speech model even though the effective entry did not change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Force<'a> {
    /// Only when it changed.
    No,
    /// When the resulting active STT entry has this id (e.g. its API key was replaced).
    IfActive(&'a str),
    /// When the resulting active STT entry has this id, it is not the running engine and no
    /// load is in flight (re-selecting a model whose load failed retries it).
    IfNotRunning(&'a str),
}

/// Whether `force` applies, given the resulting effective STT entry and the load state.
pub fn force_applies(force: Force<'_>, after: Option<&ModelEntry>, g: &ModelGen) -> bool {
    let is_after = |id: &str| after.is_some_and(|e| e.id == id);
    match force {
        Force::No => false,
        Force::IfActive(id) => is_after(id),
        Force::IfNotRunning(id) => {
            is_after(id) && g.requested == g.handed && g.running.as_ref().is_none_or(|r| r.id != id)
        }
    }
}

/// Whether `force` makes the rewrite engine rebuild: `after` is the resulting active LLM
/// entry, `running` the id of the entry whose engine the pipeline has.
pub fn force_llm_applies(
    force: Force<'_>,
    after: Option<&ModelEntry>,
    running: Option<&str>,
) -> bool {
    let is_after = |id: &str| after.is_some_and(|e| e.id == id);
    match force {
        Force::No => false,
        Force::IfActive(id) => is_after(id),
        Force::IfNotRunning(id) => is_after(id) && running != Some(id),
    }
}

/// Mutate the registry with `f`, save the config, notify windows and hot-swap when the
/// effective speech or rewrite model changed (or `force` applies; evaluated under the same
/// locks). Blocking.
pub fn update_registry<R>(
    app: &AppHandle,
    force: Force<'_>,
    f: impl FnOnce(&mut ModelsConfig) -> Result<R, String>,
) -> Result<R, String> {
    let st = state(app)?;
    let _apply = lock(&st.apply_lock);
    let dev = st.dev_model.as_deref();
    let (out, changed, reload, rebuild_llm) = {
        let mut cfg = lock(&st.config);
        let mut next = cfg.clone();
        let out = f(&mut next.models)?;
        let changed = next != *cfg;
        let after = settings::effective_stt(&next, dev);
        let forced = force_applies(force, after.as_ref(), &lock(&st.model_gen));
        let diff = settings::diff(&cfg, &next, dev);
        let reload = diff.model || forced;
        let running_llm = st.llm.running_id();
        let llm_after = next.models.active(ModelRole::Llm);
        let rebuild_llm = diff.llm || force_llm_applies(force, llm_after, running_llm.as_deref());
        if changed {
            if let Some(path) = &st.config_path {
                next.save(path).map_err(|e| format!("{e:#}"))?;
            }
            *cfg = next.clone();
        }
        let llm_cfg = rebuild_llm.then(|| next.clone());
        (
            out,
            changed,
            reload.then_some((after, next.stt.use_gpu)),
            llm_cfg,
        )
    };
    if changed {
        emit_changed(app);
    }
    if let Some((target, use_gpu)) = reload {
        tracing::info!(target = ?target.as_ref().map(|e| &e.name), "speech model changed; reloading");
        model::load_in_background(app, target, use_gpu);
    }
    if let Some(cfg) = rebuild_llm {
        let target = cfg.models.active(ModelRole::Llm).map(|e| e.name.clone());
        tracing::info!(?target, "rewrite model changed; rebuilding");
        llm::apply(app, &cfg);
    }
    Ok(out)
}

/// What `add_model` received from the UI.
#[derive(Clone)]
pub struct AddRequest {
    pub input: String,
    pub role: ModelRole,
    pub remote_model: Option<String>,
    pub api_key: Option<String>,
    pub timeout_secs: Option<u64>,
    pub activate: bool,
}

/// Detect, store the key, register (and maybe activate) a model. Blocking.
pub fn add(app: &AppHandle, req: AddRequest) -> Result<EntryView, String> {
    let desc = aks_stt::detect(&req.input, Some(req.role)).map_err(|e| e.to_string())?;
    let dir = models_dir();
    let mut entry = prepare_entry(
        &desc,
        req.remote_model.as_deref(),
        req.timeout_secs,
        dir.as_deref(),
    )?;
    let existing = {
        let st = state(app)?;
        let cfg = lock(&st.config);
        existing_id(&cfg.models, req.role, &entry)
    };
    let is_new = existing.is_none();
    if let Some(id) = existing {
        entry.id = id;
    }
    // Stored before registering so the loader finds it; moved below if the id changes.
    let new_key = match secrets::key_action(req.api_key.as_deref()) {
        secrets::KeyAction::Set(key) if entry.backend == ModelBackend::OpenAi => Some(key),
        _ => None,
    };
    // The key being replaced (an existing entry only), to put back if saving fails.
    let old_key = if new_key.is_some() && !is_new {
        secrets::get_api_key(&entry.id).unwrap_or(None)
    } else {
        None
    };
    if let Some(key) = &new_key {
        secrets::set_api_key(&entry.id, key)?;
        entry.has_api_key = true;
    }
    let key_id = entry.id.clone();
    let force = if new_key.is_some() {
        Force::IfActive(&key_id)
    } else {
        Force::No
    };
    let role = req.role;
    let registered = update_registry(app, force, |m| Ok(register(m, role, entry, req.activate)));
    let id = match registered {
        Ok(id) => id,
        Err(e) => {
            if new_key.is_some() {
                let _ = match (&old_key, is_new) {
                    (Some(old), false) => secrets::set_api_key(&key_id, old),
                    (None, false) => Ok(()),
                    (_, true) => secrets::delete_api_key(&key_id),
                };
            }
            return Err(e);
        }
    };
    // Someone registered the same endpoint meanwhile under another id: move the key there.
    if let Some(key) = &new_key
        && id != key_id
    {
        secrets::set_api_key(&id, key)?;
        let _ = secrets::delete_api_key(&key_id);
        update_registry(app, Force::IfActive(&id), |_| Ok(()))?;
    }
    tracing::info!(%id, ?role, "model registered");
    let v = list(app)?;
    let list = match role {
        ModelRole::Stt => v.stt,
        ModelRole::Llm => v.llm,
    };
    list.into_iter()
        .find(|e| e.entry.id == id && !e.dev_default)
        .ok_or_else(|| "the model was removed while it was being added".to_string())
}

/// Update an existing remote (`OpenAi`) entry's `remote_model` and (optionally) `has_api_key`
/// in place. Rejects unknown ids, local entries, empty STT model names, and duplicates on the
/// same server.
pub fn apply_remote_edit(
    m: &mut ModelsConfig,
    role: ModelRole,
    id: &str,
    remote_model: Option<&str>,
    has_api_key: Option<bool>,
) -> Result<(), String> {
    let rm = remote_model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if role == ModelRole::Stt && rm.is_none() {
        return Err(
            "Pick a model for this endpoint (use Fetch list to see available models).".into(),
        );
    }
    let list = entries_mut(m, role);
    let idx = list
        .iter()
        .position(|e| e.id == id)
        .ok_or_else(|| "That model is no longer registered.".to_string())?;
    if list[idx].backend != ModelBackend::OpenAi {
        return Err("Only remote server models can be edited.".into());
    }
    let source = list[idx].source.clone();
    if list
        .iter()
        .enumerate()
        .any(|(i, e)| i != idx && e.source == source && e.remote_model == rm)
    {
        return Err("Another entry already uses that model on this server.".into());
    }
    list[idx].remote_model = rm;
    if let Some(has) = has_api_key {
        list[idx].has_api_key = has;
    }
    Ok(())
}

/// What `update_model` received from the UI.
#[derive(Clone)]
pub struct UpdateRequest {
    pub role: ModelRole,
    pub id: String,
    pub remote_model: Option<String>,
    pub api_key: Option<String>,
    pub clear_api_key: bool,
}

/// Update a registered remote endpoint's model name and/or API key; hot-swaps if active.
/// Blocking.
pub fn update(app: &AppHandle, req: UpdateRequest) -> Result<EntryView, String> {
    if req.id == DEV_DEFAULT_ID {
        return Err("The development default can't be edited.".into());
    }
    // Validate against the current registry before touching the keychain.
    {
        let st = state(app)?;
        let mut preview = lock(&st.config).models.clone();
        apply_remote_edit(
            &mut preview,
            req.role,
            &req.id,
            req.remote_model.as_deref(),
            None,
        )?;
    }
    let new_key = if req.clear_api_key {
        None
    } else {
        match secrets::key_action(req.api_key.as_deref()) {
            secrets::KeyAction::Set(k) => Some(k),
            secrets::KeyAction::Keep => None,
        }
    };
    let key_changed = req.clear_api_key || new_key.is_some();
    let old_key = if key_changed {
        secrets::get_api_key(&req.id).unwrap_or(None)
    } else {
        None
    };
    let has_api_key = if req.clear_api_key {
        secrets::delete_api_key(&req.id)?;
        Some(false)
    } else if let Some(key) = &new_key {
        secrets::set_api_key(&req.id, key)?;
        Some(true)
    } else {
        None
    };

    let force = if key_changed {
        Force::IfActive(&req.id)
    } else {
        Force::No
    };
    let saved = update_registry(app, force, |m| {
        apply_remote_edit(
            m,
            req.role,
            &req.id,
            req.remote_model.as_deref(),
            has_api_key,
        )
    });
    if let Err(e) = saved {
        if key_changed {
            let _ = match &old_key {
                Some(old) => secrets::set_api_key(&req.id, old),
                None => secrets::delete_api_key(&req.id),
            };
        }
        return Err(e);
    }
    tracing::info!(id = %req.id, role = ?req.role, key_changed, "model updated");
    let v = list(app)?;
    let list = match req.role {
        ModelRole::Stt => v.stt,
        ModelRole::Llm => v.llm,
    };
    list.into_iter()
        .find(|e| e.entry.id == req.id && !e.dev_default)
        .ok_or_else(|| "the model was removed while it was being updated".to_string())
}

/// Remove a model; optionally delete its downloaded file. Removing the running speech model
/// is allowed: the app falls back to the dev default or unloads. Blocking.
pub fn remove(
    app: &AppHandle,
    role: ModelRole,
    id: &str,
    delete_file: bool,
) -> Result<RemoveResult, String> {
    if id == DEV_DEFAULT_ID {
        return Err("The development default isn't registered, so it can't be removed.".into());
    }
    let removed = update_registry(app, Force::No, |m| {
        m.remove(role, id)
            .ok_or_else(|| "That model is no longer registered.".to_string())
    })?;
    tracing::info!(%id, ?role, delete_file, "model removed");
    let mut out = RemoveResult::default();
    if (removed.has_api_key || removed.backend == ModelBackend::OpenAi)
        && let Err(e) = secrets::delete_api_key(&removed.id)
    {
        out.warnings.push(e);
    }
    if delete_file {
        let dir = models_dir();
        match deletable_path(&removed, dir.as_deref()) {
            Ok(path) => match std::fs::remove_file(&path) {
                Ok(()) => {
                    tracing::info!(path = %path.display(), "model file deleted");
                    out.file_deleted = true;
                }
                Err(e) => out
                    .warnings
                    .push(format!("Couldn't delete {}: {e}", path.display())),
            },
            Err(reason) => out.warnings.push(reason),
        }
    }
    Ok(out)
}

/// Make `id` the active model for `role` (`None` or `"dev-default"` clears it). Selecting
/// the model that is already selected but not running (its load failed) retries the load.
/// Blocking.
pub fn set_active(app: &AppHandle, role: ModelRole, id: Option<String>) -> Result<(), String> {
    let id = id.filter(|i| i != DEV_DEFAULT_ID);
    let force = match &id {
        Some(id) => Force::IfNotRunning(id),
        None => Force::No,
    };
    update_registry(app, force, |m| {
        m.set_active(role, id.as_deref()).map_err(|e| e.to_string())
    })
}

/// Called by the loader after a failed swap while `running_id` keeps running: point the
/// registry back at it (and save) unless a newer request superseded `generation`.
pub fn rollback_active(app: &AppHandle, failed_id: &str, running_id: &str, generation: u64) {
    let Some(st) = app.try_state::<AppState>() else {
        return;
    };
    let _apply = lock(&st.apply_lock);
    if lock(&st.model_gen).requested != generation {
        return;
    }
    {
        let mut cfg = lock(&st.config);
        let mut next = cfg.clone();
        if !rollback_selection(&mut next.models, failed_id, running_id) {
            return;
        }
        if let Some(path) = &st.config_path
            && let Err(e) = next.save(path)
        {
            tracing::warn!("cannot save the rolled-back model selection: {e:#}");
        }
        *cfg = next;
    }
    tracing::info!(%failed_id, %running_id, "active speech model rolled back");
    emit_changed(app);
}

/// Detect models in `dir`, or in the known folders plus the app's models dir. Blocking.
pub fn scan(app: &AppHandle, dir: Option<String>) -> Result<Vec<ScanResult>, String> {
    const DEPTH: usize = 2;
    let dirs: Vec<PathBuf> = match dir {
        Some(d) => {
            let p = PathBuf::from(d.trim());
            if !p.is_dir() {
                return Err(format!("{} is not a folder", p.display()));
            }
            vec![p]
        }
        None => {
            let mut v = aks_stt::known_model_dirs();
            v.extend(models_dir().filter(|d| d.is_dir()));
            v
        }
    };
    let found: Vec<ModelDescriptor> = dirs
        .iter()
        .flat_map(|d| aks_stt::scan_folder(d, DEPTH))
        .collect();
    let st = state(app)?;
    let cfg = lock(&st.config);
    Ok(mark_registered(&cfg.models, found))
}

/// Re-detect migrated entries (missing info/size) on a background thread and store the
/// details. Never triggers a reload.
pub fn redetect_in_background(app: &AppHandle) {
    let Some(st) = app.try_state::<AppState>() else {
        return;
    };
    let todo: Vec<(ModelRole, String, String)> = {
        let cfg = lock(&st.config);
        [ModelRole::Stt, ModelRole::Llm]
            .into_iter()
            .flat_map(|role| {
                cfg.models
                    .entries(role)
                    .iter()
                    .filter(|e| needs_redetect(e))
                    .map(move |e| (role, e.id.clone(), e.source.clone()))
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    if todo.is_empty() {
        return;
    }
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-redetect".into())
        .spawn(move || {
            let dir = models_dir();
            let found: Vec<(ModelRole, String, Result<ModelDescriptor, String>, bool)> = todo
                .into_iter()
                .map(|(role, id, source)| {
                    let inside = in_models_dir(&source, dir.as_deref());
                    let d = aks_stt::detect(&source, Some(role)).map_err(|e| {
                        tracing::info!(%id, "cannot re-detect model: {e}");
                        e.to_string()
                    });
                    (role, id, d, inside)
                })
                .collect();
            let result = update_registry(&app, Force::No, |m| {
                for (role, id, d, inside) in &found {
                    if let Some(e) = entries_mut(m, *role).iter_mut().find(|e| &e.id == id) {
                        match d {
                            Ok(d) => apply_detection(e, d),
                            Err(reason) => e.info = Some(failed_info(reason)),
                        }
                        e.downloaded |= *inside;
                    }
                }
                Ok(())
            });
            match result {
                Ok(()) => tracing::info!(count = found.len(), "model details re-detected"),
                Err(e) => tracing::warn!("cannot save re-detected model details: {e}"),
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("cannot start re-detection: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(source: &str) -> ModelEntry {
        ModelEntry {
            id: aks_core::new_model_id(),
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

    fn desc(backend: ModelBackend, role: ModelRole, source: &str) -> ModelDescriptor {
        ModelDescriptor {
            role,
            backend,
            name: "Detected".into(),
            source: source.into(),
            size_bytes: Some(42),
            language: Some("en".into()),
            info: Some("base · q5_0".into()),
            architecture: None,
            context_length: None,
        }
    }

    #[test]
    fn list_shows_dev_default_only_without_active_entry() {
        let dev = Path::new("/nonexistent/dev.bin");
        let mut c = Config::default();
        let v = list_view(&c, Some(dev), None);
        assert_eq!(v.stt.len(), 1);
        assert!(v.stt[0].dev_default && v.stt[0].active && !v.stt[0].exists);
        assert_eq!(v.active_stt.as_deref(), Some(DEV_DEFAULT_ID));
        let id = c.models.add(ModelRole::Stt, entry("/nonexistent/a.bin"));
        let v = list_view(&c, Some(dev), None);
        assert_eq!(v.stt.len(), 2, "inactive entry plus the dev default");
        c.models.active_stt = Some(id.clone());
        let v = list_view(&c, Some(dev), Some(Path::new("/m")));
        assert_eq!(v.stt.len(), 1);
        assert!(v.stt[0].active && !v.stt[0].dev_default);
        assert_eq!(v.active_stt, Some(id));
        assert_eq!(v.models_dir.as_deref(), Some("/m"));
        assert!(list_view(&Config::default(), None, None).stt.is_empty());
    }

    #[test]
    fn view_serializes_flat_without_keys() {
        let mut e = entry("http://h/v1");
        e.backend = ModelBackend::OpenAi;
        e.has_api_key = true;
        let v = serde_json::to_value(view(&e, true, false)).unwrap_or_default();
        assert_eq!(v["source"], "http://h/v1");
        assert_eq!(v["backend"], "open_ai");
        assert_eq!(v["exists"], true);
        assert_eq!(v["has_api_key"], true);
        assert!(v.get("api_key").is_none());
    }

    #[test]
    fn delete_guard() {
        let models = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let inside_file = models.path().join("a.bin");
        let outside_file = outside.path().join("b.bin");
        std::fs::write(&inside_file, b"x").unwrap();
        std::fs::write(&outside_file, b"x").unwrap();
        let mut e = entry(&inside_file.display().to_string());
        // Not downloaded: refused.
        assert!(deletable_path(&e, Some(models.path())).is_err());
        e.downloaded = true;
        assert!(deletable_path(&e, Some(models.path())).is_ok());
        assert!(deletable_path(&e, None).is_err());
        // Outside the models dir, also through `..`.
        let mut o = entry(&outside_file.display().to_string());
        o.downloaded = true;
        assert!(deletable_path(&o, Some(models.path())).is_err());
        // Both temp dirs share a parent, so `<models>/../<outside>/b.bin` resolves outside.
        let sneaky = models
            .path()
            .join("..")
            .join(outside.path().file_name().unwrap_or_default())
            .join("b.bin");
        assert!(sneaky.is_file());
        let mut s = entry(&sneaky.display().to_string());
        s.downloaded = true;
        assert!(deletable_path(&s, Some(models.path())).is_err());
        // The dir itself is not "inside".
        assert!(resolve_inside(models.path(), models.path()).is_none());
        // The returned path is the canonical one.
        let ok = deletable_path(&e, Some(models.path())).unwrap();
        assert_eq!(ok, inside_file.canonicalize().unwrap());
        // Folders are never deleted.
        let folder = models.path().join("onnx");
        std::fs::create_dir(&folder).unwrap();
        let mut f = entry(&folder.display().to_string());
        f.downloaded = true;
        assert!(
            deletable_path(&f, Some(models.path()))
                .unwrap_err()
                .contains("folders")
        );
        // Missing file.
        let mut gone = entry(&models.path().join("gone.bin").display().to_string());
        gone.downloaded = true;
        assert!(deletable_path(&gone, Some(models.path())).is_err());
    }

    #[test]
    fn prepare_rules() {
        let url = desc(ModelBackend::OpenAi, ModelRole::Stt, "http://h/v1");
        assert!(prepare_entry(&url, None, None, None).is_err());
        assert!(prepare_entry(&url, Some("  "), None, None).is_err());
        let e = prepare_entry(&url, Some(" whisper-1 "), Some(0), None).unwrap();
        assert_eq!(e.remote_model.as_deref(), Some("whisper-1"));
        assert_eq!(e.timeout_secs, None, "0 means default");
        let e = prepare_entry(&url, Some("w"), Some(9), None).unwrap();
        assert_eq!(e.timeout_secs, Some(9));
        // LLM endpoints may omit the model for now.
        let llm = desc(ModelBackend::OpenAi, ModelRole::Llm, "http://h/v1");
        assert!(prepare_entry(&llm, None, None, None).is_ok());
        // Files: downloaded iff inside the models dir; endpoint options ignored.
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("m.bin");
        std::fs::write(&f, b"x").unwrap();
        let file = desc(
            ModelBackend::WhisperCpp,
            ModelRole::Stt,
            &f.display().to_string(),
        );
        let e = prepare_entry(&file, Some("ignored"), Some(5), Some(dir.path())).unwrap();
        assert!(e.downloaded && e.remote_model.is_none() && e.timeout_secs.is_none());
        let other = tempfile::tempdir().unwrap();
        assert!(
            !prepare_entry(&file, None, None, Some(other.path()))
                .unwrap()
                .downloaded
        );
    }

    #[test]
    fn register_activates_first_or_requested() {
        let mut m = ModelsConfig::default();
        let a = register(&mut m, ModelRole::Stt, entry("/a.bin"), false);
        assert_eq!(
            m.active_stt.as_deref(),
            Some(a.as_str()),
            "first becomes active"
        );
        let b = register(&mut m, ModelRole::Stt, entry("/b.bin"), false);
        assert_eq!(m.active_stt.as_deref(), Some(a.as_str()));
        let c = register(&mut m, ModelRole::Stt, entry("/c.bin"), true);
        assert_eq!(m.active_stt.as_deref(), Some(c.as_str()));
        // Re-adding updates in place and keeps the id.
        assert_eq!(
            existing_id(&m, ModelRole::Stt, &entry("/b.bin")),
            Some(b.clone())
        );
        assert_eq!(register(&mut m, ModelRole::Stt, entry("/b.bin"), false), b);
        assert_eq!(m.stt.len(), 3);
        assert!(existing_id(&m, ModelRole::Llm, &entry("/b.bin")).is_none());
    }

    #[test]
    fn force_rules() {
        let a = entry("/a.bin");
        let mut g = ModelGen::default();
        assert!(!force_applies(Force::No, Some(&a), &g));
        assert!(force_applies(Force::IfActive(&a.id), Some(&a), &g));
        assert!(!force_applies(Force::IfActive("m-x"), Some(&a), &g));
        assert!(!force_applies(Force::IfActive(&a.id), None, &g));
        // Not running, nothing in flight: retry.
        assert!(force_applies(Force::IfNotRunning(&a.id), Some(&a), &g));
        let gen_a = g.request();
        // In flight: no retry.
        assert!(!force_applies(Force::IfNotRunning(&a.id), Some(&a), &g));
        g.hand_over(gen_a, &a.id, "A");
        // Running: no retry.
        assert!(!force_applies(Force::IfNotRunning(&a.id), Some(&a), &g));
    }

    #[test]
    fn llm_force_rules() {
        let a = entry("/a.gguf");
        assert!(!force_llm_applies(Force::No, Some(&a), None));
        assert!(force_llm_applies(
            Force::IfActive(&a.id),
            Some(&a),
            Some(&a.id)
        ));
        assert!(!force_llm_applies(Force::IfActive("m-x"), Some(&a), None));
        assert!(!force_llm_applies(Force::IfActive(&a.id), None, None));
        // Active but no engine for it (its build failed): retry.
        assert!(force_llm_applies(
            Force::IfNotRunning(&a.id),
            Some(&a),
            None
        ));
        assert!(force_llm_applies(
            Force::IfNotRunning(&a.id),
            Some(&a),
            Some("m-old")
        ));
        // Its engine runs: nothing to do.
        assert!(!force_llm_applies(
            Force::IfNotRunning(&a.id),
            Some(&a),
            Some(&a.id)
        ));
    }

    #[test]
    fn rollback_rules() {
        let mut m = ModelsConfig::default();
        let a = register(&mut m, ModelRole::Stt, entry("/a.bin"), true);
        let b = register(&mut m, ModelRole::Stt, entry("/b.bin"), true);
        // b failed, a still runs.
        assert!(rollback_selection(&mut m, &b, &a));
        assert_eq!(m.active_stt.as_deref(), Some(a.as_str()));
        // b is no longer active: nothing to do.
        assert!(!rollback_selection(&mut m, &b, &a));
        // Dev default running: clear the selection.
        m.active_stt = Some(b.clone());
        assert!(rollback_selection(&mut m, &b, DEV_DEFAULT_ID));
        assert!(m.active_stt.is_none());
        // Running entry was removed meanwhile: leave it.
        m.active_stt = Some(b.clone());
        assert!(!rollback_selection(&mut m, &b, "m-gone"));
        assert_eq!(m.active_stt.as_deref(), Some(b.as_str()));
        assert!(!rollback_selection(&mut m, &b, &b));
    }

    #[test]
    fn redetection_updates_details_only() {
        let mut e = entry("/a.bin");
        assert!(needs_redetect(&e));
        e.size_bytes = Some(1);
        assert!(needs_redetect(&e), "keys off info only");
        e.size_bytes = None;
        let mut failed = e.clone();
        failed.info = Some(failed_info("not a model\nsecond line"));
        assert!(!needs_redetect(&failed));
        assert_eq!(failed.info.as_deref(), Some("Not recognised: not a model"));
        let before = e.clone();
        let mut d = desc(ModelBackend::LlamaServer, ModelRole::Llm, "/elsewhere");
        apply_detection(&mut e, &d);
        assert_eq!(e.name, "Detected");
        assert_eq!(e.size_bytes, Some(42));
        assert_eq!(e.info.as_deref(), Some("base · q5_0"));
        assert_eq!(
            (e.id.as_str(), e.backend, e.source.as_str()),
            (before.id.as_str(), before.backend, before.source.as_str())
        );
        assert!(!needs_redetect(&e));
        assert!(!crate::settings::entry_changed(Some(&before), Some(&e)));
        d.info = None;
        d.name = String::new();
        apply_detection(&mut e, &d);
        assert_eq!(e.info.as_deref(), Some("base · q5_0"));
        assert_eq!(e.name, "Detected");
        let mut url = entry("http://h/v1");
        url.backend = ModelBackend::OpenAi;
        assert!(!needs_redetect(&url));
    }

    #[test]
    fn scan_marks_registered_and_dedupes() {
        let mut m = ModelsConfig::default();
        register(&mut m, ModelRole::Stt, entry("/a.bin"), false);
        let found = vec![
            desc(ModelBackend::WhisperCpp, ModelRole::Stt, "/a.bin"),
            desc(ModelBackend::WhisperCpp, ModelRole::Stt, "/a.bin"),
            desc(ModelBackend::LlamaServer, ModelRole::Llm, "/b.gguf"),
        ];
        let r = mark_registered(&m, found);
        assert_eq!(r.len(), 2);
        assert!(r[0].registered && !r[1].registered);
        let v = serde_json::to_value(&r[0]).unwrap_or_default();
        assert_eq!(v["source"], "/a.bin");
        assert_eq!(v["registered"], true);
    }

    #[test]
    fn apply_remote_edit_validates_and_updates() {
        let mut m = ModelsConfig::default();
        let mut e1 = entry("https://openrouter.ai/api/v1");
        e1.backend = ModelBackend::OpenAi;
        e1.remote_model = Some("anthropic/claude-haiku-5.5".into());
        e1.has_api_key = true;
        let id1 = register(&mut m, ModelRole::Llm, e1, true);

        let mut e2 = entry("https://openrouter.ai/api/v1");
        e2.backend = ModelBackend::OpenAi;
        e2.remote_model = Some("openai/gpt-4o-mini".into());
        let _id2 = register(&mut m, ModelRole::Llm, e2, false);

        // Updating model name and keeping key works.
        apply_remote_edit(
            &mut m,
            ModelRole::Llm,
            &id1,
            Some(" anthropic/claude-haiku-4.5 "),
            None,
        )
        .unwrap();
        let got = m.get(ModelRole::Llm, &id1).unwrap();
        assert_eq!(
            got.remote_model.as_deref(),
            Some("anthropic/claude-haiku-4.5")
        );
        assert!(got.has_api_key);

        // Clearing key and setting LLM model to server default (blank) works.
        apply_remote_edit(&mut m, ModelRole::Llm, &id1, Some("   "), Some(false)).unwrap();
        let got = m.get(ModelRole::Llm, &id1).unwrap();
        assert_eq!(got.remote_model, None);
        assert!(!got.has_api_key);

        // Duplicate (same server + same model name) is rejected.
        assert!(
            apply_remote_edit(
                &mut m,
                ModelRole::Llm,
                &id1,
                Some("openai/gpt-4o-mini"),
                None
            )
            .is_err()
        );

        // Local models cannot be edited.
        let local_id = register(&mut m, ModelRole::Llm, entry("/a.gguf"), false);
        assert!(apply_remote_edit(&mut m, ModelRole::Llm, &local_id, Some("x"), None).is_err());

        // STT requires a non-empty remote model name.
        let mut s = entry("https://api.openai.com/v1");
        s.backend = ModelBackend::OpenAi;
        s.remote_model = Some("whisper-1".into());
        let sid = register(&mut m, ModelRole::Stt, s, true);
        assert!(apply_remote_edit(&mut m, ModelRole::Stt, &sid, Some(""), None).is_err());
        apply_remote_edit(
            &mut m,
            ModelRole::Stt,
            &sid,
            Some("gpt-4o-mini-transcribe"),
            Some(true),
        )
        .unwrap();
        let got = m.get(ModelRole::Stt, &sid).unwrap();
        assert_eq!(got.remote_model.as_deref(), Some("gpt-4o-mini-transcribe"));
        assert!(got.has_api_key);
    }
}
