//! Downloads of the built-in default models, one job per catalog id.
//!
//! Each job runs [`aks_download::download`] on its own thread with an `AtomicBool` cancel
//! flag and reports progress to every window through the `download` event (throttled to at
//! most [`EVENTS_PER_SEC`] per second, plus the final event). A finished download is
//! detected and registered as a `downloaded` entry.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use aks_core::config::models_dir;
use aks_core::{ModelEntry, ModelRole};
use aks_download::catalog::{DEFAULTS, DefaultModel};
use aks_download::{DownloadError, Progress};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};

use crate::app::{AppState, lock};
use crate::models;

/// App event carrying a [`DownloadEvent`], sent to all windows.
pub const DOWNLOAD_EVENT: &str = "download";
/// Most progress events per second per job.
pub const EVENTS_PER_SEC: u32 = 5;

/// Lifecycle of a download job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Running,
    Done,
    Failed,
    Cancelled,
}

/// Payload of the `download` event and the `job` field of a default model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DownloadEvent {
    /// Catalog id.
    pub id: String,
    pub state: JobState,
    /// Bytes on disk so far (including resumed bytes).
    pub downloaded: u64,
    pub total: Option<u64>,
    /// User-facing error for `failed` / `cancelled`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// A default model as the UI lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DefaultView {
    pub id: &'static str,
    pub role: ModelRole,
    pub name: &'static str,
    /// Size in bytes.
    pub size: u64,
    pub file_name: &'static str,
    /// The file is present in the models dir.
    pub installed: bool,
    /// The installed file is registered in the role's registry.
    pub registered: bool,
    /// The current or last job for this id since the app started.
    pub job: Option<DownloadEvent>,
}

/// Limits how often progress is reported.
#[derive(Debug)]
pub struct Throttle {
    gap: Duration,
    last: Option<Instant>,
}

impl Throttle {
    /// At most `per_sec` events per second.
    pub fn per_second(per_sec: u32) -> Self {
        Self {
            gap: Duration::from_secs(1) / per_sec.max(1),
            last: None,
        }
    }

    /// Whether an event may be sent at `now` (and if so, record it).
    pub fn ready(&mut self, now: Instant) -> bool {
        if self
            .last
            .is_some_and(|t| now.saturating_duration_since(t) < self.gap)
        {
            return false;
        }
        self.last = Some(now);
        true
    }
}

/// Final job state and message for a failed download.
pub fn error_state(e: &DownloadError) -> (JobState, String) {
    match e {
        DownloadError::Cancelled => (JobState::Cancelled, e.to_string()),
        _ => (JobState::Failed, e.to_string()),
    }
}

struct Job {
    cancel: Arc<AtomicBool>,
    activate: bool,
    event: DownloadEvent,
}

/// All download jobs (in `AppState`).
#[derive(Default)]
pub struct Downloads {
    jobs: Mutex<HashMap<String, Job>>,
}

impl Downloads {
    /// Snapshot of job `id`.
    pub fn snapshot(&self, id: &str) -> Option<DownloadEvent> {
        lock(&self.jobs).get(id).map(|j| j.event.clone())
    }

    /// Ask job `id` to stop (its `.part` file is kept for resuming). Returns whether a
    /// running job was found.
    pub fn cancel(&self, id: &str) -> bool {
        match lock(&self.jobs).get(id) {
            Some(j) if j.event.state == JobState::Running => {
                j.cancel.store(true, Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    fn update(&self, id: &str, f: impl FnOnce(&mut Job)) -> Option<DownloadEvent> {
        let mut jobs = lock(&self.jobs);
        let job = jobs.get_mut(id)?;
        f(job);
        Some(job.event.clone())
    }
}

/// The default models with install and job state.
pub fn default_views(app: &AppHandle) -> Vec<DefaultView> {
    let dir = models_dir();
    let state = app.try_state::<AppState>();
    let cfg = state.as_ref().map(|s| lock(&s.config).clone());
    DEFAULTS
        .iter()
        .map(|m| DefaultView {
            id: m.id,
            role: m.role,
            name: m.name,
            size: m.size,
            file_name: m.file_name,
            installed: dir.as_ref().is_some_and(|d| d.join(m.file_name).is_file()),
            registered: dir.as_ref().zip(cfg.as_ref()).is_some_and(|(d, c)| {
                let path = d.join(m.file_name);
                path.is_file()
                    && c.models
                        .entries(m.role)
                        .iter()
                        .any(|e| same_file(&e.source, &path))
            }),
            job: state.as_ref().and_then(|s| s.downloads.snapshot(m.id)),
        })
        .collect()
}

/// Whether registry `source` points at `path` (compared resolved when possible).
fn same_file(source: &str, path: &Path) -> bool {
    let a = Path::new(source);
    a == path
        || a.canonicalize()
            .ok()
            .zip(path.canonicalize().ok())
            .is_some_and(|(x, y)| x == y)
}

fn emit(app: &AppHandle, ev: &DownloadEvent) {
    let _ = app.emit(DOWNLOAD_EVENT, ev);
}

/// Start downloading catalog model `id` (no-op if already running; `activate` then still
/// upgrades the job so the model becomes active when done).
pub fn start(app: &AppHandle, id: &str, activate: bool) -> Result<(), String> {
    let model = DefaultModel::find(id).ok_or_else(|| format!("Unknown default model {id:?}"))?;
    let dir = models_dir().ok_or("No app data folder on this system to save models in.")?;
    let state = app
        .try_state::<AppState>()
        .ok_or("the app is not ready yet")?;
    let cancel = Arc::new(AtomicBool::new(false));
    let event = DownloadEvent {
        id: model.id.to_string(),
        state: JobState::Running,
        downloaded: 0,
        total: Some(model.size),
        message: None,
    };
    {
        let mut jobs = lock(&state.downloads.jobs);
        if let Some(j) = jobs.get_mut(model.id)
            && j.event.state == JobState::Running
        {
            j.activate |= activate;
            return Ok(());
        }
        jobs.insert(
            model.id.to_string(),
            Job {
                cancel: Arc::clone(&cancel),
                activate,
                event: event.clone(),
            },
        );
    }
    emit(app, &event);
    tracing::info!(id = model.id, "download started");
    let handle = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-download".into())
        .spawn(move || run_job(&handle, model, &dir, &cancel));
    if let Err(e) = spawned {
        let msg = format!("cannot start the download thread: {e}");
        if let Some(ev) = state.downloads.update(model.id, |j| {
            j.event.state = JobState::Failed;
            j.event.message = Some(msg.clone());
        }) {
            emit(app, &ev);
        }
        return Err(msg);
    }
    Ok(())
}

/// Cancel a running download. Not an error when nothing is running.
pub fn cancel(app: &AppHandle, id: &str) {
    if let Some(state) = app.try_state::<AppState>()
        && state.downloads.cancel(id)
    {
        tracing::info!(%id, "download cancel requested");
    }
}

fn run_job(app: &AppHandle, model: &'static DefaultModel, dir: &Path, cancel: &AtomicBool) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    let spec = model.spec(dir);
    let mut throttle = Throttle::per_second(EVENTS_PER_SEC);
    // `start` just emitted the first (running) event.
    throttle.ready(Instant::now());
    let result = aks_download::download(&spec, cancel, |p: Progress| {
        let ev = state.downloads.update(model.id, |j| {
            j.event.downloaded = p.downloaded;
            j.event.total = p.total.or(j.event.total);
        });
        if let Some(ev) = ev
            && throttle.ready(Instant::now())
        {
            emit(app, &ev);
        }
    });
    let (final_state, message) = match result {
        Ok(path) => match register_download(app, model, &path) {
            Ok(()) => (JobState::Done, None),
            Err(m) => (JobState::Failed, Some(m)),
        },
        Err(e) => {
            let (s, m) = error_state(&e);
            (s, Some(m))
        }
    };
    tracing::info!(id = model.id, state = ?final_state, message = ?message, "download finished");
    if let Some(ev) = state.downloads.update(model.id, |j| {
        j.event.state = final_state;
        j.event.message = message;
        if final_state == JobState::Done {
            j.event.downloaded = j.event.total.unwrap_or(j.event.downloaded);
        }
    }) {
        emit(app, &ev);
    }
}

/// Detect the downloaded file and register it as a `downloaded` entry for its role. The
/// job's `activate` flag is read under the registry lock, so a `start_download(activate)`
/// that arrives while the download finishes is not lost.
fn register_download(app: &AppHandle, model: &DefaultModel, path: &Path) -> Result<(), String> {
    let source = path.display().to_string();
    let desc = aks_stt::detect(&source, Some(model.role)).map_err(|e| e.to_string())?;
    let mut entry = ModelEntry::from_descriptor(&desc);
    entry.downloaded = true;
    let role = model.role;
    let id = models::update_registry(app, models::Force::No, |m| {
        let activate = app.try_state::<AppState>().is_some_and(|st| {
            lock(&st.downloads.jobs)
                .get(model.id)
                .is_some_and(|j| j.activate)
        });
        Ok(models::register(m, role, entry, activate))
    })?;
    tracing::info!(%id, ?role, "downloaded model registered");
    // Re-downloading a model that is already registered and active but failed to load (e.g.
    // its file was missing) must retry the load; the registry itself did not change.
    if role == ModelRole::Stt {
        models::update_registry(app, models::Force::IfNotRunning(&id), |_| Ok(()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttle_allows_five_per_second() {
        let mut t = Throttle::per_second(EVENTS_PER_SEC);
        let t0 = Instant::now();
        assert!(t.ready(t0));
        assert!(!t.ready(t0 + Duration::from_millis(100)));
        assert!(!t.ready(t0 + Duration::from_millis(199)));
        assert!(t.ready(t0 + Duration::from_millis(200)));
        assert!(!t.ready(t0 + Duration::from_millis(300)));
        assert!(t.ready(t0 + Duration::from_millis(400)));
        // 100 progress callbacks over one second yield at most 5 events.
        let mut t = Throttle::per_second(EVENTS_PER_SEC);
        let sent = (0..100)
            .filter(|i| t.ready(t0 + Duration::from_millis(i * 10)))
            .count();
        assert_eq!(sent, 5);
    }

    #[test]
    fn error_mapping() {
        assert_eq!(
            error_state(&DownloadError::Cancelled).0,
            JobState::Cancelled
        );
        let (s, m) = error_state(&DownloadError::Http("503".into()));
        assert_eq!(s, JobState::Failed);
        assert!(m.contains("503"));
        let (s, m) = error_state(&DownloadError::Checksum {
            expected: "a".into(),
            actual: "b".into(),
        });
        assert_eq!(s, JobState::Failed);
        assert!(m.contains("checksum"));
    }

    #[test]
    fn event_shape() {
        let ev = DownloadEvent {
            id: "x".into(),
            state: JobState::Running,
            downloaded: 5,
            total: Some(10),
            message: None,
        };
        let v = serde_json::to_value(&ev).unwrap_or_default();
        assert_eq!(v["state"], "running");
        assert_eq!(v["total"], 10);
        assert!(v.get("message").is_none());
    }

    #[test]
    fn cancel_only_running_jobs() {
        let d = Downloads::default();
        assert!(!d.cancel("x"));
        let flag = Arc::new(AtomicBool::new(false));
        lock(&d.jobs).insert(
            "x".into(),
            Job {
                cancel: Arc::clone(&flag),
                activate: false,
                event: DownloadEvent {
                    id: "x".into(),
                    state: JobState::Running,
                    downloaded: 0,
                    total: None,
                    message: None,
                },
            },
        );
        assert!(d.cancel("x"));
        assert!(flag.load(Ordering::Relaxed));
        let _ = d.update("x", |j| j.event.state = JobState::Cancelled);
        assert!(!d.cancel("x"));
        assert_eq!(d.snapshot("x").map(|e| e.state), Some(JobState::Cancelled));
    }
}
