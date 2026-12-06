//! The history worker: records dictations, applies retention and serves the history window.
//!
//! All file I/O runs on one thread (`aks-history`) fed by a channel, so recording never
//! slows the paste path. Entry text is private: nothing here logs it.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aks_core::fsutil::{create_private_dir_all, create_private_file};
use aks_core::history::{HistoryEntry, HistoryStore, history_dir};
use aks_core::{PipelineEvent, SAMPLE_RATE, SpeechAudio};
use tauri::{AppHandle, Emitter, Manager};

use crate::app::{AppState, UiMsg, lock};
use crate::{llm, window};

/// Event sent to the history window after any change.
pub const HISTORY_CHANGED: &str = "history-changed";

/// How often the history worker re-applies retention while nothing else happens.
const PRUNE_EVERY: Duration = Duration::from_secs(3600);

/// Work for the history thread.
pub enum HistoryMsg {
    Record(HistoryEntry, Option<SpeechAudio>),
    Prune,
    Delete(String),
    Clear,
}

/// Cheap-to-clone access to the history: a sender for writes and the shared store for reads.
#[derive(Clone)]
pub struct HistoryHandle {
    tx: Sender<HistoryMsg>,
    /// `None` when the OS has no data directory (history is then unavailable).
    store: Option<Arc<Mutex<HistoryStore>>>,
}

impl HistoryHandle {
    /// Open the store (a small file read) and create the channel. Call [`spawn_worker`]
    /// once the app state is managed.
    pub fn new() -> (Self, Receiver<HistoryMsg>) {
        let (tx, rx) = mpsc::channel();
        let store = history_dir().map(|d| Arc::new(Mutex::new(HistoryStore::open(d))));
        if store.is_none() {
            tracing::warn!("no data directory; history is unavailable");
        }
        (Self { tx, store }, rx)
    }

    pub fn send(&self, msg: HistoryMsg) {
        let _ = self.tx.send(msg);
    }

    /// Read access to the store, if there is one.
    pub fn with<T>(&self, f: impl FnOnce(&HistoryStore) -> T) -> Option<T> {
        self.store.as_ref().map(|s| f(&lock(s)))
    }
}

/// Start the `aks-history` thread. Requires `AppState` to be managed.
pub fn spawn_worker(app: &AppHandle, rx: Receiver<HistoryMsg>) {
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("aks-history".into())
        .spawn(move || {
            loop {
                // Wake hourly even when idle so age-based retention keeps applying.
                let msg = match rx.recv_timeout(PRUNE_EVERY) {
                    Ok(m) => m,
                    Err(mpsc::RecvTimeoutError::Timeout) => HistoryMsg::Prune,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                };
                let Some(state) = app.try_state::<AppState>() else {
                    continue;
                };
                if handle_msg(&state, msg) {
                    let _ = app.emit_to(window::HISTORY, HISTORY_CHANGED, ());
                    let _ = state.ui.send(UiMsg::Refresh);
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("cannot start the history thread: {e}");
    }
}

/// Apply one message; returns whether the history changed.
fn handle_msg(state: &AppState, msg: HistoryMsg) -> bool {
    let Some(store) = state.history.store.clone() else {
        return false;
    };
    let cfg = lock(&state.config).history.clone();
    let now = now_ms();
    let result = match msg {
        HistoryMsg::Record(mut entry, speech) => {
            if !cfg.enabled {
                return false;
            }
            // Write the WAV first, outside the store lock; the entry then references it.
            if let Some(speech) = speech.filter(|_| cfg.keep_audio) {
                let dir = lock(&store).audio_dir();
                let name = format!("{}.wav", entry.id);
                let path = dir.join(&name);
                let saved = create_private_dir_all(&dir)
                    .and_then(|()| create_private_file(&path))
                    .map_err(anyhow::Error::from)
                    .and_then(|()| aks_audio::wav::write_wav(&path, &speech.0, SAMPLE_RATE));
                match saved {
                    Ok(()) => entry.audio = Some(name),
                    Err(e) => tracing::warn!("cannot keep audio for history: {e:#}"),
                }
            }
            lock(&store).push(entry, &cfg, now).map(|()| true)
        }
        HistoryMsg::Prune => lock(&store).prune(&cfg, now),
        HistoryMsg::Delete(id) => lock(&store).remove(&id),
        HistoryMsg::Clear => lock(&store).clear().map(|()| true),
    };
    match result {
        Ok(changed) => changed,
        Err(e) => {
            tracing::warn!("history write failed: {e:#}");
            // The in-memory list may still have changed.
            true
        }
    }
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// The history entry (and kept speech) for a pipeline event; `None` for events that are not
/// recorded (only inserted and failed-to-insert dictations are).
pub fn entry_from_event(
    ev: &PipelineEvent,
    now_ms: u64,
) -> Option<(HistoryEntry, Option<SpeechAudio>)> {
    let (entry, speech) = match ev {
        PipelineEvent::Transcript {
            text,
            raw,
            app,
            mode,
            audio_ms,
            rewrite,
            speech,
            ..
        } => (
            HistoryEntry {
                id: HistoryStore::new_id(now_ms),
                at_ms: now_ms,
                raw: raw.clone(),
                text: text.clone(),
                app: app.clone(),
                mode: *mode,
                rewrite: llm::describe(rewrite).0.to_string(),
                inserted: true,
                audio_ms: *audio_ms,
                audio: None,
            },
            speech,
        ),
        PipelineEvent::InsertFailed {
            text,
            raw,
            app,
            mode,
            audio_ms,
            speech,
            ..
        } => (
            HistoryEntry {
                id: HistoryStore::new_id(now_ms),
                at_ms: now_ms,
                raw: raw.clone(),
                text: text.clone(),
                app: app.clone(),
                mode: *mode,
                // The failure event does not say how the text was produced.
                rewrite: "unknown".to_string(),
                inserted: false,
                audio_ms: *audio_ms,
                audio: None,
            },
            speech,
        ),
        _ => return None,
    };
    Some((entry, speech.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aks_core::{InsertFailure, RewriteMode, RewriteResult};

    #[test]
    fn transcript_becomes_inserted_entry() {
        let speech = SpeechAudio(vec![0.1f32; 4].into());
        let ev = PipelineEvent::Transcript {
            text: "Hello.".into(),
            raw: "hello".into(),
            app: Some("com.apple.Notes".into()),
            mode: RewriteMode::Clean,
            audio_ms: 1200,
            stt_ms: 100,
            total_ms: 300,
            rewrite: RewriteResult::Rewritten { llm_ms: 150 },
            speech: Some(speech.clone()),
        };
        let (e, s) = entry_from_event(&ev, 0x1f).unwrap();
        assert_eq!(e.text, "Hello.");
        assert_eq!(e.raw, "hello");
        assert_eq!(e.app.as_deref(), Some("com.apple.Notes"));
        assert_eq!(e.mode, RewriteMode::Clean);
        assert_eq!(e.rewrite, "rewritten");
        assert!(e.inserted && e.audio.is_none());
        assert_eq!((e.at_ms, e.audio_ms), (0x1f, 1200));
        assert!(e.id.starts_with("1f-"));
        assert_eq!(s, Some(speech));
    }

    #[test]
    fn insert_failed_becomes_not_inserted_entry() {
        let ev = PipelineEvent::InsertFailed {
            reason: InsertFailure::SecureInput,
            text: "secret".into(),
            raw: "secret".into(),
            app: None,
            mode: RewriteMode::Raw,
            audio_ms: 500,
            speech: None,
        };
        let (e, s) = entry_from_event(&ev, 7).unwrap();
        assert!(!e.inserted);
        assert_eq!(e.mode, RewriteMode::Raw);
        assert!(s.is_none());
    }

    #[test]
    fn other_events_are_not_recorded() {
        assert!(entry_from_event(&PipelineEvent::NoSpeech, 1).is_none());
        assert!(entry_from_event(&PipelineEvent::TooShort, 1).is_none());
        assert!(entry_from_event(&PipelineEvent::ModelNotReady, 1).is_none());
    }
}
