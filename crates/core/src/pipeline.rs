//! Pipeline state machine: audio -> VAD -> STT -> cleanup -> insertion, on one worker thread.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use serde::Serialize;

use crate::cleanup::{PrepassOptions, apply_replacements, clean_transcript, prepass};
use crate::config::AppStylesConfig;
use crate::{
    AbortFlag, AudioSource, Fallback, InsertFailure, LlmEngine, RewriteCtx, RewriteMode,
    SAMPLE_RATE, SttEngine, SttOpts, TextSink, Vad,
};

/// Pipeline state as shown to the UI. `Cancelled` and `Error` are transient: they are
/// emitted and immediately followed by `Idle`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "state", content = "message", rename_all = "snake_case")]
pub enum PipelineState {
    Idle,
    Recording,
    Transcribing,
    /// The LLM is rewriting; only entered when a rewrite is attempted.
    Rewriting,
    Inserting,
    Cancelled,
    Error(String),
}

/// Reports the frontmost app (bundle id / exe name) when a recording starts.
pub type AppProbe = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// 16 kHz mono speech kept for history. `Debug` prints only the length, never samples.
#[derive(Clone, PartialEq)]
pub struct SpeechAudio(pub Arc<[f32]>);

impl std::fmt::Debug for SpeechAudio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpeechAudio({} samples)", self.0.len())
    }
}

/// Loads an STT engine on the worker thread.
pub type EngineLoader = Box<dyn FnOnce() -> Result<Box<dyn SttEngine>> + Send>;

/// Commands accepted by the worker.
pub enum Command {
    /// Begin recording (ignored unless idle).
    Start,
    /// Stop recording and process it (ignored unless recording).
    Stop,
    /// Start when idle, stop when recording.
    Toggle,
    /// Discard the current recording / transcription. A no-op when idle, so it is safe to send
    /// without checking the (possibly stale) state first.
    Cancel,
    /// Load (or replace) the STT engine on the worker thread; it stays warm afterwards.
    /// This blocks the worker for the duration of the load (deferred while recording); prefer
    /// [`Command::SetEngine`] for slow loads.
    LoadModel(EngineLoader),
    /// Hand over an already-loaded engine and the milliseconds the load took. Emits
    /// `ModelLoaded`. Deferred while recording.
    SetEngine(Box<dyn SttEngine>, u64),
    /// Drop the loaded engine. Deferred while recording, in order with engine swaps.
    UnloadModel,
    /// Swap the audio source (e.g. after a device change). Deferred while recording.
    ReplaceAudio(Box<dyn AudioSource>),
    /// Swap the text sink. Deferred while recording.
    ReplaceSink(Box<dyn TextSink>),
    /// Swap the voice-activity detector. Deferred while recording.
    ReplaceVad(Box<dyn Vad>),
    /// Replace (or remove) the LLM engine. Applied immediately, even while recording.
    SetLlm(Option<Arc<dyn LlmEngine>>),
    /// Update runtime options.
    SetOptions(PipelineOptions),
    /// Set (or remove) the frontmost-app probe. Applied immediately.
    SetAppProbe(Option<AppProbe>),
    /// Transcribe `pcm` (16 kHz mono) with the loaded engine, clean it up and reply. Never
    /// inserts, emits no events and does not change the state. Answers `Err("busy")` unless
    /// idle and `Err("no speech model loaded")` without an engine; it is not deferred.
    Retranscribe {
        pcm: Arc<[f32]>,
        reply: Sender<Result<String, String>>,
    },
    /// Stop the worker thread.
    Shutdown,
}

/// Runtime options.
#[derive(Debug, Clone)]
pub struct PipelineOptions {
    /// STT options; the `abort` field is overwritten by the pipeline.
    pub stt: SttOpts,
    /// Recordings shorter than this are discarded as accidental taps.
    pub min_duration: Duration,
    /// Recordings are stopped automatically after this long.
    pub max_duration: Duration,
    /// Append a space after the inserted text.
    pub trailing_space: bool,
    /// Deterministic pre-pass applied after `clean_transcript`.
    pub prepass: PrepassOptions,
    /// Raw skips the LLM; the others are passed to it.
    pub rewrite_mode: RewriteMode,
    /// Time allowed for one LLM rewrite.
    pub rewrite_budget: Duration,
    /// Per-app mode rules; they override `rewrite_mode` for the app focused at hotkey-down.
    pub apps: AppStylesConfig,
    /// Attach the recorded speech to the `Transcript` / `InsertFailed` events (for history).
    pub keep_audio: bool,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            stt: SttOpts::default(),
            min_duration: Duration::from_millis(250),
            max_duration: Duration::from_secs(300),
            trailing_space: false,
            prepass: PrepassOptions::default(),
            rewrite_mode: RewriteMode::Clean,
            rewrite_budget: Duration::from_secs(2),
            apps: AppStylesConfig {
                enabled: false,
                rules: Vec::new(),
            },
            keep_audio: false,
        }
    }
}

/// What the LLM rewrite step did for a transcript.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RewriteResult {
    /// Mode is Raw: no rewrite attempted.
    Off,
    /// A rewrite was wanted but no LLM engine is set.
    NoModel,
    /// The LLM output was inserted.
    Rewritten { llm_ms: u64 },
    /// The LLM failed; the pre-passed text was inserted.
    Fallback { llm_ms: u64, reason: Fallback },
}

/// Events reported through the `on_event` callback.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PipelineEvent {
    State(PipelineState),
    /// A recording began. Emitted just before `State(Recording)`; carries the frontmost app
    /// captured at hotkey-down and the mode resolved for it.
    Started {
        app: Option<String>,
        mode: RewriteMode,
    },
    Transcript {
        text: String,
        /// The cleaned STT output, before the pre-pass and the rewrite.
        raw: String,
        app: Option<String>,
        /// The mode used (global mode, or a per-app override).
        mode: RewriteMode,
        audio_ms: u64,
        stt_ms: u64,
        total_ms: u64,
        rewrite: RewriteResult,
        #[serde(skip)]
        speech: Option<SpeechAudio>,
    },
    NoSpeech,
    TooShort,
    ModelLoaded {
        name: String,
        load_ms: u64,
    },
    ModelError {
        message: String,
    },
    /// A recording was refused because no speech model is loaded (yet). Nothing is recorded.
    ModelNotReady,
    /// The transcript could not be inserted; `text` is kept so the UI can offer it. The state
    /// then returns to `Idle` (no `Error` state is emitted for this).
    InsertFailed {
        reason: InsertFailure,
        text: String,
        raw: String,
        app: Option<String>,
        mode: RewriteMode,
        audio_ms: u64,
        #[serde(skip)]
        speech: Option<SpeechAudio>,
    },
}

type EventFn = Arc<dyn Fn(PipelineEvent) + Send + Sync>;

struct Stamped {
    cmd: Command,
    at: Instant,
}

/// Entry point; see [`Pipeline::spawn`].
pub struct Pipeline;

impl Pipeline {
    /// Start the worker thread and return a handle to drive it.
    pub fn spawn(
        audio: Box<dyn AudioSource>,
        vad: Box<dyn Vad>,
        sink: Box<dyn TextSink>,
        opts: PipelineOptions,
        on_event: impl Fn(PipelineEvent) + Send + Sync + 'static,
    ) -> PipelineHandle {
        let (tx, rx) = mpsc::channel();
        let state = Arc::new(Mutex::new(PipelineState::Idle));
        let abort = AbortFlag::new();
        let worker = Worker {
            engine: None,
            llm: None,
            audio,
            vad,
            sink,
            opts,
            abort: abort.clone(),
            state: Arc::clone(&state),
            on_event: Arc::new(on_event),
            busy_until: Instant::now(),
            deferred: Vec::new(),
            recording_since: None,
            probe: None,
            session: Session::default(),
        };
        let join = std::thread::Builder::new()
            .name("aks-pipeline".into())
            .spawn(move || worker.run(&rx))
            .ok();
        PipelineHandle {
            tx,
            state,
            abort,
            join: Arc::new(Mutex::new(join)),
        }
    }
}

/// Cloneable handle to a running pipeline.
#[derive(Clone)]
pub struct PipelineHandle {
    tx: Sender<Stamped>,
    state: Arc<Mutex<PipelineState>>,
    abort: AbortFlag,
    join: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl PipelineHandle {
    /// Send a command, stamped with the current time.
    pub fn send(&self, cmd: Command) {
        let _ = self.tx.send(Stamped {
            cmd,
            at: Instant::now(),
        });
    }

    /// Start recording.
    pub fn start(&self) {
        self.send(Command::Start);
    }

    /// Stop recording and transcribe.
    pub fn stop(&self) {
        self.send(Command::Stop);
    }

    /// Toggle recording.
    pub fn toggle(&self) {
        self.send(Command::Toggle);
    }

    /// Cancel immediately: aborts a running transcription and discards a recording. A no-op
    /// when idle.
    pub fn cancel(&self) {
        self.abort.abort();
        self.send(Command::Cancel);
    }

    /// Latest state snapshot.
    pub fn state(&self) -> PipelineState {
        lock(&self.state).clone()
    }

    /// Stop the worker and wait for it to exit.
    pub fn shutdown(self) {
        self.abort.abort();
        self.send(Command::Shutdown);
        let join = lock(&self.join).take();
        if let Some(j) = join {
            let _ = j.join();
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct Worker {
    engine: Option<Box<dyn SttEngine>>,
    llm: Option<Arc<dyn LlmEngine>>,
    audio: Box<dyn AudioSource>,
    vad: Box<dyn Vad>,
    sink: Box<dyn TextSink>,
    opts: PipelineOptions,
    abort: AbortFlag,
    state: Arc<Mutex<PipelineState>>,
    on_event: EventFn,
    /// User commands stamped before this were sent while we were busy and are dropped.
    busy_until: Instant,
    recording_since: Option<Instant>,
    /// Engine/audio/sink swaps received while recording; applied on return to idle.
    deferred: Vec<Command>,
    probe: Option<AppProbe>,
    /// App and mode captured when the current recording started.
    session: Session,
}

/// Per-recording context fixed at hotkey-down.
#[derive(Default)]
struct Session {
    app: Option<String>,
    mode: RewriteMode,
}

/// What a finished stop-handling produced.
enum Outcome {
    Inserted,
    InsertFailed,
    NoSpeech,
    Cancelled,
}

impl Worker {
    fn run(mut self, rx: &Receiver<Stamped>) {
        loop {
            let msg = match self.recording_since {
                Some(since) => {
                    let left = self.opts.max_duration.saturating_sub(since.elapsed());
                    match rx.recv_timeout(left) {
                        Ok(m) => Some(m),
                        Err(RecvTimeoutError::Timeout) => None,
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }
                None => match rx.recv() {
                    Ok(m) => Some(m),
                    Err(_) => break,
                },
            };
            let keep_going = catch_unwind(AssertUnwindSafe(|| match msg {
                Some(Stamped { cmd, at }) => self.handle(cmd, at),
                None => {
                    self.on_stop();
                    true
                }
            }));
            match keep_going {
                Ok(true) => {}
                Ok(false) => break,
                Err(_) => self.recover_from_panic(),
            }
        }
        if self.recording_since.take().is_some() {
            let _ = catch_unwind(AssertUnwindSafe(|| self.audio.abort()));
        }
        *lock(&self.state) = PipelineState::Idle;
        self.emit(PipelineEvent::State(PipelineState::Idle));
    }

    /// A component panicked: release the mic and force the state back to Idle.
    fn recover_from_panic(&mut self) {
        self.recording_since = None;
        let _ = catch_unwind(AssertUnwindSafe(|| self.audio.abort()));
        // Swaps deferred during the failed recording must not be lost. Apply them one by
        // one so a panicking swap only drops itself.
        for cmd in std::mem::take(&mut self.deferred) {
            let _ = catch_unwind(AssertUnwindSafe(|| self.apply_swap(cmd)));
        }
        self.busy_until = Instant::now();
        self.set_state(PipelineState::Idle);
    }

    /// Returns false on shutdown.
    fn handle(&mut self, cmd: Command, at: Instant) -> bool {
        match cmd {
            Command::Start | Command::Stop | Command::Toggle if at < self.busy_until => {}
            Command::Start => self.on_start(),
            Command::Stop => self.on_stop(),
            Command::Toggle => {
                if self.recording_since.is_some() {
                    self.on_stop();
                } else {
                    self.on_start();
                }
            }
            Command::Cancel => self.on_cancel(),
            Command::SetOptions(o) => self.opts = o,
            Command::SetLlm(l) => self.llm = l,
            Command::SetAppProbe(p) => self.probe = p,
            Command::Retranscribe { pcm, reply } => {
                let busy = *lock(&self.state) != PipelineState::Idle;
                let res = self.retranscribe(&pcm);
                if !busy {
                    // STT ran on this thread: hotkey presses queued meanwhile are stale,
                    // like those sent during a dictation (they would start a late recording).
                    self.busy_until = Instant::now();
                }
                let _ = reply.send(res);
            }
            Command::Shutdown => return false,
            swap => {
                if self.recording_since.is_some() {
                    self.deferred.push(swap);
                } else {
                    self.apply_swap(swap);
                }
            }
        }
        true
    }

    /// Apply a LoadModel / SetEngine / UnloadModel / ReplaceAudio / ReplaceSink / ReplaceVad
    /// command.
    fn apply_swap(&mut self, cmd: Command) {
        match cmd {
            Command::LoadModel(loader) => self.load_model(loader),
            Command::SetEngine(e, load_ms) => self.set_engine(e, load_ms),
            Command::UnloadModel => self.engine = None,
            Command::ReplaceAudio(a) => self.audio = a,
            Command::ReplaceSink(s) => self.sink = s,
            Command::ReplaceVad(v) => self.vad = v,
            _ => {}
        }
    }

    fn apply_deferred(&mut self) {
        for cmd in std::mem::take(&mut self.deferred) {
            self.apply_swap(cmd);
        }
    }

    /// Deliver an event; a panicking listener must not affect the pipeline.
    fn emit(&self, ev: PipelineEvent) {
        let _ = catch_unwind(AssertUnwindSafe(|| (self.on_event)(ev)));
    }

    fn set_state(&self, s: PipelineState) {
        *lock(&self.state) = s.clone();
        self.emit(PipelineEvent::State(s));
    }

    /// Return to idle. Stamps `busy_until` first so commands sent during the work are stale.
    fn finish(&mut self) {
        self.apply_deferred();
        self.busy_until = Instant::now();
        self.set_state(PipelineState::Idle);
    }

    fn fail(&mut self, msg: String) {
        self.set_state(PipelineState::Error(msg));
        self.finish();
    }

    fn load_model(&mut self, loader: EngineLoader) {
        let t = Instant::now();
        match loader() {
            Ok(engine) => self.set_engine(engine, millis(t.elapsed())),
            Err(e) => {
                self.busy_until = Instant::now();
                self.emit(PipelineEvent::ModelError {
                    message: format!("{e:#}"),
                });
            }
        }
    }

    fn set_engine(&mut self, engine: Box<dyn SttEngine>, load_ms: u64) {
        let name = engine.name().to_string();
        self.engine = Some(engine);
        // Before emitting, so a press made after seeing the event is not treated as stale.
        self.busy_until = Instant::now();
        self.emit(PipelineEvent::ModelLoaded { name, load_ms });
    }

    fn on_start(&mut self) {
        if self.recording_since.is_some() || *lock(&self.state) != PipelineState::Idle {
            return;
        }
        // Recording without a model would only fail after the user finished speaking.
        if self.engine.is_none() {
            self.busy_until = Instant::now();
            self.emit(PipelineEvent::ModelNotReady);
            return;
        }
        self.abort.reset();
        // Before the mic opens or any state/overlay change, so nothing of ours can be the answer.
        let app = self.probe_app();
        let mode = self
            .opts
            .apps
            .resolve(app.as_deref(), self.opts.rewrite_mode);
        self.session = Session { app, mode };
        match self.audio.start() {
            Ok(()) => {
                self.recording_since = Some(Instant::now());
                self.emit(PipelineEvent::Started {
                    app: self.session.app.clone(),
                    mode,
                });
                self.set_state(PipelineState::Recording);
                if mode != RewriteMode::Raw
                    && let Some(llm) = &self.llm
                {
                    let _ = catch_unwind(AssertUnwindSafe(|| llm.prewarm()));
                }
            }
            Err(e) => self.fail(format!("cannot start recording: {e:#}")),
        }
    }

    /// Ask the probe for the frontmost app; a panicking probe means "unknown".
    fn probe_app(&self) -> Option<String> {
        let probe = self.probe.as_ref()?;
        let t = Instant::now();
        let app = catch_unwind(AssertUnwindSafe(|| probe())).unwrap_or(None);
        // It runs before the mic opens; a slow probe delays the recording start.
        if t.elapsed() > Duration::from_millis(50) {
            tracing::warn!(ms = millis(t.elapsed()), "frontmost-app probe was slow");
        }
        app
    }

    fn retranscribe(&self, pcm: &[f32]) -> Result<String, String> {
        if *lock(&self.state) != PipelineState::Idle || self.recording_since.is_some() {
            return Err("busy".into());
        }
        let engine = self.engine.as_ref().ok_or("no speech model loaded")?;
        let opts = SttOpts {
            abort: None,
            ..self.opts.stt.clone()
        };
        let raw = engine
            .transcribe(pcm, &opts)
            .map_err(|e| format!("{e:#}"))?;
        let cleaned = clean_transcript(&raw).ok_or("no speech detected")?;
        Ok(prepass(&cleaned, &self.opts.prepass))
    }

    fn on_cancel(&mut self) {
        if self.recording_since.take().is_some() {
            self.audio.abort();
            self.set_state(PipelineState::Cancelled);
            self.finish();
        }
    }

    fn on_stop(&mut self) {
        let Some(since) = self.recording_since.take() else {
            return;
        };
        if since.elapsed() < self.opts.min_duration {
            self.audio.abort();
            self.emit(PipelineEvent::TooShort);
            self.finish();
            return;
        }
        match self.process(since) {
            Ok(Outcome::Inserted | Outcome::InsertFailed) => {}
            Ok(Outcome::NoSpeech) => self.emit(PipelineEvent::NoSpeech),
            Ok(Outcome::Cancelled) => self.set_state(PipelineState::Cancelled),
            Err(_) if self.abort.is_aborted() => {
                self.set_state(PipelineState::Cancelled);
            }
            Err(e) => {
                self.fail(format!("{e:#}"));
                return;
            }
        }
        self.finish();
    }

    /// Stop audio, trim, transcribe, clean up, insert.
    fn process(&mut self, started: Instant) -> Result<Outcome> {
        let pcm = self.audio.stop()?;
        self.set_state(PipelineState::Transcribing);
        let Some(speech) = self.vad.trim(&pcm) else {
            return Ok(Outcome::NoSpeech);
        };
        if self.abort.is_aborted() {
            return Ok(Outcome::Cancelled);
        }
        let engine = self
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("no speech model loaded"))?;
        let opts = SttOpts {
            abort: Some(self.abort.clone()),
            ..self.opts.stt.clone()
        };
        let t = Instant::now();
        let raw = engine.transcribe(speech, &opts)?;
        let stt_ms = millis(t.elapsed());
        if self.abort.is_aborted() {
            return Ok(Outcome::Cancelled);
        }
        let Some(cleaned) = clean_transcript(&raw) else {
            return Ok(Outcome::NoSpeech);
        };
        let pre = prepass(&cleaned, &self.opts.prepass);
        if pre.trim().is_empty() {
            return Ok(Outcome::NoSpeech);
        }
        let kept = self.opts.keep_audio.then(|| SpeechAudio(Arc::from(speech)));
        let (mut text, rewrite) = match self.rewrite(&pre) {
            Ok(r) => r,
            Err(()) => return Ok(Outcome::Cancelled),
        };
        if self.opts.trailing_space {
            text.push(' ');
        }
        if self.abort.is_aborted() {
            return Ok(Outcome::Cancelled);
        }
        self.set_state(PipelineState::Inserting);
        let audio_ms = speech.len() as u64 * 1000 / u64::from(SAMPLE_RATE);
        // Not cancellable once started: a paste in flight cannot be recalled.
        if let Err(e) = self.sink.insert(&text) {
            self.emit(PipelineEvent::InsertFailed {
                reason: InsertFailure::classify(&e),
                text: text.trim_end().to_string(),
                raw: cleaned,
                app: self.session.app.clone(),
                mode: self.session.mode,
                audio_ms,
                speech: kept,
            });
            return Ok(Outcome::InsertFailed);
        }
        self.emit(PipelineEvent::Transcript {
            text: text.trim_end().to_string(),
            raw: cleaned,
            app: self.session.app.clone(),
            mode: self.session.mode,
            speech: kept,
            audio_ms,
            stt_ms,
            total_ms: millis(started.elapsed()),
            rewrite,
        });
        Ok(Outcome::Inserted)
    }
}

impl Worker {
    /// Run the optional LLM rewrite of the pre-passed text. Any failure yields `pre`;
    /// `Err(())` means the user cancelled during the rewrite.
    fn rewrite(&self, pre: &str) -> Result<(String, RewriteResult), ()> {
        let mode = self.session.mode;
        if mode == RewriteMode::Raw {
            return Ok((pre.to_string(), RewriteResult::Off));
        }
        let Some(llm) = self.llm.clone() else {
            return Ok((pre.to_string(), RewriteResult::NoModel));
        };
        if self.abort.is_aborted() {
            return Err(());
        }
        self.set_state(PipelineState::Rewriting);
        let ctx = RewriteCtx {
            mode,
            budget: crate::scaled_rewrite_budget(self.opts.rewrite_budget, pre, mode),
            abort: Some(self.abort.clone()),
            app: self.session.app.clone(),
        };
        let t = Instant::now();
        let res = self.run_guarded(llm, pre, ctx)?;
        let llm_ms = millis(t.elapsed());
        let reason = match res {
            Ok(s) if !s.trim().is_empty() => {
                // Keep leading indentation (formatted output); drop newlines around the text.
                let s = s.trim_end().trim_start_matches(['\n', '\r']).to_string();
                // The model may have undone a replacement rule; re-apply them.
                let s = apply_replacements(&s, &self.opts.prepass.dictionary);
                return Ok((s, RewriteResult::Rewritten { llm_ms }));
            }
            Ok(_) => Fallback::Error("empty".into()),
            Err(Fallback::Aborted) if self.abort.is_aborted() => return Err(()),
            Err(e) => e,
        };
        tracing::info!(%reason, llm_ms, "LLM rewrite fell back to pre-passed text");
        Ok((pre.to_string(), RewriteResult::Fallback { llm_ms, reason }))
    }

    /// Run `llm.rewrite` on a helper thread so a misbehaving engine can neither block the
    /// paste past `budget + REWRITE_GRACE` nor delay a cancel. `Err(())` = the user
    /// cancelled. A hung call is left to finish on its own thread; its result is dropped.
    fn run_guarded(
        &self,
        llm: Arc<dyn LlmEngine>,
        pre: &str,
        ctx: RewriteCtx,
    ) -> Result<Result<String, Fallback>, ()> {
        let limit = ctx
            .budget
            .saturating_add(REWRITE_GRACE)
            .min(MAX_REWRITE_WAIT);
        let (tx, rx) = mpsc::channel();
        let text = pre.to_string();
        let spawned = std::thread::Builder::new()
            .name("aks-rewrite".into())
            .spawn(move || {
                let res = catch_unwind(AssertUnwindSafe(|| llm.rewrite(&text, &ctx)))
                    .unwrap_or_else(|_| Err(Fallback::Error("panicked".into())));
                let _ = tx.send(res);
            });
        if let Err(e) = spawned {
            return Ok(Err(Fallback::Error(format!(
                "cannot start rewrite thread: {e}"
            ))));
        }
        // A hand-edited budget must not overflow the clock (a panic here would drop the text).
        let deadline = Instant::now()
            .checked_add(limit)
            .unwrap_or_else(|| Instant::now() + MAX_REWRITE_WAIT);
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(left.min(ABORT_POLL)) {
                Ok(res) => return Ok(res),
                Err(RecvTimeoutError::Disconnected) => {
                    return Ok(Err(Fallback::Error("panicked".into())));
                }
                Err(RecvTimeoutError::Timeout) => {
                    if self.abort.is_aborted() {
                        return Err(());
                    }
                    if left.is_zero() {
                        tracing::warn!("LLM engine overran its budget; abandoning the call");
                        return Ok(Err(Fallback::Timeout));
                    }
                }
            }
        }
    }
}

/// Extra time an engine gets past its budget before the pipeline stops waiting for it.
const REWRITE_GRACE: Duration = Duration::from_millis(500);
/// Longest the pipeline ever waits for a rewrite, whatever the configured budget.
const MAX_REWRITE_WAIT: Duration = Duration::from_secs(30);
/// How often a waiting rewrite checks for a user cancel.
const ABORT_POLL: Duration = Duration::from_millis(25);

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    type Log = Arc<Mutex<Vec<String>>>;

    struct MockAudio {
        log: Log,
        pcm: Vec<f32>,
        fail_start: bool,
    }
    impl AudioSource for MockAudio {
        fn start(&mut self) -> Result<()> {
            lock(&self.log).push("start".into());
            if self.fail_start {
                return Err(anyhow!("no mic"));
            }
            Ok(())
        }
        fn stop(&mut self) -> Result<Vec<f32>> {
            lock(&self.log).push("stop".into());
            Ok(self.pcm.clone())
        }
        fn abort(&mut self) {
            lock(&self.log).push("abort".into());
        }
    }

    struct MockVad(bool);
    impl Vad for MockVad {
        fn trim<'a>(&self, pcm: &'a [f32]) -> Option<&'a [f32]> {
            self.0.then_some(pcm)
        }
    }

    struct MockSink(Log);
    impl TextSink for MockSink {
        fn insert(&mut self, text: &str) -> Result<()> {
            lock(&self.0).push(text.to_string());
            Ok(())
        }
    }

    struct FnEngine<F: Fn(&SttOpts) -> Result<String> + Send + Sync>(&'static str, F);
    impl<F: Fn(&SttOpts) -> Result<String> + Send + Sync> SttEngine for FnEngine<F> {
        fn name(&self) -> &str {
            self.0
        }
        fn transcribe(&self, _: &[f32], opts: &SttOpts) -> Result<String> {
            (self.1)(opts)
        }
    }

    fn engine(
        name: &'static str,
        f: impl Fn(&SttOpts) -> Result<String> + Send + Sync + 'static,
    ) -> EngineLoader {
        Box::new(move || Ok(Box::new(FnEngine(name, f)) as Box<dyn SttEngine>))
    }

    fn text_engine(text: &'static str) -> EngineLoader {
        engine("mock", move |_| Ok(text.to_string()))
    }

    struct Fixture {
        h: PipelineHandle,
        rx: Receiver<PipelineEvent>,
        audio: Log,
        sink: Log,
    }

    fn opts(min_ms: u64) -> PipelineOptions {
        PipelineOptions {
            min_duration: Duration::from_millis(min_ms),
            ..PipelineOptions::default()
        }
    }

    fn fixture_with(vad: bool, fail_start: bool, o: PipelineOptions) -> Fixture {
        let audio: Log = Arc::default();
        let sink: Log = Arc::default();
        let (tx, rx) = mpsc::channel();
        let tx = Mutex::new(tx);
        let h = Pipeline::spawn(
            Box::new(MockAudio {
                log: Arc::clone(&audio),
                pcm: vec![0.1; 16_000],
                fail_start,
            }),
            Box::new(MockVad(vad)),
            Box::new(MockSink(Arc::clone(&sink))),
            o,
            move |e| {
                let _ = lock(&tx).send(e);
            },
        );
        Fixture { h, rx, audio, sink }
    }

    fn fixture() -> Fixture {
        fixture_with(true, false, opts(0))
    }

    impl Fixture {
        /// Consume events until `pred` matches; fail after 2 s.
        fn wait(&self, pred: impl Fn(&PipelineEvent) -> bool) -> PipelineEvent {
            loop {
                match self.rx.recv_timeout(Duration::from_secs(2)) {
                    Ok(e) if pred(&e) => return e,
                    Ok(_) => {}
                    Err(_) => panic!("timed out waiting for event"),
                }
            }
        }
        fn wait_state(&self, s: PipelineState) {
            self.wait(|e| *e == PipelineEvent::State(s.clone()));
        }
        fn load(&self, l: EngineLoader) {
            self.h.send(Command::LoadModel(l));
            self.wait(|e| matches!(e, PipelineEvent::ModelLoaded { .. }));
        }
        fn audio_log(&self) -> Vec<String> {
            lock(&self.audio).clone()
        }
        fn sink_log(&self) -> Vec<String> {
            lock(&self.sink).clone()
        }
    }

    #[test]
    fn happy_path() {
        let f = fixture();
        f.load(text_engine("  hello   world [BLANK_AUDIO]"));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        assert_eq!(f.h.state(), PipelineState::Recording);
        f.h.stop();
        f.wait_state(PipelineState::Transcribing);
        f.wait_state(PipelineState::Inserting);
        let e = f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        match e {
            PipelineEvent::Transcript { text, audio_ms, .. } => {
                assert_eq!(text, "Hello world");
                assert_eq!(audio_ms, 1000);
            }
            _ => unreachable!(),
        }
        f.wait_state(PipelineState::Idle);
        assert_eq!(f.sink_log(), ["Hello world"]);
        assert_eq!(f.audio_log(), ["start", "stop"]);
        assert_eq!(f.h.state(), PipelineState::Idle);
        f.h.shutdown();
    }

    #[test]
    fn trailing_space_option() {
        let mut o = opts(0);
        o.trailing_space = true;
        let f = fixture_with(true, false, o);
        f.load(text_engine("hi"));
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.sink_log(), ["Hi "]);
        f.h.shutdown();
    }

    #[test]
    fn too_short_tap() {
        let f = fixture_with(true, false, opts(60_000));
        f.load(text_engine("x"));
        f.h.start();
        f.h.stop();
        f.wait(|e| *e == PipelineEvent::TooShort);
        f.wait_state(PipelineState::Idle);
        assert_eq!(f.audio_log(), ["start", "abort"]);
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn no_speech_from_vad() {
        let f = fixture_with(false, false, opts(0));
        f.load(text_engine("x"));
        f.h.start();
        f.h.stop();
        f.wait(|e| *e == PipelineEvent::NoSpeech);
        f.wait_state(PipelineState::Idle);
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn no_speech_from_blank_transcript() {
        let f = fixture();
        f.load(text_engine("[BLANK_AUDIO]"));
        f.h.start();
        f.h.stop();
        f.wait(|e| *e == PipelineEvent::NoSpeech);
        f.wait_state(PipelineState::Idle);
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn cancel_during_recording() {
        let f = fixture();
        f.load(text_engine("x"));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        f.h.cancel();
        f.wait_state(PipelineState::Cancelled);
        f.wait_state(PipelineState::Idle);
        assert_eq!(f.audio_log(), ["start", "abort"]);
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn cancel_when_idle_is_noop() {
        let f = fixture();
        f.h.cancel();
        // A fresh start must still work (abort flag is reset on Start).
        f.load(text_engine("ok"));
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.sink_log(), ["Ok"]);
        f.h.shutdown();
    }

    #[test]
    fn cancel_during_transcription() {
        let f = fixture();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let entered_tx = Mutex::new(entered_tx);
        f.load(engine("slow", move |opts| {
            let _ = lock(&entered_tx).send(());
            let flag = opts.abort.clone().ok_or_else(|| anyhow!("no abort flag"))?;
            let t = Instant::now();
            while !flag.is_aborted() && t.elapsed() < Duration::from_secs(2) {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(anyhow!("transcription cancelled"))
        }));
        f.h.start();
        f.h.stop();
        assert!(entered_rx.recv_timeout(Duration::from_secs(2)).is_ok());
        f.h.cancel();
        f.wait_state(PipelineState::Cancelled);
        f.wait_state(PipelineState::Idle);
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn result_discarded_if_cancelled_after_success() {
        let f = fixture();
        f.load(engine("e", |opts| {
            if let Some(a) = &opts.abort {
                a.abort();
            }
            Ok("text".into())
        }));
        f.h.start();
        f.h.stop();
        f.wait_state(PipelineState::Cancelled);
        f.wait_state(PipelineState::Idle);
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn no_model_refuses_start() {
        let f = fixture();
        f.h.start();
        f.wait(|e| *e == PipelineEvent::ModelNotReady);
        f.h.stop();
        assert_eq!(f.h.state(), PipelineState::Idle);
        assert!(
            f.audio_log().is_empty(),
            "nothing is recorded without a model"
        );
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn engine_error_then_recovers() {
        let f = fixture();
        f.load(engine("bad", |_| Err(anyhow!("boom"))));
        f.h.start();
        f.h.stop();
        f.wait_state(PipelineState::Error("boom".into()));
        f.wait_state(PipelineState::Idle);
        f.load(text_engine("fine"));
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        f.h.shutdown();
    }

    #[test]
    fn audio_start_error() {
        let f = fixture_with(true, true, opts(0));
        f.load(text_engine("x"));
        f.h.start();
        let e = f.wait(|e| matches!(e, PipelineEvent::State(PipelineState::Error(_))));
        assert!(format!("{e:?}").contains("no mic"));
        f.wait_state(PipelineState::Idle);
        f.h.shutdown();
    }

    #[test]
    fn toggle_mode() {
        let f = fixture();
        f.load(text_engine("toggled"));
        f.h.toggle();
        f.wait_state(PipelineState::Recording);
        f.h.toggle();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.sink_log(), ["Toggled"]);
        f.h.shutdown();
    }

    #[test]
    fn stale_commands_during_transcription_are_dropped() {
        let f = fixture();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let release_rx = Mutex::new(release_rx);
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let entered_tx = Mutex::new(entered_tx);
        f.load(engine("gate", move |_| {
            let _ = lock(&entered_tx).send(());
            let _ = lock(&release_rx).recv_timeout(Duration::from_secs(2));
            Ok("done".into())
        }));
        f.h.start();
        f.h.stop();
        assert!(entered_rx.recv_timeout(Duration::from_secs(2)).is_ok());
        // Pressed during transcription: must not start a stray recording.
        f.h.start();
        f.h.toggle();
        f.h.stop();
        let _ = release_tx.send(());
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        f.wait_state(PipelineState::Idle);
        // A fresh press afterwards works, and the stale ones left no trace.
        f.h.start();
        f.wait_state(PipelineState::Recording);
        assert_eq!(f.audio_log(), ["start", "stop", "start"]);
        f.h.shutdown();
    }

    #[test]
    fn model_swap_and_error() {
        let f = fixture();
        f.load(text_engine("one"));
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        let n = Arc::new(AtomicUsize::new(0));
        let n2 = Arc::clone(&n);
        f.h.send(Command::LoadModel(Box::new(move || {
            n2.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FnEngine("second", |_| Ok("two".into()))) as Box<dyn SttEngine>)
        })));
        let e = f.wait(|e| matches!(e, PipelineEvent::ModelLoaded { .. }));
        assert!(matches!(e, PipelineEvent::ModelLoaded { ref name, .. } if name == "second"));
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.sink_log(), ["One", "Two"]);
        assert_eq!(n.load(Ordering::SeqCst), 1);
        // A failing loader reports an error and keeps the old model.
        f.h.send(Command::LoadModel(Box::new(|| Err(anyhow!("corrupt")))));
        let e = f.wait(|e| matches!(e, PipelineEvent::ModelError { .. }));
        assert!(
            matches!(e, PipelineEvent::ModelError { ref message } if message.contains("corrupt"))
        );
        f.h.send(Command::UnloadModel);
        f.h.start();
        f.wait(|e| *e == PipelineEvent::ModelNotReady);
        f.h.shutdown();
    }

    fn mock_audio(log: &Log) -> Box<dyn AudioSource> {
        Box::new(MockAudio {
            log: Arc::clone(log),
            pcm: vec![0.1; 16_000],
            fail_start: false,
        })
    }

    #[test]
    fn replace_audio_and_sink_deferred_while_recording() {
        let f = fixture();
        f.load(text_engine("a"));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        let new_audio: Log = Arc::default();
        let new_sink: Log = Arc::default();
        f.h.send(Command::ReplaceAudio(mock_audio(&new_audio)));
        f.h.send(Command::ReplaceSink(Box::new(MockSink(Arc::clone(
            &new_sink,
        )))));
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        // The old source finished the recording and the old sink got the text.
        assert_eq!(f.audio_log(), ["start", "stop"]);
        assert_eq!(f.sink_log(), ["A"]);
        f.wait_state(PipelineState::Idle);
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(lock(&new_audio).clone(), ["start", "stop"]);
        assert_eq!(lock(&new_sink).clone(), ["A"]);
        f.h.shutdown();
    }

    struct FailSink(Option<crate::InsertFailed>);
    impl TextSink for FailSink {
        fn insert(&mut self, _: &str) -> Result<()> {
            match self.0.clone() {
                Some(f) => Err(anyhow::Error::new(f)),
                None => Err(anyhow!("clipboard busy")),
            }
        }
    }

    #[test]
    fn insert_failure_is_typed_and_keeps_text() {
        use crate::{InsertFailed, InsertFailure};
        let f = fixture();
        f.load(text_engine("keep me"));
        f.h.send(Command::ReplaceSink(Box::new(FailSink(Some(
            InsertFailed(InsertFailure::NoAccessibility),
        )))));
        f.h.start();
        f.h.stop();
        let e = f.wait(|e| matches!(e, PipelineEvent::InsertFailed { .. }));
        assert_eq!(
            e,
            PipelineEvent::InsertFailed {
                reason: InsertFailure::NoAccessibility,
                text: "Keep me".into(),
                raw: "keep me".into(),
                app: None,
                mode: RewriteMode::Clean,
                audio_ms: 1000,
                speech: None,
            }
        );
        f.wait_state(PipelineState::Idle);
        f.h.send(Command::ReplaceSink(Box::new(FailSink(None))));
        f.h.start();
        f.h.stop();
        let e = f.wait(|e| matches!(e, PipelineEvent::InsertFailed { .. }));
        assert!(matches!(
            e,
            PipelineEvent::InsertFailed { reason: InsertFailure::Other(ref m), .. } if m == "clipboard busy"
        ));
        f.h.shutdown();
    }

    #[test]
    fn cancel_when_idle_is_a_noop() {
        let f = fixture();
        f.load(text_engine("still works"));
        f.h.cancel();
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.sink_log(), ["Still works"]);
        f.h.shutdown();
    }

    #[test]
    fn unload_deferred_while_recording() {
        let f = fixture();
        f.load(text_engine("kept"));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        f.h.send(Command::UnloadModel);
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        f.wait_state(PipelineState::Idle);
        f.h.start();
        f.wait(|e| *e == PipelineEvent::ModelNotReady);
        f.h.shutdown();
    }

    #[test]
    fn set_engine_deferred_while_recording() {
        let f = fixture();
        f.load(text_engine("old"));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        f.h.send(Command::SetEngine(
            Box::new(FnEngine("new", |_| Ok("new".into()))),
            7,
        ));
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        let e = f.wait(|e| matches!(e, PipelineEvent::ModelLoaded { .. }));
        assert!(matches!(e, PipelineEvent::ModelLoaded { ref name, load_ms: 7 } if name == "new"));
        f.wait_state(PipelineState::Idle);
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.sink_log(), ["Old", "New"]);
        f.h.shutdown();
    }

    #[test]
    fn panicking_listener_is_harmless() {
        let sink: Log = Arc::default();
        let audio: Log = Arc::default();
        let (tx, rx) = mpsc::channel();
        let tx = Mutex::new(tx);
        let h = Pipeline::spawn(
            mock_audio(&audio),
            Box::new(MockVad(true)),
            Box::new(MockSink(Arc::clone(&sink))),
            opts(0),
            move |e| {
                let _ = lock(&tx).send(e);
                panic!("bad listener");
            },
        );
        h.send(Command::LoadModel(text_engine("x")));
        // Commands sent during a load are dropped, so wait for it to finish.
        assert!(
            rx.recv_timeout(Duration::from_secs(2))
                .is_ok_and(|e| matches!(e, PipelineEvent::ModelLoaded { .. }))
        );
        h.start();
        h.stop();
        let t = Instant::now();
        while lock(&sink).is_empty() && t.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(lock(&sink).clone(), ["X"]);
        h.shutdown();
    }

    #[test]
    fn panicking_engine_recovers_to_idle() {
        let f = fixture();
        f.load(engine("p", |_| panic!("engine blew up")));
        f.h.start();
        f.h.stop();
        f.wait_state(PipelineState::Idle);
        assert_eq!(f.h.state(), PipelineState::Idle);
        assert_eq!(f.audio_log(), ["start", "stop", "abort"]);
        f.load(text_engine("fine"));
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        f.h.shutdown();
    }

    #[test]
    fn panic_recovery_applies_deferred_swaps() {
        let f = fixture();
        f.load(engine("p", |_| panic!("engine blew up")));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        let new_sink: Log = Arc::default();
        f.h.send(Command::ReplaceSink(Box::new(MockSink(Arc::clone(
            &new_sink,
        )))));
        f.h.send(Command::SetEngine(
            Box::new(FnEngine("ok", |_| Ok("ok".into()))),
            1,
        ));
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::ModelLoaded { name, .. } if name == "ok"));
        f.wait_state(PipelineState::Idle);
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(lock(&new_sink).clone(), ["Ok"]);
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn replace_vad() {
        let f = fixture();
        f.load(text_engine("x"));
        f.h.send(Command::ReplaceVad(Box::new(MockVad(false))));
        f.h.start();
        f.h.stop();
        f.wait(|e| *e == PipelineEvent::NoSpeech);
        f.h.shutdown();
    }

    #[test]
    fn max_duration_auto_stops() {
        let mut o = opts(0);
        o.max_duration = Duration::from_millis(20);
        let f = fixture_with(true, false, o);
        f.load(text_engine("long"));
        f.h.start();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.audio_log(), ["start", "stop"]);
        f.h.shutdown();
    }

    #[test]
    fn shutdown_publishes_idle() {
        let f = fixture();
        f.load(text_engine("x"));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        f.h.clone().shutdown();
        assert_eq!(f.h.state(), PipelineState::Idle);
        assert_eq!(f.audio_log(), ["start", "abort"]);
    }

    type LlmFn = Box<dyn Fn(&str, &RewriteCtx) -> Result<String, Fallback> + Send + Sync>;
    struct MockLlm {
        f: LlmFn,
        prewarms: Arc<AtomicUsize>,
        calls: Arc<AtomicUsize>,
    }
    impl LlmEngine for MockLlm {
        fn name(&self) -> &str {
            "mock-llm"
        }
        fn rewrite(&self, text: &str, ctx: &RewriteCtx) -> Result<String, Fallback> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            (self.f)(text, ctx)
        }
        fn prewarm(&self) {
            self.prewarms.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct LlmCounters {
        prewarms: Arc<AtomicUsize>,
        calls: Arc<AtomicUsize>,
    }

    fn llm(
        f: impl Fn(&str, &RewriteCtx) -> Result<String, Fallback> + Send + Sync + 'static,
    ) -> (Arc<dyn LlmEngine>, LlmCounters) {
        let prewarms = Arc::new(AtomicUsize::new(0));
        let calls = Arc::new(AtomicUsize::new(0));
        let e = MockLlm {
            f: Box::new(f),
            prewarms: Arc::clone(&prewarms),
            calls: Arc::clone(&calls),
        };
        (Arc::new(e), LlmCounters { prewarms, calls })
    }

    fn rewrite_of(e: PipelineEvent) -> RewriteResult {
        match e {
            PipelineEvent::Transcript { rewrite, .. } => rewrite,
            _ => unreachable!(),
        }
    }

    /// Dictate once with `engine` set (if any) and return (inserted texts, rewrite result).
    fn dictate(
        mode: RewriteMode,
        engine: Option<Arc<dyn LlmEngine>>,
        raw: &'static str,
    ) -> (Vec<String>, RewriteResult) {
        let mut o = opts(0);
        o.rewrite_mode = mode;
        let f = fixture_with(true, false, o);
        f.load(text_engine(raw));
        f.h.send(Command::SetLlm(engine));
        f.h.start();
        f.h.stop();
        let r = rewrite_of(f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })));
        f.wait_state(PipelineState::Idle);
        let log = f.sink_log();
        f.h.shutdown();
        (log, r)
    }

    #[test]
    fn raw_mode_skips_engine_but_prepasses() {
        let (e, c) = llm(|_, _| Ok("SHOULD NOT RUN".into()));
        let raw = "um hello the the world";
        let expect = prepass(&clean_transcript(raw).unwrap(), &PrepassOptions::default());
        let (log, r) = dictate(RewriteMode::Raw, Some(e), raw);
        assert_eq!(log, [expect]);
        assert_eq!(r, RewriteResult::Off);
        assert_eq!(c.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn clean_mode_inserts_rewrite_and_enters_rewriting() {
        let seen = Arc::new(Mutex::new(None));
        let s2 = Arc::clone(&seen);
        let (e, c) = llm(move |text, ctx| {
            *lock(&s2) = Some((text.to_string(), ctx.mode, ctx.budget, ctx.abort.is_some()));
            Ok("Rewritten text.".into())
        });
        let mut o = opts(0);
        o.rewrite_budget = Duration::from_millis(1234);
        let f = fixture_with(true, false, o);
        f.load(text_engine("hello world"));
        f.h.send(Command::SetLlm(Some(e)));
        f.h.start();
        f.h.stop();
        f.wait_state(PipelineState::Transcribing);
        f.wait_state(PipelineState::Rewriting);
        f.wait_state(PipelineState::Inserting);
        let r = rewrite_of(f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })));
        assert!(matches!(r, RewriteResult::Rewritten { .. }));
        assert_eq!(f.sink_log(), ["Rewritten text."]);
        assert_eq!(c.calls.load(Ordering::SeqCst), 1);
        let (text, mode, budget, has_abort) = lock(&seen).clone().unwrap();
        assert_eq!(text, "Hello world");
        assert_eq!(mode, RewriteMode::Clean);
        assert_eq!(budget, Duration::from_millis(1234));
        assert!(has_abort);
        f.h.shutdown();
    }

    #[test]
    fn llm_failures_fall_back_to_prepassed_text() {
        for fb in [
            Fallback::Timeout,
            Fallback::Rejected("length_ratio 2.3".into()),
            Fallback::Unavailable("down".into()),
        ] {
            let fb2 = fb.clone();
            let (e, _) = llm(move |_, _| Err(fb2.clone()));
            let (log, r) = dictate(RewriteMode::Clean, Some(e), "hello world");
            assert_eq!(log, ["Hello world"]);
            match r {
                RewriteResult::Fallback { reason, .. } => assert_eq!(reason, fb),
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    #[test]
    fn blank_llm_output_is_a_fallback() {
        let (e, _) = llm(|_, _| Ok("  ".into()));
        let (log, r) = dictate(RewriteMode::Structured, Some(e), "hello world");
        assert_eq!(log, ["Hello world"]);
        assert!(
            matches!(r, RewriteResult::Fallback { reason: Fallback::Error(m), .. } if m == "empty")
        );
    }

    #[test]
    fn panicking_llm_falls_back_and_pipeline_stays_usable() {
        let (e, _) = llm(|_, _| panic!("boom"));
        let f = fixture();
        f.load(text_engine("hello world"));
        f.h.send(Command::SetLlm(Some(e)));
        for _ in 0..2 {
            f.h.start();
            f.h.stop();
            let r = rewrite_of(f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })));
            assert!(matches!(
                r,
                RewriteResult::Fallback { reason: Fallback::Error(ref m), .. } if m == "panicked"
            ));
            f.wait_state(PipelineState::Idle);
        }
        assert_eq!(f.sink_log(), ["Hello world", "Hello world"]);
        assert_eq!(f.h.state(), PipelineState::Idle);
        f.h.shutdown();
    }

    #[test]
    fn hung_llm_is_abandoned_after_budget_and_text_still_pasted() {
        // Ignores both the budget and the abort flag.
        let (e, _) = llm(|_, _| {
            std::thread::sleep(Duration::from_secs(5));
            Ok("late".into())
        });
        let mut o = opts(0);
        o.rewrite_budget = Duration::from_millis(100);
        let f = fixture_with(true, false, o);
        f.load(text_engine("hello world"));
        f.h.send(Command::SetLlm(Some(e)));
        let t = Instant::now();
        f.h.start();
        f.h.stop();
        let r = rewrite_of(f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })));
        assert!(
            t.elapsed() < Duration::from_secs(2),
            "took {:?}",
            t.elapsed()
        );
        assert!(matches!(
            r,
            RewriteResult::Fallback {
                reason: Fallback::Timeout,
                ..
            }
        ));
        assert_eq!(f.sink_log(), ["Hello world"]);
        f.h.shutdown();
    }

    #[test]
    fn huge_budget_does_not_panic() {
        let (e, _) = llm(|_, _| Ok("Done.".into()));
        let mut o = opts(0);
        o.rewrite_budget = Duration::MAX;
        let f = fixture_with(true, false, o);
        f.load(text_engine("hello world"));
        f.h.send(Command::SetLlm(Some(e)));
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.sink_log(), ["Done."]);
        f.h.shutdown();
    }

    #[test]
    fn cancel_interrupts_a_hung_llm() {
        let (e, _) = llm(|_, _| {
            std::thread::sleep(Duration::from_secs(5));
            Ok("late".into())
        });
        let f = fixture();
        f.load(text_engine("hello world"));
        f.h.send(Command::SetLlm(Some(e)));
        f.h.start();
        f.h.stop();
        f.wait_state(PipelineState::Rewriting);
        let t = Instant::now();
        f.h.cancel();
        f.wait_state(PipelineState::Cancelled);
        assert!(t.elapsed() < Duration::from_secs(1));
        f.wait_state(PipelineState::Idle);
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn rewrite_keeps_indent_and_trailing_space_option() {
        let (e, _) = llm(|_, _| Ok("\n  - one\n  - two\n\n".into()));
        let mut o = opts(0);
        o.trailing_space = true;
        let f = fixture_with(true, false, o);
        f.load(text_engine("hello world"));
        f.h.send(Command::SetLlm(Some(e)));
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.sink_log(), ["  - one\n  - two "]);
        f.h.shutdown();
    }

    #[test]
    fn cancel_during_rewrite_inserts_nothing() {
        let (e, _) = llm(|_, ctx| {
            let abort = ctx.abort.clone().unwrap();
            for _ in 0..400 {
                if abort.is_aborted() {
                    return Err(Fallback::Aborted);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok("late".into())
        });
        let f = fixture();
        f.load(text_engine("hello world"));
        f.h.send(Command::SetLlm(Some(e)));
        f.h.start();
        f.h.stop();
        f.wait_state(PipelineState::Rewriting);
        f.h.cancel();
        f.wait_state(PipelineState::Cancelled);
        f.wait_state(PipelineState::Idle);
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn no_engine_reports_no_model() {
        let (log, r) = dictate(RewriteMode::Clean, None, "hello world");
        assert_eq!(log, ["Hello world"]);
        assert_eq!(r, RewriteResult::NoModel);
    }

    #[test]
    fn blank_prepass_result_is_no_speech() {
        let f = fixture();
        f.load(text_engine("um"));
        f.h.start();
        f.h.stop();
        f.wait(|e| *e == PipelineEvent::NoSpeech);
        f.wait_state(PipelineState::Idle);
        assert!(f.sink_log().is_empty());
        f.h.shutdown();
    }

    #[test]
    fn prewarm_only_when_mode_not_raw_and_engine_set() {
        let (e, c) = llm(|t, _| Ok(t.to_string()));
        let f = fixture();
        f.load(text_engine("hello"));
        // No engine yet: nothing to prewarm.
        f.h.start();
        f.wait_state(PipelineState::Recording);
        f.h.cancel();
        f.wait_state(PipelineState::Idle);
        assert_eq!(c.prewarms.load(Ordering::SeqCst), 0);
        // Engine set, Clean: prewarm on start.
        f.h.send(Command::SetLlm(Some(Arc::clone(&e))));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        // Cancel + wait for Idle so the worker has finished handle_start (prewarm runs
        // right after set_state(Recording)).
        f.h.cancel();
        f.wait_state(PipelineState::Idle);
        assert_eq!(c.prewarms.load(Ordering::SeqCst), 1);
        // Raw: no prewarm.
        let mut o = opts(0);
        o.rewrite_mode = RewriteMode::Raw;
        f.h.send(Command::SetOptions(o));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        f.h.cancel();
        f.wait_state(PipelineState::Idle);
        assert_eq!(c.prewarms.load(Ordering::SeqCst), 1);
        f.h.shutdown();
    }

    #[test]
    fn set_llm_applies_immediately_while_recording_and_none_removes() {
        let (e, c) = llm(|_, _| Ok("From LLM".into()));
        let f = fixture();
        f.load(text_engine("hello"));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        f.h.send(Command::SetLlm(Some(e)));
        f.h.stop();
        let r = rewrite_of(f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })));
        assert!(matches!(r, RewriteResult::Rewritten { .. }));
        f.wait_state(PipelineState::Idle);
        f.h.send(Command::SetLlm(None));
        f.h.start();
        f.h.stop();
        let r = rewrite_of(f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })));
        assert_eq!(r, RewriteResult::NoModel);
        assert_eq!(c.calls.load(Ordering::SeqCst), 1);
        assert_eq!(f.sink_log(), ["From LLM", "Hello"]);
        f.h.shutdown();
    }

    use crate::Replacement;
    use crate::config::AppRule;

    fn rule_opts(app: &str, mode: RewriteMode, global: RewriteMode) -> PipelineOptions {
        let mut o = opts(0);
        o.rewrite_mode = global;
        o.apps = AppStylesConfig {
            enabled: true,
            rules: vec![AppRule {
                app: app.into(),
                mode,
            }],
        };
        o
    }

    fn probe_of(app: Option<&'static str>, log: &Log) -> AppProbe {
        let log = Arc::clone(log);
        Arc::new(move || {
            lock(&log).push("probe".into());
            app.map(str::to_string)
        })
    }

    #[test]
    fn probe_runs_once_before_audio_start_and_started_precedes_recording() {
        let f = fixture();
        // Share one log between probe and audio to check ordering.
        let probe = probe_of(Some("com.test.App"), &f.audio);
        f.h.send(Command::SetAppProbe(Some(probe)));
        f.load(text_engine("hello"));
        f.h.start();
        let mut seen = Vec::new();
        loop {
            match f.rx.recv_timeout(Duration::from_secs(2)) {
                Ok(PipelineEvent::Started { app, mode }) => {
                    assert_eq!(app.as_deref(), Some("com.test.App"));
                    assert_eq!(mode, RewriteMode::Clean);
                    seen.push("started");
                }
                Ok(PipelineEvent::State(PipelineState::Recording)) => {
                    seen.push("recording");
                    break;
                }
                Ok(_) => {}
                Err(_) => panic!("timed out"),
            }
        }
        assert_eq!(seen, ["started", "recording"]);
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.audio_log(), ["probe", "start", "stop"]);
        f.h.shutdown();
    }

    #[test]
    fn rule_mode_beats_global_both_ways_and_controls_prewarm() {
        // Rule Raw while global Clean: no rewrite, no prewarm.
        let (e, c) = llm(|_, _| Ok("FROM LLM".into()));
        let f = fixture_with(
            true,
            false,
            rule_opts("term", RewriteMode::Raw, RewriteMode::Clean),
        );
        f.h.send(Command::SetAppProbe(Some(probe_of(Some("term"), &f.audio))));
        f.h.send(Command::SetLlm(Some(Arc::clone(&e))));
        f.load(text_engine("hello"));
        f.h.start();
        f.h.stop();
        let ev = f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        match ev {
            PipelineEvent::Transcript {
                mode, rewrite, app, ..
            } => {
                assert_eq!(mode, RewriteMode::Raw);
                assert_eq!(rewrite, RewriteResult::Off);
                assert_eq!(app.as_deref(), Some("term"));
            }
            _ => unreachable!(),
        }
        assert_eq!(c.prewarms.load(Ordering::SeqCst), 0);
        assert_eq!(c.calls.load(Ordering::SeqCst), 0);
        assert_eq!(f.sink_log(), ["Hello"]);
        f.h.shutdown();

        // Rule Clean while global Raw: prewarm and rewrite; other apps stay Raw.
        let (e, c) = llm(|_, _| Ok("FROM LLM".into()));
        let f = fixture_with(
            true,
            false,
            rule_opts("mail", RewriteMode::Clean, RewriteMode::Raw),
        );
        f.h.send(Command::SetAppProbe(Some(probe_of(Some("mail"), &f.audio))));
        f.h.send(Command::SetLlm(Some(Arc::clone(&e))));
        f.load(text_engine("hello"));
        f.h.start();
        f.wait_state(PipelineState::Recording);
        assert_eq!(c.prewarms.load(Ordering::SeqCst), 1);
        f.h.stop();
        let r = rewrite_of(f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })));
        assert!(matches!(r, RewriteResult::Rewritten { .. }));
        f.wait_state(PipelineState::Idle);
        f.h.send(Command::SetAppProbe(Some(probe_of(
            Some("other"),
            &f.audio,
        ))));
        f.h.start();
        f.h.stop();
        let r = rewrite_of(f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })));
        assert_eq!(r, RewriteResult::Off);
        f.h.shutdown();
    }

    #[test]
    fn rewrite_ctx_carries_app() {
        let seen: Arc<Mutex<Option<Option<String>>>> = Arc::default();
        let s2 = Arc::clone(&seen);
        let (e, _) = llm(move |t, ctx| {
            *lock(&s2) = Some(ctx.app.clone());
            Ok(t.to_string())
        });
        let f = fixture();
        f.h.send(Command::SetAppProbe(Some(probe_of(
            Some("com.x"),
            &f.audio,
        ))));
        f.h.send(Command::SetLlm(Some(e)));
        f.load(text_engine("hello"));
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(*lock(&seen), Some(Some("com.x".to_string())));
        f.h.shutdown();
    }

    fn dict_opts(mode: RewriteMode) -> PipelineOptions {
        let mut o = opts(0);
        o.rewrite_mode = mode;
        o.prepass.dictionary = vec![Replacement {
            from: "aks whisper".into(),
            to: "aks_whisper".into(),
        }];
        o
    }

    #[test]
    fn replacements_reapplied_only_after_rewritten() {
        // The model undoes the rule; the pipeline restores it.
        let (e, _) = llm(|_, _| Ok("Try aks whisper now.".into()));
        let f = fixture_with(true, false, dict_opts(RewriteMode::Clean));
        f.h.send(Command::SetLlm(Some(e)));
        f.load(text_engine("hello"));
        f.h.start();
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        assert_eq!(f.sink_log(), ["Try aks_whisper now."]);
        f.h.shutdown();

        // On fallback the pre-passed text (already replaced) is inserted untouched.
        let (e, _) = llm(|_, _| Err(Fallback::Timeout));
        let f = fixture_with(true, false, dict_opts(RewriteMode::Clean));
        f.h.send(Command::SetLlm(Some(e)));
        f.load(text_engine("use aks whisper"));
        f.h.start();
        f.h.stop();
        let r = rewrite_of(f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })));
        assert!(matches!(r, RewriteResult::Fallback { .. }));
        assert_eq!(f.sink_log(), ["Use aks_whisper"]);
        f.h.shutdown();
    }

    #[test]
    fn events_carry_raw_app_mode_and_speech_only_when_kept() {
        let mut o = opts(0);
        o.keep_audio = true;
        let f = fixture_with(true, false, o);
        f.h.send(Command::SetAppProbe(Some(probe_of(Some("a.b"), &f.audio))));
        f.load(text_engine("um hello"));
        f.h.start();
        f.h.stop();
        match f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })) {
            PipelineEvent::Transcript {
                raw,
                app,
                mode,
                speech,
                text,
                audio_ms,
                ..
            } => {
                assert_eq!(raw, clean_transcript("um hello").unwrap());
                assert_eq!(text, "Hello");
                assert_eq!(app.as_deref(), Some("a.b"));
                assert_eq!(mode, RewriteMode::Clean);
                assert_eq!(audio_ms, 1000);
                let sp = speech.unwrap();
                assert_eq!(sp.0.len(), 16_000);
                assert_eq!(format!("{sp:?}"), "SpeechAudio(16000 samples)");
            }
            _ => unreachable!(),
        }
        f.h.shutdown();

        // Default: no audio attached.
        let f = fixture();
        f.load(text_engine("hello"));
        f.h.start();
        f.h.stop();
        match f.wait(|e| matches!(e, PipelineEvent::Transcript { .. })) {
            PipelineEvent::Transcript { speech, app, .. } => {
                assert!(speech.is_none());
                assert!(app.is_none());
            }
            _ => unreachable!(),
        }
        f.h.shutdown();
    }

    #[test]
    fn insert_failed_carries_context() {
        let mut o = opts(0);
        o.keep_audio = true;
        let f = fixture_with(true, false, o);
        f.h.send(Command::SetAppProbe(Some(probe_of(Some("a.b"), &f.audio))));
        f.load(text_engine("hello"));
        f.h.send(Command::ReplaceSink(Box::new(FailSink(Some(
            crate::InsertFailed(crate::InsertFailure::SecureInput),
        )))));
        f.h.start();
        f.h.stop();
        match f.wait(|e| matches!(e, PipelineEvent::InsertFailed { .. })) {
            PipelineEvent::InsertFailed {
                text,
                raw,
                app,
                mode,
                audio_ms,
                speech,
                ..
            } => {
                assert_eq!(text, "Hello");
                assert_eq!(raw, "hello");
                assert_eq!(app.as_deref(), Some("a.b"));
                assert_eq!(mode, RewriteMode::Clean);
                assert_eq!(audio_ms, 1000);
                assert!(speech.is_some());
            }
            _ => unreachable!(),
        }
        f.h.shutdown();
    }

    #[test]
    fn probe_panic_means_unknown_app() {
        let f = fixture_with(
            true,
            false,
            rule_opts("x", RewriteMode::Raw, RewriteMode::Clean),
        );
        f.h.send(Command::SetAppProbe(Some(Arc::new(|| {
            panic!("probe boom")
        }))));
        f.load(text_engine("hello"));
        f.h.start();
        match f.wait(|e| matches!(e, PipelineEvent::Started { .. })) {
            PipelineEvent::Started { app, mode } => {
                assert_eq!(app, None);
                assert_eq!(mode, RewriteMode::Clean);
            }
            _ => unreachable!(),
        }
        f.h.stop();
        f.wait(|e| matches!(e, PipelineEvent::Transcript { .. }));
        f.h.shutdown();
    }

    #[test]
    fn retranscribe_idle_busy_and_no_engine() {
        let f = fixture();
        let ask = |f: &Fixture| {
            let (tx, rx) = mpsc::channel();
            f.h.send(Command::Retranscribe {
                pcm: Arc::from(vec![0.1f32; 100]),
                reply: tx,
            });
            rx.recv_timeout(Duration::from_secs(2)).unwrap()
        };
        assert_eq!(ask(&f), Err("no speech model loaded".to_string()));
        f.load(text_engine("um hello the the world"));
        assert_eq!(ask(&f), Ok("Hello the world".to_string()));
        // No events, no state change, nothing inserted.
        assert!(f.sink_log().is_empty());
        assert!(f.audio_log().is_empty());
        f.h.start();
        f.wait_state(PipelineState::Recording);
        assert_eq!(ask(&f), Err("busy".to_string()));
        f.h.cancel();
        f.wait_state(PipelineState::Idle);
        f.h.shutdown();
    }

    #[test]
    fn press_during_retranscribe_is_stale() {
        let f = fixture();
        f.load(engine("slow", |_| {
            std::thread::sleep(Duration::from_millis(200));
            Ok("hello".into())
        }));
        let (tx, rx) = mpsc::channel();
        f.h.send(Command::Retranscribe {
            pcm: Arc::from(vec![0.1f32; 100]),
            reply: tx,
        });
        f.h.start();
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            Ok("Hello".to_string())
        );
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(f.h.state(), PipelineState::Idle);
        assert!(f.audio_log().is_empty());
        // A press made afterwards works.
        f.h.start();
        f.wait_state(PipelineState::Recording);
        f.h.cancel();
        f.wait_state(PipelineState::Idle);
        f.h.shutdown();
    }

    #[test]
    fn serialization_shape() {
        let j = |e: &PipelineEvent| serde_json::to_string(e).unwrap_or_default();
        assert_eq!(
            j(&PipelineEvent::State(PipelineState::Error("x".into()))),
            r#"{"kind":"state","state":"error","message":"x"}"#
        );
        assert_eq!(
            j(&PipelineEvent::State(PipelineState::Idle)),
            r#"{"kind":"state","state":"idle"}"#
        );
        assert_eq!(j(&PipelineEvent::NoSpeech), r#"{"kind":"no_speech"}"#);
        assert_eq!(
            j(&PipelineEvent::State(PipelineState::Rewriting)),
            r#"{"kind":"state","state":"rewriting"}"#
        );
        let t = |rewrite| PipelineEvent::Transcript {
            text: "x".into(),
            raw: "r".into(),
            app: None,
            mode: RewriteMode::Clean,
            speech: None,
            audio_ms: 1,
            stt_ms: 2,
            total_ms: 3,
            rewrite,
        };
        assert_eq!(
            j(&t(RewriteResult::Rewritten { llm_ms: 9 })),
            r#"{"kind":"transcript","text":"x","raw":"r","app":null,"mode":"clean","audio_ms":1,"stt_ms":2,"total_ms":3,"rewrite":{"kind":"rewritten","llm_ms":9}}"#
        );
        assert_eq!(
            serde_json::to_string(&RewriteResult::Off).unwrap(),
            r#"{"kind":"off"}"#
        );
        assert_eq!(
            serde_json::to_string(&RewriteResult::NoModel).unwrap(),
            r#"{"kind":"no_model"}"#
        );
        assert_eq!(
            serde_json::to_string(&RewriteResult::Fallback {
                llm_ms: 5,
                reason: Fallback::Timeout
            })
            .unwrap(),
            r#"{"kind":"fallback","llm_ms":5,"reason":{"kind":"timeout"}}"#
        );
        assert_eq!(
            j(&PipelineEvent::Started {
                app: Some("a.b".into()),
                mode: RewriteMode::Raw
            }),
            r#"{"kind":"started","app":"a.b","mode":"raw"}"#
        );
        // Kept speech never reaches the serialized event.
        let ev = PipelineEvent::InsertFailed {
            reason: InsertFailure::SecureInput,
            text: "x".into(),
            raw: "r".into(),
            app: None,
            mode: RewriteMode::Clean,
            audio_ms: 1,
            speech: Some(SpeechAudio(Arc::from(vec![0.5f32; 4]))),
        };
        let s = j(&ev);
        assert!(s.starts_with(r#"{"kind":"insert_failed""#), "{s}");
        assert!(!s.contains("speech") && !s.contains("0.5"), "{s}");
    }
}
