//! Pipeline state machine: audio -> VAD -> STT -> cleanup -> insertion, on one worker thread.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use serde::Serialize;

use crate::cleanup::clean_transcript;
use crate::{AbortFlag, AudioSource, SAMPLE_RATE, SttEngine, SttOpts, TextSink, Vad};

/// Pipeline state as shown to the UI. `Cancelled` and `Error` are transient: they are
/// emitted and immediately followed by `Idle`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "state", content = "message", rename_all = "snake_case")]
pub enum PipelineState {
    Idle,
    Recording,
    Transcribing,
    Inserting,
    Cancelled,
    Error(String),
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
    /// Discard the current recording / transcription.
    Cancel,
    /// Load (or replace) the STT engine; it stays warm afterwards.
    LoadModel(EngineLoader),
    /// Drop the loaded engine.
    UnloadModel,
    /// Swap the audio source (e.g. after a device change). Ignored while busy.
    ReplaceAudio(Box<dyn AudioSource>),
    /// Swap the text sink. Ignored while busy.
    ReplaceSink(Box<dyn TextSink>),
    /// Update runtime options.
    SetOptions(PipelineOptions),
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
    /// Append a space after the inserted text.
    pub trailing_space: bool,
}

/// Events reported through the `on_event` callback.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PipelineEvent {
    State(PipelineState),
    Transcript {
        text: String,
        audio_ms: u64,
        stt_ms: u64,
        total_ms: u64,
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
            audio,
            vad,
            sink,
            opts,
            abort: abort.clone(),
            state: Arc::clone(&state),
            on_event: Arc::new(on_event),
            busy_until: Instant::now(),
            recording_since: None,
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

    /// Cancel immediately: aborts a running transcription and discards a recording.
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
}

/// What a finished stop-handling produced.
enum Outcome {
    Inserted,
    NoSpeech,
    Cancelled,
}

impl Worker {
    fn run(mut self, rx: &Receiver<Stamped>) {
        while let Ok(Stamped { cmd, at }) = rx.recv() {
            if !self.handle(cmd, at) {
                break;
            }
        }
        if self.recording_since.take().is_some() {
            self.audio.abort();
        }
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
            Command::LoadModel(loader) => self.load_model(loader),
            Command::UnloadModel => self.engine = None,
            Command::ReplaceAudio(a) => self.audio = a,
            Command::ReplaceSink(s) => self.sink = s,
            Command::SetOptions(o) => self.opts = o,
            Command::Shutdown => return false,
        }
        true
    }

    fn emit(&self, ev: PipelineEvent) {
        (self.on_event)(ev);
    }

    fn set_state(&self, s: PipelineState) {
        *lock(&self.state) = s.clone();
        self.emit(PipelineEvent::State(s));
    }

    /// Return to idle. Stamps `busy_until` first so commands sent during the work are stale.
    fn finish(&mut self) {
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
            Ok(engine) => {
                let name = engine.name().to_string();
                self.engine = Some(engine);
                self.emit(PipelineEvent::ModelLoaded {
                    name,
                    load_ms: millis(t.elapsed()),
                });
            }
            Err(e) => self.emit(PipelineEvent::ModelError {
                message: format!("{e:#}"),
            }),
        }
    }

    fn on_start(&mut self) {
        if self.recording_since.is_some() || *lock(&self.state) != PipelineState::Idle {
            return;
        }
        self.abort.reset();
        match self.audio.start() {
            Ok(()) => {
                self.recording_since = Some(Instant::now());
                self.set_state(PipelineState::Recording);
            }
            Err(e) => self.fail(format!("cannot start recording: {e:#}")),
        }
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
            Ok(Outcome::Inserted) => {}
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
        let Some(mut text) = clean_transcript(&raw) else {
            return Ok(Outcome::NoSpeech);
        };
        if self.opts.trailing_space {
            text.push(' ');
        }
        self.set_state(PipelineState::Inserting);
        self.sink.insert(&text)?;
        self.emit(PipelineEvent::Transcript {
            text: text.trim_end().to_string(),
            audio_ms: speech.len() as u64 * 1000 / u64::from(SAMPLE_RATE),
            stt_ms,
            total_ms: millis(started.elapsed()),
        });
        Ok(Outcome::Inserted)
    }
}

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
            stt: SttOpts::default(),
            min_duration: Duration::from_millis(min_ms),
            trailing_space: false,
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
                assert_eq!(text, "hello world");
                assert_eq!(audio_ms, 1000);
            }
            _ => unreachable!(),
        }
        f.wait_state(PipelineState::Idle);
        assert_eq!(f.sink_log(), ["hello world"]);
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
        assert_eq!(f.sink_log(), ["hi "]);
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
        assert_eq!(f.sink_log(), ["ok"]);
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
    fn no_model_is_error() {
        let f = fixture();
        f.h.start();
        f.h.stop();
        f.wait_state(PipelineState::Error("no speech model loaded".into()));
        f.wait_state(PipelineState::Idle);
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
        assert_eq!(f.sink_log(), ["toggled"]);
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
        assert_eq!(f.sink_log(), ["one", "two"]);
        assert_eq!(n.load(Ordering::SeqCst), 1);
        // A failing loader reports an error and keeps the old model.
        f.h.send(Command::LoadModel(Box::new(|| Err(anyhow!("corrupt")))));
        let e = f.wait(|e| matches!(e, PipelineEvent::ModelError { .. }));
        assert!(
            matches!(e, PipelineEvent::ModelError { ref message } if message.contains("corrupt"))
        );
        f.h.send(Command::UnloadModel);
        f.h.start();
        f.h.stop();
        f.wait_state(PipelineState::Error("no speech model loaded".into()));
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
    }
}
