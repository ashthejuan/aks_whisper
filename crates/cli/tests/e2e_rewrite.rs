//! End-to-end acceptance for the Phase-3 rewrite step: real whisper, real `EnergyVad`, a real
//! `llama-server` sidecar with Qwen3-1.7B, driven through `aks_core::Pipeline` with a WAV
//! audio source and a recording text sink.
//!
//! Run: `cargo test -p cli --release --features metal --test e2e_rewrite -- --ignored --nocapture --test-threads=1`
//! (`AKS_E2E_STT` overrides the STT model path, `AKS_LLAMA_SERVER` the sidecar binary.)

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aks_audio::{EnergyVad, convert, wav};
use aks_core::pipeline::{
    Command, Pipeline, PipelineEvent, PipelineHandle, PipelineOptions, RewriteResult,
};
use aks_core::{AudioSource, Fallback, LlmEngine, RewriteMode, SttEngine, TextSink};
use aks_llm::{RewriteEngine, Sidecar, SidecarConfig, find_llama_server};
use aks_stt::{WhisperConfig, WhisperCppEngine};

const CLIPS: [&str; 7] = [
    "jfk", "clip1", "clip2", "clip5", "clip8", "clip15", "clip30",
];
const BUDGET: Duration = Duration::from_secs(2);

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn models() -> PathBuf {
    root().join("models")
}

struct WavSource {
    samples: Vec<f32>,
}
impl WavSource {
    fn load(path: &Path) -> Self {
        let cap = wav::read_wav(path).expect("read wav");
        Self {
            samples: convert::to_16k_mono(&cap).expect("to 16k mono"),
        }
    }
}
impl AudioSource for WavSource {
    fn start(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
    fn stop(&mut self) -> anyhow::Result<Vec<f32>> {
        Ok(self.samples.clone())
    }
    fn abort(&mut self) {}
}

#[derive(Clone, Default)]
struct RecSink(Arc<Mutex<Vec<String>>>);
impl TextSink for RecSink {
    fn insert(&mut self, text: &str) -> anyhow::Result<()> {
        self.0.lock().unwrap().push(text.to_string());
        Ok(())
    }
}

/// Stops the sidecar on drop, even when a test panics.
struct SidecarGuard(Vec<Sidecar>);
impl Drop for SidecarGuard {
    fn drop(&mut self) {
        for s in &self.0 {
            s.stop();
        }
    }
}

struct Assets {
    stt: PathBuf,
    server: PathBuf,
    gguf: PathBuf,
}

fn assets() -> Option<Assets> {
    let stt = std::env::var_os("AKS_E2E_STT")
        .map(PathBuf::from)
        .or_else(|| {
            let turbo = models().join("ggml-large-v3-turbo-q5_0.bin");
            let base = models().join("ggml-base.en.bin");
            [turbo, base].into_iter().find(|p| p.exists())
        });
    let server = find_llama_server(&[root().join("crates/app/binaries/llama")]);
    let gguf = models().join("Qwen3-1.7B-Q4_K_M.gguf");
    let missing = |what: &str| eprintln!("skipped: missing {what}");
    let Some(stt) = stt.filter(|p| p.exists()) else {
        missing("STT model");
        return None;
    };
    let Some(server) = server else {
        missing("llama-server");
        return None;
    };
    if !gguf.exists() {
        missing("Qwen3 gguf");
        return None;
    }
    for c in CLIPS {
        if !models().join(format!("{c}.wav")).exists() {
            missing(&format!("{c}.wav"));
            return None;
        }
    }
    Some(Assets { stt, server, gguf })
}

struct Rig {
    handle: Option<PipelineHandle>,
    rx: Receiver<PipelineEvent>,
    inserts: Arc<Mutex<Vec<String>>>,
}

impl Rig {
    fn h(&self) -> &PipelineHandle {
        self.handle.as_ref().unwrap()
    }

    fn new(stt: &Path, wav_path: &Path, mode: RewriteMode, budget: Duration) -> Self {
        let (tx, rx) = channel::<PipelineEvent>();
        let tx: Mutex<Sender<PipelineEvent>> = Mutex::new(tx);
        let sink = RecSink::default();
        let inserts = sink.0.clone();
        let opts = PipelineOptions {
            min_duration: Duration::ZERO,
            rewrite_mode: mode,
            rewrite_budget: budget,
            ..Default::default()
        };
        let handle = Pipeline::spawn(
            Box::new(WavSource::load(wav_path)),
            Box::new(EnergyVad::default()),
            Box::new(sink),
            opts,
            move |e| {
                let _ = tx.lock().unwrap().send(e);
            },
        );
        let engine: Box<dyn SttEngine> =
            Box::new(WhisperCppEngine::load(stt, WhisperConfig::new(true)).expect("load whisper"));
        handle.send(Command::SetEngine(engine, 0));
        let rig = Self {
            handle: Some(handle),
            rx,
            inserts,
        };
        rig.wait_for(
            |e| matches!(e, PipelineEvent::ModelLoaded { .. }),
            Duration::from_secs(120),
        );
        rig
    }

    fn wait_for(&self, pred: impl Fn(&PipelineEvent) -> bool, timeout: Duration) -> PipelineEvent {
        let end = Instant::now() + timeout;
        loop {
            let left = end.saturating_duration_since(Instant::now());
            let e = self
                .rx
                .recv_timeout(left)
                .expect("timed out waiting for pipeline event");
            if pred(&e) {
                return e;
            }
        }
    }

    fn set_audio(&self, wav_path: &Path) {
        self.h()
            .send(Command::ReplaceAudio(Box::new(WavSource::load(wav_path))));
    }

    /// One dictation: Start, Stop, wait for the transcript. Returns the event and the inserts.
    fn dictate(&self) -> (Dictation, Vec<String>) {
        self.inserts.lock().unwrap().clear();
        self.h().start();
        self.h().stop();
        let e = self.wait_for(
            |e| {
                matches!(
                    e,
                    PipelineEvent::Transcript { .. }
                        | PipelineEvent::NoSpeech
                        | PipelineEvent::TooShort
                )
            },
            Duration::from_secs(120),
        );
        // Let the worker settle back to idle so nothing is in flight.
        self.wait_for(
            |e| matches!(e, PipelineEvent::State(aks_core::PipelineState::Idle)),
            Duration::from_secs(10),
        );
        let PipelineEvent::Transcript {
            text,
            stt_ms,
            total_ms,
            rewrite,
            ..
        } = e
        else {
            panic!("no transcript: {e:?}");
        };
        let ins = self.inserts.lock().unwrap().clone();
        (
            Dictation {
                text,
                stt_ms,
                total_ms,
                rewrite,
            },
            ins,
        )
    }

    fn set_llm(&self, llm: Option<Arc<dyn LlmEngine>>) {
        self.h().send(Command::SetLlm(llm));
    }

    fn set_opts(&self, mode: RewriteMode, budget: Duration) {
        self.h().send(Command::SetOptions(PipelineOptions {
            min_duration: Duration::ZERO,
            rewrite_mode: mode,
            rewrite_budget: budget,
            ..Default::default()
        }));
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown(); // joins, so whisper is freed before process exit
        }
    }
}

#[derive(Debug)]
struct Dictation {
    text: String,
    stt_ms: u64,
    total_ms: u64,
    rewrite: RewriteResult,
}

fn llm_ms(r: &RewriteResult) -> Option<u64> {
    match r {
        RewriteResult::Rewritten { llm_ms } | RewriteResult::Fallback { llm_ms, .. } => {
            Some(*llm_ms)
        }
        _ => None,
    }
}

fn kind(r: &RewriteResult) -> String {
    match r {
        RewriteResult::Off => "Off".into(),
        RewriteResult::NoModel => "NoModel".into(),
        RewriteResult::Rewritten { .. } => "Rewritten".into(),
        RewriteResult::Fallback { reason, .. } => format!(
            "Fallback({})",
            match reason {
                Fallback::Timeout => "Timeout".to_string(),
                Fallback::Aborted => "Aborted".to_string(),
                Fallback::Unavailable(_) => "Unavailable".to_string(),
                Fallback::Rejected(m) => format!("Rejected {m}"),
                Fallback::Error(m) => format!("Error {m}"),
            }
        ),
    }
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn sidecar_engine(
    a: &Assets,
    cfg_edit: impl FnOnce(&mut SidecarConfig),
) -> (Sidecar, Arc<dyn LlmEngine>) {
    let mut cfg = SidecarConfig::new(a.server.clone(), a.gguf.clone());
    cfg_edit(&mut cfg);
    let sc = Sidecar::new(cfg);
    let engine = RewriteEngine::sidecar(sc.clone(), Some("Qwen3-1.7B-Q4_K_M.gguf".into()));
    (sc, Arc::new(engine))
}

/// The pre-passed text for `clip`, taken from a Raw-mode run.
fn raw_baseline(rig: &Rig) -> Dictation {
    rig.set_llm(None);
    rig.set_opts(RewriteMode::Raw, BUDGET);
    let (d, ins) = rig.dictate();
    assert_eq!(ins, vec![d.text.clone()], "raw insert");
    d
}

#[test]
#[ignore = "needs models, llama-server"]
fn e2e_clean_latency() {
    let Some(a) = assets() else { return };
    let (sc, llm) = sidecar_engine(&a, |_| {});
    let _guard = SidecarGuard(vec![sc.clone()]);
    sc.prewarm();
    let t = Instant::now();
    drop(sc.acquire().expect("sidecar ready"));
    eprintln!(
        "sidecar ready in {:.0} ms",
        t.elapsed().as_secs_f64() * 1000.0
    );

    let rig = Rig::new(
        &a.stt,
        &models().join("clip2.wav"),
        RewriteMode::Clean,
        BUDGET,
    );
    rig.set_llm(Some(llm));
    rig.set_opts(RewriteMode::Clean, BUDGET);
    let (warm, _) = rig.dictate(); // warm-up
    eprintln!("warm-up: {} / {}", kind(&warm.rewrite), warm.text);

    println!(
        "\n{:<7} {:>6} {:>6} {:>7} {:>6}  outcome",
        "clip", "chars", "stt_ms", "llm_ms", "total"
    );
    let mut llm_times = Vec::new();
    let mut texts = Vec::new();
    for c in CLIPS {
        let path = models().join(format!("{c}.wav"));
        rig.set_audio(&path);
        let base = {
            rig.set_llm(None);
            rig.set_opts(RewriteMode::Raw, BUDGET);
            let b = raw_baseline(&rig);
            rig.set_llm(Some(Arc::new(RewriteEngine::sidecar(
                sc.clone(),
                Some("Qwen3-1.7B-Q4_K_M.gguf".into()),
            ))));
            rig.set_opts(RewriteMode::Clean, BUDGET);
            b
        };
        let (d, ins) = rig.dictate();
        assert_eq!(ins.len(), 1, "{c}: exactly one insert, got {ins:?}");
        assert!(!ins[0].trim().is_empty(), "{c}: empty insert");
        let lm = llm_ms(&d.rewrite);
        println!(
            "{:<7} {:>6} {:>6} {:>7} {:>6}  {}",
            c,
            base.text.len(),
            d.stt_ms,
            lm.map_or("-".into(), |v| v.to_string()),
            d.total_ms,
            kind(&d.rewrite)
        );
        if let Some(v) = lm {
            assert!(
                v <= BUDGET.as_millis() as u64 + 600,
                "{c}: llm_ms {v} exceeds budget + 600"
            );
            llm_times.push(v as f64);
        }
        texts.push((c, base.text, ins[0].clone()));
    }
    llm_times.sort_by(f64::total_cmp);
    let (p50, p95) = (pct(&llm_times, 0.5), pct(&llm_times, 0.95));
    println!(
        "\nllm_ms over {} clips: p50 {p50:.0}  p95 {p95:.0}\n",
        llm_times.len()
    );
    for (c, pre, out) in &texts {
        println!("[{c}]\n  pre-passed: {pre}\n  inserted:   {out}");
    }
    assert!(p50 <= 800.0, "p50 llm_ms {p50} > 800");
}

#[test]
#[ignore = "needs models"]
fn e2e_raw_mode_skips_llm() {
    let Some(a) = assets() else { return };
    let (sc, llm) = sidecar_engine(&a, |_| {});
    let _guard = SidecarGuard(vec![sc]);
    let rig = Rig::new(
        &a.stt,
        &models().join("clip5.wav"),
        RewriteMode::Raw,
        BUDGET,
    );
    rig.set_llm(Some(llm));
    let (d, ins) = rig.dictate();
    assert_eq!(d.rewrite, RewriteResult::Off);
    assert!(llm_ms(&d.rewrite).is_none());
    assert_eq!(ins, vec![d.text.clone()]);
    assert!(!d.text.trim().is_empty());
}

fn assert_unavailable_fallback(rig: &Rig, base: &Dictation, label: &str) {
    let (d, ins) = rig.dictate();
    println!(
        "{label}: {} total {} stt {}",
        kind(&d.rewrite),
        d.total_ms,
        d.stt_ms
    );
    assert_eq!(
        ins,
        vec![base.text.clone()],
        "{label}: pre-passed text must be inserted"
    );
    assert!(
        matches!(
            d.rewrite,
            RewriteResult::Fallback {
                reason: Fallback::Unavailable(_),
                ..
            }
        ),
        "{label}: got {:?}",
        d.rewrite
    );
    let extra = d.total_ms.saturating_sub(d.stt_ms);
    assert!(extra < 300, "{label}: extra time {extra} ms");
}

#[test]
#[ignore = "needs models"]
fn e2e_fallback_when_sidecar_broken() {
    let Some(a) = assets() else { return };
    let missing = root().join("does/not/exist/llama-server");

    // Case 1: binary path does not exist.
    let (sc1, llm1) = sidecar_engine(&a, |c| c.binary = missing.clone());
    // Case 2: working sidecar, stopped, then repointed to a missing binary.
    let (sc2, llm2) = sidecar_engine(&a, |_| {});
    let _guard = SidecarGuard(vec![sc1, sc2.clone()]);

    let rig = Rig::new(
        &a.stt,
        &models().join("clip5.wav"),
        RewriteMode::Raw,
        BUDGET,
    );
    let base = raw_baseline(&rig);
    rig.set_opts(RewriteMode::Clean, BUDGET);

    rig.set_llm(Some(llm1));
    assert_unavailable_fallback(&rig, &base, "missing binary");

    drop(sc2.acquire().expect("sidecar starts"));
    sc2.stop();
    let mut cfg = sc2.config();
    cfg.binary = missing;
    sc2.reconfigure(cfg);
    rig.set_llm(Some(llm2));
    assert_unavailable_fallback(&rig, &base, "stopped + reconfigured");
}

#[test]
#[ignore = "needs models, llama-server"]
fn e2e_fallback_on_tiny_budget() {
    let Some(a) = assets() else { return };
    let (sc, llm) = sidecar_engine(&a, |_| {});
    let _guard = SidecarGuard(vec![sc.clone()]);
    sc.stop(); // cold
    let rig = Rig::new(
        &a.stt,
        &models().join("clip5.wav"),
        RewriteMode::Raw,
        BUDGET,
    );
    let base = raw_baseline(&rig);
    let budget = Duration::from_millis(300);
    rig.set_opts(RewriteMode::Clean, budget);
    rig.set_llm(Some(llm));
    let (d, ins) = rig.dictate();
    println!(
        "tiny budget: {} total {} stt {}",
        kind(&d.rewrite),
        d.total_ms,
        d.stt_ms
    );
    assert_eq!(ins, vec![base.text.clone()]);
    assert!(
        matches!(
            d.rewrite,
            RewriteResult::Fallback {
                reason: Fallback::Timeout | Fallback::Unavailable(_),
                ..
            }
        ),
        "got {:?}",
        d.rewrite
    );
    let extra = d.total_ms.saturating_sub(d.stt_ms);
    assert!(extra <= 300 + 600, "extra {extra} ms");
}
