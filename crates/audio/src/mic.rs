//! Long-lived microphone source with a pre-roll ring buffer.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, Stream, StreamConfig};

use crate::capture::Captured;
use crate::convert::to_16k_mono;
use aks_core::AudioSource;

/// Longest utterance kept in memory.
const MAX_UTTERANCE_SECS: usize = 10 * 60;
/// How often the watcher checks for default-device changes and dead streams.
const WATCH_INTERVAL: Duration = Duration::from_secs(2);
/// Longest we wait for the watcher thread on drop.
const JOIN_TIMEOUT: Duration = Duration::from_millis(1500);
/// Capacity reserved when an utterance begins, so the callback rarely reallocates.
const RESERVE_SECS: usize = 30;

/// Microphone configuration.
#[derive(Debug, Clone)]
pub struct MicConfig {
    /// Input device name; `None` follows the system default.
    pub device: Option<String>,
    /// Pre-roll length in milliseconds (only used when `keep_open`).
    pub preroll_ms: u32,
    /// Keep the input stream running between utterances (enables pre-roll).
    pub keep_open: bool,
}

impl Default for MicConfig {
    fn default() -> Self {
        Self {
            device: None,
            preroll_ms: 300,
            keep_open: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Pure, hardware-free buffering logic
// ---------------------------------------------------------------------------

/// Fixed-capacity ring of interleaved samples; overwrites the oldest data.
#[derive(Debug, Default)]
struct Ring {
    buf: Vec<f32>,
    head: usize,
    len: usize,
}

impl Ring {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: vec![0.0; cap],
            head: 0,
            len: 0,
        }
    }

    fn push(&mut self, data: &[f32]) {
        let cap = self.buf.len();
        if cap == 0 || data.is_empty() {
            return;
        }
        if data.len() >= cap {
            self.buf.copy_from_slice(&data[data.len() - cap..]);
            self.head = 0;
            self.len = cap;
            return;
        }
        let first = (cap - self.head).min(data.len());
        self.buf[self.head..self.head + first].copy_from_slice(&data[..first]);
        self.buf[..data.len() - first].copy_from_slice(&data[first..]);
        self.head = (self.head + data.len()) % cap;
        self.len = (self.len + data.len()).min(cap);
    }

    /// Contents oldest first.
    fn snapshot(&self) -> Vec<f32> {
        let cap = self.buf.len();
        if self.len < cap {
            return self.buf[..self.len].to_vec();
        }
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&self.buf[self.head..]);
        out.extend_from_slice(&self.buf[..self.head]);
        out
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }
}

/// Result of feeding audio to an [`Assembler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pushed {
    Ok,
    /// The utterance just hit the length cap (reported once per utterance).
    JustCapped,
}

/// Routes incoming audio either to the pre-roll ring or to the current utterance.
#[derive(Debug, Default)]
struct Assembler {
    ring: Ring,
    utterance: Vec<f32>,
    recording: bool,
    capped: bool,
    max_samples: usize,
    sample_rate: u32,
    channels: u16,
}

impl Assembler {
    /// Prepare for a new stream format. Discards buffered audio.
    fn configure(&mut self, sample_rate: u32, channels: u16, preroll_ms: u32, max_secs: usize) {
        let ch = usize::from(channels.max(1));
        let frames = (sample_rate as usize * preroll_ms as usize) / 1000;
        self.ring = Ring::with_capacity(frames * ch);
        self.max_samples = sample_rate as usize * max_secs * ch;
        self.sample_rate = sample_rate;
        self.channels = channels;
        self.utterance = Vec::new();
        self.recording = false;
        self.capped = false;
    }

    fn push(&mut self, data: &[f32]) -> Pushed {
        if !self.recording {
            self.ring.push(data);
            return Pushed::Ok;
        }
        let room = self.max_samples.saturating_sub(self.utterance.len());
        if data.len() <= room {
            self.utterance.extend_from_slice(data);
            return Pushed::Ok;
        }
        self.utterance.extend_from_slice(&data[..room]);
        if self.capped {
            Pushed::Ok
        } else {
            self.capped = true;
            Pushed::JustCapped
        }
    }

    /// Begin an utterance seeded with the pre-roll contents.
    fn begin(&mut self, reserve_samples: usize) {
        let seed = self.ring.snapshot();
        self.ring.clear();
        self.utterance = Vec::with_capacity(seed.len().max(reserve_samples));
        self.utterance.extend_from_slice(&seed);
        self.recording = true;
        self.capped = false;
    }

    /// End the utterance and return its raw audio.
    fn take(&mut self) -> Captured {
        self.recording = false;
        Captured {
            samples: std::mem::take(&mut self.utterance),
            sample_rate: self.sample_rate,
            channels: self.channels,
        }
    }

    fn discard(&mut self) {
        self.recording = false;
        self.utterance = Vec::new();
    }
}

// ---------------------------------------------------------------------------
// Stream management
// ---------------------------------------------------------------------------

struct Shared {
    asm: Mutex<Assembler>,
    dead: AtomicBool,
}

struct OpenStream {
    // Kept alive to keep the callback running.
    _stream: Stream,
    name: String,
}

/// Lock order: `slot` before `shared.asm`.
struct Core {
    cfg: MicConfig,
    shared: Arc<Shared>,
    slot: Mutex<Option<OpenStream>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "<unknown>".to_string())
}

/// Names of all available input devices.
pub fn list_input_devices() -> Result<Vec<String>> {
    let host = cpal::default_host();
    let devices = host.input_devices().context("listing input devices")?;
    Ok(devices.map(|d| device_name(&d)).collect())
}

/// Name of the current system default input device, if any.
pub fn default_input_device_name() -> Option<String> {
    cpal::default_host()
        .default_input_device()
        .map(|d| device_name(&d))
}

fn find_device(name: Option<&str>) -> Result<cpal::Device> {
    let host = cpal::default_host();
    if let Some(wanted) = name {
        if let Ok(mut devices) = host.input_devices()
            && let Some(d) = devices.find(|d| device_name(d) == wanted)
        {
            return Ok(d);
        }
        tracing::warn!(device = wanted, "input device not found, using default");
    }
    host.default_input_device()
        .ok_or_else(|| anyhow!("no default input device"))
}

fn build_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    shared: &Arc<Shared>,
) -> Result<Stream> {
    match format {
        SampleFormat::F32 => build_typed::<f32>(device, config, shared),
        SampleFormat::I16 => build_typed::<i16>(device, config, shared),
        SampleFormat::U16 => build_typed::<u16>(device, config, shared),
        other => Err(anyhow!("unsupported input sample format: {other:?}")),
    }
}

fn build_typed<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    shared: &Arc<Shared>,
) -> Result<Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let data_shared = Arc::clone(shared);
    let err_shared = Arc::clone(shared);
    let mut scratch: Vec<f32> = Vec::new();
    let on_data = move |data: &[T], _: &cpal::InputCallbackInfo| {
        scratch.clear();
        scratch.extend(data.iter().map(|s| s.to_sample::<f32>()));
        // Short lock; drop the data if the lock is poisoned. Never panic here.
        let Ok(mut asm) = data_shared.asm.lock() else {
            return;
        };
        if asm.push(&scratch) == Pushed::JustCapped {
            tracing::warn!("utterance reached the 10 minute cap; further audio is dropped");
        }
    };
    let on_err = move |e: cpal::Error| {
        tracing::error!(error = %e, "input stream error");
        err_shared.dead.store(true, Ordering::SeqCst);
    };
    device
        .build_input_stream(*config, on_data, on_err, None)
        .context("building input stream")
}

impl Core {
    /// Open (or reopen) the stream. Caller holds the `slot` lock.
    fn open(&self, slot: &mut Option<OpenStream>) -> Result<()> {
        *slot = None; // stop the old stream before reconfiguring buffers
        let device = find_device(self.cfg.device.as_deref())?;
        let name = device_name(&device);
        let supported = device
            .default_input_config()
            .context("querying default input config")?;
        let format = supported.sample_format();
        let config = supported.config();
        tracing::info!(device = %name, ?config, ?format, "opening input stream");

        let preroll = if self.cfg.keep_open {
            self.cfg.preroll_ms
        } else {
            0
        };
        lock(&self.shared.asm).configure(
            config.sample_rate,
            config.channels,
            preroll,
            MAX_UTTERANCE_SECS,
        );
        self.shared.dead.store(false, Ordering::SeqCst);
        let stream = build_stream(&device, &config, format, &self.shared)?;
        stream.play().context("starting input stream")?;
        *slot = Some(OpenStream {
            _stream: stream,
            name,
        });
        Ok(())
    }

    fn is_recording(&self) -> bool {
        lock(&self.shared.asm).recording
    }

    /// Reopen when the stream is missing/dead or the default device changed.
    fn refresh(&self) {
        let mut slot = lock(&self.slot);
        if self.is_recording() {
            return;
        }
        let dead = self.shared.dead.load(Ordering::SeqCst) || slot.is_none();
        let moved = self.cfg.device.is_none()
            && slot.as_ref().map(|s| s.name.as_str()) != default_input_device_name().as_deref()
            && default_input_device_name().is_some();
        if (dead || moved)
            && let Err(e) = self.open(&mut slot)
        {
            tracing::warn!(error = %e, "reopening input stream failed");
        }
    }
}

struct Watcher {
    stop: mpsc::Sender<()>,
    done: mpsc::Receiver<()>,
    handle: JoinHandle<()>,
}

fn spawn_watcher(core: Arc<Core>) -> Result<Watcher> {
    let (stop, stop_rx) = mpsc::channel::<()>();
    let (done_tx, done) = mpsc::channel::<()>();
    let handle = std::thread::Builder::new()
        .name("aks-mic-watch".into())
        .spawn(move || {
            while let Err(RecvTimeoutError::Timeout) = stop_rx.recv_timeout(WATCH_INTERVAL) {
                core.refresh();
            }
            let _ = done_tx.send(());
        })
        .context("spawning mic watcher")?;
    Ok(Watcher { stop, done, handle })
}

/// Microphone implementing [`AudioSource`], with optional always-on pre-roll.
pub struct Microphone {
    core: Arc<Core>,
    watcher: Option<Watcher>,
}

impl Microphone {
    /// Create a microphone. With `keep_open` the stream is opened immediately.
    pub fn new(cfg: MicConfig) -> Result<Microphone> {
        let keep_open = cfg.keep_open;
        let core = Arc::new(Core {
            cfg,
            shared: Arc::new(Shared {
                asm: Mutex::new(Assembler::default()),
                dead: AtomicBool::new(false),
            }),
            slot: Mutex::new(None),
        });
        let mut watcher = None;
        if keep_open {
            core.open(&mut lock(&core.slot))?;
            watcher = Some(spawn_watcher(Arc::clone(&core))?);
        }
        Ok(Microphone { core, watcher })
    }

    /// Name of the device in use (or that would be used), if known.
    pub fn device_name(&self) -> Option<String> {
        if let Some(open) = lock(&self.core.slot).as_ref() {
            return Some(open.name.clone());
        }
        match &self.core.cfg.device {
            Some(n) => Some(n.clone()),
            None => default_input_device_name(),
        }
    }
}

impl AudioSource for Microphone {
    fn start(&mut self) -> Result<()> {
        let mut slot = lock(&self.core.slot);
        if slot.is_none() || self.core.shared.dead.load(Ordering::SeqCst) {
            self.core.open(&mut slot)?;
        }
        let mut asm = lock(&self.core.shared.asm);
        let reserve = asm.sample_rate as usize * usize::from(asm.channels.max(1)) * RESERVE_SECS;
        asm.begin(reserve);
        Ok(())
    }

    fn stop(&mut self) -> Result<Vec<f32>> {
        let captured = {
            let mut slot = lock(&self.core.slot);
            let mut asm = lock(&self.core.shared.asm);
            if !asm.recording {
                return Err(anyhow!("microphone is not recording"));
            }
            let captured = asm.take();
            drop(asm);
            if !self.core.cfg.keep_open {
                *slot = None;
            }
            captured
        };
        to_16k_mono(&captured)
    }

    fn abort(&mut self) {
        let mut slot = lock(&self.core.slot);
        lock(&self.core.shared.asm).discard();
        if !self.core.cfg.keep_open {
            *slot = None;
        }
    }
}

impl Drop for Microphone {
    fn drop(&mut self) {
        let Some(w) = self.watcher.take() else { return };
        let _ = w.stop.send(());
        if w.done.recv_timeout(JOIN_TIMEOUT).is_ok() {
            let _ = w.handle.join();
        } else {
            tracing::warn!("mic watcher did not stop in time; detaching");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_overwrites_oldest_in_order() {
        let mut r = Ring::with_capacity(4);
        r.push(&[1.0, 2.0]);
        assert_eq!(r.snapshot(), vec![1.0, 2.0]);
        r.push(&[3.0, 4.0, 5.0]);
        assert_eq!(r.snapshot(), vec![2.0, 3.0, 4.0, 5.0]);
        r.push(&[6.0, 7.0]);
        assert_eq!(r.snapshot(), vec![4.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    fn ring_handles_oversized_push_and_zero_capacity() {
        let mut r = Ring::with_capacity(3);
        r.push(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(r.snapshot(), vec![3.0, 4.0, 5.0]);
        let mut z = Ring::with_capacity(0);
        z.push(&[1.0]);
        assert!(z.snapshot().is_empty());
    }

    fn configured(preroll_ms: u32, max_secs: usize) -> Assembler {
        let mut a = Assembler::default();
        // 1 kHz mono: 1 sample per ms.
        a.configure(1000, 1, preroll_ms, max_secs);
        a
    }

    #[test]
    fn begin_seeds_with_preroll_then_appends_live() {
        let mut a = configured(3, 10);
        a.push(&[1.0, 2.0, 3.0, 4.0]);
        a.begin(0);
        a.push(&[5.0, 6.0]);
        let c = a.take();
        assert_eq!(c.samples, vec![2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!((c.sample_rate, c.channels), (1000, 1));
        assert!(!a.recording);
    }

    #[test]
    fn preroll_is_not_reused_across_utterances() {
        let mut a = configured(3, 10);
        a.push(&[1.0, 2.0, 3.0]);
        a.begin(0);
        a.discard();
        a.begin(0);
        assert!(a.take().samples.is_empty());
    }

    #[test]
    fn stereo_preroll_stays_frame_aligned() {
        let mut a = Assembler::default();
        a.configure(1000, 2, 2, 10); // 2 frames * 2 ch = 4 samples
        a.push(&[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
        a.begin(0);
        assert_eq!(a.take().samples, vec![2.0, 2.0, 3.0, 3.0]);
    }

    #[test]
    fn utterance_is_capped_and_reports_once() {
        let mut a = configured(0, 1); // cap = 1000 samples
        a.begin(0);
        assert_eq!(a.push(&vec![0.5; 900]), Pushed::Ok);
        assert_eq!(a.push(&vec![0.5; 200]), Pushed::JustCapped);
        assert_eq!(a.push(&vec![0.5; 200]), Pushed::Ok);
        assert_eq!(a.take().samples.len(), 1000);
    }

    #[test]
    fn discard_drops_audio() {
        let mut a = configured(0, 10);
        a.begin(0);
        a.push(&[1.0]);
        a.discard();
        assert!(a.take().samples.is_empty());
    }

    #[cfg(any(target_os = "macos", target_os = "windows"))]
    #[test]
    fn microphone_is_send_on_target_platforms() {
        fn assert_send<T: Send>() {}
        assert_send::<Microphone>();
    }

    #[test]
    #[ignore = "needs a microphone"]
    fn records_from_default_mic_with_preroll() {
        let mut mic = Microphone::new(MicConfig::default()).expect("mic");
        std::thread::sleep(Duration::from_millis(500));
        mic.start().expect("start");
        std::thread::sleep(Duration::from_millis(500));
        let pcm = mic.stop().expect("stop");
        // 500 ms live + up to 300 ms pre-roll at 16 kHz.
        assert!(pcm.len() > 8_000, "len {}", pcm.len());
    }

    #[test]
    #[ignore = "needs a microphone"]
    fn lazy_mode_opens_and_closes() {
        let mut mic = Microphone::new(MicConfig {
            keep_open: false,
            ..MicConfig::default()
        })
        .expect("mic");
        mic.start().expect("start");
        std::thread::sleep(Duration::from_millis(300));
        assert!(!mic.stop().expect("stop").is_empty());
        assert!(lock(&mic.core.slot).is_none());
    }
}
