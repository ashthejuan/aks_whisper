//! Long-lived microphone source with a pre-roll ring buffer.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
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
    /// Shared level/device probe; survives mic rebuilds when the same one is passed again.
    pub probe: Option<MicProbe>,
}

impl Default for MicConfig {
    fn default() -> Self {
        Self {
            device: None,
            preroll_ms: 300,
            keep_open: true,
            probe: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Level and device probe
// ---------------------------------------------------------------------------

/// Lowest level shown by the meter (dBFS).
const LEVEL_FLOOR_DB: f32 = -60.0;

/// Map an RMS amplitude (0..1 full scale) to a 0..1 meter value: -60..0 dBFS, clamped.
/// Zero, negative and NaN input give 0.
pub fn normalize_level(rms: f32) -> f32 {
    if rms.is_nan() || rms <= 0.0 {
        return 0.0;
    }
    let db = 20.0 * rms.log10();
    ((db - LEVEL_FLOOR_DB) / -LEVEL_FLOOR_DB).clamp(0.0, 1.0)
}

/// The input device a stream is using.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicDevice {
    pub name: String,
    /// A named device was requested but was missing, so the default is in use.
    pub fallback: bool,
    /// The device name the stream's config asked for (`None` = system default). Lets a
    /// reader tell a stale report (from a mic built for an older choice) from a current one.
    pub requested: Option<String>,
}

#[derive(Default)]
struct ProbeInner {
    /// Max RMS since the last read, as `f32` bits (non-negative floats order like integers).
    peak_rms: AtomicU32,
    device: Mutex<Option<MicDevice>>,
}

/// Cheap-to-clone view of the microphone: the loudest recent chunk and the device in use.
/// The audio callback only touches an atomic.
#[derive(Clone, Default)]
pub struct MicProbe(Arc<ProbeInner>);

impl std::fmt::Debug for MicProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MicProbe")
            .field("device", &self.device())
            .finish_non_exhaustive()
    }
}

impl MicProbe {
    pub fn new() -> Self {
        Self::default()
    }

    /// Loudest level since the last call, normalized 0..1; resets the peak.
    pub fn take_level(&self) -> f32 {
        let bits = self.0.peak_rms.swap(0, Ordering::Relaxed);
        normalize_level(f32::from_bits(bits))
    }

    /// The device of the installed stream, once one is installed.
    pub fn device(&self) -> Option<MicDevice> {
        lock(&self.0.device).clone()
    }

    /// Record a chunk's RMS. Realtime-safe: one atomic op.
    fn record_rms(&self, rms: f32) {
        // Positive finite floats compare like their bit patterns; NaN is ignored.
        if rms > 0.0 && rms.is_finite() {
            self.0.peak_rms.fetch_max(rms.to_bits(), Ordering::Relaxed);
        }
    }

    fn set_device(&self, name: &str, fallback: bool, requested: Option<&str>) {
        *lock(&self.0.device) = Some(MicDevice {
            name: name.to_string(),
            fallback,
            requested: requested.map(str::to_string),
        });
    }
}

/// RMS of a chunk; no allocation.
fn chunk_rms(data: &[f32]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }
    let sum: f32 = data.iter().map(|s| s * s).sum();
    (sum / data.len() as f32).sqrt()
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

    /// Feed audio. Beyond the cap, audio is dropped and `capped` is set.
    fn push(&mut self, data: &[f32]) {
        if !self.recording {
            self.ring.push(data);
            return;
        }
        let room = self.max_samples.saturating_sub(self.utterance.len());
        if data.len() <= room {
            self.utterance.extend_from_slice(data);
        } else {
            self.utterance.extend_from_slice(&data[..room]);
            self.capped = true;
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
    /// Generation of the stream whose audio is accepted (0 = none yet).
    current_gen: AtomicU64,
    next_gen: AtomicU64,
}

struct OpenStream {
    // Kept alive to keep the callback running.
    _stream: Stream,
    name: String,
    /// A named device was requested but was missing, so the default is in use.
    fallback: bool,
}

/// A freshly built stream that has not been installed yet.
struct Built {
    open: OpenStream,
    epoch: u64,
    sample_rate: u32,
    channels: u16,
}

/// Lock order: `slot` before `shared.asm`. `slot` is never held while enumerating
/// devices or building streams.
struct Core {
    cfg: MicConfig,
    shared: Arc<Shared>,
    slot: Mutex<Option<OpenStream>>,
    /// Whether the last background open attempt failed (to log only on change).
    failing: AtomicBool,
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

fn named_device(name: &str) -> Option<cpal::Device> {
    let mut devices = cpal::default_host().input_devices().ok()?;
    devices.find(|d| device_name(d) == name)
}

/// Resolve the device; the flag is true when a named device was missing.
fn find_device(name: Option<&str>) -> Result<(cpal::Device, bool)> {
    if let Some(wanted) = name {
        if let Some(d) = named_device(wanted) {
            return Ok((d, false));
        }
        tracing::warn!(device = wanted, "input device not found, using default");
    }
    let default = cpal::default_host()
        .default_input_device()
        .ok_or_else(|| anyhow!("no default input device"))?;
    Ok((default, name.is_some()))
}

fn build_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    shared: &Arc<Shared>,
    epoch: u64,
    probe: Option<MicProbe>,
) -> Result<Stream> {
    match format {
        SampleFormat::F32 => build_typed::<f32>(device, config, shared, epoch, probe),
        SampleFormat::I16 => build_typed::<i16>(device, config, shared, epoch, probe),
        SampleFormat::U16 => build_typed::<u16>(device, config, shared, epoch, probe),
        other => Err(anyhow!("unsupported input sample format: {other:?}")),
    }
}

fn build_typed<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    shared: &Arc<Shared>,
    epoch: u64,
    probe: Option<MicProbe>,
) -> Result<Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let data_shared = Arc::clone(shared);
    let err_shared = Arc::clone(shared);
    let mut scratch: Vec<f32> = Vec::new();
    let on_data = move |data: &[T], _: &cpal::InputCallbackInfo| {
        // Audio from streams that are not (or no longer) installed is ignored.
        if data_shared.current_gen.load(Ordering::SeqCst) != epoch {
            return;
        }
        scratch.clear();
        scratch.extend(data.iter().map(|s| s.to_sample::<f32>()));
        if let Some(p) = &probe {
            p.record_rms(chunk_rms(&scratch));
        }
        // Short lock; recover from poisoning. Never panic or log here.
        lock(&data_shared.asm).push(&scratch);
    };
    let on_err = move |e: cpal::Error| {
        tracing::error!(error = %e, "input stream error");
        if err_shared.current_gen.load(Ordering::SeqCst) == epoch {
            err_shared.dead.store(true, Ordering::SeqCst);
        }
    };
    device
        .build_input_stream(*config, on_data, on_err, None)
        .context("building input stream")
}

impl Core {
    /// Build and start a stream without touching shared state or holding any lock.
    fn build(&self) -> Result<Built> {
        let (device, fallback) = find_device(self.cfg.device.as_deref())?;
        let name = device_name(&device);
        let supported = device
            .default_input_config()
            .context("querying default input config")?;
        let format = supported.sample_format();
        let config = supported.config();
        tracing::info!(device = %name, ?config, ?format, "opening input stream");
        let epoch = self.shared.next_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let stream = build_stream(
            &device,
            &config,
            format,
            &self.shared,
            epoch,
            self.cfg.probe.clone(),
        )?;
        stream.play().context("starting input stream")?;
        Ok(Built {
            open: OpenStream {
                _stream: stream,
                name,
                fallback,
            },
            epoch,
            sample_rate: config.sample_rate,
            channels: config.channels,
        })
    }

    /// Install a built stream, unless an utterance is in progress (then it is dropped).
    fn install(&self, built: Built) {
        let mut slot = lock(&self.slot);
        let mut asm = lock(&self.shared.asm);
        if asm.recording {
            tracing::debug!("not swapping input stream while recording");
            return;
        }
        let preroll = if self.cfg.keep_open {
            self.cfg.preroll_ms
        } else {
            0
        };
        asm.configure(
            built.sample_rate,
            built.channels,
            preroll,
            MAX_UTTERANCE_SECS,
        );
        self.shared.dead.store(false, Ordering::SeqCst);
        self.shared.current_gen.store(built.epoch, Ordering::SeqCst);
        if let Some(p) = &self.cfg.probe {
            p.set_device(
                &built.open.name,
                built.open.fallback,
                self.cfg.device.as_deref(),
            );
        }
        *slot = Some(built.open); // the old stream is dropped here
    }

    fn reopen(&self) -> Result<()> {
        let built = self.build()?;
        self.install(built);
        Ok(())
    }

    fn needs_open(&self) -> bool {
        lock(&self.slot).is_none() || self.shared.dead.load(Ordering::SeqCst)
    }

    /// Whether the background watcher should reopen the stream.
    fn needs_refresh(&self) -> bool {
        let (dead, current, fallback) = {
            let slot = lock(&self.slot);
            let dead = slot.is_none() || self.shared.dead.load(Ordering::SeqCst);
            let (name, fb) = slot
                .as_ref()
                .map(|s| (Some(s.name.clone()), s.fallback))
                .unwrap_or((None, false));
            (dead, name, fb)
        };
        if dead {
            return true;
        }
        match &self.cfg.device {
            None => {
                let default = default_input_device_name(); // once per poll
                default.is_some() && default != current
            }
            Some(wanted) => fallback && named_device(wanted).is_some(),
        }
    }

    /// One watcher poll.
    fn refresh(&self) {
        if lock(&self.shared.asm).recording || !self.needs_refresh() {
            return;
        }
        match self.reopen() {
            Ok(()) => {
                if self.failing.swap(false, Ordering::SeqCst) {
                    tracing::info!("input stream recovered");
                }
            }
            Err(e) => {
                if !self.failing.swap(true, Ordering::SeqCst) {
                    tracing::warn!(error = %e, "reopening input stream failed");
                }
            }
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
                current_gen: AtomicU64::new(0),
                next_gen: AtomicU64::new(0),
            }),
            slot: Mutex::new(None),
            failing: AtomicBool::new(false),
        });
        let mut watcher = None;
        if keep_open {
            core.reopen()?;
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
        if self.core.needs_open() {
            self.core.reopen()?; // no lock held while opening
        }
        let slot = lock(&self.core.slot);
        let mut asm = lock(&self.core.shared.asm);
        if slot.is_none() {
            return Err(anyhow!("input stream unavailable"));
        }
        if asm.recording {
            tracing::debug!("start() while already recording; ignored");
            return Ok(());
        }
        let reserve = asm.sample_rate as usize * usize::from(asm.channels.max(1)) * RESERVE_SECS;
        asm.begin(reserve);
        Ok(())
    }

    fn stop(&mut self) -> Result<Vec<f32>> {
        let (captured, capped) = {
            let mut slot = lock(&self.core.slot);
            let mut asm = lock(&self.core.shared.asm);
            if !asm.recording {
                return Err(anyhow!("microphone is not recording"));
            }
            let capped = asm.capped;
            let captured = asm.take();
            drop(asm);
            if !self.core.cfg.keep_open {
                *slot = None;
            }
            (captured, capped)
        };
        if capped {
            tracing::warn!("utterance reached the 10 minute cap; later audio was dropped");
        }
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
    fn utterance_is_capped() {
        let mut a = configured(0, 1); // cap = 1000 samples
        a.begin(0);
        a.push(&vec![0.5; 900]);
        assert!(!a.capped);
        a.push(&vec![0.5; 200]);
        assert!(a.capped);
        a.push(&vec![0.5; 200]);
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

    #[test]
    fn normalize_level_maps_db_range() {
        assert_eq!(normalize_level(0.0), 0.0);
        assert_eq!(normalize_level(f32::NAN), 0.0);
        assert_eq!(normalize_level(-0.5), 0.0);
        assert!((normalize_level(1.0) - 1.0).abs() < 1e-6);
        assert!(normalize_level(2.0) <= 1.0);
        assert!(normalize_level(0.001).abs() < 1e-5); // -60 dB
        assert_eq!(normalize_level(1e-6), 0.0);
        assert!((normalize_level(0.0316228) - 0.5).abs() < 1e-3); // -30 dB
    }

    #[test]
    fn probe_keeps_max_then_resets() {
        let p = MicProbe::new();
        assert_eq!(p.take_level(), 0.0);
        p.record_rms(0.01);
        p.record_rms(0.1);
        p.record_rms(0.05);
        p.record_rms(f32::NAN);
        let first = p.take_level();
        assert!((first - normalize_level(0.1)).abs() < 1e-6);
        assert_eq!(p.take_level(), 0.0);
        // Clones share state.
        let q = p.clone();
        q.record_rms(1.0);
        assert!((p.take_level() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn probe_device_is_set_and_replaced() {
        let p = MicProbe::new();
        assert_eq!(p.device(), None);
        p.set_device("USB Mic", false, Some("USB Mic"));
        assert_eq!(
            p.device(),
            Some(MicDevice {
                name: "USB Mic".into(),
                fallback: false,
                requested: Some("USB Mic".into()),
            })
        );
        p.set_device("Built-in", true, Some("USB Mic"));
        assert!(p.device().is_some_and(|d| d.fallback));
    }

    #[test]
    fn chunk_rms_of_constant_signal() {
        assert_eq!(chunk_rms(&[]), 0.0);
        assert!((chunk_rms(&[0.5, -0.5, 0.5]) - 0.5).abs() < 1e-6);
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
