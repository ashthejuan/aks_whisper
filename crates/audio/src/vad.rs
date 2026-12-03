//! Energy-based voice-activity detection used to trim silence before STT.
//!
//! This is a deliberately simple adaptive energy gate. A Silero VAD model run through
//! `ort` is a planned upgrade; it should implement the same [`aks_core::Vad`] trait.

use aks_core::{SAMPLE_RATE, Vad};

/// Tunables for [`EnergyVad`].
#[derive(Debug, Clone, PartialEq)]
pub struct VadConfig {
    /// Frame length in milliseconds.
    pub frame_ms: u32,
    /// Percentile (0.0..=1.0) of frame energies used as the noise floor.
    pub noise_percentile: f32,
    /// Upper bound for the adaptive threshold (dBFS), so continuous soft speech with no
    /// pauses (where the percentile floor is the speech itself) is still detected.
    pub max_threshold_db: f32,
    /// A frame is speech when it is this many dB above the noise floor...
    pub margin_db: f32,
    /// ...and above this absolute level (dBFS).
    pub abs_floor_db: f32,
    /// Minimum speech duration within one run; shorter runs are ignored as transients.
    pub min_speech_ms: u32,
    /// Gaps between speech frames up to this long are bridged into one run.
    pub hangover_ms: u32,
    /// Padding kept on each side of the detected speech.
    pub pad_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            frame_ms: 20,
            noise_percentile: 0.10,
            max_threshold_db: -40.0,
            margin_db: 12.0,
            abs_floor_db: -50.0,
            min_speech_ms: 120,
            hangover_ms: 200,
            pad_ms: 200,
        }
    }
}

/// Adaptive energy VAD over 16 kHz mono audio.
#[derive(Debug, Clone, Default)]
pub struct EnergyVad {
    cfg: VadConfig,
}

impl EnergyVad {
    /// Create a VAD with the given configuration.
    pub fn new(cfg: VadConfig) -> Self {
        Self { cfg }
    }

    fn ms_to_samples(ms: u32) -> usize {
        (SAMPLE_RATE as usize * ms as usize) / 1000
    }

    /// Per-frame energy in dBFS (full-size frames only).
    fn frame_energies(&self, pcm: &[f32]) -> Vec<f32> {
        let frame = Self::ms_to_samples(self.cfg.frame_ms).max(1);
        pcm.chunks_exact(frame).map(rms_dbfs).collect()
    }

    fn threshold_db(&self, energies: &[f32]) -> f32 {
        let mut sorted = energies.to_vec();
        sorted.sort_by(f32::total_cmp);
        let idx = ((sorted.len() - 1) as f32 * self.cfg.noise_percentile.clamp(0.0, 1.0)) as usize;
        let thr = (sorted[idx] + self.cfg.margin_db).max(self.cfg.abs_floor_db);
        thr.min(self.cfg.max_threshold_db.max(self.cfg.abs_floor_db))
    }

    /// Group speech frames into runs (bridging short gaps) and keep those with enough
    /// speech. Returns `(first_frame, last_frame)` of each qualifying run.
    fn speech_runs(&self, speech: &[usize]) -> Vec<(usize, usize)> {
        let frame = Self::ms_to_samples(self.cfg.frame_ms).max(1);
        let hang = Self::ms_to_samples(self.cfg.hangover_ms) / frame;
        let min_frames = Self::ms_to_samples(self.cfg.min_speech_ms).div_ceil(frame);
        let mut runs = Vec::new();
        let mut cur: Option<(usize, usize, usize)> = None; // first, last, count
        for &i in speech {
            cur = match cur {
                Some((f, l, n)) if i - l <= hang + 1 => Some((f, i, n + 1)),
                other => {
                    push_if_long(&mut runs, other, min_frames);
                    Some((i, i, 1))
                }
            };
        }
        push_if_long(&mut runs, cur, min_frames);
        runs
    }
}

impl Vad for EnergyVad {
    fn trim<'a>(&self, pcm_16k_mono: &'a [f32]) -> Option<&'a [f32]> {
        let energies = self.frame_energies(pcm_16k_mono);
        if energies.is_empty() {
            return None;
        }
        let threshold = self.threshold_db(&energies);
        let speech: Vec<usize> = energies
            .iter()
            .enumerate()
            .filter(|(_, e)| **e > threshold)
            .map(|(i, _)| i)
            .collect();
        let frame = Self::ms_to_samples(self.cfg.frame_ms).max(1);
        let runs = self.speech_runs(&speech);
        let first = runs.first()?.0;
        let last = runs.last()?.1;
        let pad = Self::ms_to_samples(self.cfg.pad_ms);
        let start = (first * frame).saturating_sub(pad);
        let end = ((last + 1) * frame + pad).min(pcm_16k_mono.len());
        Some(&pcm_16k_mono[start..end])
    }
}

fn push_if_long(
    runs: &mut Vec<(usize, usize)>,
    run: Option<(usize, usize, usize)>,
    min_frames: usize,
) {
    if let Some((f, l, n)) = run
        && n >= min_frames
    {
        runs.push((f, l));
    }
}

fn rms_dbfs(frame: &[f32]) -> f32 {
    let mean_sq = frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32;
    if !mean_sq.is_finite() {
        return -200.0; // NaN/inf input is treated as silence
    }
    10.0 * mean_sq.max(1e-20).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: usize = 320;

    fn ms(n: usize) -> usize {
        n * 16
    }

    fn silence(samples: usize) -> Vec<f32> {
        vec![0.0; samples]
    }

    /// Deterministic noise with peak amplitude `amp`.
    fn noise(samples: usize, amp: f32) -> Vec<f32> {
        let mut state = 12345u32;
        (0..samples)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn tone(samples: usize, amp: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin() * amp)
            .collect()
    }

    #[test]
    fn silence_is_none() {
        assert!(EnergyVad::default().trim(&silence(ms(2000))).is_none());
        assert!(EnergyVad::default().trim(&[]).is_none());
    }

    #[test]
    fn low_noise_is_none() {
        let quiet = noise(ms(2000), 0.002);
        assert!(EnergyVad::default().trim(&quiet).is_none());
        let hiss = noise(ms(2000), 0.01);
        assert!(EnergyVad::default().trim(&hiss).is_none());
    }

    /// A short chime alone (like a start sound cue picked up by the mic) is not speech when
    /// the app raises `min_speech_ms` for sound cues; a real utterance still is.
    #[test]
    fn short_cue_alone_is_not_speech_with_longer_min() {
        let vad = EnergyVad::new(VadConfig {
            min_speech_ms: 250,
            ..VadConfig::default()
        });
        let mut cue = noise(ms(300), 0.001);
        cue.extend(tone(ms(180), 0.3));
        cue.extend(noise(ms(1000), 0.001));
        assert!(vad.trim(&cue).is_none());
        let mut speech = cue.clone();
        speech.extend(tone(ms(600), 0.3));
        speech.extend(noise(ms(300), 0.001));
        assert!(vad.trim(&speech).is_some());
    }

    #[test]
    fn burst_in_middle_is_trimmed_with_padding() {
        let mut pcm = noise(ms(1000), 0.001);
        pcm.extend(tone(ms(600), 0.3));
        pcm.extend(noise(ms(1000), 0.001));
        let out = EnergyVad::default().trim(&pcm).expect("speech");
        // 600 ms burst + 2 * 200 ms padding, within one frame of tolerance.
        let expected = ms(600) + 2 * ms(200);
        assert!(out.len().abs_diff(expected) <= FRAME, "len {}", out.len());
        let offset = out.as_ptr() as usize - pcm.as_ptr() as usize;
        let start = offset / std::mem::size_of::<f32>();
        assert!(start.abs_diff(ms(1000) - ms(200)) <= FRAME);
    }

    #[test]
    fn speech_at_edges_is_clamped() {
        let mut pcm = tone(ms(500), 0.3);
        pcm.extend(silence(ms(1000)));
        let out = EnergyVad::default().trim(&pcm).expect("speech");
        assert_eq!(out.as_ptr(), pcm.as_ptr());
        assert!(out.len().abs_diff(ms(700)) <= FRAME);

        let mut pcm = silence(ms(1000));
        pcm.extend(tone(ms(500), 0.3));
        let out = EnergyVad::default().trim(&pcm).expect("speech");
        assert_eq!(
            out.len() + (out.as_ptr() as usize - pcm.as_ptr() as usize) / 4,
            pcm.len()
        );
        assert!(out.len().abs_diff(ms(700)) <= FRAME);
    }

    #[test]
    fn short_click_is_none() {
        let mut pcm = silence(ms(1000));
        pcm.extend(tone(ms(60), 0.5));
        pcm.extend(silence(ms(1000)));
        assert!(EnergyVad::default().trim(&pcm).is_none());
    }

    #[test]
    fn continuous_loud_signal_is_speech() {
        let pcm = tone(ms(1000), 0.3);
        assert!(EnergyVad::default().trim(&pcm).is_some());
    }

    #[test]
    fn scattered_clicks_are_none() {
        let mut pcm = Vec::new();
        for _ in 0..4 {
            pcm.extend(silence(ms(600)));
            pcm.extend(tone(ms(60), 0.5));
        }
        pcm.extend(silence(ms(600)));
        assert!(EnergyVad::default().trim(&pcm).is_none());
    }

    #[test]
    fn click_plus_speech_trims_to_speech() {
        let mut pcm = silence(ms(300));
        pcm.extend(tone(ms(60), 0.5)); // thump
        pcm.extend(silence(ms(1200)));
        let speech_at = pcm.len();
        pcm.extend(tone(ms(800), 0.3));
        pcm.extend(silence(ms(1500)));
        let out = EnergyVad::default().trim(&pcm).expect("speech");
        let start = (out.as_ptr() as usize - pcm.as_ptr() as usize) / 4;
        assert!(
            start.abs_diff(speech_at - ms(200)) <= FRAME,
            "start {start}"
        );
        assert!(out.len().abs_diff(ms(800) + 2 * ms(200)) <= FRAME);
    }

    #[test]
    fn short_gaps_within_speech_are_bridged() {
        let mut pcm = silence(ms(500));
        pcm.extend(tone(ms(300), 0.3));
        pcm.extend(silence(ms(150)));
        pcm.extend(tone(ms(300), 0.3));
        pcm.extend(silence(ms(500)));
        let out = EnergyVad::default().trim(&pcm).expect("speech");
        assert!(out.len().abs_diff(ms(750) + 2 * ms(200)) <= FRAME);
    }

    #[test]
    fn continuous_soft_speech_is_detected() {
        // About -35 dBFS RMS (amplitude 0.025), no pauses.
        let pcm = tone(ms(1000), 0.025);
        assert!(EnergyVad::default().trim(&pcm).is_some());
    }

    #[test]
    fn nan_and_short_input_are_safe() {
        let vad = EnergyVad::default();
        assert!(vad.trim(&vec![f32::NAN; ms(500)]).is_none());
        assert!(vad.trim(&vec![f32::INFINITY; ms(500)]).is_none());
        assert!(vad.trim(&[0.5; 100]).is_none());
        let mut pcm = tone(ms(500), 0.3);
        pcm[10] = f32::NAN;
        assert!(vad.trim(&pcm).is_some());
    }
}
