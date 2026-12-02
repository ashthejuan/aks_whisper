//! Channel downmix and resampling.

use anyhow::{Context, Result};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};

use crate::capture::Captured;
use aks_core::SAMPLE_RATE;

const CHUNK: usize = 1024;

/// Average interleaved channels into mono.
pub fn downmix_to_mono(interleaved: &[f32], channels: u16) -> Vec<f32> {
    let ch = usize::from(channels.max(1));
    if ch == 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks_exact(ch)
        .map(|f| f.iter().sum::<f32>() / ch as f32)
        .collect()
}

/// Resample mono audio from `from_rate` to 16 kHz.
pub fn resample_to_16k(mono: &[f32], from_rate: u32) -> Result<Vec<f32>> {
    if from_rate == SAMPLE_RATE || mono.is_empty() {
        return Ok(mono.to_vec());
    }
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: Some(0.95),
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    let ratio = f64::from(SAMPLE_RATE) / f64::from(from_rate);
    let mut resampler = Async::<f32>::new_sinc(ratio, 1.1, &params, CHUNK, 1, FixedAsync::Input)
        .context("creating resampler")?;
    let input = InterleavedSlice::new(mono, 1, mono.len()).context("wrapping input")?;
    let out = resampler
        .process_all(&input, mono.len(), None)
        .context("resampling")?;
    Ok(out.take_data())
}

/// Convert captured audio to 16 kHz mono f32.
pub fn to_16k_mono(c: &Captured) -> Result<Vec<f32>> {
    let mono = downmix_to_mono(&c.samples, c.channels);
    resample_to_16k(&mono, c.sample_rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f32, rate: u32, secs: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin() * 0.5)
            .collect()
    }

    fn zero_crossings(x: &[f32]) -> usize {
        x.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count()
    }

    #[test]
    fn downmix_stereo() {
        let out = downmix_to_mono(&[1.0, 0.0, 0.5, 0.5, -1.0, 1.0], 2);
        assert_eq!(out, vec![0.5, 0.5, 0.0]);
    }

    #[test]
    fn resample_48k_to_16k() {
        let input = sine(440.0, 48_000, 1.0);
        let out = resample_to_16k(&input, 48_000).unwrap();
        let len = out.len() as f64;
        assert!((len - 16_000.0).abs() / 16_000.0 < 0.01, "len {len}");
        let zc = zero_crossings(&out) as f64;
        assert!((zc - 440.0).abs() / 440.0 < 0.05, "zero crossings {zc}");
    }

    #[test]
    fn passthrough_at_16k() {
        let input = sine(440.0, 16_000, 0.1);
        assert_eq!(resample_to_16k(&input, 16_000).unwrap(), input);
    }

    #[test]
    fn resample_short_input_has_expected_length_and_signal() {
        // Shorter than one resampler chunk: delay must still be trimmed.
        let input = vec![0.5f32; 300];
        let out = resample_to_16k(&input, 48_000).unwrap();
        assert_eq!(out.len(), 100);
        assert!(
            out[30..70].iter().all(|v| (v - 0.5).abs() < 0.05),
            "{out:?}"
        );
        assert_eq!(resample_to_16k(&[0.25], 48_000).unwrap().len(), 1);
        assert!(resample_to_16k(&[], 48_000).unwrap().is_empty());
    }

    #[test]
    fn zero_channels_treated_as_mono() {
        assert_eq!(downmix_to_mono(&[0.1, 0.2], 0), vec![0.1, 0.2]);
    }

    #[test]
    fn cpal_sample_scaling() {
        use cpal::Sample;
        assert_eq!(i16::MIN.to_sample::<f32>(), -1.0);
        assert_eq!(16384i16.to_sample::<f32>(), 0.5);
        assert_eq!(32768u16.to_sample::<f32>(), 0.0);
        assert_eq!(0u16.to_sample::<f32>(), -1.0);
    }
}
