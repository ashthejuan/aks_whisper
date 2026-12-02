//! WAV reading and writing via hound.

use std::path::Path;

use anyhow::{Context, Result, bail};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

use crate::capture::Captured;

/// Read a WAV file (int 8/16/24/32 or float) into interleaved f32.
pub fn read_wav(path: impl AsRef<Path>) -> Result<Captured> {
    let path = path.as_ref();
    let mut reader =
        WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = reader.spec();
    let samples = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .context("reading float samples")?,
        (SampleFormat::Int, bits @ (8 | 16 | 24 | 32)) => {
            let scale = (1u64 << (bits - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<Vec<_>, _>>()
                .context("reading int samples")?
        }
        (fmt, bits) => bail!("unsupported WAV format: {fmt:?} {bits}-bit"),
    };
    Ok(Captured {
        samples,
        sample_rate: spec.sample_rate,
        channels: spec.channels,
    })
}

/// Write mono 32-bit float WAV.
pub fn write_wav(path: impl AsRef<Path>, samples: &[f32], sample_rate: u32) -> Result<()> {
    let path = path.as_ref();
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut w =
        WavWriter::create(path, spec).with_context(|| format!("creating {}", path.display()))?;
    for &s in samples {
        w.write_sample(s).context("writing sample")?;
    }
    w.finalize().context("finalizing wav")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let path = std::env::temp_dir().join(format!("aks_audio_rt_{}.wav", std::process::id()));
        let data: Vec<f32> = (0..1000).map(|i| (i as f32 / 1000.0) - 0.5).collect();
        write_wav(&path, &data, 16_000).unwrap();
        let c = read_wav(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!((c.sample_rate, c.channels), (16_000, 1));
        assert_eq!(c.samples, data);
    }

    #[test]
    fn reads_int16() {
        let path = std::env::temp_dir().join(format!("aks_audio_i16_{}.wav", std::process::id()));
        let spec = WavSpec {
            channels: 1,
            sample_rate: 8000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut w = WavWriter::create(&path, spec).unwrap();
        w.write_sample(16384i16).unwrap();
        w.finalize().unwrap();
        let c = read_wav(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(c.samples, vec![0.5]);
    }

    fn write_int(name: &str, bits: u16, vals: &[i32]) -> Captured {
        let path =
            std::env::temp_dir().join(format!("aks_audio_{name}_{}.wav", std::process::id()));
        let spec = WavSpec {
            channels: 1,
            sample_rate: 8000,
            bits_per_sample: bits,
            sample_format: SampleFormat::Int,
        };
        let mut w = WavWriter::create(&path, spec).unwrap();
        for &v in vals {
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
        let c = read_wav(&path).unwrap();
        std::fs::remove_file(&path).ok();
        c
    }

    #[test]
    fn reads_int8_24_32_scaling() {
        assert_eq!(write_int("i8", 8, &[64, -128]).samples, vec![0.5, -1.0]);
        assert_eq!(
            write_int("i24", 24, &[4_194_304, -8_388_608]).samples,
            vec![0.5, -1.0]
        );
        assert_eq!(
            write_int("i32", 32, &[1 << 30, i32::MIN]).samples,
            vec![0.5, -1.0]
        );
    }
}
