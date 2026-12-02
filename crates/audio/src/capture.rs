//! Microphone capture via cpal.

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, Stream, StreamConfig};

/// Raw interleaved audio as captured from the device.
#[derive(Debug, Clone)]
pub struct Captured {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

type Buffer = Arc<Mutex<Vec<f32>>>;

/// An active recording on the default input device.
///
/// `Send` on macOS (CoreAudio) and Windows (WASAPI), so it can be moved to or stored on
/// another thread. cpal does not guarantee `Send` on every host, so other targets may
/// need a dedicated audio thread.
pub struct Recorder {
    stream: Stream,
    buffer: Buffer,
    sample_rate: u32,
    channels: u16,
}

impl Recorder {
    /// Open the default input device and start recording immediately.
    pub fn start() -> Result<Recorder> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| anyhow!("no default input device"))?;
        let name = device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "<unknown>".to_string());
        let supported = device
            .default_input_config()
            .context("querying default input config")?;
        let format = supported.sample_format();
        let config = supported.config();
        tracing::info!(device = %name, ?config, ?format, "starting capture");

        let buffer: Buffer = Arc::new(Mutex::new(Vec::new()));
        let stream = build_stream(&device, &config, format, buffer.clone())?;
        stream.play().context("starting input stream")?;
        Ok(Recorder {
            stream,
            buffer,
            sample_rate: config.sample_rate,
            channels: config.channels,
        })
    }

    /// Stop recording and return everything captured so far.
    pub fn stop(self) -> Result<Captured> {
        if let Err(e) = self.stream.pause() {
            tracing::warn!(error = %e, "pausing stream failed");
        }
        drop(self.stream);
        let samples = match self.buffer.lock() {
            Ok(mut g) => std::mem::take(&mut *g),
            Err(p) => std::mem::take(&mut *p.into_inner()),
        };
        Ok(Captured {
            samples,
            sample_rate: self.sample_rate,
            channels: self.channels,
        })
    }
}

fn build_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    buffer: Buffer,
) -> Result<Stream> {
    match format {
        SampleFormat::F32 => build_typed::<f32>(device, config, buffer),
        SampleFormat::I16 => build_typed::<i16>(device, config, buffer),
        SampleFormat::U16 => build_typed::<u16>(device, config, buffer),
        other => Err(anyhow!("unsupported input sample format: {other:?}")),
    }
}

fn build_typed<T>(device: &cpal::Device, config: &StreamConfig, buffer: Buffer) -> Result<Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let on_data = move |data: &[T], _: &cpal::InputCallbackInfo| {
        // Never panic or block long on the audio thread; drop on a poisoned lock.
        if let Ok(mut buf) = buffer.lock() {
            buf.extend(data.iter().map(|s| s.to_sample::<f32>()));
        }
    };
    let on_err = |e: cpal::Error| tracing::error!(error = %e, "input stream error");
    device
        .build_input_stream(*config, on_data, on_err, None)
        .context("building input stream")
}

#[cfg(all(test, any(target_os = "macos", target_os = "windows")))]
mod tests {
    #[test]
    fn recorder_is_send_on_target_platforms() {
        fn assert_send<T: Send>() {}
        assert_send::<super::Recorder>();
    }
}
