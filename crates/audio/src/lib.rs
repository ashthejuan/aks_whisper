//! Audio capture, conversion, VAD and WAV I/O.

pub mod capture;
pub mod convert;
pub mod mic;
pub mod vad;
pub mod wav;

pub use capture::{Captured, Recorder};
pub use mic::{
    MicConfig, MicDevice, MicProbe, Microphone, default_input_device_name, list_input_devices,
    normalize_level,
};
pub use vad::{EnergyVad, VadConfig};
