//! Audio capture, conversion and WAV I/O.

pub mod capture;
pub mod convert;
pub mod wav;

pub use capture::{Captured, Recorder};
