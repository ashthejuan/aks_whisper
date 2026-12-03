//! Fallback for operating systems without a key hook implementation.

use std::sync::mpsc::Sender;
use std::time::Duration;

use super::{HookKey, Msg};

/// No keys are supported.
pub(super) fn supports(_key: HookKey) -> bool {
    false
}

/// Key state is unknown.
pub(super) fn key_is_down(_key: HookKey) -> Option<bool> {
    None
}

/// Never constructed.
pub(super) struct Backend;

impl Backend {
    /// Always fails.
    pub(super) fn start(_tx: Sender<Msg>) -> anyhow::Result<Self> {
        anyhow::bail!("push-to-talk key hooks are only supported on macOS and Windows")
    }

    /// No-op.
    pub(super) fn stop(self, _timeout: Duration) {}
}
