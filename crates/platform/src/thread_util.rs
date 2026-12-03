//! Helpers for background threads that must never hang shutdown.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::Duration;

/// A spawned thread plus a receiver that disconnects when the thread's closure returns.
pub(crate) struct BoundedThread {
    name: &'static str,
    handle: JoinHandle<()>,
    exited: Receiver<()>,
}

/// Dropped when the thread body returns (or unwinds), which disconnects `exited`.
struct ExitGuard(#[allow(dead_code)] Sender<()>);

impl BoundedThread {
    /// Spawn `body` on a named thread.
    pub(crate) fn spawn<F>(name: &'static str, body: F) -> std::io::Result<Self>
    where
        F: FnOnce() + Send + 'static,
    {
        let (tx, exited) = mpsc::channel();
        let handle = std::thread::Builder::new()
            .name(name.to_string())
            .spawn(move || {
                let _guard = ExitGuard(tx);
                body();
            })?;
        Ok(Self {
            name,
            handle,
            exited,
        })
    }

    /// Join the thread if it exits within `timeout`; otherwise detach it and log a warning.
    pub(crate) fn join_within(self, timeout: Duration) {
        match self.exited.recv_timeout(timeout) {
            Err(RecvTimeoutError::Timeout) => {
                tracing::warn!(thread = self.name, "thread did not stop in time; detaching");
            }
            Ok(()) | Err(RecvTimeoutError::Disconnected) => {
                if self.handle.join().is_err() {
                    tracing::warn!(thread = self.name, "thread panicked");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn joins_finished_thread() {
        let t = BoundedThread::spawn("t-finish", || {}).unwrap();
        t.join_within(Duration::from_secs(1));
    }

    #[test]
    fn detaches_stuck_thread_without_hanging() {
        let (_keep, rx) = mpsc::channel::<()>();
        let t = BoundedThread::spawn("t-stuck", move || {
            let _ = rx.recv_timeout(Duration::from_secs(5));
        })
        .unwrap();
        let start = Instant::now();
        t.join_within(Duration::from_millis(50));
        assert!(start.elapsed() < Duration::from_secs(1));
    }
}
