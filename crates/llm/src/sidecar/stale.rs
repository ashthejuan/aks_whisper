//! Pidfile bookkeeping and cleanup of a `llama-server` orphaned by an app crash.
//!
//! Windows ties the child to the app with a kill-on-close Job Object. Unix has no
//! kill-on-parent-death, so a crashed app (SIGKILL, abort, power-cut-then-resume) leaves its
//! server running with the model in RAM. The sidecar therefore records `"<pid>\n<binary>\n"`
//! in a pidfile and the app calls [`kill_stale`] at startup to clean up after a previous run.

use std::path::Path;

/// Write `"<pid>\n<binary>\n"` to `path` (temp file in the same dir, then rename). Returns
/// whether it worked; failures are logged, never fatal.
pub(super) fn write(path: &Path, pid: u32, binary: &Path) -> bool {
    let result = (|| -> std::io::Result<()> {
        let dir = path
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(dir)?;
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(format!(".{pid}.tmp"));
        let tmp = std::path::PathBuf::from(tmp);
        let body = format!("{pid}\n{}\n", binary.display());
        std::fs::write(&tmp, body)?;
        std::fs::rename(&tmp, path).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
    })();
    if let Err(e) = &result {
        tracing::warn!(
            "couldn't write llama-server pidfile {}: {e}",
            path.display()
        );
    }
    result.is_ok()
}

/// Remove the pidfile if it still names `pid` (a newer server may have replaced it).
pub(super) fn remove_if_pid(path: &Path, pid: u32) {
    if parse(path).is_some_and(|(p, _)| p == pid)
        && let Err(e) = std::fs::remove_file(path)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(
            "couldn't remove llama-server pidfile {}: {e}",
            path.display()
        );
    }
}

/// `(pid, binary)` from a pidfile; `None` when absent or malformed.
fn parse(path: &Path) -> Option<(u32, String)> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    let pid: u32 = lines.next()?.trim().parse().ok()?;
    // `kill` takes a signed pid; anything larger would wrap to a process group.
    if pid > i32::MAX as u32 {
        return None;
    }
    let binary = lines.next()?.trim_end().to_string();
    (!binary.is_empty()).then_some((pid, binary))
}

/// Kill a `llama-server` left running by a previous app run that crashed, as recorded in
/// `pidfile`, and remove the file. Returns the pid it killed.
///
/// On unix the process is only killed when it is alive and its command line (`ps`) starts
/// with the recorded binary path, so a recycled pid is never hit. It gets SIGTERM, then
/// SIGKILL after 1 s. A missing or malformed file, a dead pid or a different command gives
/// `None`. The file is removed in every case. Pids 0 and 1 and our own are never killed.
/// On Windows the Job Object already kills the server with the app, so this only removes
/// the file and returns `None`. Never panics.
///
/// It cannot tell an orphan from a live server of another running instance that shares the
/// pidfile; the app runs single-instance, so that does not happen.
pub fn kill_stale(pidfile: &Path) -> Option<u32> {
    let killed = kill_recorded(pidfile);
    if let Err(e) = std::fs::remove_file(pidfile)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!("couldn't remove stale pidfile {}: {e}", pidfile.display());
    }
    killed
}

#[cfg(not(unix))]
fn kill_recorded(_pidfile: &Path) -> Option<u32> {
    None
}

#[cfg(unix)]
fn kill_recorded(pidfile: &Path) -> Option<u32> {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let Some((pid, binary)) = parse(pidfile) else {
        tracing::debug!("no usable stale pidfile at {}", pidfile.display());
        return None;
    };
    if pid <= 1 || pid == std::process::id() {
        tracing::debug!(pid, "ignoring stale pidfile naming a protected pid");
        return None;
    }
    let signal = |args: &[&str]| -> bool {
        Command::new("/bin/kill")
            .args(args)
            .arg(pid.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    };
    let alive = || signal(&["-0"]);
    if !alive() {
        tracing::debug!(pid, "stale llama-server already gone");
        return None;
    }
    let command = Command::new("/bin/ps")
        .args(["-p", &pid.to_string(), "-o", "command="])
        .stderr(Stdio::null())
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    // Whole-path match: `/x/llama-server` must not match `/x/llama-server2`.
    let matches = command == binary || command.starts_with(&format!("{binary} "));
    if !matches {
        tracing::info!(
            pid,
            "pid from the stale pidfile is a different program; leaving it"
        );
        return None;
    }
    tracing::info!(pid, "killing llama-server orphaned by a previous run");
    signal(&[]);
    let deadline = Instant::now() + Duration::from_secs(1);
    while Instant::now() < deadline && alive() {
        std::thread::sleep(Duration::from_millis(20));
    }
    if alive() {
        signal(&["-9"]);
    }
    Some(pid)
}
