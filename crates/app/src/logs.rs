//! File logging (daily rotation, 7 files) and the "Export logs" bundle.
//!
//! Only log files are exported; config and history are never included (privacy).

use std::path::{Path, PathBuf};

use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

const PREFIX: &str = "aks_whisper";
const SUFFIX: &str = "log";
const KEEP_FILES: usize = 7;

/// Cap on an exported bundle: the newest 20 MB of log text.
pub const EXPORT_CAP: u64 = 20 * 1024 * 1024;

/// Install the global subscriber: stderr plus a rolling file (no ANSI, blocking writes so
/// nothing is lost on exit or crash). `RUST_LOG` sets the level, default `info`. If the file
/// cannot be opened, stderr logging still works. Also installs the panic hook.
pub fn init() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let stderr = tracing_subscriber::fmt::layer().with_writer(std::io::stderr);
    let (file, file_err) = match open_appender() {
        Ok(a) => (
            Some(
                tracing_subscriber::fmt::layer()
                    .with_ansi(false)
                    .with_writer(a),
            ),
            None,
        ),
        Err(e) => (None, Some(e)),
    };
    tracing_subscriber::registry()
        .with(filter)
        .with(stderr)
        .with(file)
        .init();
    if let Some(e) = file_err {
        tracing::warn!("file logging disabled: {e}");
    }
    install_panic_hook();
}

fn open_appender() -> Result<RollingFileAppender, String> {
    let dir = aks_core::config::log_dir().ok_or("no log directory")?;
    RollingFileAppender::builder()
        .rotation(Rotation::DAILY)
        .filename_prefix(PREFIX)
        .filename_suffix(SUFFIX)
        .max_log_files(KEEP_FILES)
        .build(&dir)
        .map_err(|e| format!("{}: {e}", dir.display()))
}

fn install_panic_hook() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "(non-string payload)".into());
        let loc = info
            .location()
            .map(|l| format!("{}:{}", l.file(), l.line()))
            .unwrap_or_else(|| "unknown".into());
        tracing::error!("panic: {msg} at {loc}");
        default(info);
    }));
}

/// Log files in `dir`, oldest first (the date in the name sorts chronologically).
fn log_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n.starts_with(&format!("{PREFIX}.")) && n.ends_with(&format!(".{SUFFIX}"))
                })
        })
        .collect();
    files.sort();
    files
}

/// Build the export text: `header`, then every log file oldest to newest, each preceded by
/// `===== <name> =====`, keeping at most the newest `cap` bytes of log content. No files
/// gives the header plus `(no log files)`.
pub fn build_export(dir: &Path, header: &str, cap: u64) -> String {
    let mut out = String::from(header);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    let files = log_files(dir);
    if files.is_empty() {
        out.push_str("\n(no log files)\n");
        return out;
    }
    // Walk newest to oldest while the budget lasts; the first (newest) file is truncated
    // to its tail if it alone exceeds the cap.
    let mut budget = cap;
    let mut parts: Vec<(String, Vec<u8>)> = Vec::new();
    for path in files.iter().rev() {
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let len = bytes.len() as u64;
        if len <= budget {
            budget -= len;
            parts.push((name, bytes));
        } else {
            if parts.is_empty() {
                let tail = bytes[bytes.len() - budget as usize..].to_vec();
                parts.push((name, tail));
            }
            break;
        }
    }
    for (name, bytes) in parts.into_iter().rev() {
        out.push_str(&format!("\n===== {name} =====\n"));
        out.push_str(&String::from_utf8_lossy(&bytes));
        if !out.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

/// Header for an export: app version, OS/arch and the log directory.
pub fn export_header(dir: &Path) -> String {
    format!(
        "aks_whisper logs\nversion: {}\nos: {} {}\nlog dir: {}\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        dir.display()
    )
}

/// Build and write the export to `dest`.
pub fn export_to(dest: &Path) -> Result<(), String> {
    let dir = aks_core::config::log_dir().ok_or("no log directory on this system")?;
    let text = build_export(&dir, &export_header(&dir), EXPORT_CAP);
    aks_core::fsutil::write_atomic(dest, text.as_bytes())
        .map_err(|e| format!("could not write {}: {e}", dest.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, name: &str, body: &str) {
        std::fs::write(dir.join(name), body).unwrap();
    }

    #[test]
    fn export_concatenates_oldest_to_newest() {
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "aks_whisper.2026-01-03.log", "three\n");
        write(d.path(), "aks_whisper.2026-01-01.log", "one\n");
        write(d.path(), "aks_whisper.2026-01-02.log", "two\n");
        write(d.path(), "config.toml", "SECRET\n");
        let s = build_export(d.path(), "HEADER", 1 << 20);
        assert!(s.starts_with("HEADER\n"));
        let a = s
            .find("===== aks_whisper.2026-01-01.log =====\none")
            .unwrap();
        let b = s
            .find("===== aks_whisper.2026-01-02.log =====\ntwo")
            .unwrap();
        let c = s
            .find("===== aks_whisper.2026-01-03.log =====\nthree")
            .unwrap();
        assert!(a < b && b < c);
        assert!(!s.contains("SECRET"));
    }

    #[test]
    fn export_cap_keeps_newest() {
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "aks_whisper.2026-01-01.log", "old-old-old\n");
        write(d.path(), "aks_whisper.2026-01-02.log", "new\n");
        let s = build_export(d.path(), "H", 6);
        assert!(s.contains("new"));
        assert!(!s.contains("old-old"));
        assert!(!s.contains("2026-01-01"));
        // A single oversized newest file keeps its tail.
        let d2 = tempfile::tempdir().unwrap();
        write(d2.path(), "aks_whisper.2026-01-01.log", "0123456789\n");
        let s = build_export(d2.path(), "H", 4);
        assert!(s.ends_with("789\n") && !s.contains("0123"));
    }

    #[test]
    fn export_without_files() {
        let d = tempfile::tempdir().unwrap();
        let s = build_export(d.path(), "HEADER", 100);
        assert!(s.starts_with("HEADER\n") && s.contains("(no log files)"));
        let s = build_export(&d.path().join("missing"), "HEADER", 100);
        assert!(s.contains("(no log files)"));
    }
}
