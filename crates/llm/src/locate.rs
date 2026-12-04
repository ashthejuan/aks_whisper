//! Find the `llama-server` binary that serves local `.gguf` models.

use std::path::{Path, PathBuf};

/// Env var that points straight at a `llama-server` binary (highest priority).
pub const SERVER_ENV: &str = "AKS_LLAMA_SERVER";

/// File name of the server binary on this OS.
pub fn server_file_name() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

/// Find `llama-server`; the first existing file wins, in this order:
///
/// 1. the `AKS_LLAMA_SERVER` env var (must name an existing file);
/// 2. `<dir>/llama-server` for each of `extra_dirs` (the app passes its `llama/` resource dir);
/// 3. next to the running executable: `<exe_dir>/`, `<exe_dir>/llama/`,
///    `<exe_dir>/../Resources/llama/` (macOS bundle);
/// 4. debug builds only: the dev checkout's `crates/app/binaries/llama/` (filled by
///    `scripts/fetch-llama-server.sh`);
/// 5. absolute `PATH` entries (for example Homebrew's `llama-server`); relative entries are
///    skipped so the current directory can't supply the binary.
pub fn find_llama_server(extra_dirs: &[PathBuf]) -> Option<PathBuf> {
    let name = server_file_name();
    from_env()
        .or_else(|| first_file(extra_dirs.iter().map(|d| d.join(name))))
        .or_else(|| first_file(beside_exe(name)))
        .or_else(|| first_file(dev_checkout_dir().map(|d| d.join(name))))
        .or_else(|| first_file(path_candidates(name)))
}

fn from_env() -> Option<PathBuf> {
    let value = std::env::var_os(SERVER_ENV)?;
    first_file([PathBuf::from(value)])
}

fn first_file(candidates: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    candidates.into_iter().find(|p| p.is_file())
}

fn beside_exe(name: &str) -> Vec<PathBuf> {
    let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
    else {
        return Vec::new();
    };
    vec![
        dir.join(name),
        dir.join("llama").join(name),
        dir.join("..").join("Resources").join("llama").join(name),
    ]
}

/// `crates/app/binaries/llama` in the checkout this crate was compiled from (debug builds
/// only: a release build must not look at the build machine's paths).
fn dev_checkout_dir() -> Option<PathBuf> {
    cfg!(debug_assertions).then(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("crates/app/binaries/llama")
    })
}

fn path_candidates(name: &str) -> Vec<PathBuf> {
    std::env::var_os("PATH")
        .map(|p| {
            std::env::split_paths(&p)
                .filter(|d| d.is_absolute())
                .map(|d| d.join(name))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_dirs_are_searched_in_order() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        std::fs::write(b.path().join(server_file_name()), b"x").unwrap();
        let dirs = [a.path().to_path_buf(), b.path().to_path_buf()];
        // The env var may be set by whoever runs the tests; only assert when it isn't.
        if std::env::var_os(SERVER_ENV).is_none() {
            assert_eq!(
                find_llama_server(&dirs),
                Some(b.path().join(server_file_name()))
            );
        }
    }

    #[test]
    fn directories_are_not_binaries() {
        let a = tempfile::tempdir().unwrap();
        std::fs::create_dir(a.path().join(server_file_name())).unwrap();
        assert_eq!(first_file([a.path().join(server_file_name())]), None);
    }
}
