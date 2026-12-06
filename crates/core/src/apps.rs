//! Per-app rewrite modes: which apps force which mode.

use crate::config::AppStylesConfig;
use crate::llm::RewriteMode;

/// Apps that default to Raw: terminals, code editors and IDEs (macOS bundle ids and Windows
/// exe names; the list is OS-independent).
pub const DEFAULT_APP_RULES: &[&str] = &[
    "com.apple.Terminal",
    "com.googlecode.iterm2",
    "dev.warp.Warp-Stable",
    "com.mitchellh.ghostty",
    "net.kovidgoyal.kitty",
    "org.alacritty",
    "com.github.wez.wezterm",
    "com.microsoft.VSCode",
    "com.microsoft.VSCodeInsiders",
    "com.todesktop.230313mzl4w4u92", // Cursor
    "dev.zed.Zed",
    "com.jetbrains.*",
    "com.apple.dt.Xcode",
    "com.sublimetext.4",
    "WindowsTerminal.exe",
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "wezterm-gui.exe",
    "alacritty.exe",
    "Code.exe",
    "Cursor.exe",
    "devenv.exe",
    "idea64.exe",
    "pycharm64.exe",
    "webstorm64.exe",
    "rider64.exe",
    "clion64.exe",
    "goland64.exe",
    "sublime_text.exe",
];

/// Whether `app` matches `pattern`: trimmed, ASCII case-insensitive; a trailing `*` makes
/// it a prefix match, otherwise the match is exact.
pub fn app_matches(pattern: &str, app: &str) -> bool {
    let (pattern, app) = (pattern.trim(), app.trim());
    if pattern.is_empty() {
        return false;
    }
    match pattern.strip_suffix('*') {
        Some(prefix) => {
            app.len() >= prefix.len()
                && app.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
        }
        None => pattern.eq_ignore_ascii_case(app),
    }
}

impl AppStylesConfig {
    /// The mode for a dictation started in `app`: the first matching rule, else `global`.
    pub fn resolve(&self, app: Option<&str>, global: RewriteMode) -> RewriteMode {
        let Some(app) = app.filter(|_| self.enabled) else {
            return global;
        };
        self.rules
            .iter()
            .find(|r| app_matches(&r.app, app))
            .map_or(global, |r| r.mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AppRule;

    #[test]
    fn matching() {
        assert!(app_matches("com.apple.Terminal", "com.apple.Terminal"));
        assert!(app_matches("com.apple.terminal", "COM.APPLE.TERMINAL"));
        assert!(app_matches("  cmd.exe ", "cmd.exe\n"));
        assert!(!app_matches("com.apple.Term", "com.apple.Terminal"));
        assert!(app_matches("com.jetbrains.*", "com.jetbrains.intellij"));
        assert!(app_matches("com.JetBrains.*", "com.jetbrains."));
        assert!(!app_matches("com.jetbrains.*", "com.jetbrain"));
        assert!(!app_matches("", "x"));
        assert!(app_matches("*", "anything"));
        // Non-ASCII must not panic on a char boundary.
        assert!(!app_matches("é*", "e"));
        assert!(app_matches("é*", "ébc"));
    }

    #[test]
    fn resolve_rules() {
        let cfg = AppStylesConfig {
            enabled: true,
            rules: vec![
                AppRule {
                    app: "a.b".into(),
                    mode: RewriteMode::Clean,
                },
                AppRule {
                    app: "a.*".into(),
                    mode: RewriteMode::Structured,
                },
            ],
        };
        assert_eq!(
            cfg.resolve(Some("a.b"), RewriteMode::Raw),
            RewriteMode::Clean
        );
        assert_eq!(
            cfg.resolve(Some("a.c"), RewriteMode::Raw),
            RewriteMode::Structured
        );
        assert_eq!(cfg.resolve(Some("z"), RewriteMode::Raw), RewriteMode::Raw);
        assert_eq!(cfg.resolve(None, RewriteMode::Clean), RewriteMode::Clean);
        let off = AppStylesConfig {
            enabled: false,
            ..cfg
        };
        assert_eq!(off.resolve(Some("a.b"), RewriteMode::Raw), RewriteMode::Raw);
    }

    #[test]
    fn defaults_are_raw_and_enabled() {
        let d = AppStylesConfig::default();
        assert!(d.enabled);
        assert_eq!(d.rules.len(), DEFAULT_APP_RULES.len());
        assert!(d.rules.iter().all(|r| r.mode == RewriteMode::Raw));
        assert_eq!(
            d.resolve(Some("com.apple.Terminal"), RewriteMode::Clean),
            RewriteMode::Raw
        );
        assert_eq!(
            d.resolve(Some("com.tinyspeck.slackmacgap"), RewriteMode::Clean),
            RewriteMode::Clean
        );
    }
}
