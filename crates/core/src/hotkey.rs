//! Hotkey trigger parsing.

use std::fmt;

use anyhow::{Result, anyhow, bail};

/// A physical modifier key usable as a push-to-talk trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModifierKey {
    LeftCtrl,
    RightCtrl,
    LeftShift,
    RightShift,
    LeftAlt,
    RightAlt,
    LeftMeta,
    RightMeta,
    Fn,
}

impl ModifierKey {
    /// Canonical name (round-trips through [`Trigger::parse`]).
    pub fn name(self) -> &'static str {
        match self {
            Self::LeftCtrl => "LeftCtrl",
            Self::RightCtrl => "RightCtrl",
            Self::LeftShift => "LeftShift",
            Self::RightShift => "RightShift",
            Self::LeftAlt => "LeftAlt",
            Self::RightAlt => "RightAlt",
            Self::LeftMeta => "LeftMeta",
            Self::RightMeta => "RightMeta",
            Self::Fn => "Fn",
        }
    }

    fn from_alias(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "leftctrl" | "leftcontrol" => Self::LeftCtrl,
            "rightctrl" | "rightcontrol" => Self::RightCtrl,
            "leftshift" => Self::LeftShift,
            "rightshift" => Self::RightShift,
            "leftoption" | "leftalt" => Self::LeftAlt,
            "rightoption" | "rightalt" | "altgr" => Self::RightAlt,
            "leftcmd" | "leftcommand" | "leftmeta" | "leftwin" | "leftsuper" => Self::LeftMeta,
            "rightcmd" | "rightcommand" | "rightmeta" | "rightwin" | "rightsuper" => {
                Self::RightMeta
            }
            "fn" => Self::Fn,
            _ => return None,
        })
    }
}

/// What the user presses to dictate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Trigger {
    /// A lone modifier key, observed through a low-level hook.
    Modifier(ModifierKey),
    /// An accelerator string for `tauri-plugin-global-shortcut`, e.g. `Ctrl+Shift+Space`.
    Combo(String),
}

impl Trigger {
    /// Parse a trigger from its config string.
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim();
        if s.is_empty() {
            bail!("hotkey must not be empty");
        }
        if let Some(m) = ModifierKey::from_alias(s) {
            return Ok(Self::Modifier(m));
        }
        validate_combo(s)?;
        Ok(Self::Combo(s.to_string()))
    }
}

/// Exactly the modifier words `tauri-plugin-global-shortcut` (global-hotkey) accepts.
const COMBO_MODIFIERS: [&str; 12] = [
    "ctrl",
    "control",
    "cmd",
    "command",
    "super",
    "alt",
    "option",
    "shift",
    "cmdorctrl",
    "cmdorcontrol",
    "commandorctrl",
    "commandorcontrol",
];

fn is_combo_modifier(part: &str) -> bool {
    COMBO_MODIFIERS.contains(&part.to_ascii_lowercase().as_str())
}

/// `F1`..`F24`.
fn is_function_key(s: &str) -> bool {
    let up = s.to_ascii_uppercase();
    up.strip_prefix('F')
        .and_then(|n| n.parse::<u8>().ok())
        .is_some_and(|n| (1..=24).contains(&n))
}

/// A combo needs at least one modifier plus a final non-modifier key, or be a lone F-key.
fn validate_combo(s: &str) -> Result<()> {
    if !s.contains('+') {
        if is_function_key(s) {
            return Ok(());
        }
        if is_combo_modifier(s) {
            bail!(
                "{s:?} is ambiguous; use LeftCtrl/RightCtrl, LeftAlt/RightAlt (Option), LeftMeta/RightMeta (Cmd) or LeftShift/RightShift"
            );
        }
        bail!("hotkey {s:?} needs a modifier (e.g. Ctrl+{s}) or must be F1-F24");
    }
    let parts: Vec<&str> = s.split('+').map(str::trim).collect();
    if parts.iter().any(|p| p.is_empty()) {
        return Err(anyhow!("invalid hotkey combo: {s:?}"));
    }
    let (key, mods) = parts.split_last().ok_or_else(|| anyhow!("empty hotkey"))?;
    if is_combo_modifier(key) {
        bail!("hotkey combo {s:?} must end with a non-modifier key");
    }
    if !mods.iter().any(|m| is_combo_modifier(m)) {
        bail!("hotkey combo {s:?} must include a modifier (Ctrl, Alt, Shift, Cmd...)");
    }
    Ok(())
}

impl fmt::Display for Trigger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Modifier(m) => f.write_str(m.name()),
            Self::Combo(c) => f.write_str(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases() {
        for (s, m) in [
            ("RightOption", ModifierKey::RightAlt),
            ("altgr", ModifierKey::RightAlt),
            ("LeftCommand", ModifierKey::LeftMeta),
            ("rightwin", ModifierKey::RightMeta),
            ("RIGHTCONTROL", ModifierKey::RightCtrl),
            ("Fn", ModifierKey::Fn),
        ] {
            assert_eq!(Trigger::parse(s).unwrap(), Trigger::Modifier(m), "{s}");
        }
    }

    #[test]
    fn combos() {
        assert_eq!(
            Trigger::parse("Ctrl+Shift+Space").unwrap(),
            Trigger::Combo("Ctrl+Shift+Space".into())
        );
        assert_eq!(Trigger::parse("F13").unwrap(), Trigger::Combo("F13".into()));
        assert!(Trigger::parse("Ctrl+").is_err());
        assert!(Trigger::parse("Ctrl+Shift").is_err());
        assert!(Trigger::parse("a").is_err());
        assert!(Trigger::parse("Shift+Alt+F1").is_ok());
        assert!(Trigger::parse("F24").is_ok());
        assert!(Trigger::parse("F25").is_err());
        assert!(Trigger::parse("CmdOrCtrl+Space").is_ok());
        assert!(Trigger::parse("CommandOrCtrl+Space").is_ok());
        // `Meta` is not a combo modifier for the shortcut plugin.
        assert!(Trigger::parse("Meta+K").is_err());
        assert!(Trigger::parse("Space+A").is_err());
        for bare in ["Option", "Cmd", "Shift", "Ctrl"] {
            let e = Trigger::parse(bare).unwrap_err().to_string();
            assert!(e.contains("LeftCtrl"), "{e}");
        }
        assert!(Trigger::parse("  ").is_err());
    }

    #[test]
    fn display_round_trips() {
        for m in [
            ModifierKey::LeftCtrl,
            ModifierKey::RightCtrl,
            ModifierKey::LeftShift,
            ModifierKey::RightShift,
            ModifierKey::LeftAlt,
            ModifierKey::RightAlt,
            ModifierKey::LeftMeta,
            ModifierKey::RightMeta,
            ModifierKey::Fn,
        ] {
            let t = Trigger::Modifier(m);
            assert_eq!(Trigger::parse(&t.to_string()).unwrap(), t);
        }
        let c = Trigger::Combo("Ctrl+A".into());
        assert_eq!(Trigger::parse(&c.to_string()).unwrap(), c);
    }
}
