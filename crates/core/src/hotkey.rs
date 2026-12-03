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
        if s.contains('+') {
            if s.split('+').any(|p| p.trim().is_empty()) {
                return Err(anyhow!("invalid hotkey combo: {s:?}"));
            }
            return Ok(Self::Combo(s.to_string()));
        }
        Ok(ModifierKey::from_alias(s).map_or_else(|| Self::Combo(s.to_string()), Self::Modifier))
    }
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
