//! API keys for remote endpoints, kept in the OS keychain (macOS Keychain, Windows
//! Credential Manager). Service `dev.aks.whisper`, user = the model entry id.
//!
//! Keys never touch the config file or the log. All functions block (the OS may show a
//! prompt): call them off the main thread and outside async tasks.

/// Keychain service name (matches the bundle identifier).
pub const SERVICE: &str = "dev.aks.whisper";

/// What to do with the stored key when an endpoint is (re-)added.
#[derive(Clone, PartialEq, Eq)]
pub enum KeyAction {
    /// Store this key (replacing any previous one).
    Set(String),
    /// Leave the keychain alone: an existing key stays, otherwise there is none.
    Keep,
}

impl std::fmt::Debug for KeyAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Set(_) => f.write_str("Set(<redacted>)"),
            Self::Keep => f.write_str("Keep"),
        }
    }
}

/// Decide what to do with a key typed by the user. `None`, empty or blank means "no key
/// given", which keeps a key already stored for the same endpoint.
pub fn key_action(input: Option<&str>) -> KeyAction {
    match input.map(str::trim) {
        Some(k) if !k.is_empty() => KeyAction::Set(k.to_string()),
        _ => KeyAction::Keep,
    }
}

fn entry(id: &str) -> Result<keyring::Entry, String> {
    if id.is_empty() {
        return Err("missing model id for the API key".into());
    }
    keyring::Entry::new(SERVICE, id).map_err(|e| format!("Keychain unavailable: {e}"))
}

/// Store `key` for entry `id`, replacing any previous key.
pub fn set_api_key(id: &str, key: &str) -> Result<(), String> {
    entry(id)?
        .set_password(key)
        .map_err(|e| format!("Couldn't save the API key in the keychain: {e}"))
}

/// The key stored for entry `id`, if any.
pub fn get_api_key(id: &str) -> Result<Option<String>, String> {
    match entry(id)?.get_password() {
        Ok(k) => Ok(Some(k)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(format!("Couldn't read the API key from the keychain: {e}")),
    }
}

/// Delete the key stored for entry `id`. A missing key is not an error.
pub fn delete_api_key(id: &str) -> Result<(), String> {
    match entry(id)?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(format!(
            "Couldn't delete the API key from the keychain: {e}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blank_keys_keep_the_stored_one() {
        assert_eq!(key_action(None), KeyAction::Keep);
        assert_eq!(key_action(Some("")), KeyAction::Keep);
        assert_eq!(key_action(Some("   ")), KeyAction::Keep);
        assert_eq!(key_action(Some(" sk-1 ")), KeyAction::Set("sk-1".into()));
    }

    #[test]
    fn empty_id_is_rejected_before_touching_the_keychain() {
        assert!(set_api_key("", "k").is_err());
        assert!(get_api_key("").is_err());
        assert!(delete_api_key("").is_err());
    }

    #[test]
    fn debug_never_prints_the_key() {
        assert_eq!(
            format!("{:?}", key_action(Some("sk-secret"))),
            "Set(<redacted>)"
        );
    }
}
