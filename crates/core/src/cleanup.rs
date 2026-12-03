//! Deterministic transcript cleanup.

/// Clean a raw transcript: strip whisper non-speech annotations (`[BLANK_AUDIO]`,
/// `(silence)`, `[ Music ]`...), trim and collapse whitespace. `None` if nothing remains.
pub fn clean_transcript(raw: &str) -> Option<String> {
    let stripped = strip_annotations(raw);
    let collapsed = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
    (!collapsed.is_empty()).then_some(collapsed)
}

/// Non-speech words whisper emits inside parentheses.
const PAREN_NOISE: [&str; 8] = [
    "silence",
    "music",
    "blank_audio",
    "noise",
    "applause",
    "laughter",
    "inaudible",
    "static",
];

/// Square brackets are always annotations; parentheses only for known noise words, so real
/// parenthetical speech survives.
fn is_annotation(close: char, inner: &str) -> bool {
    if inner.contains(['[', '(', '\n']) {
        return false;
    }
    close == ']' || PAREN_NOISE.contains(&inner.trim().to_ascii_lowercase().as_str())
}

/// Remove every complete `[...]` or `(...)` group (no nesting, no newlines inside).
fn strip_annotations(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find(['[', '(']) {
        out.push_str(&rest[..i]);
        let close = if rest[i..].starts_with('[') { ']' } else { ')' };
        let tail = &rest[i + 1..];
        match tail.find(close) {
            Some(j) if is_annotation(close, &tail[..j]) => {
                // Keep separation between the words on either side.
                out.push(' ');
                rest = &tail[j + 1..];
            }
            _ => {
                out.push_str(&rest[i..=i]);
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_and_collapses() {
        assert_eq!(
            clean_transcript("  hello   \n world ").as_deref(),
            Some("hello world")
        );
    }

    #[test]
    fn annotations_only_is_none() {
        for s in [
            "[BLANK_AUDIO]",
            "(silence)",
            "[ Silence ]",
            " [Music] ",
            "[Music] (silence)",
            "",
            "   ",
        ] {
            assert_eq!(clean_transcript(s), None, "{s:?}");
        }
    }

    #[test]
    fn annotations_inline_removed() {
        assert_eq!(
            clean_transcript("hello [Music] world").as_deref(),
            Some("hello world")
        );
        assert_eq!(
            clean_transcript("[BLANK_AUDIO] hi there.").as_deref(),
            Some("hi there.")
        );
    }

    #[test]
    fn real_parentheses_kept() {
        assert_eq!(
            clean_transcript("go (see above) now").as_deref(),
            Some("go (see above) now")
        );
    }

    #[test]
    fn unbalanced_kept() {
        assert_eq!(clean_transcript("a (b").as_deref(), Some("a (b"));
        assert_eq!(clean_transcript("x ] y").as_deref(), Some("x ] y"));
    }
}
