//! Deterministic transcript cleanup.

/// Non-speech annotations whisper emits (compared lowercase, `_` treated as a space).
const NOISE: [&str; 28] = [
    "silence",
    "blank audio",
    "no audio",
    "music",
    "music playing",
    "upbeat music",
    "soft music",
    "gentle music",
    "dramatic music",
    "background music",
    "background noise",
    "noise",
    "static",
    "inaudible",
    "applause",
    "clapping",
    "laughter",
    "laughs",
    "laughing",
    "cough",
    "coughs",
    "coughing",
    "sigh",
    "sighs",
    "clears throat",
    "crosstalk",
    "silence.",
    "music.",
];

/// Delimiter pairs that may wrap an annotation.
const DELIMS: [(char, char); 3] = [('[', ']'), ('(', ')'), ('*', '*')];

/// Clean a raw transcript: strip whisper non-speech annotations (`[BLANK_AUDIO]`,
/// `(silence)`, `*music*`, `♪`), trim and collapse whitespace. `None` if nothing remains.
pub fn clean_transcript(raw: &str) -> Option<String> {
    let stripped = strip_annotations(&raw.replace('♪', " "));
    let collapsed = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
    (!collapsed.is_empty()).then_some(collapsed)
}

fn is_noise(inner: &str) -> bool {
    let norm = inner
        .replace('_', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    NOISE.contains(&norm.as_str())
}

/// Remove annotation groups; keep everything else (`array[0]`, `see [Appendix]`).
fn strip_annotations(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find(['[', '(', '*']) {
        out.push_str(&rest[..i]);
        let open = rest[i..].chars().next().unwrap_or('[');
        let tail = &rest[i + 1..];
        let close = DELIMS
            .iter()
            .find(|(o, _)| *o == open)
            .map_or(']', |(_, c)| *c);
        match tail.find(close) {
            Some(j) if is_noise(&tail[..j]) => {
                rest = &tail[j + 1..];
                // No gap before trailing punctuation: `hello [Music].` -> `hello.`
                if rest.starts_with(['.', ',', '!', '?', ';', ':']) {
                    let trimmed = out.trim_end().len();
                    out.truncate(trimmed);
                } else {
                    out.push(' ');
                }
            }
            _ => {
                out.push(open);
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

    fn c(s: &str) -> Option<String> {
        clean_transcript(s)
    }

    #[test]
    fn trims_and_collapses() {
        assert_eq!(c("  hello   \n world ").as_deref(), Some("hello world"));
    }

    #[test]
    fn annotations_only_is_none() {
        for s in [
            "[BLANK_AUDIO]",
            "(silence)",
            "[ Silence ]",
            " [Music] ",
            "[Music] (silence)",
            "[blank audio]",
            "[Upbeat Music]",
            "(Inaudible)",
            "*music*",
            "♪",
            "♪ ♪",
            "",
            "   ",
        ] {
            assert_eq!(c(s), None, "{s:?}");
        }
    }

    #[test]
    fn annotations_inline_removed() {
        assert_eq!(c("hello [Music] world").as_deref(), Some("hello world"));
        assert_eq!(c("[BLANK_AUDIO] hi there.").as_deref(), Some("hi there."));
        assert_eq!(c("hi *music* there").as_deref(), Some("hi there"));
        assert_eq!(c("hi ♪ there").as_deref(), Some("hi there"));
    }

    #[test]
    fn no_space_before_punctuation() {
        assert_eq!(c("hello [Music].").as_deref(), Some("hello."));
        assert_eq!(c("yes (silence), no").as_deref(), Some("yes, no"));
    }

    #[test]
    fn legit_brackets_survive() {
        assert_eq!(c("array[0] is set").as_deref(), Some("array[0] is set"));
        assert_eq!(c("see [Appendix]").as_deref(), Some("see [Appendix]"));
        assert_eq!(
            c("go (see above) now").as_deref(),
            Some("go (see above) now")
        );
        assert_eq!(c("2 * 3 * 4").as_deref(), Some("2 * 3 * 4"));
        assert_eq!(c("a (b").as_deref(), Some("a (b"));
        assert_eq!(c("x ] y").as_deref(), Some("x ] y"));
    }
}
