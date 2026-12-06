//! The STT prompt built from the context sentence and the user's vocabulary words.

use serde::Serialize;

/// Prompt cap in characters. Whisper keeps at most n_text_ctx/2 = 224 prompt tokens; 500
/// characters stays under that even for odd tokenizations.
pub const VOCAB_PROMPT_MAX_CHARS: usize = 500;

/// The built prompt and how well the words fit.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VocabPrompt {
    /// `None` when there is nothing to send.
    pub prompt: Option<String>,
    /// Length of `prompt` in characters.
    pub chars: usize,
    /// Words (after trimming and de-duplication) that did not fit.
    pub dropped: usize,
}

/// Build `initial` (trimmed) + `" "` + words joined by `", "` + `"."`, capped at
/// [`VOCAB_PROMPT_MAX_CHARS`]. Words are trimmed, empties skipped, de-duplicated
/// case-insensitively (first spelling wins). Words are added in order until one does not
/// fit; it and all later ones are dropped whole. An over-long `initial` is cut at a char
/// boundary and then every word is dropped.
pub fn build_prompt(initial: &str, words: &[String]) -> VocabPrompt {
    let mut seen = std::collections::HashSet::new();
    let unique: Vec<&str> = words
        .iter()
        .map(|w| w.trim())
        .filter(|w| !w.is_empty() && seen.insert(w.to_lowercase()))
        .collect();

    let initial = initial.trim();
    let initial_chars = initial.chars().count();
    if initial_chars > VOCAB_PROMPT_MAX_CHARS {
        let cut: String = initial.chars().take(VOCAB_PROMPT_MAX_CHARS).collect();
        let cut = cut.trim_end().to_string();
        return VocabPrompt {
            chars: cut.chars().count(),
            prompt: Some(cut),
            dropped: unique.len(),
        };
    }

    // Fixed part: the initial text and its separating space; the words add ", " between
    // them and a closing ".".
    let base = if initial.is_empty() {
        0
    } else {
        initial_chars + 1
    };
    let mut used = base + 1; // closing "."
    let mut taken = 0;
    for w in &unique {
        let add = w.chars().count() + if taken == 0 { 0 } else { 2 };
        if used + add > VOCAB_PROMPT_MAX_CHARS {
            break;
        }
        used += add;
        taken += 1;
    }
    let dropped = unique.len() - taken;

    let prompt = if taken == 0 {
        (!initial.is_empty()).then(|| initial.to_string())
    } else {
        let list = unique[..taken].join(", ");
        Some(if initial.is_empty() {
            format!("{list}.")
        } else {
            format!("{initial} {list}.")
        })
    };
    VocabPrompt {
        chars: prompt.as_deref().map_or(0, |p| p.chars().count()),
        prompt,
        dropped,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn order_dedupe_and_format() {
        let p = build_prompt(
            "  Notes about code. ",
            &w(&["Kubernetes", " qwen ", "", "kubernetes", "Qwen", "Rust"]),
        );
        assert_eq!(
            p.prompt.as_deref(),
            Some("Notes about code. Kubernetes, qwen, Rust.")
        );
        assert_eq!(p.dropped, 0);
        assert_eq!(p.chars, p.prompt.as_ref().unwrap().chars().count());
        let p = build_prompt("", &w(&["A", "B"]));
        assert_eq!(p.prompt.as_deref(), Some("A, B."));
    }

    #[test]
    fn empty_and_initial_only() {
        let p = build_prompt("  ", &w(&["", " "]));
        assert_eq!((p.prompt, p.chars, p.dropped), (None, 0, 0));
        let p = build_prompt(" hi ", &[]);
        assert_eq!(p.prompt.as_deref(), Some("hi"));
    }

    #[test]
    fn cap_drops_whole_words() {
        let words: Vec<String> = (0..100).map(|i| format!("word{i:03}")).collect();
        let p = build_prompt("", &words);
        let s = p.prompt.unwrap();
        assert!(s.chars().count() <= VOCAB_PROMPT_MAX_CHARS);
        assert_eq!(p.chars, s.chars().count());
        assert!(p.dropped > 0 && p.dropped < 100);
        assert!(s.ends_with('.'));
        // Every kept word is whole and in order.
        let kept = 100 - p.dropped;
        assert!(s.ends_with(&format!("word{:03}.", kept - 1)));
        // Exactly full is accepted: 7*k + 2*(k-1) + 1 <= 500.
        let one = build_prompt("", &w(&[&"x".repeat(499)]));
        assert_eq!((one.chars, one.dropped), (500, 0));
        let over = build_prompt("", &w(&[&"x".repeat(500)]));
        assert_eq!((over.prompt, over.dropped), (None, 1));
    }

    #[test]
    fn long_initial_is_cut() {
        let p = build_prompt(&"é".repeat(700), &w(&["a", "b"]));
        assert_eq!(p.chars, 500);
        assert_eq!(p.dropped, 2);
        assert_eq!(p.prompt.unwrap().chars().count(), 500);
    }
}
