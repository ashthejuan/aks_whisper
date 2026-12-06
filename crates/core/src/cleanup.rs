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

// ---------------------------------------------------------------------------
// Deterministic pre-pass
// ---------------------------------------------------------------------------

/// Options for [`prepass`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PrepassOptions {
    /// Remove spoken fillers (um, uh, comma-delimited "like" / "you know", sentence-start
    /// "I mean,"). With `false`, repeats, spacing and capitalization are still fixed.
    pub remove_fillers: bool,
    /// The text is English. When `false`, the English-only rules (fillers, "like" / "you
    /// know" / "I mean", repeats, "i" -> "I") are skipped; spacing, sentence-start
    /// capitalization and the dictionary still apply.
    pub english: bool,
    /// Also drop sentence-initial discourse markers ("okay so", "ok so", "yeah so",
    /// "alright so", "so", "well,", "basically"), English only. Off by default: the LLM
    /// engine turns it on for the text it sends, the raw fallback keeps them.
    pub strip_discourse_markers: bool,
    /// Personal dictionary, applied after fillers and repeats but before case fixing.
    pub dictionary: Vec<Replacement>,
}

impl Default for PrepassOptions {
    fn default() -> Self {
        Self {
            remove_fillers: true,
            english: true,
            strip_discourse_markers: false,
            dictionary: Vec::new(),
        }
    }
}

/// One dictionary entry: whole word or phrase, matched case-insensitively.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Replacement {
    /// Text to find. An entry with no words is ignored.
    pub from: String,
    /// Replacement, inserted exactly as written (missing = delete the match).
    #[serde(default)]
    pub to: String,
}

/// Single-word fillers, always removed (compared lowercase).
const FILLERS: &[&str] = &["um", "umm", "uh", "uhh", "er", "erm", "ah", "hmm", "mm"];

/// Function words that may be collapsed when doubled ("the the"). Deliberately short: any
/// other doubled word ("is is", "really really", "Bora Bora", "five five") is kept.
const STUTTER_WORDS: &[&str] = &[
    "the", "a", "an", "to", "of", "and", "or", "but", "i", "we", "you", "he", "she", "it", "they",
    "in", "on", "at", "for", "with", "my", "our", "your", "it's", "i'm", "i've", "i'll", "i'd",
    "we're", "we've", "we'll", "you're", "they're", "that's", "there's", "he's", "she's", "don't",
    "doesn't", "didn't", "isn't", "aren't", "wasn't", "can't", "won't", "let's", "what's",
];

/// Sentence-initial discourse markers dropped by
/// [`PrepassOptions::strip_discourse_markers`] (lowercase word sequences; commas between and
/// after the words go with them).
const DISCOURSE_MARKERS: &[&[&str]] = &[
    &["okay", "so"],
    &["ok", "so"],
    &["yeah", "so"],
    &["alright", "so"],
    &["all", "right", "so"],
    &["so"],
    &["well"],
    &["basically"],
];

/// Words after which a sentence-initial "so" (without a comma) carries meaning: "So far",
/// "So what?", "So much for that", "So do I".
const SO_KEEPERS: &[&str] = &[
    "far", "much", "many", "long", "what", "few", "little", "be", "do", "did", "does", "is", "was",
    "am", "are", "that", "too", "sorry", "good", "cool", "true",
];

/// Words after which a `.` does not end a sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "vs", "etc", "inc", "jr", "sr", "st", "e.g", "i.e", "a.m", "p.m",
];

/// Characters that may wrap a word on the left / right.
const OPENERS: &[char] = &['"', '\'', '\u{201C}', '\u{2018}', '(', '[', '{', '\u{AB}'];
const CLOSERS: &[char] = &['"', '\'', '\u{201D}', '\u{2019}', ')', ']', '}', '\u{BB}'];

/// Punctuation split off the end of a word and handled on its own.
fn is_punct(c: char) -> bool {
    matches!(c, ',' | '.' | '!' | '?' | ';' | ':')
}

/// A word (any run of non-space text) or one punctuation mark.
#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Word(String),
    Punct(char),
}

impl Tok {
    /// Lowercase form used for matching.
    fn key(&self) -> String {
        match self {
            Tok::Word(w) => w.to_lowercase(),
            Tok::Punct(c) => c.to_string(),
        }
    }

    fn is_word(&self, lower: &str) -> bool {
        matches!(self, Tok::Word(w) if w.to_lowercase() == lower)
    }
}

/// Run the deterministic cleanup that precedes any LLM: remove fillers and stuttered repeats
/// (English only), apply the dictionary, then fix spacing and capitalization. All whitespace,
/// newlines included, is collapsed to single spaces.
///
/// Conservative by design: when unsure whether a word is a filler or a stutter it is kept.
/// The result is empty when no word survives (input made only of fillers or punctuation);
/// the pipeline then treats it like no speech.
pub fn prepass(text: &str, opts: &PrepassOptions) -> String {
    let mut toks = tokenize(text);
    if opts.english {
        if opts.remove_fillers {
            toks = remove_fillers(toks);
        }
        if opts.strip_discourse_markers {
            toks = strip_discourse(toks);
        }
        toks = collapse_repeats(toks);
    }
    toks = apply_dictionary(toks, &opts.dictionary);
    toks = fix_case(&toks, opts.english);
    if !toks
        .iter()
        .any(|t| matches!(t, Tok::Word(w) if !w.is_empty()))
    {
        return String::new();
    }
    render(&toks)
}

/// Split on whitespace; peel trailing `, . ! ? ; :` off each chunk into punctuation tokens.
fn tokenize(text: &str) -> Vec<Tok> {
    let mut toks = Vec::new();
    for chunk in text.split_whitespace() {
        let word = chunk.trim_end_matches(is_punct);
        if !word.is_empty() {
            toks.push(Tok::Word(word.to_string()));
        }
        toks.extend(chunk[word.len()..].chars().map(Tok::Punct));
    }
    toks
}

/// Join tokens: a space before words, none before punctuation.
fn render(toks: &[Tok]) -> String {
    let mut out = String::new();
    for tok in toks {
        match tok {
            Tok::Word(w) if w.is_empty() => {}
            Tok::Word(w) => {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(w);
            }
            Tok::Punct(c) => out.push(*c),
        }
    }
    out
}

/// Start of text or right after `.`, `!` or `?`.
fn at_clause_start(out: &[Tok]) -> bool {
    matches!(out.last(), None | Some(Tok::Punct('.' | '!' | '?')))
}

/// How many tokens starting at `i` form a filler, given the tokens already kept in `out`.
fn filler_len(toks: &[Tok], i: usize, out: &[Tok]) -> Option<usize> {
    let Tok::Word(w) = &toks[i] else { return None };
    let w = w.to_lowercase();
    if FILLERS.contains(&w.as_str()) {
        return Some(1);
    }
    let prev_comma = out.last() == Some(&Tok::Punct(','));
    let at_start = at_clause_start(out);
    let second = |lower: &str| toks.get(i + 1).is_some_and(|t| t.is_word(lower));
    let next = |n: usize| toks.get(i + n);
    match w.as_str() {
        // ", like," only.
        "like" if prev_comma && next(1) == Some(&Tok::Punct(',')) => Some(1),
        // "I mean," only at a sentence start; mid-sentence it marks a self-correction.
        "i" if second("mean") && at_start && next(2) == Some(&Tok::Punct(',')) => Some(2),
        // "you know" delimited by a comma and a clause edge. A trailing "?" keeps it.
        "you" if second("know") => {
            let next_comma = next(2) == Some(&Tok::Punct(','));
            let at_end = matches!(next(2), None | Some(Tok::Punct('.' | '!')));
            let delimited = (prev_comma || at_start) && (next_comma || at_end);
            (delimited && (prev_comma || next_comma)).then_some(2)
        }
        _ => None,
    }
}

/// Drop fillers and tidy the punctuation around them, repeating until nothing changes.
fn remove_fillers(mut toks: Vec<Tok>) -> Vec<Tok> {
    loop {
        let next = remove_fillers_once(&toks);
        if next == toks {
            return toks;
        }
        toks = next;
    }
}

fn remove_fillers_once(toks: &[Tok]) -> Vec<Tok> {
    let mut out: Vec<Tok> = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        match filler_len(toks, i, &out) {
            Some(len) => i = drop_filler(toks, i + len, &mut out),
            None => {
                out.push(toks[i].clone());
                i += 1;
            }
        }
    }
    out
}

/// Fix up punctuation around a filler that ends just before `after`; returns where to resume.
///
/// - At a clause start the punctuation after the filler is dropped with it ("Um, so" ->
///   "So", "Yes. Um. Okay." -> "Yes. Okay.", "Um..." -> nothing).
/// - Commas on both sides collapse to one ("Hello, um, John" -> "Hello, John").
/// - A comma before a filler at a clause end goes ("fine, um." -> "fine.").
fn drop_filler(toks: &[Tok], after: usize, out: &mut Vec<Tok>) -> usize {
    let run = toks[after..]
        .iter()
        .take_while(|t| matches!(t, Tok::Punct(_)))
        .count();
    if at_clause_start(out) {
        return after + run;
    }
    let commas = toks[after..]
        .iter()
        .take_while(|t| **t == Tok::Punct(','))
        .count();
    let prev_comma = out.last() == Some(&Tok::Punct(','));
    if prev_comma && commas == 0 && (run > 0 || after >= toks.len()) {
        out.pop();
    }
    after + commas
}

/// Drop discourse markers at the text start and after `.`, `!`, `?`, repeatedly ("Okay so
/// basically the plan" -> "the plan"; case is fixed later).
fn strip_discourse(toks: Vec<Tok>) -> Vec<Tok> {
    let mut out: Vec<Tok> = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        if at_clause_start(&out)
            && let Some(n) = DISCOURSE_MARKERS
                .iter()
                .filter_map(|m| marker_len(&toks, i, m))
                .max()
        {
            i += n;
            continue;
        }
        out.push(toks[i].clone());
        i += 1;
    }
    out
}

/// Tokens taken by `marker` at `i` (with commas between and after), if it is a droppable
/// marker there: a word must follow, "well" needs a comma, and a bare "so" keeps its
/// meaning before [`SO_KEEPERS`].
fn marker_len(toks: &[Tok], i: usize, marker: &[&str]) -> Option<usize> {
    let skip_commas = |mut j: usize| {
        while toks.get(j) == Some(&Tok::Punct(',')) {
            j += 1;
        }
        j
    };
    let mut j = i;
    for (k, w) in marker.iter().enumerate() {
        if k > 0 {
            j = skip_commas(j);
        }
        if !toks.get(j)?.is_word(w) {
            return None;
        }
        j += 1;
    }
    let comma = toks.get(j) == Some(&Tok::Punct(','));
    let end = skip_commas(j);
    let Some(Tok::Word(next)) = toks.get(end) else {
        return None;
    };
    let next = next.to_lowercase();
    match marker {
        ["well"] if !comma => None,
        ["so"] if !comma && SO_KEEPERS.contains(&next.as_str()) => None,
        _ => Some(end - i),
    }
}

/// Lowercase with curly apostrophes made straight, for repeat matching.
fn fold(w: &str) -> String {
    w.to_lowercase().replace('\u{2019}', "'")
}

/// Collapse immediate repeats of [`STUTTER_WORDS`] ("the the" -> "the") and consecutive
/// 2- to 8-word phrase repeats ("it looks cool in a demo it looks cool in a demo" ->
/// "it looks cool in a demo"), keeping the first.
fn collapse_repeats(toks: Vec<Tok>) -> Vec<Tok> {
    let mut single: Vec<Tok> = Vec::with_capacity(toks.len());
    for tok in toks {
        let repeat = match (single.last(), &tok) {
            (Some(Tok::Word(prev)), Tok::Word(cur)) => {
                let cur = fold(cur);
                fold(prev) == cur && STUTTER_WORDS.contains(&cur.as_str())
            }
            _ => false,
        };
        if !repeat {
            single.push(tok);
        }
    }
    collapse_phrase_repeats(single)
}

/// Collapse immediate 2- to 8-word phrase repeats when all tokens are words (no punctuation
/// between them) and the phrase contains at least two distinct words.
fn collapse_phrase_repeats(toks: Vec<Tok>) -> Vec<Tok> {
    let mut out: Vec<Tok> = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        let mut skipped = false;
        for n in (2..=8).rev() {
            if out.len() >= n
                && i + n <= toks.len()
                && phrase_repeats(&out[out.len() - n..], &toks[i..i + n])
            {
                i += n;
                skipped = true;
                break;
            }
        }
        if !skipped {
            out.push(toks[i].clone());
            i += 1;
        }
    }
    out
}

fn phrase_repeats(a: &[Tok], b: &[Tok]) -> bool {
    let mut first: Option<String> = None;
    let mut has_distinct = false;
    for (ta, tb) in a.iter().zip(b.iter()) {
        let (Tok::Word(wa), Tok::Word(wb)) = (ta, tb) else {
            return false;
        };
        let fa = fold(wa);
        if fa != fold(wb) {
            return false;
        }
        match &first {
            None => first = Some(fa),
            Some(f) if *f != fa => has_distinct = true,
            _ => {}
        }
    }
    has_distinct
}

/// `i`, `i'm`, `i've`, `i'll`, `i'd` -> capital I.
fn fix_pronoun_i(word: &str) -> Option<String> {
    let rest = word.strip_prefix('i')?;
    (rest.is_empty() || rest.starts_with(['\'', '\u{2019}'])).then(|| format!("I{rest}"))
}

/// Whether a word looks like code, a path, a URL or a handle: never capitalized.
fn is_code_like(core: &str) -> bool {
    core.contains(['/', '@', '_', '(', ')', ':', '.'])
        || core.chars().next().is_some_and(|c| !c.is_alphanumeric())
}

/// Uppercase the first letter, unless the word is code-like, already has capitals
/// (`iPhone`, `eBay`) or starts with a digit. Leading quotes and brackets are skipped.
fn capitalize(word: &str) -> String {
    let rest = word.trim_start_matches(OPENERS);
    let pre = &word[..word.len() - rest.len()];
    let core = rest.trim_end_matches(CLOSERS);
    let suffix = &rest[core.len()..];
    let mut chars = core.chars();
    match chars.next() {
        Some(f)
            if f.is_lowercase()
                && !is_code_like(core)
                && !chars.as_str().chars().any(char::is_uppercase) =>
        {
            format!("{pre}{}{}{suffix}", f.to_uppercase(), chars.as_str())
        }
        _ => word.to_string(),
    }
}

/// Whether `word` is an abbreviation whose trailing `.` does not end a sentence.
fn is_abbreviation(word: &str) -> bool {
    let mut chars = word.chars();
    let single_letter =
        matches!((chars.next(), chars.next()), (Some(c), None) if c.is_alphabetic() && c != 'I');
    single_letter || word.contains('.') || ABBREVIATIONS.contains(&word.to_lowercase().as_str())
}

/// Whether the punctuation token at `k` ends a sentence. Ellipses and abbreviation periods
/// do not.
fn ends_sentence(toks: &[Tok], k: usize) -> bool {
    let at = |j: Option<usize>| j.and_then(|j| toks.get(j));
    match toks[k] {
        Tok::Punct('!' | '?') => true,
        Tok::Punct('.') => {
            let dot = Some(&Tok::Punct('.'));
            let abbreviated =
                matches!(at(k.checked_sub(1)), Some(Tok::Word(w)) if is_abbreviation(w));
            at(k.checked_sub(1)) != dot && at(Some(k + 1)) != dot && !abbreviated
        }
        _ => false,
    }
}

/// Capitalize the text start and sentence starts; fix the pronoun "I" (English only).
fn fix_case(toks: &[Tok], english: bool) -> Vec<Tok> {
    let mut sentence_start = true;
    let mut out = Vec::with_capacity(toks.len());
    for (k, tok) in toks.iter().enumerate() {
        match tok {
            Tok::Word(w) if w.is_empty() => out.push(tok.clone()),
            Tok::Word(w) => {
                let w = english
                    .then(|| fix_pronoun_i(w))
                    .flatten()
                    .unwrap_or_else(|| w.clone());
                let w = if sentence_start { capitalize(&w) } else { w };
                sentence_start = false;
                out.push(Tok::Word(w));
            }
            Tok::Punct(_) => {
                sentence_start |= ends_sentence(toks, k);
                out.push(tok.clone());
            }
        }
    }
    out
}

/// Split a word into (leading quotes/brackets, core, trailing quotes/brackets/possessive).
fn split_affixes(word: &str) -> (&str, &str, &str) {
    let rest = word.trim_start_matches(OPENERS);
    let pre = &word[..word.len() - rest.len()];
    let mut core = rest;
    loop {
        let trimmed = core.trim_end_matches(CLOSERS);
        let trimmed = trimmed
            .strip_suffix("'s")
            .or_else(|| trimmed.strip_suffix("\u{2019}s"))
            .filter(|t| !t.is_empty())
            .unwrap_or(trimmed);
        if trimmed.len() == core.len() {
            break;
        }
        core = trimmed;
    }
    (pre, core, &rest[core.len()..])
}

/// A dictionary entry compiled to lowercase token keys.
struct Rule {
    keys: Vec<String>,
    to: String,
}

/// Compile entries, dropping empty ones; longest phrase first.
fn compile_rules(dictionary: &[Replacement]) -> Vec<Rule> {
    let mut rules: Vec<Rule> = dictionary
        .iter()
        .map(|r| Rule {
            keys: tokenize(&r.from).iter().map(Tok::key).collect(),
            to: r.to.clone(),
        })
        .filter(|r| !r.keys.is_empty())
        .collect();
    rules.sort_by_key(|r| std::cmp::Reverse(r.keys.iter().map(String::len).sum::<usize>()));
    rules
}

/// Whether `rule` matches the start of `toks`. Quotes/brackets may wrap the phrase and a
/// possessive may follow it, but not sit between its words.
fn matches_rule(toks: &[Tok], rule: &Rule) -> bool {
    let n = rule.keys.len();
    toks.len() >= n
        && toks
            .iter()
            .zip(&rule.keys)
            .enumerate()
            .all(|(j, (tok, key))| match tok {
                Tok::Punct(c) => c.to_string() == *key,
                Tok::Word(w) => {
                    let (pre, core, suf) = split_affixes(w);
                    core.to_lowercase() == *key
                        && (j == 0 || pre.is_empty())
                        && (j + 1 == n || suf.is_empty())
                }
            })
}

/// The replacement token: `to` with the phrase's outer affixes re-attached.
fn replacement_token(toks: &[Tok], rule: &Rule) -> Tok {
    let pre = match &toks[0] {
        Tok::Word(w) => split_affixes(w).0,
        Tok::Punct(_) => "",
    };
    let suf = match &toks[rule.keys.len() - 1] {
        Tok::Word(w) => split_affixes(w).2,
        Tok::Punct(_) => "",
    };
    Tok::Word(format!("{pre}{}{suf}", rule.to))
}

/// Replace whole-word/phrase matches, case-insensitively, longest entry first.
fn apply_dictionary(toks: Vec<Tok>, dictionary: &[Replacement]) -> Vec<Tok> {
    let rules = compile_rules(dictionary);
    if rules.is_empty() {
        return toks;
    }
    let mut out = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        match rules.iter().find(|r| matches_rule(&toks[i..], r)) {
            Some(rule) => {
                out.push(replacement_token(&toks[i..], rule));
                i += rule.keys.len();
            }
            None => {
                out.push(toks[i].clone());
                i += 1;
            }
        }
    }
    out
}

/// Characters that continue a word for [`apply_replacements`] boundaries.
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '\''
}

fn eq_ci(a: char, b: char) -> bool {
    a == b || a.to_lowercase().eq(b.to_lowercase())
}

/// Byte length of a match of `words` (case-insensitive, joined by spaces/tabs) at the start
/// of `rest`, or `None`.
fn match_words(rest: &str, words: &[Vec<char>]) -> Option<usize> {
    let mut it = rest.char_indices().peekable();
    for (wi, word) in words.iter().enumerate() {
        if wi > 0 {
            let mut gap = 0;
            while matches!(it.peek(), Some((_, ' ' | '\t'))) {
                it.next();
                gap += 1;
            }
            if gap == 0 {
                return None;
            }
        }
        for &wc in word {
            match it.next() {
                Some((_, c)) if eq_ci(c, wc) => {}
                _ => return None,
            }
        }
    }
    let end = it.peek().map_or(rest.len(), |&(i, _)| i);
    // The match must end at a word boundary.
    if rest[end..].chars().next().is_some_and(is_word_char) {
        return None;
    }
    Some(end)
}

/// Apply `rules` to `text` at string level (used on LLM output, which has no tokens to
/// reuse). Rules with no words are skipped; the longest `from` goes first. A match is the
/// `from` words, case-insensitive, separated by spaces/tabs (never a newline), with word
/// boundaries (neighbours are not alphanumeric, `_` or `'`). Matches overlapping an exact
/// occurrence of the rule's own `to` are skipped, so rules are idempotent. The replacement
/// is `to` verbatim; everything else is unchanged.
pub fn apply_replacements(text: &str, rules: &[Replacement]) -> String {
    let mut compiled: Vec<(Vec<Vec<char>>, &str)> = rules
        .iter()
        .map(|r| {
            let words: Vec<Vec<char>> = r
                .from
                .split_whitespace()
                .map(|w| w.chars().collect())
                .collect();
            (words, r.to.as_str())
        })
        .filter(|(w, _)| !w.is_empty())
        .collect();
    compiled.sort_by_key(|(w, _)| std::cmp::Reverse(w.iter().map(Vec::len).sum::<usize>()));

    let mut text = text.to_string();
    for (words, to) in &compiled {
        let protected: Vec<(usize, usize)> = if to.is_empty() {
            Vec::new()
        } else {
            text.match_indices(to)
                .map(|(i, m)| (i, i + m.len()))
                .collect()
        };
        let mut out = String::with_capacity(text.len());
        let mut prev: Option<char> = None;
        let mut i = 0;
        while i < text.len() {
            let c = text[i..].chars().next().unwrap_or(' ');
            let hit = (!prev.is_some_and(is_word_char))
                .then(|| match_words(&text[i..], words))
                .flatten()
                .filter(|len| !protected.iter().any(|&(s, e)| i < e && s < i + len));
            match hit {
                Some(len) => {
                    out.push_str(to);
                    prev = text[i..i + len].chars().last();
                    i += len;
                }
                None => {
                    out.push(c);
                    prev = Some(c);
                    i += c.len_utf8();
                }
            }
        }
        text = out;
    }
    text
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

#[cfg(test)]
mod prepass_tests {
    use super::*;

    fn check(s: &str, opts: &PrepassOptions) -> String {
        let out = prepass(s, opts);
        assert_eq!(prepass(&out, opts), out, "not idempotent for {s:?}");
        out
    }

    /// Prepass with default options; also asserts idempotence.
    fn p(s: &str) -> String {
        check(s, &PrepassOptions::default())
    }

    /// Prepass with `english = false`.
    fn non_en(s: &str) -> String {
        let opts = PrepassOptions {
            english: false,
            ..PrepassOptions::default()
        };
        check(s, &opts)
    }

    fn with_dict(s: &str, pairs: &[(&str, &str)]) -> String {
        let opts = PrepassOptions {
            dictionary: pairs
                .iter()
                .map(|(f, t)| Replacement {
                    from: (*f).into(),
                    to: (*t).into(),
                })
                .collect(),
            ..PrepassOptions::default()
        };
        check(s, &opts)
    }

    #[test]
    fn every_filler_removed() {
        for f in FILLERS {
            assert_eq!(p(&format!("I went {f} home")), "I went home", "{f}");
            assert_eq!(
                p(&format!("{} I went home", f.to_uppercase())),
                "I went home"
            );
            assert_eq!(p(&format!("I went home {f}.")), "I went home.", "{f}");
        }
    }

    #[test]
    fn filler_only_input_is_empty() {
        for s in [
            "um uh", "Um, ", "Um.", "er.", "Um...", "um?!", "...", ", , ,", "?",
        ] {
            assert_eq!(p(s), "", "{s:?}");
        }
    }

    #[test]
    fn commas_around_fillers() {
        assert_eq!(p("So, um, I think"), "So, I think");
        assert_eq!(p("Apples, oranges, um, pears"), "Apples, oranges, pears");
        assert_eq!(p("Hello, um, John"), "Hello, John");
        assert_eq!(p("Um, so we go"), "So we go");
        assert_eq!(p("it's fine, um."), "It's fine.");
        assert_eq!(p("it's fine, um"), "It's fine");
        assert_eq!(p("Hello, um John"), "Hello, John");
        assert_eq!(p("I went um, home"), "I went home");
        assert_eq!(p("Um, hello there"), "Hello there");
        assert_eq!(p("um, uh, hello"), "Hello");
        assert_eq!(p("so, like, um, you know, yes"), "So, yes");
        assert_eq!(p("a, like, um, b"), "A, b");
    }

    #[test]
    fn no_orphaned_or_doubled_punctuation() {
        assert_eq!(p("Yes. Um. Okay."), "Yes. Okay.");
        assert_eq!(p("So... um... yes"), "So... yes");
        assert_eq!(p("Um... hello"), "Hello");
        assert_eq!(p("Yes. Um, no."), "Yes. No.");
        assert_eq!(p("wait ... what ?!"), "Wait... what?!");
        assert_eq!(p("Really?! Yes."), "Really?! Yes.");
    }

    #[test]
    fn sentence_start_filler_recapitalizes() {
        assert_eq!(p("um so we should go"), "So we should go");
        assert_eq!(p("Okay. Uh so we go"), "Okay. So we go");
    }

    #[test]
    fn uh_huh_is_not_a_filler() {
        assert_eq!(p("uh-huh sure"), "Uh-huh sure");
    }

    #[test]
    fn like_is_conservative() {
        assert_eq!(p("I like it"), "I like it");
        assert_eq!(p("looks like rain"), "Looks like rain");
        assert_eq!(p("something like that"), "Something like that");
        assert_eq!(p("it was, like, huge"), "It was, huge");
        assert_eq!(p("it was like, huge"), "It was like, huge");
    }

    #[test]
    fn you_know_is_conservative() {
        assert_eq!(p("do you know him"), "Do you know him");
        assert_eq!(p("you know what I mean?"), "You know what I mean?");
        assert_eq!(p("it's fine, you know?"), "It's fine, you know?");
        assert_eq!(p("you know."), "You know.");
        assert_eq!(p("it's, you know, fine"), "It's, fine");
        assert_eq!(p("You know, it's fine"), "It's fine");
        assert_eq!(p("it's fine, you know."), "It's fine.");
        assert_eq!(p("it's fine you know"), "It's fine you know");
    }

    #[test]
    fn i_mean_only_at_sentence_start() {
        assert_eq!(p("I mean it"), "I mean it");
        assert_eq!(p("what I mean, is this"), "What I mean, is this");
        assert_eq!(p("I mean, it's fine"), "It's fine");
        assert_eq!(p("Okay. I mean, it's fine"), "Okay. It's fine");
        assert_eq!(
            p("Meet on Tuesday, I mean, Wednesday"),
            "Meet on Tuesday, I mean, Wednesday"
        );
        assert_eq!(p("it's, I mean, fine"), "It's, I mean, fine");
    }

    fn dm(s: &str) -> String {
        let opts = PrepassOptions {
            strip_discourse_markers: true,
            ..Default::default()
        };
        check(s, &opts)
    }

    #[test]
    fn discourse_markers_stripped_at_sentence_start() {
        assert_eq!(dm("okay so basically the plan is done"), "The plan is done");
        assert_eq!(dm("Ok, so we ship it."), "We ship it.");
        assert_eq!(
            dm("yeah so the the main issue is speed"),
            "The main issue is speed"
        );
        assert_eq!(
            dm("alright so let's go. so I think it works"),
            "Let's go. I think it works"
        );
        assert_eq!(dm("all right, so here we are"), "Here we are");
        assert_eq!(dm("Well, I'm sorry I missed it"), "I'm sorry I missed it");
        assert_eq!(dm("basically, it's broken"), "It's broken");
        assert_eq!(
            dm("um so what's the capital of France?"),
            "What's the capital of France?"
        );
        assert_eq!(dm("So, what do you think?"), "What do you think?");
    }

    #[test]
    fn discourse_markers_kept_when_meaningful() {
        // Default options: off.
        assert_eq!(p("so the plan is done"), "So the plan is done");
        for keep in [
            "So far so good",
            "So what?",
            "So much for that",
            "So do I",
            "Well done",
            "Well I think so",
            "So.",
            "Okay.",
            "I think so we should go",
            "It was okay so we left",
            "Yeah, I'll be there",
        ] {
            assert_eq!(dm(keep), keep, "{keep}");
        }
        // Non-English text is untouched.
        let opts = PrepassOptions {
            strip_discourse_markers: true,
            english: false,
            ..Default::default()
        };
        assert_eq!(check("so bueno", &opts), "So bueno");
    }

    #[test]
    fn discourse_markers_without_filler_removal_and_contractions() {
        let opts = PrepassOptions {
            remove_fillers: false,
            strip_discourse_markers: true,
            ..Default::default()
        };
        assert_eq!(check("so um we should go", &opts), "Um we should go");
        assert_eq!(check("um so we should go", &opts), "Um so we should go");
        assert_eq!(check("okay so the plan is done", &opts), "The plan is done");
        // Contractions ("what's", "that's") are not in SO_KEEPERS, so leading "So" is stripped,
        // whereas bare "what" / "that" keep it.
        assert_eq!(dm("So what's up?"), "What's up?");
        assert_eq!(dm("So that's why"), "That's why");
        assert_eq!(dm("So that works"), "So that works");
    }

    #[test]
    fn contraction_stutters_collapse() {
        assert_eq!(p("it's it's kind of hard"), "It's kind of hard");
        assert_eq!(p("we don't don\u{2019}t know"), "We don't know");
        assert_eq!(p("That's that's it"), "That's it");
    }

    #[test]
    fn stutters_collapse() {
        assert_eq!(p("the the cat"), "The cat");
        assert_eq!(p("I I think"), "I think");
        assert_eq!(p("to to go"), "To go");
        assert_eq!(p("the The THE cat"), "The cat");
        assert_eq!(p("the um the cat"), "The cat");
    }

    #[test]
    fn other_repeats_kept() {
        assert_eq!(p("what it is is fine"), "What it is is fine");
        assert_eq!(p("Bora Bora is nice"), "Bora Bora is nice");
        assert_eq!(
            p("call five five five one two"),
            "Call five five five one two"
        );
        assert_eq!(
            p("what we really really want"),
            "What we really really want"
        );
        assert_eq!(p("bye bye now"), "Bye bye now");
        assert_eq!(p("no no no"), "No no no");
        assert_eq!(p("10 10 people"), "10 10 people");
        assert_eq!(p("he said that that works"), "He said that that works");
        assert_eq!(p("I had had enough"), "I had had enough");
        assert_eq!(p("great, great"), "Great, great");
    }

    #[test]
    fn non_english_skips_english_rules() {
        assert_eq!(non_en("Er geht nach Hause"), "Er geht nach Hause");
        assert_eq!(
            non_en("ich weiß dass das das Problem ist"),
            "Ich weiß dass das das Problem ist"
        );
        assert_eq!(non_en("vous vous êtes"), "Vous vous êtes");
        assert_eq!(non_en("i libri"), "I libri");
        assert_eq!(non_en("um, like, you know"), "Um, like, you know");
        // Spacing and capitalization still apply.
        assert_eq!(
            non_en("hallo , welt ! wie geht's"),
            "Hallo, welt! Wie geht's"
        );
    }

    #[test]
    fn capitalization_after_sentence_end() {
        assert_eq!(p("wait. what? yes! ok"), "Wait. What? Yes! Ok");
        assert_eq!(p("a, b; c"), "A, b; c");
        assert_eq!(p("it costs 3.14 dollars"), "It costs 3.14 dollars");
        assert_eq!(p("iPhone is here"), "iPhone is here");
    }

    #[test]
    fn no_sentence_start_after_abbreviations_or_ellipsis() {
        assert_eq!(p("at 5 p.m. tomorrow"), "At 5 p.m. tomorrow");
        assert_eq!(p("use tools, e.g. hammers"), "Use tools, e.g. hammers");
        assert_eq!(p("the U.S. government"), "The U.S. government");
        assert_eq!(p("I was thinking... maybe"), "I was thinking... maybe");
        assert_eq!(p("ask Dr. smith"), "Ask Dr. smith");
        assert_eq!(p("plan B. then go"), "Plan B. then go");
        assert_eq!(p("it is done. then go"), "It is done. Then go");
    }

    #[test]
    fn code_like_tokens_not_capitalized() {
        assert_eq!(
            p("https://github.com/foo is the repo"),
            "https://github.com/foo is the repo"
        );
        assert_eq!(p("foo.bar() returns null"), "foo.bar() returns null");
        assert_eq!(p("/usr/bin is here"), "/usr/bin is here");
        assert_eq!(p("my_var is set"), "my_var is set");
        assert_eq!(p("@alice said hi"), "@alice said hi");
        assert_eq!(p("npm install"), "Npm install");
        assert_eq!(p("\"hello there\" she said"), "\"Hello there\" she said");
        assert_eq!(p("(see above) now"), "(See above) now");
    }

    #[test]
    fn pronoun_i() {
        assert_eq!(
            p("i think i'm sure i've i'll i'd go"),
            "I think I'm sure I've I'll I'd go"
        );
        assert_eq!(p("i\u{2019}m here"), "I\u{2019}m here");
        assert_eq!(p("hi it is ill"), "Hi it is ill");
    }

    #[test]
    fn spacing_and_punctuation() {
        assert_eq!(p("hello , world !"), "Hello, world!");
        assert_eq!(p("  hello \n  world  "), "Hello world");
        assert_eq!(p("note : this ; that"), "Note: this; that");
    }

    #[test]
    fn dictionary_whole_word_case_insensitive() {
        assert_eq!(
            with_dict("the category has a Cat", &[("cat", "dog")]),
            "The category has a dog"
        );
        assert_eq!(with_dict("use CAT now", &[("Cat", "dog")]), "Use dog now");
    }

    #[test]
    fn dictionary_phrase_and_longest_first() {
        assert_eq!(
            with_dict("I use open ai daily", &[("open ai", "OpenAI")]),
            "I use OpenAI daily"
        );
        assert_eq!(
            with_dict("I love new york", &[("york", "Y"), ("new york", "NYC")]),
            "I love NYC"
        );
        assert_eq!(
            with_dict("I love new york", &[("new york", "NYC"), ("york", "Y")]),
            "I love NYC"
        );
    }

    #[test]
    fn dictionary_matches_through_affixes() {
        let d = [("open ai", "OpenAI"), ("chat gpt", "ChatGPT")];
        assert_eq!(with_dict("(open ai)", &d), "(OpenAI)");
        assert_eq!(with_dict("\"chat gpt\"", &d), "\"ChatGPT\"");
        assert_eq!(with_dict("open ai's roadmap", &d), "OpenAI's roadmap");
        assert_eq!(
            with_dict("open ai\u{2019}s roadmap", &d),
            "OpenAI\u{2019}s roadmap"
        );
        assert_eq!(with_dict("ask (chat gpt), ok", &d), "Ask (ChatGPT), ok");
        assert_eq!(with_dict("a (open) ai b", &d), "A (open) ai b");
    }

    #[test]
    fn dictionary_punctuation_and_empty_entries() {
        assert_eq!(
            with_dict("ask chat gpt.", &[("chat gpt", "ChatGPT")]),
            "Ask ChatGPT."
        );
        assert_eq!(
            with_dict("hello world", &[("", "x"), ("  ", "y")]),
            "Hello world"
        );
        assert_eq!(with_dict("say hello world", &[("hello", "")]), "Say world");
    }

    #[test]
    fn dictionary_runs_before_case_fixing() {
        // An empty replacement at the start still leaves a capitalized next word.
        assert_eq!(with_dict("hello world", &[("hello", "")]), "World");
        assert_eq!(with_dict("hello world", &[("hello", "hi")]), "Hi world");
        assert_eq!(
            with_dict("iphone sales", &[("iphone", "iPhone")]),
            "iPhone sales"
        );
    }

    #[test]
    fn non_ascii_preserved() {
        assert_eq!(p("café ☕ 你好，世界 😀 ok"), "Café ☕ 你好，世界 😀 ok");
        assert_eq!(p("él dijo que sí."), "Él dijo que sí.");
        assert_eq!(p("日本語 um です"), "日本語 です");
    }

    #[test]
    fn filler_removal_can_be_disabled() {
        let opts = PrepassOptions {
            remove_fillers: false,
            ..PrepassOptions::default()
        };
        assert_eq!(
            prepass("um so it was, like, huge the the", &opts),
            "Um so it was, like, huge the"
        );
    }

    #[test]
    fn empty_and_whitespace() {
        assert_eq!(p(""), "");
        assert_eq!(p("   \n\t "), "");
    }

    #[test]
    fn idempotent_over_samples() {
        for s in [
            "um so, like, the the thing is, you know, i think i'm done.",
            "a, um, like, b",
            "a, like, um, b",
            "I mean, I mean, yes",
            "wait... what?! no no.",
            "hello,world",
            "\"quoted text\" and (parens)",
            "e.g. this ... that",
            ", , ,",
            "um,,, hi",
            "Um.",
            "er.",
            "Um...",
            "Er geht nach Hause",
            "ich weiß dass das das Problem ist",
            "vous vous êtes",
            "i libri",
            "what it is is fine",
            "Bora Bora is nice",
            "call five five five one two",
            "what we really really want",
            "the the cat",
            "to to go",
            "Meet on Tuesday, I mean, Wednesday",
            "Apples, oranges, um, pears",
            "Hello, um, John",
            "So, um, I think",
            "Um, so we go",
            "it's fine, um.",
            "Yes. Um. Okay.",
            "So... um... yes",
            "Um... hello",
            "at 5 p.m. tomorrow",
            "use tools, e.g. hammers",
            "the U.S. government",
            "I was thinking... maybe",
            "https://github.com/foo is the repo",
            "foo.bar() returns null",
            "/usr/bin is here",
            "my_var is set",
            "@alice said hi",
            "npm install",
            "(open ai)",
            "\"chat gpt\"",
            "open ai's roadmap",
            "so, like, um, you know, yes",
        ] {
            p(s);
            non_en(s);
        }
    }

    #[test]
    fn serde_round_trip() {
        let opts = PrepassOptions {
            remove_fillers: false,
            english: false,
            strip_discourse_markers: true,
            dictionary: vec![Replacement {
                from: "a".into(),
                to: "b".into(),
            }],
        };
        let json = serde_json::to_string(&opts).unwrap();
        assert_eq!(serde_json::from_str::<PrepassOptions>(&json).unwrap(), opts);
        let d: PrepassOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(d, PrepassOptions::default());
        assert!(d.remove_fillers && d.english && !d.strip_discourse_markers);
    }

    fn rep(f: &str, t: &str) -> Replacement {
        Replacement {
            from: f.into(),
            to: t.into(),
        }
    }

    #[test]
    fn replacements_case_boundaries_and_multiword() {
        let r = [rep("aks whisper", "aks_whisper"), rep("github", "GitHub")];
        assert_eq!(
            apply_replacements("Try Aks  Whisper, on github.", &r),
            "Try aks_whisper, on GitHub."
        );
        assert_eq!(
            apply_replacements("githubs xgithub github's", &r),
            "githubs xgithub github's"
        );
        assert_eq!(apply_replacements("(github)", &r), "(GitHub)");
        assert_eq!(apply_replacements("aks\twhisper", &r), "aks_whisper");
    }

    #[test]
    fn replacements_never_cross_newlines() {
        let r = [rep("aks whisper", "X")];
        assert_eq!(apply_replacements("aks\nwhisper", &r), "aks\nwhisper");
        assert_eq!(apply_replacements("a\n\nb  c\n", &r), "a\n\nb  c\n");
    }

    #[test]
    fn replacements_protect_own_output() {
        let r = [rep("whisper", "aks whisper")];
        assert_eq!(apply_replacements("aks whisper", &r), "aks whisper");
        assert_eq!(
            apply_replacements("whisper and aks whisper", &r),
            "aks whisper and aks whisper"
        );
        let gh = [rep("github", "GitHub")];
        assert_eq!(apply_replacements("Github", &gh), "GitHub");
        assert_eq!(apply_replacements("GitHub", &gh), "GitHub");
    }

    #[test]
    fn replacements_skip_empty_and_delete() {
        assert_eq!(
            apply_replacements("keep  me", &[rep("  ", "x"), rep("", "y")]),
            "keep  me"
        );
        assert_eq!(apply_replacements("a foo b", &[rep("foo", "")]), "a  b");
        assert_eq!(
            apply_replacements("héllo wörld", &[rep("WÖRLD", "earth")]),
            "héllo earth"
        );
    }

    #[test]
    fn replacements_longest_first() {
        let r = [rep("a", "1"), rep("a b", "2")];
        assert_eq!(apply_replacements("a b a", &r), "2 1");
    }

    #[test]
    fn phrase_repeats_collapse_but_not_across_punctuation() {
        let opts = PrepassOptions::default();
        assert_eq!(
            prepass("i just had i just had a crazy idea", &opts),
            "I just had a crazy idea"
        );
        assert_eq!(
            prepass(
                "it actually it actually sits and it understands it understands us",
                &opts
            ),
            "It actually sits and it understands us"
        );
        assert_eq!(
            prepass(
                "sure it looks cool in a demo it looks cool in a demo but",
                &opts
            ),
            "Sure it looks cool in a demo but"
        );
        assert_eq!(prepass("very very good", &opts), "Very very good");
        assert_eq!(prepass("go now, go now", &opts), "Go now, go now");
    }
}
