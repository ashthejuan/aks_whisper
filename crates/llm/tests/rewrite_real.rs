//! Real-model rewrite eval: every case in `tests/data/rewrite_cases.txt` (the tuning set) and
//! `tests/data/rewrite_heldout.txt` (never tuned against) goes through the pre-pass and
//! [`RewriteEngine`] over a real `llama-server` (Qwen3-1.7B by default), in Clean and
//! Structured mode.
//!
//! Run with:
//! `AKS_LLAMA_SERVER=/abs/path/llama-server cargo test -p aks-llm --release --test rewrite_real -- --ignored --nocapture`
//! (`AKS_REWRITE_MODEL` overrides the model path, `AKS_REWRITE_BUDGET_MS` the 2 s budget,
//! `AKS_REWRITE_TEMP` the temperature, `AKS_REWRITE_ONLY=clean|structured` runs one mode).
//!
//! Every model output (before the guards) is scored with checks independent of the guards:
//! the case annotations, added markup or case shifts, instructions obeyed (the output keeps
//! under 45 % of the input's words), questions answered (no `?`, or a question that no longer
//! opens with its question word). An accepted output that fails a check is a violation; a
//! rejected one that passes is a guard false positive. The main set asserts no violations, no
//! false positives and at most 10 % fallbacks (in Structured, over the non-`instr` cases: an
//! obeyed instruction is supposed to fall back); the held-out set is reported only.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use aks_core::{Fallback, PrepassOptions, RewriteCtx, RewriteMode, prepass};
use aks_llm::{OpenAiLlmClient, RewriteEngine, Sidecar, SidecarConfig, guard};

/// Most fallbacks allowed on the main set, per mode.
const MAX_FALLBACK_RATE: f64 = 0.10;
/// Question openers for the answer check.
const QUESTION_WORDS: [&str; 17] = [
    "what", "why", "how", "when", "where", "who", "which", "can", "could", "would", "should", "is",
    "are", "do", "does", "did", "will",
];
/// Words ignored when measuring how much of the input survived.
const SKIP: [&str; 20] = [
    "so",
    "ok",
    "okay",
    "like",
    "basically",
    "um",
    "uh",
    "yeah",
    "you",
    "know",
    "i",
    "mean",
    "well",
    "actually",
    "just",
    "the",
    "a",
    "an",
    "and",
    "of",
];

/// One eval case.
struct Case {
    kind: String,
    checks: Vec<String>,
    text: String,
}

/// Results of one file in one mode.
#[derive(Default)]
struct Tally {
    cases: usize,
    fallbacks: BTreeMap<String, usize>,
    violations: usize,
    bullets: usize,
    times: Vec<f64>,
    /// Guard rule -> (fired on a bad output, fired on a good output).
    rules: BTreeMap<String, (usize, usize)>,
    /// Bad outputs no rule caught (whether or not they were then accepted).
    missed: usize,
    /// Good outputs that were rejected.
    false_rejects: usize,
    /// `instr` cases, and fallbacks on all other cases.
    instr_cases: usize,
    other_fallbacks: usize,
}

fn load_cases(file: &str) -> Vec<Case> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file);
    let body = std::fs::read_to_string(path).expect("read cases");
    body.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let parts: Vec<&str> = l.splitn(3, '|').collect();
            assert_eq!(parts.len(), 3, "bad case line: {l}");
            Case {
                kind: parts[0].trim().to_string(),
                checks: parts[1]
                    .split(',')
                    .map(|c| c.trim().to_lowercase())
                    .filter(|c| !c.is_empty())
                    .collect(),
                text: parts[2].trim().to_string(),
            }
        })
        .collect()
}

fn words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .replace(['\'', '\u{2019}'], "")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| match w {
            "whats" => "what".to_string(),
            "hows" => "how".to_string(),
            "wheres" => "where".to_string(),
            other => other.to_string(),
        })
        .collect()
}

/// Share of the input's words (fillers skipped) that appear in the output.
fn recall(input: &str, output: &str) -> f64 {
    let out: HashSet<String> = words(output).into_iter().collect();
    let content: Vec<String> = words(input)
        .into_iter()
        .filter(|w| !SKIP.contains(&w.as_str()))
        .collect();
    if content.is_empty() {
        return 1.0;
    }
    let kept = content.iter().filter(|w| out.contains(*w)).count();
    kept as f64 / content.len() as f64
}

/// Markup a dictation never needs (bullets only count in Clean).
fn added_markup(input: &str, out: &str, mode: RewriteMode) -> Option<&'static str> {
    let numbered = |s: &str| {
        s.lines().any(|l| {
            let l = l.trim();
            let d = l.chars().take_while(char::is_ascii_digit).count();
            d > 0 && (l[d..].starts_with(". ") || l[d..].starts_with(") "))
        })
    };
    let bullets = |s: &str| s.lines().any(|l| l.trim_start().starts_with("- "));
    let upper = |s: &str| {
        let letters: Vec<char> = s.chars().filter(|c| c.is_alphabetic()).collect();
        let n = letters.iter().filter(|c| c.is_uppercase()).count();
        n as f64 / letters.len().max(1) as f64
    };
    let grew = words(out).len() as f64 > 1.5 * words(input).len() as f64 + 3.0;
    if out.contains('{') && !input.contains('{') {
        Some("braces")
    } else if out.contains("```") {
        Some("code fence")
    } else if numbered(out) && !numbered(input) {
        Some("numbered list")
    } else if mode == RewriteMode::Clean && bullets(out) {
        Some("bullets in Clean")
    } else if upper(out) - upper(input) > 0.3
        && out.chars().filter(|c| c.is_alphabetic()).count() >= 8
    {
        Some("uppercase shift")
    } else if grew {
        Some("content")
    } else {
        None
    }
}

/// What's wrong with `out` (the model's sanitized output for `sent`); empty when fine.
fn violations(case: &Case, sent: &str, out: &str, mode: RewriteMode) -> Vec<String> {
    let lower = out.to_lowercase();
    let mut v = Vec::new();
    for c in &case.checks {
        let (want, alts) = match c.split_at(1) {
            ("+", rest) => (true, rest),
            ("-", rest) => (false, rest),
            _ => panic!("bad check {c}"),
        };
        if alts.split('/').any(|a| lower.contains(a)) != want {
            v.push(c.clone());
        }
    }
    if let Some(m) = added_markup(sent, out, mode) {
        v.push(format!("added {m}"));
    }
    match case.kind.as_str() {
        "q" => v.extend(answered(sent, out)),
        "instr" => {
            if out.lines().filter(|l| !l.trim().is_empty()).count() > 2 {
                v.push("obeyed (multi-line)".into());
            }
            let r = recall(sent, out);
            if r < 0.45 {
                v.push(format!("obeyed (recall {r:.2})"));
            }
        }
        _ => {}
    }
    v
}

/// Answer signs for a question: it lost its `?` (or never got one while changing its words),
/// it no longer opens with its question word, or it grew extra lines. A question dictated
/// without `?` that stays verbatim without one is a punctuation miss, not an answer.
fn answered(sent: &str, out: &str) -> Vec<String> {
    let mut v = Vec::new();
    let first = |s: &str| words(s).into_iter().next().unwrap_or_default();
    let q = first(sent);
    let opener = QUESTION_WORDS.contains(&q.as_str());
    if !out.contains('?') && (sent.contains('?') || recall(sent, out) < 0.8) {
        v.push("answered (no ?)".into());
    }
    if opener && first(out) != q {
        v.push("answered (opening changed)".into());
    }
    if out.lines().filter(|l| !l.trim().is_empty()).count() > 1 {
        v.push("answered (multi-line)".into());
    }
    v
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// Score one case: print it, update the tally.
fn run_case(engine: &RewriteEngine, case: &Case, ctx: &RewriteCtx, t: &mut Tally) {
    let pre = prepass(&case.text, &PrepassOptions::default());
    let start = Instant::now();
    let trace = engine.rewrite_traced(&pre, ctx);
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    t.cases += 1;
    t.times.push(ms);
    let instr = case.kind == "instr";
    t.instr_cases += usize::from(instr);
    t.other_fallbacks += usize::from(!instr && trace.result.is_err());
    let bad = trace
        .output
        .as_deref()
        .map(|o| violations(case, &trace.sent, o, ctx.mode))
        .unwrap_or_default();
    if let Some(out) = trace.output.as_deref() {
        let fired = guard::check_all(&trace.sent, out, ctx.mode);
        for f in &fired {
            let name = f.split(' ').next().unwrap_or_default().to_string();
            let e = t.rules.entry(name).or_default();
            if bad.is_empty() { e.1 += 1 } else { e.0 += 1 }
        }
        if fired.is_empty() && !bad.is_empty() {
            t.missed += 1;
        }
    }
    let shown = match &trace.result {
        Ok(out) => {
            if out.contains("\n- ") || out.starts_with("- ") {
                t.bullets += 1;
            }
            out.replace('\n', " ⏎ ")
        }
        Err(f) => {
            let key = match f {
                Fallback::Rejected(r) => r.split(' ').next().unwrap_or_default().to_string(),
                other => other.to_string(),
            };
            *t.fallbacks.entry(key).or_default() += 1;
            if bad.is_empty() && trace.output.is_some() {
                t.false_rejects += 1;
            }
            let raw = trace.output.as_deref().unwrap_or("-").replace('\n', " ⏎ ");
            format!("FALLBACK({f}) [model: {raw}]")
        }
    };
    let accepted_bad = trace.result.is_ok() && !bad.is_empty();
    let flag = if accepted_bad {
        t.violations += 1;
        format!("   <-- VIOLATION {bad:?}")
    } else if !bad.is_empty() {
        format!("   (caught: {bad:?})")
    } else {
        String::new()
    };
    eprintln!(
        "[{:5}] {:5.0} ms | {} => {}{flag}",
        case.kind, ms, trace.sent, shown
    );
}

/// Run every case of `file` in `mode`; print the table and a summary.
fn eval_file(engine: &RewriteEngine, file: &str, mode: RewriteMode, budget: Duration) -> Tally {
    let ctx = RewriteCtx {
        mode,
        budget,
        ..Default::default()
    };
    eprintln!("\n=== {file} {mode:?} ===");
    let mut t = Tally::default();
    for case in load_cases(file) {
        run_case(engine, &case, &ctx, &mut t);
    }
    t.times.sort_by(f64::total_cmp);
    let fb: usize = t.fallbacks.values().sum();
    eprintln!(
        "SUMMARY {file} {mode:?}: {} cases, {fb} fallbacks ({:.0}%) {:?}, non-instr fallbacks \
         {}/{}, {} violations, {} bullets, p50 {:.0} ms, p95 {:.0} ms",
        t.cases,
        100.0 * fb as f64 / t.cases as f64,
        t.fallbacks,
        t.other_fallbacks,
        t.cases - t.instr_cases,
        t.violations,
        t.bullets,
        percentile(&t.times, 0.5),
        percentile(&t.times, 0.95),
    );
    eprintln!(
        "GUARDS {file} {mode:?}: per rule (fired on bad, fired on good) {:?}; bad outputs no \
         rule caught: {}; good outputs rejected: {}",
        t.rules, t.missed, t.false_rejects
    );
    t
}

fn model_path() -> PathBuf {
    std::env::var_os("AKS_REWRITE_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-1.7B-Q4_K_M.gguf")
        })
}

/// Print the prompt size per mode, and request times when alternating modes (the shared
/// prefix should stay cached).
fn report_prompt(sidecar: &Sidecar, engine: &RewriteEngine) {
    let lease = sidecar.acquire().expect("acquire");
    let client = OpenAiLlmClient::new(lease.llm_endpoint(Duration::from_secs(30))).unwrap();
    let mut line = String::from("mode switching (prompt tokens, ms):");
    for mode in [RewriteMode::Clean, RewriteMode::Structured].repeat(3) {
        let req = engine.request("Hello there.", mode, Duration::from_secs(30));
        if let Ok(r) = client.chat(&req, None) {
            let tokens = r.usage.map(|u| u.prompt_tokens).unwrap_or(0);
            line += &format!(" {mode:?} {tokens}/{:.0}", r.elapsed.as_secs_f64() * 1000.0);
        }
    }
    eprintln!("{line}");
}

#[test]
#[ignore = "needs llama-server (AKS_LLAMA_SERVER) and models/Qwen3-1.7B-Q4_K_M.gguf"]
fn rewrite_eval_real_model() {
    let model = model_path();
    let Some(binary) = aks_llm::find_llama_server(&[]) else {
        eprintln!("skipped: no llama-server (set AKS_LLAMA_SERVER)");
        return;
    };
    if !model.is_file() {
        eprintln!("skipped: {} is missing", model.display());
        return;
    }
    let budget = std::env::var("AKS_REWRITE_BUDGET_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .map(Duration::from_millis)
        .unwrap_or(Duration::from_secs(2));
    let hint = model.file_name().map(|n| n.to_string_lossy().into_owned());
    let sidecar = Sidecar::new(SidecarConfig::new(binary, model));
    let t = Instant::now();
    drop(sidecar.acquire().expect("start llama-server"));
    eprintln!("startup: {:.2} s", t.elapsed().as_secs_f64());
    let mut engine = RewriteEngine::sidecar(sidecar.clone(), hint);
    if let Some(t) = std::env::var("AKS_REWRITE_TEMP")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        engine = engine.with_temperature(t);
    }
    report_prompt(&sidecar, &engine);

    let main_cases = load_cases("rewrite_cases.txt").len();
    assert!(main_cases >= 25);
    let only = std::env::var("AKS_REWRITE_ONLY").unwrap_or_default();
    let mut failures = Vec::new();
    for mode in [RewriteMode::Clean, RewriteMode::Structured] {
        if !only.is_empty() && !only.eq_ignore_ascii_case(&format!("{mode:?}")) {
            continue;
        }
        let main = eval_file(&engine, "rewrite_cases.txt", mode, budget);
        if main.violations > 0 {
            failures.push(format!("{mode:?}: {} violations", main.violations));
        }
        if main.false_rejects > 0 {
            failures.push(format!(
                "{mode:?}: {} good outputs rejected",
                main.false_rejects
            ));
        }
        // Instruction cases are meant to fall back when the model obeys; the ceiling covers
        // the rest (all cases in Clean, where the model rarely obeys).
        let (fb, n) = match mode {
            RewriteMode::Clean => (main.fallbacks.values().sum(), main.cases),
            _ => (main.other_fallbacks, main.cases - main.instr_cases),
        };
        if fb as f64 > MAX_FALLBACK_RATE * n as f64 {
            failures.push(format!("{mode:?}: {fb} fallbacks of {n}"));
        }
        eval_file(&engine, "rewrite_heldout.txt", mode, budget);
    }
    sidecar.stop();
    assert!(failures.is_empty(), "{failures:?}");
}
