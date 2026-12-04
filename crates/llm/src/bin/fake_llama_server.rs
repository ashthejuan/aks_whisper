//! Test double for `llama-server`, used by `crates/llm/tests/sidecar.rs`.
//!
//! Understands `--port` and `-m` (other llama-server flags are ignored), requires the
//! `LLAMA_API_KEY` Bearer token on `/v1/*`, and behaves per mode:
//!
//! - `ok` (default): `/health` answers 503 while "loading" (300 ms, or `--fake-load-ms`),
//!   then 200; `GET /v1/models` lists one model; `POST /v1/chat/completions` replies
//!   `echo: <last user message>`, except that a message holding `<transcript>X</transcript>`
//!   (a rewrite request) is answered with `X`, prefixed with `THINKING ` unless the request
//!   sets `chat_template_kwargs.enable_thinking` to false.
//! - `crash`: prints a line to stderr and exits 1 at once.
//! - `hang`: `/health` stays 503 forever.
//! - `die_after_ready`: like `ok`, then exits 500 ms after becoming healthy.
//! - `bind_fail_once`: when the marker file is absent, creates it, prints llama-server's
//!   bind error and exits 1; otherwise like `ok`.
//!
//! Settings come from env vars or from flags (flags win; tests use flags through
//! `SidecarConfig::extra_args` so parallel tests don't share process env):
//! mode `FAKE_LLAMA_MODE` / `--fake-mode`, marker `FAKE_LLAMA_MARKER` / `--fake-marker`,
//! pid file `FAKE_LLAMA_PIDFILE` / `--fake-pidfile` (each start appends its pid as a line).
//! Flag-only: `--fake-load-ms N` (loading time) and `--fake-argv-file F` (each start appends
//! its argv as one line, so tests can check what was passed).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// How long `/health` reports "loading" by default.
const LOADING: Duration = Duration::from_millis(300);
/// How long `die_after_ready` stays up after becoming healthy.
const LIFETIME_AFTER_READY: Duration = Duration::from_millis(500);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Ok,
    Crash,
    Hang,
    DieAfterReady,
    BindFailOnce,
}

struct Opts {
    port: u16,
    mode: Mode,
    marker: Option<PathBuf>,
    pidfile: Option<PathBuf>,
    argv_file: Option<PathBuf>,
    loading: Duration,
    key: String,
}

fn main() {
    let opts = parse_opts();
    eprintln!("fake llama-server: model loading");
    match opts.mode {
        Mode::Crash => {
            record_start(&opts);
            fail("error: fake crash while loading the model");
        }
        Mode::BindFailOnce => bind_fail_once(&opts),
        _ => {}
    }
    serve(&opts);
}

/// Append this start's pid and argv to the files the tests read. Called for simulated
/// failures and after a successful bind, but not when a real bind race (another test
/// grabbed the port) kills the start, so tests count only the starts they caused.
fn record_start(opts: &Opts) {
    if let Some(p) = &opts.pidfile {
        append_line(p, &std::process::id().to_string());
    }
    if let Some(p) = &opts.argv_file {
        append_line(p, &std::env::args().collect::<Vec<_>>().join(" "));
    }
}

fn fail(line: &str) -> ! {
    eprintln!("{line}");
    std::process::exit(1);
}

fn bind_fail_once(opts: &Opts) {
    let marker = opts
        .marker
        .as_ref()
        .expect("bind_fail_once needs a marker file");
    if !marker.exists() {
        std::fs::write(marker, b"x").expect("write marker");
        record_start(opts);
        fail("error: couldn't bind HTTP server socket, hostname: 127.0.0.1");
    }
}

fn parse_opts() -> Opts {
    let env = |k: &str| std::env::var(k).ok();
    let mut port = None;
    let mut mode = env("FAKE_LLAMA_MODE");
    let mut marker = env("FAKE_LLAMA_MARKER");
    let mut pidfile = env("FAKE_LLAMA_PIDFILE");
    let mut argv_file = None;
    let mut loading = LOADING;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--port" => port = args.next().and_then(|v| v.parse().ok()),
            "--fake-mode" => mode = args.next(),
            "--fake-marker" => marker = args.next(),
            "--fake-pidfile" => pidfile = args.next(),
            "--fake-argv-file" => argv_file = args.next(),
            "--fake-load-ms" => {
                let ms = args.next().and_then(|v| v.parse().ok()).unwrap_or(300);
                loading = Duration::from_millis(ms);
            }
            _ => {}
        }
    }
    Opts {
        port: port.expect("--port is required"),
        mode: parse_mode(mode.as_deref().unwrap_or("ok")),
        marker: marker.map(PathBuf::from),
        pidfile: pidfile.map(PathBuf::from),
        argv_file: argv_file.map(PathBuf::from),
        loading,
        key: env("LLAMA_API_KEY").unwrap_or_default(),
    }
}

fn parse_mode(s: &str) -> Mode {
    match s {
        "ok" => Mode::Ok,
        "crash" => Mode::Crash,
        "hang" => Mode::Hang,
        "die_after_ready" => Mode::DieAfterReady,
        "bind_fail_once" => Mode::BindFailOnce,
        other => fail(&format!("unknown fake mode {other}")),
    }
}

fn append_line(path: &PathBuf, line: &str) {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("open file");
    writeln!(f, "{line}").expect("write file");
}

fn serve(opts: &Opts) {
    let listener = TcpListener::bind(("127.0.0.1", opts.port))
        .unwrap_or_else(|e| fail(&format!("error: couldn't bind HTTP server socket: {e}")));
    record_start(opts);
    let started = Instant::now();
    if opts.mode == Mode::DieAfterReady {
        let lifetime = opts.loading + LIFETIME_AFTER_READY;
        std::thread::spawn(move || {
            std::thread::sleep(lifetime);
            fail("fake llama-server: dying after ready");
        });
    }
    eprintln!("fake llama-server: listening on 127.0.0.1:{}", opts.port);
    for conn in listener.incoming().flatten() {
        let healthy = opts.mode != Mode::Hang && started.elapsed() >= opts.loading;
        let key = opts.key.clone();
        std::thread::spawn(move || handle(conn, healthy, &key));
    }
}

fn handle(mut conn: TcpStream, healthy: bool, key: &str) {
    let _ = conn.set_read_timeout(Some(Duration::from_secs(5)));
    let Some((head, body)) = read_request(&conn) else {
        return;
    };
    let request_line = head.lines().next().unwrap_or("");
    let (status, json) = if request_line.starts_with("GET /health ") {
        health(healthy)
    } else if !authorized(&head, key) {
        (
            401,
            r#"{"error":{"message":"Invalid API Key","type":"authentication_error"}}"#.into(),
        )
    } else if request_line.starts_with("POST /v1/chat/completions ") {
        (200, completion(&body))
    } else if request_line.starts_with("GET /v1/models ") {
        (
            200,
            r#"{"object":"list","data":[{"id":"fake","object":"model"}]}"#.into(),
        )
    } else {
        (404, r#"{"error":{"message":"not found"}}"#.into())
    };
    let reply = format!(
        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{json}",
        json.len()
    );
    let _ = conn.write_all(reply.as_bytes());
}

fn health(healthy: bool) -> (u16, String) {
    if healthy {
        (200, r#"{"status":"ok"}"#.into())
    } else {
        (
            503,
            r#"{"error":{"message":"Loading model","code":503}}"#.into(),
        )
    }
}

/// Head (request line + headers, names lowercased) and body.
fn read_request(conn: &TcpStream) -> Option<(String, Vec<u8>)> {
    let mut reader = BufReader::new(conn);
    let mut head = String::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            return None;
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        head.push_str(&lowercase_name(&line));
    }
    let len = head
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).ok()?;
    Some((head, body))
}

/// Lowercase a header line's name (before the first `:`), keeping the value as sent.
fn lowercase_name(line: &str) -> String {
    match line.split_once(':') {
        Some((name, value)) if !name.contains(' ') => {
            format!("{}:{value}", name.to_ascii_lowercase())
        }
        _ => line.to_string(),
    }
}

fn authorized(head: &str, key: &str) -> bool {
    let expected = format!("Bearer {key}");
    head.lines()
        .filter_map(|l| l.strip_prefix("authorization:"))
        .any(|v| v.trim() == expected)
}

/// The text between `<transcript>` tags, if any.
fn transcript(msg: &str) -> Option<&str> {
    let start = msg.find("<transcript>")? + "<transcript>".len();
    let end = msg[start..].find("</transcript>")? + start;
    Some(&msg[start..end])
}

fn completion(body: &[u8]) -> String {
    let req: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
    let last_user = req["messages"]
        .as_array()
        .and_then(|m| m.iter().rev().find(|m| m["role"] == "user"))
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    let content = match transcript(last_user) {
        Some(t) if req["chat_template_kwargs"]["enable_thinking"] == false => t.to_string(),
        Some(t) => format!("THINKING {t}"),
        None => format!("echo: {last_user}"),
    };
    serde_json::json!({
        "model": "fake",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2}
    })
    .to_string()
}
