use super::*;
use std::io::{BufRead, BufReader};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

enum Step {
    Normal,
    /// Close the connection after this many body bytes.
    Drop(usize),
    /// Reply with a bare status and no body.
    Status(u16),
    /// Answer ranged requests with a wrong Content-Range start.
    BadOffset,
    /// Accept, then never send anything (for ~3 s).
    Hang,
}

struct Server {
    data: Vec<u8>,
    ignore_range: bool,
    /// Per-request behaviour, popped front first; empty = `Step::Normal`.
    script: Mutex<Vec<Step>>,
    requests: Mutex<Vec<Option<u64>>>,
}

fn handle(mut s: TcpStream, srv: &Server) {
    let mut reader = BufReader::new(s.try_clone().expect("clone"));
    let mut range = None;
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
            break;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
            range = v.trim().trim_end_matches('-').parse::<u64>().ok();
        }
    }
    srv.requests.lock().expect("lock").push(range);
    let step = {
        let mut d = srv.script.lock().expect("lock");
        if d.is_empty() {
            Step::Normal
        } else {
            d.remove(0)
        }
    };
    let drop_at = match step {
        Step::Drop(k) => Some(k),
        Step::Status(code) => {
            let _ = s.write_all(
                format!("HTTP/1.1 {code} X\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .as_bytes(),
            );
            return;
        }
        Step::Hang => {
            std::thread::sleep(Duration::from_secs(3));
            return;
        }
        _ => None,
    };
    let bad_offset = matches!(step, Step::BadOffset);
    let len = srv.data.len() as u64;
    let (head, body): (String, &[u8]) = match range {
        Some(start) if !srv.ignore_range && start >= len => (
            format!(
                "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{len}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            ),
            &[],
        ),
        Some(start) if !srv.ignore_range => (
            format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{len}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                if bad_offset { 0 } else { start },
                len - 1,
                len - start
            ),
            &srv.data[start as usize..],
        ),
        _ => (
            format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"),
            &srv.data[..],
        ),
    };
    let _ = s.write_all(head.as_bytes());
    let body = match drop_at {
        Some(k) => &body[..k.min(body.len())],
        None => body,
    };
    let _ = s.write_all(body);
    let _ = s.flush();
}

fn serve(data: Vec<u8>, ignore_range: bool, script: Vec<Step>) -> (String, Arc<Server>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}/f.bin", listener.local_addr().expect("addr"));
    let srv = Arc::new(Server {
        data,
        ignore_range,
        script: Mutex::new(script),
        requests: Mutex::new(Vec::new()),
    });
    let s2 = srv.clone();
    std::thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            let s3 = s2.clone();
            std::thread::spawn(move || handle(conn, &s3));
        }
    });
    (url, srv)
}

fn data(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 31 % 251) as u8).collect()
}

fn sha(d: &[u8]) -> String {
    hex(&Sha256::digest(d))
}

fn spec(url: &str, dir: &Path, d: &[u8]) -> DownloadSpec {
    DownloadSpec {
        url: url.to_string(),
        dest: dir.join("sub/model.bin"),
        sha256: Some(sha(d)),
        size: Some(d.len() as u64),
    }
}

fn run(s: &DownloadSpec) -> Result<PathBuf, DownloadError> {
    download(s, &AtomicBool::new(false), |_| {})
}

#[test]
fn fresh_download() {
    let d = data(300_000);
    let (url, _) = serve(d.clone(), false, vec![]);
    let dir = tempfile::tempdir().expect("tmp");
    let s = spec(&url, dir.path(), &d);
    let mut last = None;
    let out = download(&s, &AtomicBool::new(false), |p| last = Some(p)).expect("ok");
    assert_eq!(fs::read(out).expect("read"), d);
    assert!(!part_path(&s.dest).exists());
    let last = last.expect("progress");
    assert_eq!(last.downloaded, d.len() as u64);
    assert_eq!(last.total, Some(d.len() as u64));
}

#[test]
fn resumes_partial() {
    let d = data(200_000);
    let (url, srv) = serve(d.clone(), false, vec![]);
    let dir = tempfile::tempdir().expect("tmp");
    let s = spec(&url, dir.path(), &d);
    fs::create_dir_all(s.dest.parent().expect("parent")).expect("mkdir");
    fs::write(part_path(&s.dest), &d[..70_000]).expect("part");
    run(&s).expect("ok");
    assert_eq!(fs::read(&s.dest).expect("read"), d);
    assert_eq!(srv.requests.lock().expect("lock")[0], Some(70_000));
}

#[test]
fn full_part_gets_416_and_completes() {
    let d = data(50_000);
    let (url, _) = serve(d.clone(), false, vec![]);
    let dir = tempfile::tempdir().expect("tmp");
    let s = spec(&url, dir.path(), &d);
    fs::create_dir_all(s.dest.parent().expect("parent")).expect("mkdir");
    fs::write(part_path(&s.dest), &d).expect("part");
    run(&s).expect("ok");
    assert_eq!(fs::read(&s.dest).expect("read"), d);
}

#[test]
fn server_ignoring_range_restarts() {
    let d = data(120_000);
    let (url, _) = serve(d.clone(), true, vec![]);
    let dir = tempfile::tempdir().expect("tmp");
    let s = spec(&url, dir.path(), &d);
    fs::create_dir_all(s.dest.parent().expect("parent")).expect("mkdir");
    fs::write(part_path(&s.dest), &d[..30_000]).expect("part");
    run(&s).expect("ok");
    assert_eq!(fs::read(&s.dest).expect("read"), d);
}

#[test]
fn checksum_mismatch_cleans_up() {
    let d = data(40_000);
    let (url, _) = serve(d.clone(), false, vec![]);
    let dir = tempfile::tempdir().expect("tmp");
    let mut s = spec(&url, dir.path(), &d);
    s.sha256 = Some(sha(b"something else"));
    let err = run(&s).expect_err("must fail");
    assert!(matches!(err, DownloadError::Checksum { .. }));
    assert!(!s.dest.exists());
    assert!(!part_path(&s.dest).exists());
}

#[test]
fn cancel_keeps_part_then_resumes() {
    let d = data(500_000);
    let (url, _) = serve(d.clone(), false, vec![]);
    let dir = tempfile::tempdir().expect("tmp");
    let s = spec(&url, dir.path(), &d);
    let cancel = AtomicBool::new(false);
    let err =
        download(&s, &cancel, |_| cancel.store(true, Ordering::Relaxed)).expect_err("cancelled");
    assert!(matches!(err, DownloadError::Cancelled));
    let part = part_path(&s.dest);
    assert!(part.exists());
    assert!(!s.dest.exists());
    run(&s).expect("resume ok");
    assert_eq!(fs::read(&s.dest).expect("read"), d);
    assert!(!part.exists());
}

#[test]
fn complete_dest_short_circuits() {
    let d = data(10_000);
    let dir = tempfile::tempdir().expect("tmp");
    // Unreachable URL: must not be contacted.
    let s = spec("http://127.0.0.1:1/none", dir.path(), &d);
    fs::create_dir_all(s.dest.parent().expect("parent")).expect("mkdir");
    fs::write(&s.dest, &d).expect("dest");
    assert_eq!(run(&s).expect("ok"), s.dest);
}

#[test]
fn mid_stream_disconnect_is_retried() {
    let d = data(300_000);
    let (url, srv) = serve(
        d.clone(),
        false,
        vec![Step::Drop(100_000), Step::Drop(50_000)],
    );
    let dir = tempfile::tempdir().expect("tmp");
    let s = spec(&url, dir.path(), &d);
    run(&s).expect("ok");
    assert_eq!(fs::read(&s.dest).expect("read"), d);
    let reqs = srv.requests.lock().expect("lock");
    assert_eq!(reqs.len(), 3);
    assert!(reqs[1].is_some_and(|r| r > 0));
}

#[test]
fn server_error_then_success() {
    let d = data(50_000);
    let (url, srv) = serve(d.clone(), false, vec![Step::Status(503), Step::Status(429)]);
    let dir = tempfile::tempdir().expect("tmp");
    let s = spec(&url, dir.path(), &d);
    run(&s).expect("ok");
    assert_eq!(fs::read(&s.dest).expect("read"), d);
    assert_eq!(srv.requests.lock().expect("lock").len(), 3);
}

#[test]
fn not_found_fails_immediately() {
    let d = data(1_000);
    let (url, srv) = serve(d.clone(), false, vec![Step::Status(404)]);
    let dir = tempfile::tempdir().expect("tmp");
    let s = spec(&url, dir.path(), &d);
    let err = run(&s).expect_err("404");
    assert!(matches!(err, DownloadError::Http(_)));
    assert_eq!(srv.requests.lock().expect("lock").len(), 1);
}

#[test]
fn wrong_content_range_offset_recovers() {
    let d = data(100_000);
    let (url, _) = serve(d.clone(), false, vec![Step::BadOffset]);
    let dir = tempfile::tempdir().expect("tmp");
    let s = spec(&url, dir.path(), &d);
    fs::create_dir_all(s.dest.parent().expect("parent")).expect("mkdir");
    fs::write(part_path(&s.dest), &d[..40_000]).expect("part");
    run(&s).expect("ok");
    assert_eq!(fs::read(&s.dest).expect("read"), d);
}

#[test]
fn hanging_server_is_cancellable() {
    let d = data(1_000);
    let (url, _) = serve(d.clone(), false, vec![Step::Hang]);
    let dir = tempfile::tempdir().expect("tmp");
    let s = spec(&url, dir.path(), &d);
    let cancel = AtomicBool::new(false);
    let start = Instant::now();
    let err = std::thread::scope(|sc| {
        sc.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            cancel.store(true, Ordering::Relaxed);
        });
        download(&s, &cancel, |_| {})
    })
    .expect_err("cancelled");
    assert!(matches!(err, DownloadError::Cancelled));
    assert!(start.elapsed() < Duration::from_secs(1));
}
