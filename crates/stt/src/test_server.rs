//! Minimal localhost HTTP/1.1 server for tests.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// A captured request.
#[derive(Clone)]
pub struct Req {
    /// Request line plus headers, header names lowercased.
    pub head: String,
    /// Raw body bytes.
    pub body: Vec<u8>,
}

/// What the server does with a request.
pub enum Reply {
    Json(u16, String),
    /// 302 to the given location.
    Redirect(String),
    /// Accept and say nothing for a few seconds.
    Stall,
}

impl Reply {
    pub fn json(status: u16, body: &str) -> Self {
        Reply::Json(status, body.to_string())
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn read_request(s: &mut TcpStream) -> Option<Req> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        if let Some(i) = find(&buf, b"\r\n\r\n") {
            break i;
        }
        let n = s.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head_raw = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut body = buf[head_end + 4..].to_vec();
    let lower = head_raw.to_ascii_lowercase();
    let head: String = head_raw
        .lines()
        .enumerate()
        .map(|(i, l)| {
            if i == 0 {
                l.to_string()
            } else {
                l.to_ascii_lowercase()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    if let Some(len) = lower
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        while body.len() < len {
            let n = s.read(&mut tmp).ok()?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
    } else if lower.contains("transfer-encoding: chunked") {
        let mut raw = body;
        let mut out = Vec::new();
        loop {
            // Decode as many complete chunks as available.
            out.clear();
            let mut pos = 0;
            let mut done = false;
            while let Some(i) = find(&raw[pos..], b"\r\n") {
                let size =
                    usize::from_str_radix(String::from_utf8_lossy(&raw[pos..pos + i]).trim(), 16)
                        .unwrap_or(0);
                let start = pos + i + 2;
                if size == 0 {
                    done = true;
                    break;
                }
                if raw.len() < start + size + 2 {
                    break;
                }
                out.extend_from_slice(&raw[start..start + size]);
                pos = start + size + 2;
            }
            if done {
                break;
            }
            let n = s.read(&mut tmp).ok()?;
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&tmp[..n]);
        }
        body = out;
    }
    Some(Req { head, body })
}

/// Start a server; returns its base URL and the captured requests.
pub fn serve(
    handler: impl Fn(&Req) -> Reply + Send + Sync + 'static,
) -> (String, Arc<Mutex<Vec<Req>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen2 = seen.clone();
    let handler = Arc::new(handler);
    std::thread::spawn(move || {
        for mut conn in listener.incoming().flatten() {
            let seen = seen2.clone();
            let handler = handler.clone();
            std::thread::spawn(move || {
                let Some(req) = read_request(&mut conn) else {
                    return;
                };
                seen.lock().expect("lock").push(req.clone());
                match handler(&req) {
                    Reply::Json(code, body) => {
                        let _ = conn.write_all(
                            format!(
                                "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            )
                            .as_bytes(),
                        );
                    }
                    Reply::Redirect(loc) => {
                        let _ = conn.write_all(
                            format!("HTTP/1.1 302 Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes(),
                        );
                    }
                    Reply::Stall => std::thread::sleep(Duration::from_secs(3)),
                }
            });
        }
    });
    (url, seen)
}
