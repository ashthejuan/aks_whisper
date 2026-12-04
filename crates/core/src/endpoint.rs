//! Pure string helpers for OpenAI-compatible endpoint URLs.

use anyhow::{Result, bail};

/// Endpoint suffixes users commonly paste; stripped before the version rule.
const ENDPOINT_SUFFIXES: [&str; 4] = [
    "/chat/completions",
    "/audio/transcriptions",
    "/completions",
    "/models",
];

/// Normalize a user-supplied endpoint to an API base URL.
///
/// Accepts `http://` and `https://` only (scheme is lowercased), trims whitespace and
/// trailing `/`, strips a pasted endpoint suffix such as `/chat/completions`, and appends
/// `/v1` unless the last path segment is already a version (`v` plus digits, any case).
/// Queries, fragments, credentials in the URL, bad ports and empty hosts are rejected.
pub fn normalize_base_url(input: &str) -> Result<String> {
    let s = input.trim();
    let (scheme, rest) = if let Some(r) = strip_scheme(s, "http://") {
        ("http://", r)
    } else if let Some(r) = strip_scheme(s, "https://") {
        ("https://", r)
    } else {
        bail!("endpoint must start with http:// or https://");
    };
    if s.contains('?') || s.contains('#') {
        bail!("endpoint must not contain a query string or fragment");
    }
    if s.chars().any(char::is_whitespace) {
        bail!("endpoint must not contain spaces");
    }
    let (authority, path) = match rest.find('/') {
        Some(i) => rest.split_at(i),
        None => (rest, ""),
    };
    if authority.contains('@') {
        bail!("endpoint must not contain credentials; put the key in the API key field");
    }
    validate_authority(authority)?;
    let authority = authority.to_ascii_lowercase();
    let authority = authority.as_str();
    let mut path = path.trim_end_matches('/');
    for suffix in ENDPOINT_SUFFIXES {
        if let Some(p) = path.strip_suffix(suffix) {
            path = p;
            break;
        }
    }
    let last = path.rsplit('/').next().unwrap_or("");
    let versioned = last
        .strip_prefix(['v', 'V'])
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
    Ok(if versioned {
        format!("{scheme}{authority}{path}")
    } else {
        format!("{scheme}{authority}{path}/v1")
    })
}

/// Check `host[:port]` (host may be a bracketed IPv6 literal).
fn validate_authority(authority: &str) -> Result<()> {
    let (host, port) = if let Some(inner) = authority.strip_prefix('[') {
        let Some((host, after)) = inner.split_once(']') else {
            bail!("endpoint has an unclosed [ in the host");
        };
        match after {
            "" => (host, None),
            a => match a.strip_prefix(':') {
                Some(p) => (host, Some(p)),
                None => bail!("endpoint has unexpected text after the IPv6 address"),
            },
        }
    } else {
        match authority.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        }
    };
    if host.is_empty() {
        bail!("endpoint has no host");
    }
    if let Some(p) = port {
        match p.parse::<u16>() {
            Ok(n) if n >= 1 && p.bytes().all(|b| b.is_ascii_digit()) => {}
            _ => bail!("endpoint port must be 1-65535"),
        }
    }
    Ok(())
}

/// Case-insensitive scheme prefix strip.
fn strip_scheme<'a>(s: &'a str, scheme: &str) -> Option<&'a str> {
    let head = s.get(..scheme.len())?;
    head.eq_ignore_ascii_case(scheme)
        .then(|| &s[scheme.len()..])
}

/// `host[:port]` of an authority or URL, without scheme, userinfo or path.
pub fn host_port(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split('/').next().unwrap_or("");
    authority.rsplit('@').next().unwrap_or("").to_string()
}

/// Whether the authority of `url` is a loopback host (localhost, 127.0.0.0/8, ::1).
pub fn is_loopback(url: &str) -> bool {
    let hp = host_port(url);
    let host = if let Some(inner) = hp.strip_prefix('[') {
        inner.split(']').next().unwrap_or("")
    } else {
        hp.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Maximum characters of an error response body included in messages.
pub const BODY_SNIPPET_CHARS: usize = 300;
/// Maximum bytes read from an error body.
pub const ERROR_BODY_LIMIT: u64 = 64 * 1024;
/// Maximum bytes read from a successful response body.
pub const OK_BODY_LIMIT: u64 = 4 * 1024 * 1024;

/// The key to send as a bearer token: trimmed, or `None` when absent or blank.
pub fn bearer_key(key: Option<&str>) -> Option<&str> {
    key.map(str::trim).filter(|k| !k.is_empty())
}

/// A response body fit for an error message: the (trimmed) API key redacted, then
/// trimmed and truncated to [`BODY_SNIPPET_CHARS`] characters (char-boundary safe).
pub fn snippet(body: &str, key: Option<&str>) -> String {
    let body = match bearer_key(key) {
        Some(k) => body.replace(k, "<redacted>"),
        None => body.to_string(),
    };
    body.trim().chars().take(BODY_SNIPPET_CHARS).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(s: &str) -> String {
        normalize_base_url(s).unwrap()
    }

    #[test]
    fn appends_v1() {
        assert_eq!(n("http://localhost:8080"), "http://localhost:8080/v1");
        assert_eq!(n("http://localhost:8080/"), "http://localhost:8080/v1");
        assert_eq!(
            n("https://api.example.com/openai"),
            "https://api.example.com/openai/v1"
        );
        assert_eq!(n("  https://x.io  "), "https://x.io/v1");
    }

    #[test]
    fn keeps_existing_version() {
        assert_eq!(n("https://api.openai.com/v1"), "https://api.openai.com/v1");
        assert_eq!(n("https://api.openai.com/v1/"), "https://api.openai.com/v1");
        assert_eq!(n("https://x.io/api/v2"), "https://x.io/api/v2");
        // `v` alone or `vx` is not a version.
        assert_eq!(n("https://x.io/v"), "https://x.io/v/v1");
        assert_eq!(n("https://x.io/v1beta"), "https://x.io/v1beta/v1");
    }

    #[test]
    fn version_case_insensitive() {
        assert_eq!(n("https://x.io/V1"), "https://x.io/V1");
    }

    #[test]
    fn strips_endpoint_suffixes() {
        assert_eq!(n("https://x.io/v1/chat/completions"), "https://x.io/v1");
        assert_eq!(
            n("https://x.io/v1/audio/transcriptions/"),
            "https://x.io/v1"
        );
        assert_eq!(n("https://x.io/v1/models"), "https://x.io/v1");
        assert_eq!(n("https://x.io/v1/completions"), "https://x.io/v1");
        assert_eq!(n("https://x.io/chat/completions"), "https://x.io/v1");
    }

    #[test]
    fn port_validation() {
        assert_eq!(n("http://h:65535"), "http://h:65535/v1");
        for bad in [
            "http://h:0",
            "http://h:65536",
            "http://h:abc",
            "http://h:",
            "http://h:+80",
        ] {
            assert!(normalize_base_url(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn ipv6_hosts() {
        assert_eq!(n("http://[::1]:8080"), "http://[::1]:8080/v1");
        assert_eq!(n("http://[::1]"), "http://[::1]/v1");
        for bad in [
            "http://[::1",
            "http://[::1]x",
            "http://[]:80",
            "http://[::1]:99999",
        ] {
            assert!(normalize_base_url(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rejects_credentials() {
        let e = normalize_base_url("https://user:pw@x.io")
            .unwrap_err()
            .to_string();
        assert!(e.contains("API key"), "{e}");
    }

    #[test]
    fn host_lowercased_path_kept() {
        assert_eq!(
            n("http://LocalHost:8080/API"),
            "http://localhost:8080/API/v1"
        );
        assert_eq!(n("https://Api.OpenAI.com/v1"), "https://api.openai.com/v1");
        assert_eq!(n("http://[::1]:80"), "http://[::1]:80/v1");
    }

    #[test]
    fn scheme_case_insensitive() {
        assert_eq!(n("HTTPS://x.io"), "https://x.io/v1");
    }

    #[test]
    fn rejects_bad_input() {
        for bad in [
            "",
            "localhost:8080",
            "ftp://x.io",
            "http://",
            "http:///v1",
            "http://:8080",
            "https://x.io/v1?key=1",
            "https://x.io/v1#frag",
            "https://x .io",
            "http://",
        ] {
            assert!(normalize_base_url(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn host_port_extraction() {
        assert_eq!(host_port("http://localhost:8080/v1"), "localhost:8080");
        assert_eq!(host_port("https://user:pw@api.x.io/v1"), "api.x.io");
        assert_eq!(host_port("https://api.x.io"), "api.x.io");
    }

    #[test]
    fn loopback_detection() {
        for u in [
            "http://localhost:1/v1",
            "http://127.0.0.5/v1",
            "http://[::1]:2/v1",
        ] {
            assert!(is_loopback(u), "{u}");
        }
        assert!(!is_loopback("https://api.openai.com/v1"));
    }

    #[test]
    fn bearer_key_trims_and_drops_blank() {
        assert_eq!(bearer_key(None), None);
        assert_eq!(bearer_key(Some("  \n")), None);
        assert_eq!(bearer_key(Some(" sk-1\n")), Some("sk-1"));
    }

    #[test]
    fn snippet_redacts_trimmed_key_and_truncates() {
        assert_eq!(
            snippet("bad key sk-123 here", Some("sk-123\n")),
            "bad key <redacted> here"
        );
        assert_eq!(snippet(&"x".repeat(1000), None).len(), BODY_SNIPPET_CHARS);
        let multi = "\u{e9}".repeat(1000);
        assert_eq!(snippet(&multi, None).chars().count(), BODY_SNIPPET_CHARS);
    }
}
