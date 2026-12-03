//! Minimal, bounded GGUF metadata reader (versions 2 and 3, little-endian).
//!
//! Reads only the header and the key/value section, and stops as soon as the
//! architecture, name and context length are known. Malformed input returns an error;
//! it never panics or allocates unbounded memory.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, bail};

const MAGIC: &[u8; 4] = b"GGUF";
const MAX_KEY_LEN: u64 = 64 * 1024;
const MAX_STRING_LEN: u64 = 64 * 1024;
/// Longest `*.context_length` key kept as a candidate, and how many candidates are kept.
const MAX_CTX_KEY_LEN: usize = 128;
const MAX_CTX_CANDIDATES: usize = 8;
const MAX_KV_COUNT: u64 = 1_000_000;

/// Metadata extracted from a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GgufInfo {
    /// GGUF format version (2 or 3).
    pub version: u32,
    pub tensor_count: u64,
    /// `general.architecture`.
    pub architecture: Option<String>,
    /// `general.name`.
    pub name: Option<String>,
    /// `<architecture>.context_length`.
    pub context_length: Option<u64>,
}

impl GgufInfo {
    fn complete(&self) -> bool {
        self.architecture.is_some() && self.name.is_some() && self.context_length.is_some()
    }
}

/// Read the metadata of the GGUF file at `path`.
pub fn read_info(path: &Path) -> Result<GgufInfo> {
    let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    parse(BufReader::new(f))
}

/// Parse GGUF metadata from `reader`, positioned at the start of the file.
pub fn parse<R: Read>(mut reader: R) -> Result<GgufInfo> {
    let r = &mut reader;
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).context("file too short")?;
    if &magic != MAGIC {
        bail!("not a GGUF file");
    }
    let version = read_u32(r)?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version}");
    }
    let tensor_count = read_u64(r)?;
    let kv_count = read_u64(r)?;
    if kv_count > MAX_KV_COUNT {
        bail!("implausible GGUF metadata count {kv_count}");
    }
    let mut info = GgufInfo {
        version,
        tensor_count,
        ..GgufInfo::default()
    };
    // `<arch>.context_length` may precede `general.architecture`, so remember candidates.
    let mut ctx_by_key: Vec<(String, u64)> = Vec::new();
    for _ in 0..kv_count {
        let key = read_string(r, MAX_KEY_LEN)?;
        let ty = read_u32(r)?;
        match (key.as_str(), ty) {
            ("general.architecture", 8) if info.architecture.is_none() => {
                info.architecture = Some(read_string(r, MAX_STRING_LEN)?)
            }
            ("general.name", 8) if info.name.is_none() => {
                info.name = Some(read_string(r, MAX_STRING_LEN)?)
            }
            (k, 4 | 10 | 5 | 11 | 2 | 3)
                if k.ends_with(".context_length")
                    && k.len() <= MAX_CTX_KEY_LEN
                    && ctx_by_key.len() < MAX_CTX_CANDIDATES =>
            {
                if let Some(v) = read_uint(r, ty)? {
                    ctx_by_key.push((k.to_string(), v));
                }
            }
            _ => skip_value(r, ty, false)?,
        }
        if let Some(arch) = &info.architecture {
            let want = format!("{arch}.context_length");
            info.context_length = ctx_by_key.iter().find(|(k, _)| *k == want).map(|(_, v)| *v);
        }
        if info.complete() {
            break;
        }
    }
    Ok(info)
}

fn read_exact_vec<R: Read>(r: &mut R, n: u64) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let got = r.take(n).read_to_end(&mut buf)?;
    if got as u64 != n {
        bail!("truncated GGUF file");
    }
    Ok(buf)
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).context("truncated GGUF file")?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).context("truncated GGUF file")?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R, max: u64) -> Result<String> {
    let len = read_u64(r)?;
    if len > max {
        bail!("GGUF string of {len} bytes exceeds limit");
    }
    Ok(String::from_utf8_lossy(&read_exact_vec(r, len)?).into_owned())
}

/// Read an integer value of GGUF type `ty` as `u64` (`None` if negative).
fn read_uint<R: Read>(r: &mut R, ty: u32) -> Result<Option<u64>> {
    let mut b = [0u8; 8];
    let n = scalar_size(ty).context("not an integer type")?;
    r.read_exact(&mut b[..n]).context("truncated GGUF file")?;
    Ok(match ty {
        2 => Some(u64::from(u16::from_le_bytes([b[0], b[1]]))),
        3 => u64::try_from(i16::from_le_bytes([b[0], b[1]])).ok(),
        4 => Some(u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))),
        5 => u64::try_from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok(),
        10 => Some(u64::from_le_bytes(b)),
        11 => u64::try_from(i64::from_le_bytes(b)).ok(),
        _ => None,
    })
}

/// Byte size of a fixed-width scalar type, or `None` for string/array/unknown.
fn scalar_size(ty: u32) -> Option<usize> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// Discard `n` bytes.
fn discard<R: Read>(r: &mut R, n: u64) -> Result<()> {
    let copied = io::copy(&mut r.take(n), &mut io::sink())?;
    if copied != n {
        bail!("truncated GGUF file");
    }
    Ok(())
}

fn skip_value<R: Read>(r: &mut R, ty: u32, in_array: bool) -> Result<()> {
    if let Some(n) = scalar_size(ty) {
        return discard(r, n as u64);
    }
    match ty {
        8 => {
            let len = read_u64(r)?;
            discard(r, len)
        }
        9 if in_array => bail!("nested GGUF arrays are not supported"),
        9 => {
            let elem = read_u32(r)?;
            let count = read_u64(r)?;
            if elem == 9 {
                bail!("nested GGUF arrays are not supported");
            }
            if let Some(n) = scalar_size(elem) {
                return discard(r, count.checked_mul(n as u64).context("array too large")?);
            }
            for _ in 0..count {
                skip_value(r, elem, true)?;
            }
            Ok(())
        }
        _ => bail!("unknown GGUF value type {ty}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    enum V {
        Str(&'static str),
        U32(u32),
        I32(i32),
        StrArray(usize),
        U8Array(usize),
        F32(f32),
    }

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn build(version: u32, kvs: &[(&str, V)]) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(version.to_le_bytes());
        b.extend(7u64.to_le_bytes());
        b.extend((kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            string(&mut b, k);
            match v {
                V::Str(s) => {
                    b.extend(8u32.to_le_bytes());
                    string(&mut b, s);
                }
                V::U32(n) => {
                    b.extend(4u32.to_le_bytes());
                    b.extend(n.to_le_bytes());
                }
                V::I32(n) => {
                    b.extend(5u32.to_le_bytes());
                    b.extend(n.to_le_bytes());
                }
                V::F32(n) => {
                    b.extend(6u32.to_le_bytes());
                    b.extend(n.to_le_bytes());
                }
                V::StrArray(n) => {
                    b.extend(9u32.to_le_bytes());
                    b.extend(8u32.to_le_bytes());
                    b.extend((*n as u64).to_le_bytes());
                    for i in 0..*n {
                        string(&mut b, &format!("tok{i}"));
                    }
                }
                V::U8Array(n) => {
                    b.extend(9u32.to_le_bytes());
                    b.extend(0u32.to_le_bytes());
                    b.extend((*n as u64).to_le_bytes());
                    b.extend(std::iter::repeat_n(7u8, *n));
                }
            }
        }
        b
    }

    #[test]
    fn reads_metadata_and_skips_arrays() {
        let bytes = build(
            3,
            &[
                ("general.quantization_version", V::U32(2)),
                ("tokenizer.ggml.tokens", V::StrArray(5000)),
                ("general.architecture", V::Str("qwen3")),
                ("tokenizer.ggml.merges", V::U8Array(10_000)),
                ("general.name", V::Str("Qwen3 1.7B")),
                ("rope.freq", V::F32(1.0)),
                ("qwen3.context_length", V::U32(40960)),
                ("never.reached", V::Str("x")),
            ],
        );
        let info = parse(&bytes[..]).unwrap();
        assert_eq!(info.version, 3);
        assert_eq!(info.tensor_count, 7);
        assert_eq!(info.architecture.as_deref(), Some("qwen3"));
        assert_eq!(info.name.as_deref(), Some("Qwen3 1.7B"));
        assert_eq!(info.context_length, Some(40960));
    }

    #[test]
    fn context_length_before_architecture() {
        let bytes = build(
            2,
            &[
                ("llama.context_length", V::I32(4096)),
                ("general.name", V::Str("n")),
                ("general.architecture", V::Str("llama")),
            ],
        );
        let info = parse(&bytes[..]).unwrap();
        assert_eq!(info.context_length, Some(4096));
        assert_eq!(info.version, 2);
    }

    #[test]
    fn missing_fields_are_none() {
        let bytes = build(3, &[("general.architecture", V::Str("llama"))]);
        let info = parse(&bytes[..]).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("llama"));
        assert!(info.name.is_none() && info.context_length.is_none());
    }

    #[test]
    fn wrong_magic() {
        let mut bytes = build(3, &[]);
        bytes[0] = b'X';
        assert!(parse(&bytes[..]).is_err());
    }

    #[test]
    fn unsupported_versions() {
        assert!(parse(&build(1, &[])[..]).is_err());
        assert!(parse(&build(4, &[])[..]).is_err());
    }

    #[test]
    fn truncated_file() {
        let bytes = build(3, &[("tokens", V::StrArray(100)), ("a", V::U32(1))]);
        for cut in [0, 3, 10, 30, bytes.len() / 2, bytes.len() - 1] {
            assert!(parse(&bytes[..cut]).is_err(), "cut at {cut}");
        }
    }

    #[test]
    fn oversized_key_rejected() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend((MAX_KEY_LEN + 1).to_le_bytes());
        assert!(parse(&b[..]).is_err());
    }

    #[test]
    fn huge_kv_count_rejected() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(u64::MAX.to_le_bytes());
        assert!(parse(&b[..]).is_err());
    }

    #[test]
    fn huge_skipped_length_does_not_allocate() {
        // A string value claiming u64::MAX bytes in a key we skip.
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        string(&mut b, "other");
        b.extend(8u32.to_le_bytes());
        b.extend(u64::MAX.to_le_bytes());
        assert!(parse(&b[..]).is_err());
    }

    #[test]
    fn oversized_kept_string_rejected() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        string(&mut b, "general.name");
        b.extend(8u32.to_le_bytes());
        b.extend((MAX_STRING_LEN + 1).to_le_bytes());
        assert!(parse(&b[..]).is_err());
    }

    #[test]
    fn nested_arrays_rejected() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        string(&mut b, "nested");
        b.extend(9u32.to_le_bytes());
        b.extend(9u32.to_le_bytes()); // element type: array
        b.extend(1u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        assert!(parse(&b[..]).is_err());
    }

    #[test]
    fn nested_empty_array_rejected() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        string(&mut b, "nested");
        b.extend(9u32.to_le_bytes());
        b.extend(9u32.to_le_bytes());
        b.extend(0u64.to_le_bytes()); // zero elements
        assert!(parse(&b[..]).is_err());
    }

    #[test]
    fn first_architecture_and_name_win() {
        let bytes = build(
            3,
            &[
                ("general.architecture", V::Str("llama")),
                ("general.name", V::Str("first")),
                ("general.name", V::Str("second")),
                ("general.architecture", V::Str("other")),
                ("llama.context_length", V::U32(2048)),
            ],
        );
        let info = parse(&bytes[..]).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("llama"));
        assert_eq!(info.name.as_deref(), Some("first"));
        assert_eq!(info.context_length, Some(2048));
    }

    #[test]
    fn context_candidates_are_capped() {
        let long = format!("{}.context_length", "x".repeat(200));
        let names: Vec<String> = (0..10).map(|i| format!("a{i}.context_length")).collect();
        let mut kvs: Vec<(&str, V)> = vec![(long.as_str(), V::U32(1))];
        for n in &names {
            kvs.push((n.as_str(), V::U32(7)));
        }
        kvs.push(("general.architecture", V::Str("a9")));
        kvs.push(("general.name", V::Str("n")));
        let info = parse(&build(3, &kvs)[..]).unwrap();
        // a9 was beyond the 8-candidate cap, so no context length is reported.
        assert_eq!(info.context_length, None);
        assert_eq!(info.architecture.as_deref(), Some("a9"));
    }

    #[test]
    fn read_info_missing_file_errors() {
        assert!(read_info(Path::new("/definitely/not/here.gguf")).is_err());
    }
}
