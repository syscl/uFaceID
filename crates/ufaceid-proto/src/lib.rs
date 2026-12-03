//! Hardened line protocol, Zeroizing wire codec, and cross-platform kernel peer
//! authentication shared across `ufaceidd`, `pam_ufaceid`, `ufaceid-lockagent`,
//! `ufaceid-sensor`, and the `ufaceid` CLI.

use std::ffi::{CStr, CString, c_char, c_int};
use std::io::{self, Read, Write};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use zeroize::Zeroizing;

#[cfg(target_os = "macos")]
pub const DEFAULT_SOCKET_PATH: &str = "/var/run/ufaceid/ufaceidd.sock";
#[cfg(not(target_os = "macos"))]
pub const DEFAULT_SOCKET_PATH: &str = "/run/ufaceid/ufaceidd.sock";

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(12);
const MAX_LINE_BYTES: u64 = 1024;
const MAX_SENSOR_LINE_BYTES: u64 = 32_768;
pub const MAX_SUBMIT_SAMPLES: usize = 8;

/// Single captured face feature frame transferred over a private `socketpair`
/// (`ufaceid-sensor` -> `ufaceid-lockagent`) or outbound over the authenticated
/// daemon socket (`ufaceid-lockagent` -> `ufaceidd`). Contains zero images.
#[derive(Debug, Clone, PartialEq)]
pub struct SensorSample {
    pub landmarks: [[f32; 2]; 5],
    pub pad_score: Option<f32>,
    pub quality: f32,
    pub pose_bucket: u8,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    Ping,
    Verify {
        user: String,
        service: String,
    },
    /// macOS Lock Screen unlock request carrying sensor feature samples captured by
    /// the isolated `ufaceid-sensor` worker and submitted outbound by Hardened-Runtime
    /// `ufaceid-lockagent`. `ufaceidd` reads `sample_count` subsequent `S ...` lines.
    UnlockSubmit {
        user: String,
        model_tag: String,
        sample_count: usize,
    },
    /// Re-syncs the dedicated `_ufaceid` escrow after the user changes their macOS password.
    /// Accepted ONLY on macOS while UNLOCKED, from the code-sign-verified Hardened-Runtime
    /// `ufaceid-lockagent`, rate-limited, after verifying via macOS OpenDirectory.
    UpdateEscrow {
        user: String,
        secret: Zeroizing<Vec<u8>>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Allow,
    Deny(String),
    Unavailable(String),
}

pub enum UnlockVerdict {
    Allow(Zeroizing<Vec<u8>>),
    Deny(String),
    Unavailable(String),
}

/// Cross-platform peer authentication policy for privileged IPC commands.
#[derive(Debug, Clone)]
pub struct PeerPolicy {
    /// Expected canonical executable path of the peer binary (required; no basename fallback).
    pub pinned_binary: PathBuf,
    /// Optional macOS `SecRequirement` expression (e.g., pinned cert CN/Team ID + identifier).
    /// When `None` on macOS, falls back to the static Designated Requirement of `pinned_binary`.
    pub macos_requirement: Option<String>,
    /// Require macOS Hardened Runtime (`CS_RUNTIME`, blocking `DYLD_INSERT_LIBRARIES` and
    /// `task_for_pid`). Always `true` in production.
    pub require_hardened_runtime: bool,
}

/// Verified kernel identity of a connected Unix domain socket peer.
#[derive(Debug, Clone)]
pub struct VerifiedPeer {
    pub euid: u32,
    pub pid: i32,
    pub exec_path: PathBuf,
    pub identifier: Option<String>,
    pub has_hardened_runtime: bool,
}

pub fn default_socket_path() -> PathBuf {
    std::env::var_os("UFACEID_SOCKET")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_SOCKET_PATH))
}

/// Validates usernames, service names, model tags, and reason tokens so protocol framing
/// and vault paths cannot be broken by whitespace, control chars, traversal, or dot names.
pub fn is_valid_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && !s.starts_with('.')
        && !s.contains("..")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

impl Request {
    pub fn encode(&self) -> io::Result<Zeroizing<String>> {
        match self {
            Request::Ping => Ok(Zeroizing::new("PING\n".to_owned())),
            Request::Verify { user, service } => {
                if !is_valid_token(user) || !is_valid_token(service) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid username or service token",
                    ));
                }
                Ok(Zeroizing::new(format!("VERIFY {user} {service}\n")))
            }
            Request::UnlockSubmit {
                user,
                model_tag,
                sample_count,
            } => {
                if !is_valid_token(user)
                    || !is_valid_token(model_tag)
                    || !(2..=MAX_SUBMIT_SAMPLES).contains(sample_count)
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid unlock submit header",
                    ));
                }
                Ok(Zeroizing::new(format!(
                    "UNLOCK_SUBMIT {user} {model_tag} {sample_count}\n"
                )))
            }
            Request::UpdateEscrow { user, secret } => {
                if !is_valid_token(user) || secret.is_empty() || secret.len() > 256 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid username or secret",
                    ));
                }
                let hex = encode_hex(secret);
                let mut wire = Zeroizing::new(String::with_capacity(16 + user.len() + hex.len()));
                wire.push_str("UPDATE_ESCROW ");
                wire.push_str(user);
                wire.push(' ');
                wire.push_str(&hex);
                wire.push('\n');
                Ok(wire)
            }
        }
    }

    pub fn parse(line: &str) -> io::Result<Self> {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        let mut parts = trimmed.split(' ');
        match (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) {
            (Some("PING"), None, None, None, None) => Ok(Request::Ping),
            (Some("VERIFY"), Some(user), Some(service), None, None)
                if is_valid_token(user) && is_valid_token(service) =>
            {
                Ok(Request::Verify {
                    user: user.to_owned(),
                    service: service.to_owned(),
                })
            }
            (Some("UNLOCK_SUBMIT"), Some(user), Some(model_tag), Some(count_str), None)
                if is_valid_token(user) && is_valid_token(model_tag) =>
            {
                let sample_count = count_str
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| (2..=MAX_SUBMIT_SAMPLES).contains(&n))
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid sample count")
                    })?;
                Ok(Request::UnlockSubmit {
                    user: user.to_owned(),
                    model_tag: model_tag.to_owned(),
                    sample_count,
                })
            }
            (Some("UPDATE_ESCROW"), Some(user), Some(hex), None, None) if is_valid_token(user) => {
                let secret = decode_hex(hex).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "malformed secret hex")
                })?;
                if secret.len() > 256 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "secret exceeds maximum length",
                    ));
                }
                Ok(Request::UpdateEscrow {
                    user: user.to_owned(),
                    secret,
                })
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "malformed request",
            )),
        }
    }
}

impl Verdict {
    pub fn encode(&self) -> String {
        match self {
            Verdict::Allow => "ALLOW\n".to_owned(),
            Verdict::Deny(reason) => {
                let safe = sanitize_reason(reason);
                format!("DENY {safe}\n")
            }
            Verdict::Unavailable(reason) => {
                let safe = sanitize_reason(reason);
                format!("UNAVAILABLE {safe}\n")
            }
        }
    }

    pub fn parse(line: &str) -> Self {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed == "ALLOW" {
            return Verdict::Allow;
        }
        if let Some(reason) = trimmed.strip_prefix("DENY ") {
            return Verdict::Deny(reason.to_owned());
        }
        if let Some(reason) = trimmed.strip_prefix("UNAVAILABLE ") {
            return Verdict::Unavailable(reason.to_owned());
        }
        Verdict::Unavailable("invalid_response".to_owned())
    }
}

fn encode_hex(bytes: &[u8]) -> Zeroizing<String> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = Zeroizing::new(String::with_capacity(bytes.len() * 2));
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

pub fn encode_unlock_ok(secret: &[u8]) -> Zeroizing<String> {
    let hex = encode_hex(secret);
    let mut s = Zeroizing::new(String::with_capacity(11 + hex.len()));
    s.push_str("UNLOCK_OK ");
    s.push_str(&hex);
    s.push('\n');
    s
}

fn decode_hex(hex: &str) -> Option<Zeroizing<Vec<u8>>> {
    let bytes = hex.as_bytes();
    if bytes.is_empty() || bytes.len() % 2 != 0 {
        return None;
    }
    let mut out = Zeroizing::new(Vec::with_capacity(bytes.len() / 2));
    for pair in bytes.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn sanitize_reason(reason: &str) -> String {
    let cleaned: String = reason
        .chars()
        .take(64)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "unknown".to_owned()
    } else {
        cleaned
    }
}

/// Reads a single newline-terminated UTF-8 line up to `limit` bytes directly into a
/// `Zeroizing` buffer without using an unzeroized `BufReader` intermediate heap buffer.
/// Safe for secret-carrying lines (`UNLOCK_OK`, `UPDATE_ESCROW`) and preserves any unread
/// bytes on the stream for subsequent reads.
pub fn read_bounded_line_zeroizing<R: Read>(
    reader: &mut R,
    limit: u64,
) -> io::Result<Zeroizing<String>> {
    let cap = limit.min(MAX_SENSOR_LINE_BYTES) as usize;
    let mut raw = Zeroizing::new(Vec::with_capacity(cap.min(256)));
    let mut byte = Zeroizing::new([0u8; 1]);

    loop {
        if raw.len() as u64 >= limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "line exceeded limit",
            ));
        }
        match reader.read(&mut byte[..]) {
            Ok(0) => {
                if raw.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "connection closed",
                    ));
                }
                break;
            }
            Ok(_) => {
                let b = byte[0];
                raw.push(b);
                if b == b'\n' {
                    break;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }

    let mut owned = Vec::new();
    std::mem::swap(&mut *raw, &mut owned);
    match String::from_utf8(owned) {
        Ok(s) => Ok(Zeroizing::new(s)),
        Err(err) => {
            let mut bad = Zeroizing::new(err.into_bytes());
            bad.clear();
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "line was not valid UTF-8",
            ))
        }
    }
}

pub fn read_bounded_line(stream: &mut UnixStream) -> io::Result<Zeroizing<String>> {
    read_bounded_line_zeroizing(stream, MAX_LINE_BYTES)
}

pub fn read_bounded_sensor_line(stream: &mut UnixStream) -> io::Result<Zeroizing<String>> {
    read_bounded_line_zeroizing(stream, MAX_SENSOR_LINE_BYTES)
}

/// Encodes a sensor capture result (`SAMPLES <model_tag> <count>\n` + sample lines).
pub fn encode_sensor_samples(model_tag: &str, samples: &[SensorSample]) -> String {
    let mut out = format!("SAMPLES {model_tag} {}\n", samples.len());
    for s in samples {
        append_sample_line(&mut out, s);
    }
    out
}

pub fn append_sample_line(out: &mut String, s: &SensorSample) {
    out.push_str("S2 ");
    match s.pad_score {
        Some(p) => out.push_str(&format!("{p:.6}")),
        None => out.push_str("none"),
    }
    out.push(' ');
    out.push_str(&format!("{:.4} {} ", s.quality.clamp(0.1, 4.0), s.pose_bucket.min(4)));
    for (i, pt) in s.landmarks.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{:.2},{:.2}", pt[0], pt[1]));
    }
    out.push(' ');
    for (i, &v) in s.embedding.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{v:.6}"));
    }
    out.push('\n');
}

/// Reads `SAMPLES <model_tag> <count>` + sample lines from a private `socketpair` stream
/// connected to an isolated `ufaceid-sensor` child process.
pub fn read_sensor_response(stream: &mut UnixStream) -> Result<(String, Vec<SensorSample>), String> {
    let header = read_bounded_line(stream).map_err(|e| format!("sensor_read_{}", e.kind()))?;
    let trimmed = header.trim_end_matches(['\r', '\n']);

    if let Some(reason) = trimmed.strip_prefix("ERR ") {
        return Err(reason.to_owned());
    }

    let mut parts = trimmed.split(' ');
    let (Some("SAMPLES"), Some(model_tag), Some(count_str), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err("sensor_bad_header".to_owned());
    };
    if !is_valid_token(model_tag) {
        return Err("sensor_bad_model_tag".to_owned());
    }
    let count: usize = count_str
        .parse()
        .ok()
        .filter(|&n| (2..=MAX_SUBMIT_SAMPLES).contains(&n))
        .ok_or_else(|| "sensor_bad_count".to_owned())?;

    let samples = read_sample_lines(stream, count)?;
    Ok((model_tag.to_owned(), samples))
}

/// Reads `count` validated `S ...` sample lines from `stream`.
pub fn read_sample_lines(
    stream: &mut UnixStream,
    count: usize,
) -> Result<Vec<SensorSample>, String> {
    if !(2..=MAX_SUBMIT_SAMPLES).contains(&count) {
        return Err("bad_sample_count".to_owned());
    }
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        let line =
            read_bounded_sensor_line(stream).map_err(|e| format!("sample_read_{}", e.kind()))?;
        let sample = parse_sensor_sample_line(&line).ok_or_else(|| "bad_sample_line".to_owned())?;
        samples.push(sample);
    }
    Ok(samples)
}

/// Parses a single `S2 <pad> <quality> <pose> <landmarks> <embedding>` (or legacy `S ...`) line,
/// strictly rejecting any non-finite (`NaN`/`inf`), out-of-range PAD/quality/pose, or zero-norm
/// embedding vectors, and re-normalizing the embedding to unit L2 norm.
pub fn parse_sensor_sample_line(line: &str) -> Option<SensorSample> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split(' ');
    let tag = parts.next()?;
    let (pad_str, quality, pose_bucket, lm_str, emb_str) = match tag {
        "S2" => {
            let (Some(pad_s), Some(q_s), Some(pose_s), Some(lm_s), Some(emb_s), None) = (
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
            ) else {
                return None;
            };
            let q = q_s.parse::<f32>().ok()?;
            if !q.is_finite() || !(0.05..=10.0).contains(&q) {
                return None;
            }
            let pose = pose_s.parse::<u8>().ok().filter(|&p| p <= 4)?;
            (pad_s, q.clamp(0.1, 4.0), pose, lm_s, emb_s)
        }
        "S" => {
            let (Some(pad_s), Some(lm_s), Some(emb_s), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return None;
            };
            (pad_s, 1.0f32, 0u8, lm_s, emb_s)
        }
        _ => return None,
    };

    let pad_score = if pad_str == "none" {
        None
    } else {
        let p = pad_str.parse::<f32>().ok()?;
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return None;
        }
        Some(p)
    };

    let lm_vals: Vec<f32> = lm_str
        .split(',')
        .map(|x| x.parse::<f32>().ok().filter(|v| v.is_finite()))
        .collect::<Option<Vec<_>>>()?;
    if lm_vals.len() != 10 {
        return None;
    }
    let mut landmarks = [[0.0f32; 2]; 5];
    for i in 0..5 {
        let x = lm_vals[i * 2];
        let y = lm_vals[i * 2 + 1];
        if !(-16_384.0..=16_384.0).contains(&x) || !(-16_384.0..=16_384.0).contains(&y) {
            return None;
        }
        landmarks[i] = [x, y];
    }

    let raw_embedding: Vec<f32> = emb_str
        .split(',')
        .map(|x| x.parse::<f32>().ok().filter(|v| v.is_finite()))
        .collect::<Option<Vec<_>>>()?;
    if raw_embedding.len() < 3 || raw_embedding.len() > 2048 {
        return None;
    }

    let norm = raw_embedding
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-6 {
        return None;
    }
    let inv = (1.0 / norm) as f32;
    let embedding: Vec<f32> = raw_embedding.into_iter().map(|v| v * inv).collect();

    Some(SensorSample {
        landmarks,
        pad_score,
        quality,
        pose_bucket,
        embedding,
    })
}

pub fn ping(socket: &Path, timeout: Duration) -> io::Result<()> {
    let mut stream = connect_with_timeout(socket, timeout)?;
    let req = Request::Ping.encode()?;
    stream.write_all(req.as_bytes())?;
    let line = read_bounded_line(&mut stream)?;
    if line.trim_end_matches(['\r', '\n']) == "PONG" {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected reply: {}", line.trim()),
        ))
    }
}

pub fn verify(socket: &Path, user: &str, service: &str, timeout: Duration) -> Verdict {
    let encoded = match (Request::Verify {
        user: user.to_owned(),
        service: service.to_owned(),
    })
    .encode()
    {
        Ok(s) => s,
        Err(_) => return Verdict::Unavailable("invalid_request".to_owned()),
    };

    let mut stream = match connect_with_timeout(socket, timeout) {
        Ok(s) => s,
        Err(e) => return Verdict::Unavailable(format!("connect_{}", e.kind())),
    };

    if let Err(e) = stream.write_all(encoded.as_bytes()) {
        return Verdict::Unavailable(format!("write_{}", e.kind()));
    }

    match read_bounded_line(&mut stream) {
        Ok(line) => Verdict::parse(&line),
        Err(e) => Verdict::Unavailable(format!("read_{}", e.kind())),
    }
}

/// Sends `UNLOCK_SUBMIT <user> <model_tag> <count>` + sample lines outbound to `ufaceidd`
/// and decodes the ephemeral secret directly into a `Zeroizing` buffer (zero unzeroized
/// `BufReader` copies).
pub fn submit_unlock_samples(
    socket: &Path,
    user: &str,
    model_tag: &str,
    samples: &[SensorSample],
    timeout: Duration,
) -> UnlockVerdict {
    let header = match (Request::UnlockSubmit {
        user: user.to_owned(),
        model_tag: model_tag.to_owned(),
        sample_count: samples.len(),
    })
    .encode()
    {
        Ok(h) => h,
        Err(_) => return UnlockVerdict::Unavailable("invalid_request".to_owned()),
    };

    let mut payload = String::with_capacity(header.len() + samples.len() * 4096);
    payload.push_str(&header);
    for s in samples {
        append_sample_line(&mut payload, s);
    }

    let mut stream = match connect_with_timeout(socket, timeout) {
        Ok(s) => s,
        Err(e) => return UnlockVerdict::Unavailable(format!("connect_{}", e.kind())),
    };

    if let Err(e) = stream.write_all(payload.as_bytes()) {
        return UnlockVerdict::Unavailable(format!("write_{}", e.kind()));
    }

    let line = match read_bounded_line(&mut stream) {
        Ok(l) => l,
        Err(e) => return UnlockVerdict::Unavailable(format!("read_{}", e.kind())),
    };

    let trimmed = line.trim_end_matches(['\r', '\n']);
    if let Some(hex) = trimmed.strip_prefix("UNLOCK_OK ") {
        match decode_hex(hex) {
            Some(secret) => UnlockVerdict::Allow(secret),
            None => UnlockVerdict::Unavailable("malformed_secret".to_owned()),
        }
    } else if let Some(reason) = trimmed.strip_prefix("DENY ") {
        UnlockVerdict::Deny(reason.to_owned())
    } else if let Some(reason) = trimmed.strip_prefix("UNAVAILABLE ") {
        UnlockVerdict::Unavailable(reason.to_owned())
    } else {
        UnlockVerdict::Unavailable("invalid_response".to_owned())
    }
}

/// Sends `UPDATE_ESCROW <user> <hex>` to `ufaceidd` while scrubbing all transient buffers.
pub fn update_escrow_secret(
    socket: &Path,
    user: &str,
    secret: &[u8],
    timeout: Duration,
) -> Verdict {
    let wire = match (Request::UpdateEscrow {
        user: user.to_owned(),
        secret: Zeroizing::new(secret.to_vec()),
    })
    .encode()
    {
        Ok(w) => w,
        Err(_) => return Verdict::Unavailable("invalid_request".to_owned()),
    };

    let mut stream = match connect_with_timeout(socket, timeout) {
        Ok(s) => s,
        Err(e) => return Verdict::Unavailable(format!("connect_{}", e.kind())),
    };

    if let Err(e) = stream.write_all(wire.as_bytes()) {
        return Verdict::Unavailable(format!("write_{}", e.kind()));
    }
    drop(wire);

    match read_bounded_line(&mut stream) {
        Ok(line) => Verdict::parse(&line),
        Err(e) => Verdict::Unavailable(format!("read_{}", e.kind())),
    }
}

fn connect_with_timeout(socket: &Path, timeout: Duration) -> io::Result<UnixStream> {
    let stream = UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    Ok(stream)
}

// ---------------------------------------------------------------------------
// Cross-platform kernel peer identity & code-signature verification
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
#[repr(C)]
struct MacPeerAuthResult {
    ok: i32,
    euid: u32,
    pid: i32,
    cs_flags: u32,
    has_hardened_runtime: i32,
    exec_path: [c_char; 4096],
    identifier: [c_char; 256],
    error_reason: [c_char; 128],
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn proc_pidpath(pid: c_int, buffer: *mut libc::c_void, buffersize: u32) -> c_int;
    fn ufaceid_macos_verify_peer(
        fd: i32,
        pinned_bin_path: *const c_char,
        requirement_str: *const c_char,
        require_hardened_runtime: i32,
        out: *mut MacPeerAuthResult,
    ) -> i32;
}

/// Cryptographically authenticates a connected peer against `policy`.
///
/// - **macOS:** Uses kernel `LOCAL_PEERTOKEN` (`audit_token_t`) + `SecCodeCopyGuestWithAttributes`
///   + `SecCodeCheckValidity` + `CS_RUNTIME` check + canonical binary path verification.
/// - **Linux:** Uses `SO_PEERCRED` + `pidfd_open` + `/proc/<pid>/exe` verification.
pub fn verify_peer_identity(
    stream: &UnixStream,
    policy: &PeerPolicy,
) -> Result<VerifiedPeer, String> {
    let expected_path =
        std::fs::canonicalize(&policy.pinned_binary).unwrap_or_else(|_| policy.pinned_binary.clone());

    #[cfg(target_os = "macos")]
    {
        let c_bin = CString::new(expected_path.to_string_lossy().as_bytes())
            .map_err(|_| "invalid_pinned_binary".to_owned())?;
        let c_req = match &policy.macos_requirement {
            Some(r) if !r.is_empty() => {
                Some(CString::new(r.as_bytes()).map_err(|_| "invalid_requirement".to_owned())?)
            }
            _ => None,
        };
        let mut res: MacPeerAuthResult = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            ufaceid_macos_verify_peer(
                stream.as_raw_fd(),
                c_bin.as_ptr(),
                c_req.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                if policy.require_hardened_runtime { 1 } else { 0 },
                &mut res,
            )
        };
        if ok != 1 || res.ok != 1 {
            let reason = unsafe { CStr::from_ptr(res.error_reason.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(if reason.is_empty() {
                "peer_verification_failed".to_owned()
            } else {
                reason
            });
        }

        let path_str = unsafe { CStr::from_ptr(res.exec_path.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        if path_str.is_empty() {
            return Err("peer_exec_path_unavailable".to_owned());
        }
        let actual_path = std::fs::canonicalize(&path_str).unwrap_or_else(|_| PathBuf::from(&path_str));
        if actual_path != expected_path {
            return Err("peer_path_mismatch".to_owned());
        }

        let ident_str = unsafe { CStr::from_ptr(res.identifier.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        Ok(VerifiedPeer {
            euid: res.euid,
            pid: res.pid,
            exec_path: actual_path,
            identifier: if ident_str.is_empty() {
                None
            } else {
                Some(ident_str)
            },
            has_hardened_runtime: res.has_hardened_runtime != 0,
        })
    }

    #[cfg(target_os = "linux")]
    {
        let cred = linux_peer_ucred(stream.as_raw_fd()).map_err(|_| "so_peercred_failed".to_owned())?;
        if cred.pid <= 0 {
            return Err("invalid_peer_pid".to_owned());
        }
        // Open a pidfd before reading /proc/<pid>/exe and confirm the process is still
        // alive via pidfd_send_signal(0) afterwards to prevent PID-reuse TOCTOU.
        let pidfd = unsafe { libc::syscall(libc::SYS_pidfd_open, cred.pid as libc::c_long, 0 as libc::c_long) } as i32;
        let actual_path = std::fs::read_link(format!("/proc/{}/exe", cred.pid))
            .map_err(|_| "peer_exe_read_failed".to_owned())?;
        let still_alive = if pidfd >= 0 {
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    pidfd as libc::c_long,
                    0 as libc::c_long,
                    std::ptr::null::<libc::siginfo_t>(),
                    0 as libc::c_long,
                )
            };
            unsafe { libc::close(pidfd) };
            rc == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
        } else {
            true
        };
        if !still_alive {
            return Err("peer_exited_during_check".to_owned());
        }
        let actual_canon = std::fs::canonicalize(&actual_path).unwrap_or(actual_path);
        if actual_canon != expected_path {
            return Err("peer_path_mismatch".to_owned());
        }
        Ok(VerifiedPeer {
            euid: cred.uid,
            pid: cred.pid,
            exec_path: actual_canon,
            identifier: None,
            has_hardened_runtime: false,
        })
    }
}

/// Returns the kernel-verified effective UID of the process connected to `stream`.
pub fn peer_uid(stream: &UnixStream) -> io::Result<u32> {
    let fd = stream.as_raw_fd();

    #[cfg(target_os = "macos")]
    {
        let mut uid: libc::uid_t = 0;
        let mut gid: libc::gid_t = 0;
        let rc = unsafe { libc::getpeereid(fd, &mut uid, &mut gid) };
        if rc == 0 {
            Ok(uid)
        } else {
            Err(io::Error::last_os_error())
        }
    }

    #[cfg(target_os = "linux")]
    {
        Ok(linux_peer_ucred(fd)?.uid)
    }
}

/// Returns the kernel-verified PID of the process connected to `stream`.
pub fn peer_pid(stream: &UnixStream) -> io::Result<i32> {
    let fd = stream.as_raw_fd();

    #[cfg(target_os = "macos")]
    {
        let mut pid: c_int = 0;
        let mut len = std::mem::size_of::<c_int>() as libc::socklen_t;
        let rc = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_LOCAL,
                libc::LOCAL_PEERPID,
                (&mut pid as *mut c_int).cast(),
                &mut len,
            )
        };
        if rc == 0 && pid > 0 {
            Ok(pid)
        } else {
            Err(io::Error::last_os_error())
        }
    }

    #[cfg(target_os = "linux")]
    {
        Ok(linux_peer_ucred(fd)?.pid)
    }
}

#[cfg(target_os = "linux")]
fn linux_peer_ucred(fd: c_int) -> io::Result<libc::ucred> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc == 0 {
        Ok(cred)
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Resolves the canonical on-disk executable path for `pid`.
pub fn peer_exec_path(pid: i32) -> Option<PathBuf> {
    if pid <= 0 {
        return None;
    }

    #[cfg(target_os = "macos")]
    {
        let mut buf = [0u8; 4096];
        let ret = unsafe { proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
        if ret <= 0 {
            return None;
        }
        let s = std::str::from_utf8(&buf[..ret as usize]).ok()?;
        let p = PathBuf::from(s);
        Some(std::fs::canonicalize(&p).unwrap_or(p))
    }

    #[cfg(target_os = "linux")]
    {
        std::fs::read_link(format!("/proc/{pid}/exe")).ok()
    }
}

pub fn current_euid() -> u32 {
    unsafe { libc::geteuid() }
}

pub fn lookup_uid(username: &str) -> Option<u32> {
    let c_name = CString::new(username).ok()?;
    let mut pwd = unsafe { std::mem::zeroed::<libc::passwd>() };
    let mut buf = vec![0u8; 4096];
    let mut result: *mut libc::passwd = std::ptr::null_mut();

    let rc = unsafe {
        libc::getpwnam_r(
            c_name.as_ptr(),
            &mut pwd,
            buf.as_mut_ptr().cast::<c_char>(),
            buf.len(),
            &mut result,
        )
    };
    if rc == 0 && !result.is_null() {
        Some(pwd.pw_uid)
    } else {
        None
    }
}

pub fn lookup_username(uid: u32) -> Option<String> {
    let mut pwd = unsafe { std::mem::zeroed::<libc::passwd>() };
    let mut buf = vec![0u8; 4096];
    let mut result: *mut libc::passwd = std::ptr::null_mut();

    let rc = unsafe {
        libc::getpwuid_r(
            uid,
            &mut pwd,
            buf.as_mut_ptr().cast::<c_char>(),
            buf.len(),
            &mut result,
        )
    };
    if rc == 0 && !result.is_null() && !pwd.pw_name.is_null() {
        unsafe { CStr::from_ptr(pwd.pw_name) }
            .to_str()
            .ok()
            .map(str::to_owned)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_requests_verdicts_and_strict_tokens() {
        let req = Request::Verify {
            user: "syscl".into(),
            service: "sudo".into(),
        };
        let encoded = req.encode().unwrap();
        assert_eq!(&*encoded, "VERIFY syscl sudo\n");
        assert_eq!(Request::parse(&encoded).unwrap(), req);

        let ureq = Request::UnlockSubmit {
            user: "syscl".into(),
            model_tag: "sface-128".into(),
            sample_count: 3,
        };
        let uenc = ureq.encode().unwrap();
        assert_eq!(&*uenc, "UNLOCK_SUBMIT syscl sface-128 3\n");
        assert_eq!(Request::parse(&uenc).unwrap(), ureq);

        assert_eq!(Request::parse("PING\n").unwrap(), Request::Ping);
        assert!(Request::parse("VERIFY bad user sudo\n").is_err());
        assert!(Request::parse("VERIFY ../etc sudo\n").is_err());
        assert!(!is_valid_token("."));
        assert!(!is_valid_token(".."));
        assert!(!is_valid_token(".hidden"));
        assert!(!is_valid_token("alice..bob"));
        assert!(Request::parse("UNLOCK_SUBMIT syscl sface-128 1\n").is_err());
        assert!(Request::parse("UNLOCK_SUBMIT syscl sface-128 99\n").is_err());

        assert_eq!(Verdict::parse(&Verdict::Allow.encode()), Verdict::Allow);
        assert_eq!(
            Verdict::parse(&Verdict::Deny("no_face".into()).encode()),
            Verdict::Deny("no_face".into())
        );

        let line = encode_unlock_ok(b"s3cr3t!");
        let hex = line.trim().strip_prefix("UNLOCK_OK ").unwrap();
        assert_eq!(&*decode_hex(hex).unwrap(), b"s3cr3t!");
    }

    #[test]
    fn sensor_sample_parser_rejects_nan_inf_out_of_range_and_normalizes() {
        let sample = SensorSample {
            landmarks: [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]],
            pad_score: Some(0.91),
            quality: 1.45,
            pose_bucket: 2,
            embedding: vec![3.0, 4.0, 0.0], // non-unit norm -> must be normalized
        };
        let encoded_s = encode_sensor_samples("glintr100-512", &[sample.clone()]);
        let second_line = encoded_s.lines().nth(1).unwrap();
        let parsed = parse_sensor_sample_line(second_line).unwrap();
        assert_eq!(parsed.landmarks, sample.landmarks);
        assert!((parsed.pad_score.unwrap() - 0.91).abs() < 1e-4);
        assert!((parsed.quality - 1.45).abs() < 1e-3);
        assert_eq!(parsed.pose_bucket, 2);
        let norm: f32 = parsed.embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);

        // Reject NaN, inf, out-of-range PAD/pose, zero vector
        assert!(parse_sensor_sample_line("S2 0.9 1.0 9 1,2,3,4,5,6,7,8,9,10 1,0,0").is_none());
        assert!(parse_sensor_sample_line("S2 0.9 NaN 0 1,2,3,4,5,6,7,8,9,10 1,0,0").is_none());
        assert!(parse_sensor_sample_line("S NaN 1,2,3,4,5,6,7,8,9,10 1,0,0").is_none());
        assert!(parse_sensor_sample_line("S 1.5 1,2,3,4,5,6,7,8,9,10 1,0,0").is_none());
        assert!(parse_sensor_sample_line("S -0.1 1,2,3,4,5,6,7,8,9,10 1,0,0").is_none());
        assert!(parse_sensor_sample_line("S 0.9 1,2,3,4,5,6,7,8,9,10 inf,0,0").is_none());
        assert!(parse_sensor_sample_line("S 0.9 1,2,3,4,5,6,7,8,9,10 0,0,0").is_none());
        assert!(parse_sensor_sample_line("S 0.9 NaN,2,3,4,5,6,7,8,9,10 1,0,0").is_none());
    }

    #[test]
    fn zeroizing_reader_preserves_multiline_stream_and_enforces_limit() {
        let mut cursor = io::Cursor::new(b"LINE1\nLINE2\n".to_vec());
        let l1 = read_bounded_line_zeroizing(&mut cursor, 32).unwrap();
        let l2 = read_bounded_line_zeroizing(&mut cursor, 32).unwrap();
        assert_eq!(&*l1, "LINE1\n");
        assert_eq!(&*l2, "LINE2\n");

        let mut too_long = io::Cursor::new(b"0123456789\n".to_vec());
        assert!(read_bounded_line_zeroizing(&mut too_long, 5).is_err());
    }

    #[test]
    fn root_uid_lookup_and_self_peer_verify_work() {
        assert_eq!(lookup_uid("root"), Some(0));
        assert_eq!(lookup_username(0).as_deref(), Some("root"));
        let self_path = peer_exec_path(std::process::id() as i32).expect("self exec path");
        assert!(self_path.exists());

        let (a, _b) = UnixStream::pair().expect("socketpair");
        // Verify our own test binary fails when hardened runtime is required (debug test bin has no CS_RUNTIME)
        // and passes when require_hardened_runtime = false + pinned to self_path.
        let policy_relaxed = PeerPolicy {
            pinned_binary: self_path.clone(),
            macos_requirement: None,
            require_hardened_runtime: false,
        };
        let verified = verify_peer_identity(&a, &policy_relaxed).expect("self peer auth");
        assert_eq!(verified.euid, current_euid());
        assert_eq!(verified.pid, std::process::id() as i32);

        #[cfg(target_os = "macos")]
        {
            let policy_strict = PeerPolicy {
                pinned_binary: self_path,
                macos_requirement: None,
                require_hardened_runtime: true,
            };
            let err = verify_peer_identity(&a, &policy_strict).unwrap_err();
            assert_eq!(err, "missing_hardened_runtime");
        }
    }
}
