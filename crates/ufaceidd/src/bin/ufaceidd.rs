//! `ufaceidd`: rootless, privilege-separated cross-platform face authentication daemon.
//!
//! Runs as dedicated non-root system user `_ufaceid` on BOTH macOS and Linux GNOME:
//!
//!   - **Linux GNOME (`--mode real`)**:
//!       Directly owns V4L2 camera (via group `video`) + ONNX Runtime + `/var/lib/ufaceid/vault`.
//!       Serves `VERIFY <user> <service>` to `pam_ufaceid.so` (GDM / `polkit-1` / `sudo`).
//!       Zero password escrow (`UNLOCK_SUBMIT` / `UPDATE_ESCROW` compiled out on Linux!).
//!
//!   - **macOS Lock Screen (`--mode vault`)**:
//!       Zero camera, zero ONNX, zero `/tmp` sockets, zero `sudo` PAM escalation!
//!       Refuses `VERIFY` (`macos_pam_disabled`) so UID 501 can never escalate to `root`.
//!       Serves `UNLOCK_SUBMIT` & rate-limited `UPDATE_ESCROW` ONLY when ALL 5 gates pass:
//!         1. Kernel `LOCAL_PEERTOKEN` (`audit_token_t`) + `SecCodeCheckValidity` + `CS_RUNTIME`
//!            (Hardened Runtime) + pinned `--lockagent-bin` + matching user UID
//!         2. Independent session-lock check (`CGSSessionScreenIsLocked` / `notifyd`) before & after
//!         3. Fail-closed OpenDirectory `passwordLastSetTime` match
//!         4. Encrypted persistent lockout with exponential backoff
//!         5. Minimum `Passive`/`Strict` liveness + AAD-bound template match inside `_ufaceid`

#[cfg(target_os = "macos")]
use std::collections::HashMap;
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
#[cfg(target_os = "macos")]
use std::time::Instant;

use ufaceid_ml::liveness::LivenessMode;
use ufaceid_proto::{
    PeerPolicy, Request, Verdict, current_euid, default_socket_path, lookup_uid, peer_uid,
    read_bounded_line,
};
#[cfg(target_os = "macos")]
use ufaceid_proto::{SensorSample, encode_unlock_ok, read_sample_lines, verify_peer_identity};
#[cfg(target_os = "macos")]
use ufaceid_vault::EscrowRecord;
use ufaceid_vault::Vault;
use ufaceidd::{
    DEFAULT_QUORUM_FRAMES, RealAuthenticator, RealConfig, VaultAdjudicator, default_models_dir,
};
#[cfg(target_os = "macos")]
use ufaceidd::{check_password_drift_fail_closed, os_password_last_set_secs, verify_os_password};

const MAX_CONCURRENT_CLIENTS: usize = 16;
#[cfg(target_os = "macos")]
const ESCROW_UPDATE_MAX_ATTEMPTS: usize = 3;
#[cfg(target_os = "macos")]
const ESCROW_UPDATE_WINDOW: Duration = Duration::from_secs(300);

trait Authenticator: Send {
    fn verify(&mut self, user: &str, service: &str) -> Verdict;
    #[cfg(target_os = "macos")]
    fn adjudicate_submitted(
        &mut self,
        _user: &str,
        _model_tag: &str,
        _samples: &[SensorSample],
    ) -> Verdict {
        Verdict::Deny("unlock_submit_unsupported".into())
    }
    #[cfg(target_os = "macos")]
    fn load_escrow_record(&self, _user: &str) -> Result<Option<EscrowRecord>, String> {
        Ok(None)
    }
    #[cfg(target_os = "macos")]
    fn save_escrow_with_ts(
        &mut self,
        _user: &str,
        _secret: &[u8],
        _password_last_set_secs: i64,
    ) -> Result<(), String> {
        Err("unsupported in this mode".into())
    }
}

struct MockAuthenticator {
    allow: bool,
    delay: Duration,
}

impl Authenticator for MockAuthenticator {
    fn verify(&mut self, _user: &str, _service: &str) -> Verdict {
        if !self.delay.is_zero() {
            thread::sleep(self.delay);
        }
        if self.allow {
            Verdict::Allow
        } else {
            Verdict::Deny("mock_denied".to_owned())
        }
    }
}

impl Authenticator for RealAuthenticator {
    fn verify(&mut self, user: &str, _service: &str) -> Verdict {
        self.verify_user(user)
    }

    #[cfg(target_os = "macos")]
    fn load_escrow_record(&self, user: &str) -> Result<Option<EscrowRecord>, String> {
        RealAuthenticator::load_escrow_record(self, user)
    }

    #[cfg(target_os = "macos")]
    fn save_escrow_with_ts(
        &mut self,
        user: &str,
        secret: &[u8],
        password_last_set_secs: i64,
    ) -> Result<(), String> {
        RealAuthenticator::save_escrow_with_ts(self, user, secret, password_last_set_secs)
    }
}

impl Authenticator for VaultAdjudicator {
    fn verify(&mut self, _user: &str, _service: &str) -> Verdict {
        // Vault-only mode intentionally refuses PAM VERIFY so an Aqua sensor process
        // running under UID 501 can NEVER escalate to root via sudo!
        Verdict::Deny("macos_pam_disabled".to_owned())
    }

    #[cfg(target_os = "macos")]
    fn adjudicate_submitted(
        &mut self,
        user: &str,
        model_tag: &str,
        samples: &[SensorSample],
    ) -> Verdict {
        VaultAdjudicator::adjudicate_submitted(self, user, model_tag, samples)
    }

    #[cfg(target_os = "macos")]
    fn load_escrow_record(&self, user: &str) -> Result<Option<EscrowRecord>, String> {
        VaultAdjudicator::load_escrow_record(self, user)
    }

    #[cfg(target_os = "macos")]
    fn save_escrow_with_ts(
        &mut self,
        user: &str,
        secret: &[u8],
        password_last_set_secs: i64,
    ) -> Result<(), String> {
        VaultAdjudicator::save_escrow_with_ts(self, user, secret, password_last_set_secs)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DaemonMode {
    Vault,
    Real,
    MockAllow,
    MockDeny,
}

struct Config {
    socket: PathBuf,
    socket_mode: u32,
    mode: DaemonMode,
    delay: Duration,
    models_dir: PathBuf,
    vault_dir: PathBuf,
    camera_device: Option<String>,
    liveness: LivenessMode,
    threshold: Option<f32>,
    quorum: usize,
    scan_timeout: Duration,
    lockagent_policy: Option<PeerPolicy>,
}

fn parse_args() -> Result<Config, String> {
    #[cfg(target_os = "macos")]
    let default_mode = DaemonMode::Vault;
    #[cfg(not(target_os = "macos"))]
    let default_mode = DaemonMode::Real;

    let mut cfg = Config {
        socket: default_socket_path(),
        socket_mode: 0o666,
        mode: default_mode,
        delay: Duration::from_millis(0),
        models_dir: default_models_dir(),
        vault_dir: Vault::default_dir(),
        camera_device: None,
        liveness: LivenessMode::Passive,
        threshold: None,
        quorum: DEFAULT_QUORUM_FRAMES,
        scan_timeout: Duration::from_millis(3500),
        lockagent_policy: None,
    };

    let mut lockagent_bin: Option<PathBuf> = None;
    let mut lockagent_req: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--socket" => cfg.socket = PathBuf::from(args.next().ok_or("--socket requires path")?),
            "--mode" => {
                let val = args.next().ok_or("--mode requires vault|real|allow|deny")?;
                cfg.mode = match val.as_str() {
                    "vault" => DaemonMode::Vault,
                    "real" => DaemonMode::Real,
                    "allow" => DaemonMode::MockAllow,
                    "deny" => DaemonMode::MockDeny,
                    _ => {
                        return Err(format!(
                            "invalid --mode '{val}' (expected vault|real|allow|deny)"
                        ))
                    }
                };
            }
            "--models-dir" => {
                cfg.models_dir = PathBuf::from(args.next().ok_or("--models-dir requires path")?);
            }
            "--vault-dir" => {
                cfg.vault_dir = PathBuf::from(args.next().ok_or("--vault-dir requires path")?);
            }
            "--camera" => {
                cfg.camera_device = Some(args.next().ok_or("--camera requires device path")?);
            }
            "--liveness" => {
                let val = args.next().ok_or("--liveness requires off|passive|strict")?;
                cfg.liveness = LivenessMode::parse(&val)
                    .ok_or_else(|| format!("invalid --liveness '{val}'"))?;
            }
            "--threshold" => {
                let val = args.next().ok_or("--threshold requires float")?;
                cfg.threshold = Some(val.parse().map_err(|_| format!("invalid float '{val}'"))?);
            }
            "--quorum" => {
                let val = args.next().ok_or("--quorum requires count")?;
                cfg.quorum = val.parse().map_err(|_| format!("invalid integer '{val}'"))?;
            }
            "--timeout-ms" => {
                let val = args.next().ok_or("--timeout-ms requires ms")?;
                let ms: u64 = val.parse().map_err(|_| format!("invalid ms '{val}'"))?;
                cfg.scan_timeout = Duration::from_millis(ms);
            }
            "--delay-ms" => {
                let val = args.next().ok_or("--delay-ms requires ms")?;
                let ms: u64 = val.parse().map_err(|_| format!("invalid ms '{val}'"))?;
                cfg.delay = Duration::from_millis(ms);
            }
            "--lockagent-bin" => {
                let p = PathBuf::from(args.next().ok_or("--lockagent-bin requires path")?);
                lockagent_bin = Some(std::fs::canonicalize(&p).unwrap_or(p));
            }
            "--lockagent-req" => {
                lockagent_req = Some(args.next().ok_or("--lockagent-req requires SecRequirement")?);
            }
            "--socket-mode" => {
                let val = args.next().ok_or("--socket-mode requires octal")?;
                cfg.socket_mode =
                    u32::from_str_radix(&val, 8).map_err(|_| format!("invalid octal '{val}'"))?;
            }
            "-h" | "--help" => {
                return Err(
                    "usage: ufaceidd [--socket PATH] [--mode vault|real|allow|deny] [--models-dir DIR] \
                     [--vault-dir DIR] [--liveness off|passive|strict] [--threshold F] [--quorum N] \
                     [--camera DEV] [--timeout-ms MS] [--lockagent-bin PATH] [--lockagent-req REQ]"
                        .to_owned(),
                );
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    if let Some(bin) = lockagent_bin {
        cfg.lockagent_policy = Some(PeerPolicy {
            pinned_binary: bin,
            macos_requirement: lockagent_req,
            require_hardened_runtime: true,
        });
    }
    Ok(cfg)
}

fn is_peer_uid_authorized(caller_uid: u32, daemon_uid: u32, target_user: &str) -> bool {
    if caller_uid == 0 || caller_uid == daemon_uid {
        return true;
    }
    lookup_uid(target_user) == Some(caller_uid)
}

/// Cryptographically authenticates `ufaceid-lockagent` via kernel `LOCAL_PEERTOKEN` +
/// `SecCodeCheckValidity` + `CS_RUNTIME` + exact canonical `--lockagent-bin` match.
/// Fail-closed if `--lockagent-bin` is not configured (zero basename fallback!).
#[cfg(target_os = "macos")]
fn verify_lockagent_caller(
    stream: &UnixStream,
    daemon_uid: u32,
    target_user: &str,
    policy: Option<&PeerPolicy>,
) -> Result<(), String> {
    let Some(policy) = policy else {
        return Err("lockagent_not_pinned".to_owned());
    };
    let peer = verify_peer_identity(stream, policy)?;
    if !is_peer_uid_authorized(peer.euid, daemon_uid, target_user) {
        return Err("uid_mismatch".to_owned());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn is_macos_session_locked() -> bool {
    use std::ffi::{c_char, c_int, c_void};

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGSessionCopyCurrentDictionary() -> *const c_void;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringCreateWithCString(
            alloc: *const c_void,
            c_str: *const c_char,
            encoding: u32,
        ) -> *const c_void;
        fn CFDictionaryGetValue(dict: *const c_void, key: *const c_void) -> *const c_void;
        fn CFGetTypeID(cf: *const c_void) -> usize;
        fn CFBooleanGetTypeID() -> usize;
        fn CFBooleanGetValue(b: *const c_void) -> bool;
        fn CFRelease(cf: *const c_void);
    }

    unsafe extern "C" {
        fn notify_register_check(name: *const c_char, out_token: *mut c_int) -> u32;
        fn notify_get_state(token: c_int, state: *mut u64) -> u32;
        fn notify_cancel(token: c_int) -> u32;
    }

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    unsafe {
        let dict = CGSessionCopyCurrentDictionary();
        if !dict.is_null() {
            let key = CFStringCreateWithCString(
                std::ptr::null(),
                c"CGSSessionScreenIsLocked".as_ptr(),
                K_CF_STRING_ENCODING_UTF8,
            );
            let mut locked = false;
            if !key.is_null() {
                let val = CFDictionaryGetValue(dict, key);
                if !val.is_null() && CFGetTypeID(val) == CFBooleanGetTypeID() {
                    locked = CFBooleanGetValue(val);
                }
                CFRelease(key);
            }
            CFRelease(dict);
            return locked;
        }

        let mut token: c_int = 0;
        if notify_register_check(
            c"com.apple.sessionagent.screenIsLocked".as_ptr(),
            &mut token,
        ) == 0
        {
            let mut state: u64 = 0;
            let ok = notify_get_state(token, &mut state) == 0;
            notify_cancel(token);
            if ok {
                return state != 0;
            }
        }
        false
    }
}

struct EscrowRateLimiter {
    #[cfg(target_os = "macos")]
    attempts: HashMap<String, Vec<Instant>>,
}

impl EscrowRateLimiter {
    fn new() -> Self {
        Self {
            #[cfg(target_os = "macos")]
            attempts: HashMap::new(),
        }
    }

    #[cfg(target_os = "macos")]
    fn check_and_record(&mut self, user: &str) -> bool {
        let now = Instant::now();
        let entry = self.attempts.entry(user.to_owned()).or_default();
        entry.retain(|t| now.duration_since(*t) < ESCROW_UPDATE_WINDOW);
        if entry.len() >= ESCROW_UPDATE_MAX_ATTEMPTS {
            return false;
        }
        entry.push(now);
        true
    }
}

struct ActiveGuard(Arc<AtomicUsize>);
impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn handle_client(
    mut stream: UnixStream,
    daemon_uid: u32,
    lockagent_policy: Option<Arc<PeerPolicy>>,
    auth: Arc<Mutex<Box<dyn Authenticator>>>,
    escrow_limiter: Arc<Mutex<EscrowRateLimiter>>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(4)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(4)));

    let caller_uid = match peer_uid(&stream) {
        Ok(uid) => uid,
        Err(e) => {
            eprintln!("ufaceidd: peer_uid failed: {e}");
            return;
        }
    };

    let line = match read_bounded_line(&mut stream) {
        Ok(l) => l,
        Err(_) => return,
    };

    match Request::parse(&line) {
        Ok(Request::Ping) => {
            let _ = stream.write_all(b"PONG\n");
        }
        Ok(Request::Verify { user, service }) => {
            let reply = if !is_peer_uid_authorized(caller_uid, daemon_uid, &user) {
                eprintln!(
                    "ufaceidd: rejected unauthorized peer uid={caller_uid} for user={user} service={service}"
                );
                Verdict::Deny("unauthorized_peer".to_owned()).encode()
            } else {
                let verdict = match auth.lock() {
                    Ok(mut guard) => guard.verify(&user, &service),
                    Err(_) => Verdict::Unavailable("auth_lock_poisoned".to_owned()),
                };
                eprintln!(
                    "ufaceidd: peer_uid={caller_uid} user={user} service={service} -> {verdict:?}"
                );
                verdict.encode()
            };
            let _ = stream.write_all(reply.as_bytes());
        }
        #[cfg(target_os = "macos")]
        Ok(Request::UnlockSubmit {
            user,
            model_tag,
            sample_count,
        }) => {
            // Gate 1: Kernel LOCAL_PEERTOKEN + SecCode + CS_RUNTIME + pinned binary + UID.
            if let Err(reason) =
                verify_lockagent_caller(&stream, daemon_uid, &user, lockagent_policy.as_deref())
            {
                eprintln!(
                    "ufaceidd: UNLOCK_SUBMIT rejected unauthorized caller uid={caller_uid} user={user} ({reason})"
                );
                let _ = stream.write_all(
                    Verdict::Deny(format!("unauthorized_lockagent_{reason}"))
                        .encode()
                        .as_bytes(),
                );
                return;
            }

            // Read bounded, finite, unit-normalized feature samples from the verified peer.
            let samples = match read_sample_lines(&mut stream, sample_count) {
                Ok(s) => s,
                Err(reason) => {
                    eprintln!("ufaceidd: UNLOCK_SUBMIT bad samples ({reason}) user={user}");
                    let _ = stream.write_all(Verdict::Deny(reason).encode().as_bytes());
                    return;
                }
            };

            // Gate 2: Independent screen-lock verification inside `_ufaceid` daemon.
            if !is_macos_session_locked() {
                eprintln!("ufaceidd: UNLOCK_SUBMIT refused (screen is NOT locked) user={user}");
                let _ = stream.write_all(
                    Verdict::Deny("session_not_locked".into())
                        .encode()
                        .as_bytes(),
                );
                return;
            }

            let Ok(mut guard) = auth.lock() else {
                let _ = stream.write_all(
                    Verdict::Unavailable("auth_lock_poisoned".into())
                        .encode()
                        .as_bytes(),
                );
                return;
            };

            // Gate 3: Fail-closed OpenDirectory `passwordLastSetTime` drift check.
            let stored_ts = match guard.load_escrow_record(&user) {
                Ok(Some(rec)) => rec.password_last_set_secs,
                Ok(None) => {
                    let _ = stream.write_all(
                        Verdict::Deny("escrow_not_configured".into())
                            .encode()
                            .as_bytes(),
                    );
                    return;
                }
                Err(e) => {
                    eprintln!("ufaceidd: UNLOCK_SUBMIT escrow read error for {user}: {e}");
                    let _ = stream.write_all(
                        Verdict::Unavailable("escrow_error".into())
                            .encode()
                            .as_bytes(),
                    );
                    return;
                }
            };
            let live_ts = os_password_last_set_secs(&user);
            if let Err(drift_reason) = check_password_drift_fail_closed(stored_ts, live_ts) {
                eprintln!(
                    "ufaceidd: UNLOCK_SUBMIT refused ({drift_reason}: stored_ts={stored_ts} live_ts={live_ts}) user={user}"
                );
                let reply = if drift_reason == "od_timestamp_unavailable" {
                    Verdict::Unavailable(drift_reason.into())
                } else {
                    Verdict::Deny(drift_reason.into())
                };
                let _ = stream.write_all(reply.encode().as_bytes());
                return;
            }

            // Gate 4 & 5: Persistent lockout + liveness + AAD template adjudication inside `_ufaceid`.
            let verdict = guard.adjudicate_submitted(&user, &model_tag, &samples);
            if verdict != Verdict::Allow {
                eprintln!("ufaceidd: UNLOCK_SUBMIT user={user} -> {verdict:?}");
                let _ = stream.write_all(verdict.encode().as_bytes());
                return;
            }

            // Re-verify session is STILL locked immediately before decrypting & releasing escrow!
            if !is_macos_session_locked() {
                let _ = stream.write_all(
                    Verdict::Deny("session_not_locked".into())
                        .encode()
                        .as_bytes(),
                );
                return;
            }

            match guard.load_escrow_record(&user) {
                Ok(Some(rec)) => {
                    let wire = encode_unlock_ok(&rec.secret);
                    let _ = stream.write_all(wire.as_bytes());
                    eprintln!("ufaceidd: UNLOCK_SUBMIT user={user} -> Allow (secret released while locked)");
                }
                Ok(None) => {
                    let _ = stream.write_all(
                        Verdict::Deny("escrow_not_configured".into())
                            .encode()
                            .as_bytes(),
                    );
                }
                Err(e) => {
                    eprintln!("ufaceidd: UNLOCK_SUBMIT escrow load error for {user}: {e}");
                    let _ = stream.write_all(
                        Verdict::Unavailable("escrow_error".into())
                            .encode()
                            .as_bytes(),
                    );
                }
            }
        }
        #[cfg(target_os = "macos")]
        Ok(Request::UpdateEscrow { user, secret }) => {
            // Gate 1: Kernel LOCAL_PEERTOKEN + SecCode + CS_RUNTIME + pinned binary + UID.
            if let Err(reason) =
                verify_lockagent_caller(&stream, daemon_uid, &user, lockagent_policy.as_deref())
            {
                eprintln!(
                    "ufaceidd: UPDATE_ESCROW rejected unauthorized caller uid={caller_uid} user={user} ({reason})"
                );
                let _ = stream.write_all(
                    Verdict::Deny(format!("unauthorized_lockagent_{reason}"))
                        .encode()
                        .as_bytes(),
                );
                return;
            }
            // Gate 2: Only allow escrow password updates while UNLOCKED.
            if is_macos_session_locked() {
                let _ = stream.write_all(Verdict::Deny("session_locked".into()).encode().as_bytes());
                return;
            }
            // Gate 3: Rate limit BEFORE touching OpenDirectory (prevents OD account lockout DoS).
            let allowed_rate = escrow_limiter
                .lock()
                .map(|mut l| l.check_and_record(&user))
                .unwrap_or(false);
            if !allowed_rate {
                eprintln!("ufaceidd: UPDATE_ESCROW rate-limited user={user}");
                let _ = stream.write_all(Verdict::Deny("rate_limited".into()).encode().as_bytes());
                return;
            }
            // Gate 4: Proof of ownership against macOS OpenDirectory.
            if !verify_os_password(&user, &secret) {
                let _ = stream.write_all(
                    Verdict::Deny("invalid_password".into())
                        .encode()
                        .as_bytes(),
                );
                return;
            }
            let ts = os_password_last_set_secs(&user);
            if ts <= 0 {
                let _ = stream.write_all(
                    Verdict::Unavailable("od_timestamp_unavailable".into())
                        .encode()
                        .as_bytes(),
                );
                return;
            }
            let Ok(mut guard) = auth.lock() else {
                let _ = stream.write_all(
                    Verdict::Unavailable("auth_lock_poisoned".into())
                        .encode()
                        .as_bytes(),
                );
                return;
            };
            match guard.save_escrow_with_ts(&user, &secret, ts) {
                Ok(()) => {
                    eprintln!(
                        "ufaceidd: UPDATE_ESCROW succeeded for user={user} (password_last_set={ts})"
                    );
                    let _ = stream.write_all(Verdict::Allow.encode().as_bytes());
                }
                Err(e) => {
                    eprintln!("ufaceidd: UPDATE_ESCROW save failed for user={user}: {e}");
                    let _ = stream.write_all(
                        Verdict::Unavailable("escrow_save_error".into())
                            .encode()
                            .as_bytes(),
                    );
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        Ok(Request::UnlockSubmit { .. } | Request::UpdateEscrow { .. }) => {
            let _ = (lockagent_policy, escrow_limiter);
            let _ = stream.write_all(
                Verdict::Deny("unsupported_on_platform".into())
                    .encode()
                    .as_bytes(),
            );
        }
        Err(_) => {
            let _ = stream.write_all(
                Verdict::Unavailable("bad_request".to_owned())
                    .encode()
                    .as_bytes(),
            );
        }
    }
}

#[cfg(target_os = "macos")]
fn try_activate_launchd_socket(name: &std::ffi::CStr) -> io::Result<Option<UnixListener>> {
    use std::os::unix::io::FromRawFd;

    unsafe extern "C" {
        fn launch_activate_socket(
            name: *const std::ffi::c_char,
            fds: *mut *mut libc::c_int,
            cnt: *mut libc::size_t,
        ) -> libc::c_int;
    }

    let mut fds: *mut libc::c_int = std::ptr::null_mut();
    let mut cnt: libc::size_t = 0;
    let rc = unsafe { launch_activate_socket(name.as_ptr(), &mut fds, &mut cnt) };
    if rc == libc::ESRCH || rc == libc::ENOENT {
        return Ok(None);
    }
    if rc != 0 {
        return Err(io::Error::from_raw_os_error(rc));
    }
    if fds.is_null() || cnt == 0 {
        if !fds.is_null() {
            unsafe { libc::free(fds.cast()) };
        }
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "launch_activate_socket returned 0 descriptors",
        ));
    }

    let fd = unsafe { *fds };
    for i in 1..cnt {
        unsafe { libc::close(*fds.add(i)) };
    }
    unsafe {
        libc::free(fds.cast());
        let flags = libc::fcntl(fd, libc::F_GETFD);
        if flags >= 0 {
            let _ = libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
        }
        Ok(Some(UnixListener::from_raw_fd(fd)))
    }
}

fn bind_socket(path: &Path, mode: u32) -> io::Result<UnixListener> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    // Bind with restrictive umask (0177) so the socket never briefly has broader permissions.
    let old_umask = unsafe { libc::umask(0o177) };
    let bind_res = UnixListener::bind(path);
    unsafe { libc::umask(old_umask) };
    let listener = bind_res?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))?;
    Ok(listener)
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    let authenticator: Box<dyn Authenticator> = match cfg.mode {
        DaemonMode::Vault => {
            if cfg.lockagent_policy.is_none() {
                eprintln!(
                    "ufaceidd: warning: --lockagent-bin not set; UNLOCK_SUBMIT and UPDATE_ESCROW will fail closed"
                );
            }
            match VaultAdjudicator::open(
                cfg.vault_dir.clone(),
                cfg.liveness,
                cfg.threshold,
                cfg.quorum,
            ) {
                Ok(v) => Box::new(v),
                Err(e) => {
                    eprintln!("ufaceidd: failed to open vault: {e}");
                    std::process::exit(1);
                }
            }
        }
        DaemonMode::Real => match RealAuthenticator::load(RealConfig {
            models_dir: cfg.models_dir.clone(),
            vault_dir: cfg.vault_dir.clone(),
            camera_device: cfg.camera_device.clone(),
            liveness: cfg.liveness,
            threshold: cfg.threshold,
            quorum: cfg.quorum,
            scan_timeout: cfg.scan_timeout,
            strict_integrity: true,
        }) {
            Ok(real) => Box::new(real),
            Err(e) => {
                eprintln!("ufaceidd: failed to initialize ML engine: {e}");
                std::process::exit(1);
            }
        },
        DaemonMode::MockAllow => Box::new(MockAuthenticator {
            allow: true,
            delay: cfg.delay,
        }),
        DaemonMode::MockDeny => Box::new(MockAuthenticator {
            allow: false,
            delay: cfg.delay,
        }),
    };

    let (listener, via_launchd) = {
        #[cfg(target_os = "macos")]
        let activated = match try_activate_launchd_socket(c"Listeners") {
            Ok(opt) => opt,
            Err(e) => {
                eprintln!("ufaceidd: launch_activate_socket failed: {e}");
                std::process::exit(1);
            }
        };
        #[cfg(not(target_os = "macos"))]
        let activated: Option<UnixListener> = None;

        if let Some(l) = activated {
            (l, true)
        } else {
            match bind_socket(&cfg.socket, cfg.socket_mode) {
                Ok(l) => (l, false),
                Err(e) => {
                    eprintln!("ufaceidd: failed to bind {}: {e}", cfg.socket.display());
                    std::process::exit(1);
                }
            }
        }
    };

    let daemon_uid = current_euid();
    let lockagent_policy = cfg.lockagent_policy.map(Arc::new);
    let auth: Arc<Mutex<Box<dyn Authenticator>>> = Arc::new(Mutex::new(authenticator));
    let escrow_limiter = Arc::new(Mutex::new(EscrowRateLimiter::new()));
    let active_clients = Arc::new(AtomicUsize::new(0));

    eprintln!(
        "ufaceidd listening on {} (via={}, uid={daemon_uid}, vault={}, liveness={})",
        cfg.socket.display(),
        if via_launchd { "launchd" } else { "bind" },
        cfg.vault_dir.display(),
        cfg.liveness.as_str()
    );

    for conn in listener.incoming() {
        match conn {
            Ok(mut stream) => {
                let prev = active_clients.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_CLIENTS {
                    active_clients.fetch_sub(1, Ordering::AcqRel);
                    let _ = stream.write_all(b"UNAVAILABLE server_busy\n");
                    continue;
                }
                let guard = ActiveGuard(Arc::clone(&active_clients));
                let auth = Arc::clone(&auth);
                let policy = lockagent_policy.clone();
                let limiter = Arc::clone(&escrow_limiter);
                thread::spawn(move || {
                    let _guard = guard;
                    handle_client(stream, daemon_uid, policy, auth, limiter);
                });
            }
            Err(e) => eprintln!("ufaceidd: accept error: {e}"),
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn launchd_socket_activation_falls_back_cleanly_outside_launchd() {
        let res = try_activate_launchd_socket(c"Listeners").expect("non-launchd fallback");
        assert!(res.is_none());
    }
}
