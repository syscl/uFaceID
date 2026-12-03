//! `ufaceid-lockagent`: truly tiny, zero-ML, zero-camera macOS Lock Screen trigger helper.
//!
//! Security & Architecture:
//!   - Links ZERO ONNX Runtime and ZERO AVFoundation/camera decoders (~1 MB binary).
//!   - Keeps Apple's 100% native Lock Screen (`screenUnlockMode = 1`) untouched (zero private
//!     SkyLight APIs), coexisting cleanly with Touch ID, Apple Watch, and Password.
//!   - Spawns the ephemeral Seatbelt-sandboxed `ufaceid-sensor` worker on demand ONLY while
//!     locked & awake over an anonymous kernel `socketpair(AF_UNIX)` (zero `/tmp` sockets!).
//!   - Submits captured feature samples outbound to the rootless `_ufaceid` `ufaceidd` daemon
//!     over `/var/run/ufaceid/ufaceidd.sock`, authenticated by `LOCAL_PEERTOKEN` + `SecCode`
//!     (`CS_RUNTIME` Hardened Runtime).
//!   - Defaults to `--wait-for-input` so `Ctrl+Cmd+Q` while seated stays locked until you
//!     return and nudge the mouse / press a key (or explicitly pass `--no-delay`).

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("ufaceid-lockagent is macOS-only (Linux GNOME unlocks natively via pam_ufaceid.so).");
}

#[cfg(target_os = "macos")]
fn main() {
    macos_agent::run();
}

#[cfg(target_os = "macos")]
mod macos_agent {
    use std::ffi::CString;
    use std::fs;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::thread;
    use std::time::{Duration, Instant};

    use ufaceid_proto::{
        SensorSample, UnlockVerdict, Verdict, current_euid, default_socket_path, lookup_username,
        read_sensor_response, submit_unlock_samples, update_escrow_secret,
    };
    use zeroize::Zeroizing;

    const PINNED_SENSOR_BIN: &str = "/usr/local/libexec/ufaceid/ufaceid-sensor";

    unsafe extern "C" {
        fn ufaceid_la_init();
        fn ufaceid_la_is_ax_trusted(prompt: bool) -> bool;
        fn ufaceid_la_is_session_locked() -> bool;
        fn ufaceid_la_is_display_asleep() -> bool;
        fn ufaceid_la_seconds_since_last_hid_input() -> f64;
        fn ufaceid_la_seconds_since_last_keydown() -> f64;
        fn ufaceid_la_preflight_loginwindow(out_ax_err: *mut i32) -> i32;
        fn ufaceid_la_inject_utf16(units: *const u16, len: usize) -> i32;
        fn ufaceid_la_prompt_password_update(
            username: *const std::ffi::c_char,
            subtitle: *const std::ffi::c_char,
            out_buf: *mut u8,
            cap: usize,
        ) -> i32;
    }

    struct Config {
        socket: PathBuf,
        sensor_bin: PathBuf,
        user: String,
        liveness: String,
        quorum: usize,
        wait_for_input: bool,
        settle_ms: u64,
        max_failures: u32,
        prompt_ax: bool,
        grant_permissions: bool,
    }

    fn parse_args() -> Result<Config, String> {
        let user = lookup_username(current_euid())
            .or_else(|| std::env::var("USER").ok())
            .unwrap_or_else(|| "unknown".to_owned());
        let mut cfg = Config {
            socket: default_socket_path(),
            sensor_bin: PathBuf::from(PINNED_SENSOR_BIN),
            user,
            liveness: "passive".to_owned(),
            quorum: 3,
            wait_for_input: true, // Safe default: Ctrl+Cmd+Q stays locked until HID nudge!
            settle_ms: 650,
            max_failures: 5,
            prompt_ax: false,
            grant_permissions: false,
        };

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--socket" => {
                    cfg.socket = PathBuf::from(args.next().ok_or("--socket requires path")?);
                }
                "--sensor-bin" => {
                    cfg.sensor_bin = PathBuf::from(args.next().ok_or("--sensor-bin requires path")?);
                }
                "--user" => {
                    cfg.user = args.next().ok_or("--user requires username")?;
                }
                "--liveness" => {
                    let v = args.next().ok_or("--liveness requires passive|strict")?;
                    match v.to_ascii_lowercase().as_str() {
                        "passive" | "strict" => cfg.liveness = v.to_ascii_lowercase(),
                        _ => return Err(format!("invalid --liveness '{v}' (expected passive|strict)")),
                    }
                }
                "--quorum" => {
                    let v = args.next().ok_or("--quorum requires count")?;
                    cfg.quorum = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid count '{v}'"))?
                        .clamp(2, 8);
                }
                "--wait-for-input" => cfg.wait_for_input = true,
                "--no-delay" => {
                    cfg.wait_for_input = false;
                    cfg.settle_ms = 650;
                }
                "--settle-ms" => {
                    let v = args.next().ok_or("--settle-ms requires milliseconds")?;
                    cfg.settle_ms = v.parse().map_err(|_| format!("invalid ms '{v}'"))?;
                }
                "--prompt-ax" => cfg.prompt_ax = true,
                "--grant-permissions" => cfg.grant_permissions = true,
                "--max-failures" => {
                    let v = args.next().ok_or("--max-failures requires number")?;
                    cfg.max_failures = v.parse().map_err(|_| format!("invalid count '{v}'"))?;
                }
                "-h" | "--help" => {
                    return Err(
                        "usage: ufaceid-lockagent [--socket PATH] [--sensor-bin PATH] [--user USER] \
                         [--liveness passive|strict] [--quorum N] [--wait-for-input|--no-delay] \
                         [--settle-ms MS] [--prompt-ax] [--grant-permissions]"
                            .to_owned(),
                    );
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        Ok(cfg)
    }

    fn verify_trusted_sensor_binary(path: &Path) -> Result<PathBuf, String> {
        let meta = fs::symlink_metadata(path)
            .map_err(|e| format!("sensor binary unavailable ({}): {e}", path.display()))?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err("sensor_binary_is_symlink".to_owned());
        }
        // Must be owned by root (uid 0) and not group/world writable so UID 501 cannot tamper.
        if meta.uid() != 0 || (meta.permissions().mode() & 0o022) != 0 {
            return Err("sensor_binary_insecure_permissions".to_owned());
        }
        Ok(path.to_path_buf())
    }

    /// Spawns the ephemeral Seatbelt-sandboxed `ufaceid-sensor` worker connected over a private
    /// anonymous `socketpair` (FD 3), captures `quorum` live samples, and reaps the child immediately.
    fn capture_via_isolated_sensor(
        sensor_bin: &Path,
        quorum: usize,
        liveness: &str,
    ) -> Result<(String, Vec<SensorSample>), String> {
        let verified_bin = verify_trusted_sensor_binary(sensor_bin)?;
        let (mut parent_sock, child_sock) =
            UnixStream::pair().map_err(|e| format!("socketpair_{}", e.kind()))?;
        // Allow up to 20s for first-ever cold CoreML compile of GlintR100 + 1080p ISP warmup
        // (subsequent cached CoreML runs complete in ~2s total).
        parent_sock
            .set_read_timeout(Some(Duration::from_secs(20)))
            .map_err(|e| format!("timeout_set_{}", e.kind()))?;
        let child_raw_fd = child_sock.as_raw_fd();

        let mut cmd = Command::new(&verified_bin);
        cmd.arg("--ipc-fd")
            .arg("3")
            .arg("--quorum")
            .arg(quorum.to_string())
            .arg("--liveness")
            .arg(liveness)
            .arg("--timeout-ms")
            .arg("5500")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());

        unsafe {
            cmd.pre_exec(move || {
                // Dup child socketpair endpoint strictly onto FD 3 (inheritable without CLOEXEC).
                if child_raw_fd != 3 {
                    if libc::dup2(child_raw_fd, 3) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                let flags = libc::fcntl(3, libc::F_GETFD);
                if flags < 0 || libc::fcntl(3, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("sensor_spawn_{}", e.kind()))?;
        // Close our parent copy of the child's end so EOF propagates cleanly if sensor exits early.
        drop(child_sock);

        let res = read_sensor_response(&mut parent_sock);
        drop(parent_sock);

        // Reap child promptly (kill if somehow wedged after writing/closing).
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < wait_deadline => {
                    thread::sleep(Duration::from_millis(25));
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
            }
        }
        res
    }

    fn preflight_reason_str(code: i32) -> &'static str {
        match code {
            0 => "ok",
            -1 => "accessibility_not_trusted",
            -2 => "session_not_locked",
            -3 => "no_focused_ax_element",
            -4 => "focused_not_apple_loginwindow",
            -5 => "focused_not_secure_text_field",
            -6 => "secure_field_disabled",
            -7 => "user_already_typing",
            _ => "unknown",
        }
    }

    pub fn run() {
        let cfg = match parse_args() {
            Ok(c) => c,
            Err(msg) => {
                eprintln!("{msg}");
                std::process::exit(2);
            }
        };

        unsafe { ufaceid_la_init() };

        if cfg.grant_permissions {
            println!("Requesting Camera & Accessibility permissions for uFaceID...");
            if let Ok(verified_bin) = verify_trusted_sensor_binary(&cfg.sensor_bin) {
                let _ = Command::new(verified_bin).arg("--grant-camera").status();
            } else {
                eprintln!(
                    "  warning: sensor binary not verified at {}",
                    cfg.sensor_bin.display()
                );
            }
            let ax = unsafe { ufaceid_la_is_ax_trusted(true) };
            println!(
                "  Accessibility: {}",
                if ax {
                    "GRANTED"
                } else {
                    "PROMPTED: enable ufaceid-lockagent in System Settings > Privacy & Security > Accessibility"
                }
            );
            return;
        }

        let ax_ok = unsafe { ufaceid_la_is_ax_trusted(cfg.prompt_ax) };
        if !ax_ok {
            eprintln!(
                "ufaceid-lockagent: Accessibility permission not yet granted. \
                 Enable ufaceid-lockagent in System Settings > Privacy & Security > Accessibility."
            );
        }

        // Request Camera TCC once from the launchd-owned process while unlocked (never turns on LED)
        // so TCC attributes Camera permission directly to `ufaceid-lockagent`, not Terminal.
        if cfg.prompt_ax && !unsafe { ufaceid_la_is_session_locked() } {
            let sensor_for_tcc = cfg.sensor_bin.clone();
            thread::spawn(move || {
                if let Ok(verified_bin) = verify_trusted_sensor_binary(&sensor_for_tcc) {
                    let status = Command::new(verified_bin)
                        .arg("--grant-camera")
                        .stdin(Stdio::null())
                        .status();
                    eprintln!("ufaceid-lockagent: camera TCC preflight finished ({status:?})");
                }
            });
        }

        eprintln!(
            "ufaceid-lockagent running (zero-ML) for user={} socket={} sensor={} liveness={} wait_for_input={} settle_ms={} ax_trusted={}",
            cfg.user,
            cfg.socket.display(),
            cfg.sensor_bin.display(),
            cfg.liveness,
            cfg.wait_for_input,
            cfg.settle_ms,
            ax_ok
        );

        let mut was_locked = false;
        let mut locked_at: Option<Instant> = None;
        let mut injected_at: Option<Instant> = None;
        let mut needs_password_update = false;
        let mut gate_open = false;
        let mut logged_gate_wait = false;
        let mut logged_display_asleep = false;
        let mut failures: u32 = 0;
        let mut next_attempt_at = Instant::now();
        let mut warned_ax = false;
        let mut last_preflight_code: i32 = 0;

        loop {
            let locked = unsafe { ufaceid_la_is_session_locked() };

            if !locked {
                if was_locked {
                    eprintln!("ufaceid-lockagent: screen unlocked");
                    if needs_password_update {
                        needs_password_update = false;
                        thread::sleep(Duration::from_millis(800));
                        run_password_update_dialog(&cfg.socket, &cfg.user);
                    }
                }
                was_locked = false;
                locked_at = None;
                injected_at = None;
                gate_open = false;
                logged_gate_wait = false;
                logged_display_asleep = false;
                failures = 0;
                warned_ax = false;
                last_preflight_code = 0;
                thread::sleep(Duration::from_millis(250));
                continue;
            }

            if !was_locked {
                was_locked = true;
                locked_at = Some(Instant::now());
                injected_at = None;
                gate_open = !cfg.wait_for_input;
                logged_gate_wait = false;
                logged_display_asleep = false;
                failures = 0;
                last_preflight_code = 0;
                next_attempt_at = Instant::now() + Duration::from_millis(cfg.settle_ms);
                eprintln!(
                    "ufaceid-lockagent: lock screen detected (wait_for_input={}, settle={}ms)",
                    cfg.wait_for_input, cfg.settle_ms
                );
            }

            // Do not activate camera while display is asleep!
            if unsafe { ufaceid_la_is_display_asleep() } {
                if !logged_display_asleep {
                    eprintln!("ufaceid-lockagent: display is asleep; waiting for wake");
                    logged_display_asleep = true;
                }
                thread::sleep(Duration::from_millis(400));
                continue;
            }
            logged_display_asleep = false;

            // One-shot post-injection guard: never loop stale passwords into loginwindow.
            if let Some(t_inj) = injected_at {
                if !needs_password_update && t_inj.elapsed() >= Duration::from_millis(2200) {
                    needs_password_update = true;
                    eprintln!(
                        "ufaceid-lockagent: screen remained locked after injection; escrowed password appears stale, will prompt after unlock"
                    );
                }
                thread::sleep(Duration::from_millis(400));
                continue;
            }

            if failures >= cfg.max_failures {
                thread::sleep(Duration::from_millis(500));
                continue;
            }

            let now = Instant::now();
            let elapsed_locked = locked_at.map(|t| now.duration_since(t)).unwrap_or_default();

            // Post-lock gate (ON by default): waits for user HID nudge after manual lock.
            if !gate_open {
                if elapsed_locked >= Duration::from_millis(cfg.settle_ms) {
                    let hid_idle = unsafe { ufaceid_la_seconds_since_last_hid_input() };
                    if !logged_gate_wait {
                        eprintln!(
                            "ufaceid-lockagent: waiting for unlock intent (move mouse, click, or tap Shift; hid_idle={hid_idle:.2}s)"
                        );
                        logged_gate_wait = true;
                    }
                    if hid_idle.is_finite() && hid_idle < 0.65 {
                        gate_open = true;
                        eprintln!(
                            "ufaceid-lockagent: unlock intent detected (hid_idle={hid_idle:.2}s) -> starting isolated sensor"
                        );
                    }
                }
                thread::sleep(Duration::from_millis(100));
                continue;
            }

            if now < next_attempt_at {
                thread::sleep(Duration::from_millis(100));
                continue;
            }

            if !unsafe { ufaceid_la_is_ax_trusted(false) } {
                if !warned_ax {
                    eprintln!("ufaceid-lockagent: waiting for Accessibility permission");
                    warned_ax = true;
                }
                thread::sleep(Duration::from_millis(1000));
                continue;
            }

            // Skip scan if user is actively typing their password manually.
            let key_idle = unsafe { ufaceid_la_seconds_since_last_keydown() };
            if key_idle.is_finite() && key_idle < 0.8 && elapsed_locked > Duration::from_secs(2) {
                thread::sleep(Duration::from_millis(250));
                continue;
            }

            let mut ax_err: i32 = 0;
            let preflight = unsafe { ufaceid_la_preflight_loginwindow(&mut ax_err) };
            if preflight != 0 {
                if preflight != last_preflight_code {
                    eprintln!(
                        "ufaceid-lockagent: preflight waiting ({}, code={preflight}, ax_err={ax_err})",
                        preflight_reason_str(preflight)
                    );
                    last_preflight_code = preflight;
                }
                thread::sleep(Duration::from_millis(250));
                continue;
            }
            last_preflight_code = 0;

            eprintln!("ufaceid-lockagent: preflight ok -> spawning Seatbelt-confined ufaceid-sensor");
            let scan_started = Instant::now();
            let (model_tag, samples) =
                match capture_via_isolated_sensor(&cfg.sensor_bin, cfg.quorum, &cfg.liveness) {
                    Ok(res) => res,
                    Err(reason) => {
                        eprintln!("ufaceid-lockagent: sensor capture ended ({reason})");
                        next_attempt_at = Instant::now() + Duration::from_secs(2);
                        continue;
                    }
                };

            // Abort before touching daemon escrow if user started typing during sensor capture.
            let scan_window_secs = scan_started.elapsed().as_secs_f64() + 0.15;
            let key_idle = unsafe { ufaceid_la_seconds_since_last_keydown() };
            if key_idle.is_finite() && key_idle < scan_window_secs {
                eprintln!(
                    "ufaceid-lockagent: user typed during scan (key_idle={key_idle:.2}s < {scan_window_secs:.2}s) -> aborting before UNLOCK_SUBMIT"
                );
                next_attempt_at = Instant::now() + Duration::from_secs(2);
                continue;
            }

            match submit_unlock_samples(
                &cfg.socket,
                &cfg.user,
                &model_tag,
                &samples,
                Duration::from_secs(6),
            ) {
                UnlockVerdict::Allow(secret_utf8) => {
                    let total_window_secs = scan_started.elapsed().as_secs_f64() + 0.15;
                    let key_idle = unsafe { ufaceid_la_seconds_since_last_keydown() };
                    if key_idle.is_finite() && key_idle < total_window_secs {
                        drop(secret_utf8);
                        eprintln!("ufaceid-lockagent: user typed before injection -> aborting cleanly");
                        next_attempt_at = Instant::now() + Duration::from_secs(2);
                        continue;
                    }

                    let ok = inject_secret(&secret_utf8);
                    drop(secret_utf8);
                    if ok {
                        eprintln!("ufaceid-lockagent: verified face -> unlocked loginwindow");
                        injected_at = Some(Instant::now());
                    } else {
                        next_attempt_at = Instant::now() + Duration::from_secs(2);
                    }
                }
                UnlockVerdict::Deny(reason) => {
                    eprintln!("ufaceid-lockagent: ufaceidd denied ({reason})");
                    if reason == "password_changed" || reason == "escrow_not_configured" {
                        needs_password_update = true;
                        failures = cfg.max_failures;
                        eprintln!(
                            "ufaceid-lockagent: macOS password change detected ({reason}); pausing face unlock until updated after login"
                        );
                    } else if reason.starts_with("unauthorized_") || reason == "locked_out" {
                        failures = cfg.max_failures;
                    } else if reason != "no_face" && reason != "session_not_locked" {
                        failures += 1;
                    }
                    next_attempt_at = Instant::now() + Duration::from_secs(2);
                }
                UnlockVerdict::Unavailable(reason) => {
                    eprintln!("ufaceid-lockagent: ufaceidd unavailable ({reason})");
                    next_attempt_at = Instant::now() + Duration::from_secs(3);
                }
            }
        }
    }

    fn run_password_update_dialog(socket: &Path, user: &str) {
        let Ok(c_user) = CString::new(user) else {
            return;
        };
        let mut subtitle = String::new();

        for attempt in 0..3 {
            let c_sub =
                CString::new(subtitle.as_str()).unwrap_or_else(|_| CString::new("").unwrap());
            let mut buf = Zeroizing::new(vec![0u8; 256]);
            let len = unsafe {
                ufaceid_la_prompt_password_update(
                    c_user.as_ptr(),
                    c_sub.as_ptr(),
                    buf.as_mut_ptr(),
                    buf.len(),
                )
            };
            if len <= 0 {
                eprintln!("ufaceid-lockagent: password update deferred by user");
                return;
            }
            let secret = Zeroizing::new(buf[..len as usize].to_vec());
            drop(buf);

            match update_escrow_secret(socket, user, &secret, Duration::from_secs(5)) {
                Verdict::Allow => {
                    eprintln!(
                        "ufaceid-lockagent: updated dedicated _ufaceid escrow password for '{user}'"
                    );
                    return;
                }
                Verdict::Deny(reason) if reason == "invalid_password" && attempt < 2 => {
                    eprintln!(
                        "ufaceid-lockagent: entered password did not match OpenDirectory; re-prompting"
                    );
                    subtitle = format!(
                        "That password did not match your macOS login password for \"{user}\". Please try again."
                    );
                }
                other => {
                    eprintln!("ufaceid-lockagent: escrow update failed ({other:?})");
                    return;
                }
            }
        }
    }

    fn inject_secret(secret_utf8: &[u8]) -> bool {
        let Ok(as_str) = std::str::from_utf8(secret_utf8) else {
            eprintln!("ufaceid-lockagent: malformed UTF-8 secret");
            return false;
        };
        let utf16 = Zeroizing::new(as_str.encode_utf16().collect::<Vec<u16>>());
        if utf16.is_empty() {
            return false;
        }
        let rc = unsafe { ufaceid_la_inject_utf16(utf16.as_ptr(), utf16.len()) };
        if rc != 0 {
            eprintln!("ufaceid-lockagent: injection aborted safely (code={rc})");
            return false;
        }
        true
    }
}
