//! `ufaceid-lockagent`: truly tiny, zero-ML, zero-camera macOS Lock Screen trigger helper.
//!
//! Security & Architecture:
//!   - Links ZERO ONNX Runtime and ZERO AVFoundation/camera decoders (~1 MB binary).
//!   - Keeps Apple's 100% native Lock Screen (`screenUnlockMode = 1`) untouched (zero private
//!     SkyLight APIs), coexisting cleanly with Touch ID, Apple Watch, and Password.
//!   - Spawns the ephemeral Seatbelt-sandboxed `ufaceid-sensor` worker on demand ONLY while
//!     locked & awake over an anonymous kernel `socketpair(AF_UNIX)` (zero `/tmp` sockets!).
//!   - Submits captured feature samples outbound to the rootless `_ufaceid` `ufaceidd` daemon
//!     over `/var/run/ufaceid.sock` (`launchd` socket-activated), authenticated by `LOCAL_PEERTOKEN` + `SecCode`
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
    use std::time::{Duration, Instant, SystemTime};

    use ufaceid_proto::{
        SensorSample, UnlockVerdict, Verdict, current_euid, default_socket_path, lookup_username,
        read_sensor_response, submit_unlock_samples, update_escrow_secret,
    };
    use zeroize::Zeroizing;

    const PINNED_SENSOR_BIN: &str = "/usr/local/libexec/ufaceid/ufaceid-sensor";

    unsafe extern "C" {
        fn ufaceid_la_init();
        fn ufaceid_la_take_wake_event() -> bool;
        fn ufaceid_la_is_ax_trusted(prompt: bool) -> bool;
        fn ufaceid_la_is_session_locked() -> bool;
        fn ufaceid_la_is_display_asleep() -> bool;
        fn ufaceid_la_seconds_since_last_hid_input() -> f64;
        fn ufaceid_la_seconds_since_last_keydown() -> f64;
        fn ufaceid_la_preflight_loginwindow(out_ax_err: *mut i32) -> i32;
        fn ufaceid_la_inject_utf16(
            units: *const u16,
            len: usize,
            clear_existing: bool,
        ) -> i32;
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
            .arg(if cfg!(target_arch = "x86_64") {
                "8000"
            } else {
                "5500"
            })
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

        let max_injection_retries: u32 = cfg.max_failures.max(1);

        let epoch = Instant::now();
        let now_s = || epoch.elapsed().as_secs_f64();
        // macOS quantizes `CGEventSourceSecondsSinceLastEventType(..., kCGEventKeyDown)` to 0.5 s
        // buckets and publishes updates after bucket close. Tracking the monotonic timestamp
        // `now_s() - key_idle` cleanly distinguishes: (a) no keyDown, (b) single trigger keyDown
        // at gate-open/wake, and (c) active manual typing during scan.
        let current_keydown_ts = || -> Option<f64> {
            let ki = unsafe { ufaceid_la_seconds_since_last_keydown() };
            if ki.is_finite() && ki >= 0.0 {
                Some(now_s() - ki)
            } else {
                None
            }
        };

        let mut was_locked = false;
        let mut locked_at: Option<Instant> = None;
        let mut injected_at: Option<Instant> = None;
        let mut injection_attempts_this_lock: u32 = 0;
        let mut logged_injection_failure = false;
        let mut force_clear_existing = false;
        let mut needs_password_update = false;
        let mut gate_open = false;
        let mut gate_armed = false;
        let mut gate_opened_at: Option<Instant> = None;
        let mut prev_hid_idle: f64 = 0.0;
        let mut baseline_kd_ts: Option<f64> = None;
        let mut wake_triggered_by_keydown = false;
        let mut display_was_asleep = false;
        let mut logged_gate_wait = false;
        let mut logged_display_asleep = false;
        let mut failures: u32 = 0;
        let mut next_attempt_at = Instant::now();
        let mut warned_ax = false;
        let mut last_preflight_code: i32 = 0;
        let mut last_wall = SystemTime::now();

        loop {
            // Detect deep system sleep / clamshell lid-open via wall-clock discontinuity (> 3 s jump
            // across a short poll tick) in addition to NSWorkspace wake notifications and CGDisplayIsAsleep.
            let now_wall = SystemTime::now();
            let sleep_jumped = now_wall
                .duration_since(last_wall)
                .map(|d| d >= Duration::from_secs(3))
                .unwrap_or(false);
            last_wall = now_wall;

            let wake_notified = unsafe { ufaceid_la_take_wake_event() };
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
                injection_attempts_this_lock = 0;
                logged_injection_failure = false;
                force_clear_existing = false;
                gate_open = false;
                gate_armed = false;
                gate_opened_at = None;
                prev_hid_idle = 0.0;
                baseline_kd_ts = None;
                wake_triggered_by_keydown = false;
                display_was_asleep = false;
                logged_gate_wait = false;
                logged_display_asleep = false;
                failures = 0;
                warned_ax = false;
                last_preflight_code = 0;
                thread::sleep(Duration::from_millis(200));
                continue;
            }

            if !was_locked {
                was_locked = true;
                locked_at = Some(Instant::now());
                injected_at = None;
                injection_attempts_this_lock = 0;
                logged_injection_failure = false;
                force_clear_existing = false;
                let woke_into_lock = wake_notified || sleep_jumped;
                gate_open = !cfg.wait_for_input || woke_into_lock;
                gate_armed = false;
                gate_opened_at = if gate_open { Some(Instant::now()) } else { None };
                prev_hid_idle = 0.0;
                baseline_kd_ts = if gate_open { current_keydown_ts() } else { None };
                let ki = unsafe { ufaceid_la_seconds_since_last_keydown() };
                wake_triggered_by_keydown = woke_into_lock && ki.is_finite() && ki < 1.5;
                display_was_asleep = false;
                logged_gate_wait = false;
                logged_display_asleep = false;
                failures = 0;
                last_preflight_code = 0;
                let initial_settle = if woke_into_lock {
                    250
                } else {
                    cfg.settle_ms
                };
                next_attempt_at = Instant::now() + Duration::from_millis(initial_settle);
                eprintln!(
                    "ufaceid-lockagent: lock screen detected (wait_for_input={}, wake_passthrough={}, settle={}ms)",
                    cfg.wait_for_input, woke_into_lock, initial_settle
                );
            }

            // Do not activate camera while display is asleep!
            if unsafe { ufaceid_la_is_display_asleep() } {
                display_was_asleep = true;
                // Keep baseline_kd_ts synced to pre-wake keys (e.g. Esc that slept the display)
                // without overwriting it if a fresh wake keypress just landed.
                let ki = unsafe { ufaceid_la_seconds_since_last_keydown() };
                if ki.is_finite() && ki > 1.5 {
                    baseline_kd_ts = Some(now_s() - ki);
                }
                if !logged_display_asleep {
                    eprintln!("ufaceid-lockagent: display is asleep; waiting for wake");
                    logged_display_asleep = true;
                }
                thread::sleep(Duration::from_millis(50));
                continue;
            }

            // Lid open / display wake / system wake / screensaver stop immediately opens the gate
            // without requiring a touchpad or mouse move!
            let woke_from_sleep = display_was_asleep || wake_notified || sleep_jumped;
            if woke_from_sleep {
                // A fresh Esc/sleep->wake cycle clears the password box, so allow an immediate
                // retry (capped at `max_injection_retries` so a bad escrow never spams loginwindow).
                // Ignore any stale wake notification arriving < 600ms after injection unless display
                // actually slept (`display_was_asleep`).
                let mut retried_after_injection = false;
                if let Some(t_inj) = injected_at {
                    let real_post_inject_wake = display_was_asleep
                        || t_inj.elapsed() >= Duration::from_millis(600);
                    if real_post_inject_wake
                        && injection_attempts_this_lock < max_injection_retries
                    {
                        injected_at = None;
                        logged_injection_failure = false;
                        retried_after_injection = true;
                    }
                }
                display_was_asleep = false;
                logged_display_asleep = false;
                let ki = unsafe { ufaceid_la_seconds_since_last_keydown() };
                wake_triggered_by_keydown = ki.is_finite() && ki < 1.5;
                if baseline_kd_ts.is_none() {
                    baseline_kd_ts = current_keydown_ts();
                }
                let was_closed = !gate_open;
                gate_open = true;
                gate_armed = false;
                gate_opened_at = Some(Instant::now());
                if failures >= cfg.max_failures && !needs_password_update {
                    failures = 0;
                }
                next_attempt_at = Instant::now();
                if was_closed || retried_after_injection {
                    eprintln!(
                        "ufaceid-lockagent: wake/lid-open detected (retry={}, key_wake={wake_triggered_by_keydown}) -> starting isolated sensor immediately",
                        retried_after_injection
                    );
                }
            }

            // Post-injection guard: wait 2.0s for loginwindow to accept the injected password.
            // If it remains locked (e.g. a stray user keystroke interleaved during injection),
            // automatically retry with full field clear up to `max_injection_retries` (default 5)
            // before pausing and flagging a password-update prompt after manual unlock.
            if let Some(t_inj) = injected_at {
                if t_inj.elapsed() >= Duration::from_millis(2000) {
                    if injection_attempts_this_lock < max_injection_retries {
                        eprintln!(
                            "ufaceid-lockagent: screen remained locked after injection #{injection_attempts_this_lock}/{max_injection_retries} -> retrying cleanly"
                        );
                        injected_at = None;
                        logged_injection_failure = false;
                        force_clear_existing = true;
                        next_attempt_at = Instant::now() + Duration::from_millis(300);
                    } else if !logged_injection_failure {
                        logged_injection_failure = true;
                        needs_password_update = true;
                        eprintln!(
                            "ufaceid-lockagent: screen remained locked after {injection_attempts_this_lock} injections; pausing retries and will prompt after unlock"
                        );
                    }
                }
                thread::sleep(Duration::from_millis(50));
                continue;
            }

            if failures >= cfg.max_failures {
                thread::sleep(Duration::from_millis(200));
                continue;
            }

            let now = Instant::now();
            let elapsed_locked = locked_at.map(|t| now.duration_since(t)).unwrap_or_default();

            // Post-lock gate (ON by default): waits for a genuine NEW HID nudge after manual Ctrl+Cmd+Q lock.
            if !gate_open {
                if elapsed_locked >= Duration::from_millis(cfg.settle_ms) && now >= next_attempt_at
                {
                    let hid_idle = unsafe { ufaceid_la_seconds_since_last_hid_input() };
                    if !gate_armed {
                        // Wait until input has settled briefly (e.g. fingers off Ctrl+Cmd+Q or
                        // user finished typing) before arming drop detection.
                        if hid_idle.is_finite() && hid_idle >= 0.25 {
                            gate_armed = true;
                            prev_hid_idle = hid_idle;
                            baseline_kd_ts = current_keydown_ts();
                            wake_triggered_by_keydown = false;
                            if !logged_gate_wait {
                                eprintln!(
                                    "ufaceid-lockagent: waiting for unlock intent (move mouse, click, tap Shift/key, or open lid; hid_idle={hid_idle:.2}s)"
                                );
                                logged_gate_wait = true;
                            }
                        }
                        thread::sleep(Duration::from_millis(30));
                        continue;
                    }

                    if hid_idle.is_finite() && (hid_idle + 0.05 < prev_hid_idle) {
                        gate_open = true;
                        gate_armed = false;
                        gate_opened_at = Some(Instant::now());
                        next_attempt_at = Instant::now();
                        eprintln!(
                            "ufaceid-lockagent: unlock intent detected (hid_idle={hid_idle:.2}s, prev={prev_hid_idle:.2}s) -> starting isolated sensor"
                        );
                        // Fall straight through to preflight + sensor spawn with zero extra sleep!
                    } else {
                        if hid_idle.is_finite() {
                            prev_hid_idle = hid_idle;
                        }
                        thread::sleep(Duration::from_millis(30));
                        continue;
                    }
                } else {
                    thread::sleep(Duration::from_millis(30));
                    continue;
                }
            }

            if now < next_attempt_at {
                thread::sleep(Duration::from_millis(30));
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
                thread::sleep(Duration::from_millis(40));
                continue;
            }
            last_preflight_code = 0;

            eprintln!("ufaceid-lockagent: preflight ok -> spawning Seatbelt-confined ufaceid-sensor");
            let scan_started_s = now_s();
            let (model_tag, samples) =
                match capture_via_isolated_sensor(&cfg.sensor_bin, cfg.quorum, &cfg.liveness) {
                    Ok(res) => res,
                    Err(reason) => {
                        eprintln!("ufaceid-lockagent: sensor capture ended ({reason})");
                        next_attempt_at = Instant::now() + Duration::from_secs(2);
                        continue;
                    }
                };

            match submit_unlock_samples(
                &cfg.socket,
                &cfg.user,
                &model_tag,
                &samples,
                Duration::from_secs(6),
            ) {
                UnlockVerdict::Allow(secret_utf8) => {
                    // Ensure at least one 0.5s WindowServer timestamp bucket has elapsed since
                    // gate open so `kCGEventKeyDown` reflects any key pressed to trigger unlock.
                    if let Some(opened_at) = gate_opened_at {
                        let min_publish = Duration::from_millis(550);
                        if let Some(rem) = min_publish.checked_sub(opened_at.elapsed()) {
                            thread::sleep(rem);
                        }
                    }

                    let mut kd_before_inject = current_keydown_ts();
                    let typed_during_scan = kd_before_inject
                        .map(|ts| ts > scan_started_s + 0.15)
                        .unwrap_or(false);

                    // If the user typed keys during the scan (e.g. random keys `advgdtfewt` or
                    // continuous typing), wait for a genuine 450ms typing pause (up to 2.5s) so
                    // field clear + password injection never interleaves with live keystrokes.
                    if typed_during_scan {
                        let wait_deadline = Instant::now() + Duration::from_millis(2500);
                        let mut paused = false;
                        while Instant::now() < wait_deadline {
                            if !unsafe { ufaceid_la_is_session_locked() } {
                                break;
                            }
                            let hid_idle = unsafe { ufaceid_la_seconds_since_last_hid_input() };
                            if hid_idle.is_finite() && hid_idle >= 0.45 {
                                paused = true;
                                break;
                            }
                            thread::sleep(Duration::from_millis(30));
                        }
                        if !unsafe { ufaceid_la_is_session_locked() } {
                            drop(secret_utf8);
                            continue;
                        }
                        if !paused {
                            drop(secret_utf8);
                            force_clear_existing = true;
                            eprintln!(
                                "ufaceid-lockagent: user still actively typing -> deferring injection cleanly"
                            );
                            next_attempt_at = Instant::now() + Duration::from_millis(800);
                            continue;
                        }
                        kd_before_inject = current_keydown_ts();
                    }

                    let keydown_since_baseline = match (kd_before_inject, baseline_kd_ts) {
                        (Some(now_ts), Some(base_ts)) => now_ts > base_ts + 0.25,
                        _ => false,
                    };
                    let clear_existing = wake_triggered_by_keydown
                        || typed_during_scan
                        || keydown_since_baseline
                        || force_clear_existing;
                    wake_triggered_by_keydown = false;

                    let ok = inject_secret(&secret_utf8, clear_existing);
                    drop(secret_utf8);
                    // Discard any wake notifications queued before/during sensor capture so they
                    // cannot immediately trip a false retry right after this injection.
                    let _ = unsafe { ufaceid_la_take_wake_event() };
                    if ok {
                        force_clear_existing = false;
                        injection_attempts_this_lock =
                            injection_attempts_this_lock.saturating_add(1);
                        logged_injection_failure = false;
                        eprintln!(
                            "ufaceid-lockagent: verified face -> unlocked loginwindow (attempt={injection_attempts_this_lock}/{max_injection_retries}, clear_existing={clear_existing})"
                        );
                        injected_at = Some(Instant::now());
                    } else {
                        force_clear_existing = true;
                        next_attempt_at = Instant::now() + Duration::from_secs(1);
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

    fn inject_secret(secret_utf8: &[u8], clear_existing: bool) -> bool {
        let Ok(as_str) = std::str::from_utf8(secret_utf8) else {
            eprintln!("ufaceid-lockagent: malformed UTF-8 secret");
            return false;
        };
        let utf16 = Zeroizing::new(as_str.encode_utf16().collect::<Vec<u16>>());
        if utf16.is_empty() {
            return false;
        }
        let rc = unsafe { ufaceid_la_inject_utf16(utf16.as_ptr(), utf16.len(), clear_existing) };
        if rc != 0 {
            eprintln!("ufaceid-lockagent: injection aborted safely (code={rc})");
            return false;
        }
        true
    }
}
