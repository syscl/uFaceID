//! Cross-platform PAM module (`pam_ufaceid.so`) for Linux GNOME (Linux-PAM) and macOS (OpenPAM).
//!
//! Safety & Security contract:
//!   - Never panics across the C ABI (`catch_unwind` at every entry point).
//!   - Always returns `PAM_IGNORE` for remote/SSH sessions (`PAM_RHOST`, `SSH_CONNECTION`,
//!     `SSH_CLIENT`, `SSH_TTY`, or `PAM_TTY == "ssh"`) so a remote attacker cannot silently
//!     authenticate off a user sitting in front of the local camera.
//!   - Always returns `PAM_IGNORE` when `ufaceidd` is unavailable so GDM / `polkit` / `sudo`
//!     cleanly fall back to fingerprint or password without ever locking the user out.
//!
//! Module arguments (in `/etc/pam.d/*`):
//!   - `socket=/run/ufaceid/ufaceidd.sock`  override daemon socket path
//!   - `quiet`                              suppress `PAM_TEXT_INFO` status messages

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::ptr;

use ufaceid_proto::{DEFAULT_SOCKET_PATH, DEFAULT_TIMEOUT, Verdict, verify};

// Shared XSSO/POSIX PAM constants (identical on macOS OpenPAM and Linux-PAM).
const PAM_SUCCESS: c_int = 0;
const PAM_IGNORE: c_int = 25;
const PAM_SERVICE: c_int = 1;
const PAM_TTY: c_int = 3;
const PAM_RHOST: c_int = 4;
const PAM_CONV: c_int = 5;
const PAM_TEXT_INFO: c_int = 4;

// OS-specific PAM_AUTH_ERR values verified from system headers:
//   macOS OpenPAM (`/usr/include/security/pam_constants.h`): PAM_AUTH_ERR = 9
//   Linux-PAM     (`/usr/include/security/_pam_types.h`):    PAM_AUTH_ERR = 7
#[cfg(target_os = "macos")]
const PAM_AUTH_ERR: c_int = 9;
#[cfg(target_os = "linux")]
const PAM_AUTH_ERR: c_int = 7;

#[repr(C)]
pub struct PamHandle {
    _private: [u8; 0],
}

#[repr(C)]
struct PamMessage {
    msg_style: c_int,
    msg: *const c_char,
}

#[repr(C)]
struct PamResponse {
    resp: *mut c_char,
    resp_retcode: c_int,
}

type PamConvFn = unsafe extern "C" fn(
    num_msg: c_int,
    msg: *const *const PamMessage,
    resp: *mut *mut PamResponse,
    appdata_ptr: *mut c_void,
) -> c_int;

#[repr(C)]
struct PamConv {
    conv: Option<PamConvFn>,
    appdata_ptr: *mut c_void,
}

#[link(name = "pam")]
unsafe extern "C" {
    fn pam_get_user(
        pamh: *mut PamHandle,
        user: *mut *const c_char,
        prompt: *const c_char,
    ) -> c_int;
    fn pam_get_item(
        pamh: *const PamHandle,
        item_type: c_int,
        item: *mut *const c_void,
    ) -> c_int;
}

unsafe extern "C" {
    fn free(ptr: *mut c_void);
}

struct ModuleOptions {
    socket: PathBuf,
    quiet: bool,
}

fn parse_module_args(argc: c_int, argv: *const *const c_char) -> ModuleOptions {
    let mut opts = ModuleOptions {
        socket: PathBuf::from(DEFAULT_SOCKET_PATH),
        quiet: false,
    };
    if argc <= 0 || argv.is_null() {
        return opts;
    }

    for i in 0..(argc as usize) {
        let ptr = unsafe { *argv.add(i) };
        if ptr.is_null() {
            continue;
        }
        let Ok(arg) = unsafe { CStr::from_ptr(ptr) }.to_str() else {
            continue;
        };
        if let Some(path) = arg.strip_prefix("socket=") {
            if !path.is_empty() {
                opts.socket = PathBuf::from(path);
            }
        } else if arg == "quiet" {
            opts.quiet = true;
        }
    }
    opts
}

fn pam_get_string_item(pamh: *const PamHandle, item_type: c_int) -> Option<String> {
    let mut item: *const c_void = ptr::null();
    let rc = unsafe { pam_get_item(pamh, item_type, &mut item) };
    if rc == PAM_SUCCESS && !item.is_null() {
        if let Ok(s) = unsafe { CStr::from_ptr(item.cast::<c_char>()) }.to_str() {
            if !s.is_empty() {
                return Some(s.to_owned());
            }
        }
    }
    None
}

fn is_remote_session_inputs(rhost: Option<&str>, tty: Option<&str>, has_ssh_env: bool) -> bool {
    if has_ssh_env {
        return true;
    }
    if let Some(host) = rhost {
        if !host.trim().is_empty() {
            return true;
        }
    }
    if let Some(t) = tty {
        if t.eq_ignore_ascii_case("ssh") || t.starts_with("ssh") {
            return true;
        }
    }
    false
}

fn is_remote_session(pamh: *const PamHandle) -> bool {
    let rhost = pam_get_string_item(pamh, PAM_RHOST);
    let tty = pam_get_string_item(pamh, PAM_TTY);
    let has_ssh_env = std::env::var_os("SSH_CONNECTION").is_some()
        || std::env::var_os("SSH_CLIENT").is_some()
        || std::env::var_os("SSH_TTY").is_some();
    is_remote_session_inputs(rhost.as_deref(), tty.as_deref(), has_ssh_env)
}

fn send_info_message(pamh: *const PamHandle, text: &str) {
    let Ok(c_text) = CString::new(text) else {
        return;
    };
    let mut conv_ptr: *const c_void = ptr::null();
    if unsafe { pam_get_item(pamh, PAM_CONV, &mut conv_ptr) } != PAM_SUCCESS || conv_ptr.is_null() {
        return;
    }
    let conv = unsafe { &*conv_ptr.cast::<PamConv>() };
    let Some(conv_fn) = conv.conv else {
        return;
    };

    let msg = PamMessage {
        msg_style: PAM_TEXT_INFO,
        msg: c_text.as_ptr(),
    };
    let msg_ptr: *const PamMessage = &msg;
    let mut resp: *mut PamResponse = ptr::null_mut();

    let conv_rc = unsafe { conv_fn(1, &msg_ptr, &mut resp, conv.appdata_ptr) };

    // Per OpenPAM / Linux-PAM conventions, `resp` is only guaranteed allocated when conv_fn succeeds.
    if conv_rc == PAM_SUCCESS && !resp.is_null() {
        unsafe {
            if !(*resp).resp.is_null() {
                free((*resp).resp.cast::<c_void>());
            }
            free(resp.cast::<c_void>());
        }
    }
}

fn authenticate_inner(pamh: *mut PamHandle, argc: c_int, argv: *const *const c_char) -> c_int {
    if pamh.is_null() {
        return PAM_IGNORE;
    }

    // Refuse remote/SSH sessions unconditionally so remote callers cannot silently trigger
    // the local physical camera and authenticate off a victim sitting at the machine.
    if is_remote_session(pamh) {
        return PAM_IGNORE;
    }

    let opts = parse_module_args(argc, argv);

    let mut user_ptr: *const c_char = ptr::null();
    let rc = unsafe { pam_get_user(pamh, &mut user_ptr, ptr::null()) };
    if rc != PAM_SUCCESS || user_ptr.is_null() {
        return PAM_IGNORE;
    }
    let Ok(user) = unsafe { CStr::from_ptr(user_ptr) }.to_str() else {
        return PAM_IGNORE;
    };

    let service = pam_get_string_item(pamh, PAM_SERVICE).unwrap_or_else(|| "pam".to_owned());
    if !opts.quiet {
        send_info_message(pamh, "uFaceID: verifying...");
    }

    match verify(&opts.socket, user, &service, DEFAULT_TIMEOUT) {
        Verdict::Allow => PAM_SUCCESS,
        Verdict::Deny(_) => PAM_AUTH_ERR,
        Verdict::Unavailable(_) => PAM_IGNORE,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pam_sm_authenticate(
    pamh: *mut PamHandle,
    _flags: c_int,
    argc: c_int,
    argv: *const *const c_char,
) -> c_int {
    std::panic::catch_unwind(|| authenticate_inner(pamh, argc, argv)).unwrap_or(PAM_IGNORE)
}

#[unsafe(no_mangle)]
pub extern "C" fn pam_sm_setcred(
    _pamh: *mut PamHandle,
    _flags: c_int,
    _argc: c_int,
    _argv: *const *const c_char,
) -> c_int {
    PAM_IGNORE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_session_guard_rejects_rhost_ssh_env_and_ssh_tty() {
        assert!(!is_remote_session_inputs(None, Some("/dev/ttys001"), false));
        assert!(!is_remote_session_inputs(Some(""), Some("tty2"), false));
        assert!(is_remote_session_inputs(Some("10.0.0.5"), Some("/dev/pts/0"), false));
        assert!(is_remote_session_inputs(None, Some("ssh"), false));
        assert!(is_remote_session_inputs(None, Some("/dev/ttys002"), true));
    }
}
