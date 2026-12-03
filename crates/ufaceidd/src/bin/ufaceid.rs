//! `ufaceid`: CLI for enrolling faces, managing the dedicated `_ufaceid` escrow vault,
//! testing camera+ONNX locally, and checking `ufaceidd`.

use std::io::{self, Write};
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::time::Duration;

use ufaceid_camera::Camera;
use ufaceid_ml::liveness::LivenessMode;
use ufaceid_proto::{
    DEFAULT_TIMEOUT, Verdict, default_socket_path, ping, read_bounded_line_zeroizing, verify,
};
use ufaceid_vault::Vault;
use ufaceidd::{
    DEFAULT_QUORUM_FRAMES, RealAuthenticator, RealConfig, default_models_dir,
    os_password_last_set_secs, verify_os_password,
};
use zeroize::Zeroizing;

fn main() {
    let mut socket = default_socket_path();
    let mut models_dir = default_models_dir();
    let mut vault_dir = Vault::default_dir();
    let mut camera_device: Option<String> = None;
    let mut liveness = LivenessMode::Passive; // Safe default: enforce PAD during enroll & check!
    let mut threshold: Option<f32> = None;
    let mut samples: usize = 8;
    let mut add_appearance = false;
    let mut positional: Vec<String> = Vec::new();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--socket" => socket = PathBuf::from(need_arg(&mut args, "--socket")),
            "--models-dir" => models_dir = PathBuf::from(need_arg(&mut args, "--models-dir")),
            "--vault-dir" => vault_dir = PathBuf::from(need_arg(&mut args, "--vault-dir")),
            "--camera" => camera_device = Some(need_arg(&mut args, "--camera")),
            "--liveness" => {
                let v = need_arg(&mut args, "--liveness");
                liveness = LivenessMode::parse(&v).unwrap_or_else(|| {
                    eprintln!("invalid --liveness '{v}' (expected off|passive|strict)");
                    std::process::exit(2);
                });
            }
            "--threshold" => {
                let v = need_arg(&mut args, "--threshold");
                threshold = Some(v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --threshold '{v}'");
                    std::process::exit(2);
                }));
            }
            "--samples" => {
                let v = need_arg(&mut args, "--samples");
                samples = v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --samples '{v}'");
                    std::process::exit(2);
                });
            }
            "--add-appearance" => add_appearance = true,
            "-h" | "--help" => {
                print_usage();
                return;
            }
            other => positional.push(other.to_owned()),
        }
    }

    let default_user = || {
        std::env::var("SUDO_USER")
            .or_else(|_| std::env::var("USER"))
            .unwrap_or_else(|_| "unknown".to_owned())
    };

    match positional.first().map(String::as_str) {
        Some("ping") => match ping(&socket, DEFAULT_TIMEOUT) {
            Ok(()) => println!("PONG ({})", socket.display()),
            Err(e) => {
                eprintln!("PING failed ({}): {e}", socket.display());
                std::process::exit(1);
            }
        },
        Some("verify") => {
            let user = positional.get(1).cloned().unwrap_or_else(default_user);
            let service = positional
                .get(2)
                .cloned()
                .unwrap_or_else(|| "cli".to_owned());
            match verify(&socket, &user, &service, DEFAULT_TIMEOUT) {
                Verdict::Allow => println!("ALLOW user={user} service={service}"),
                Verdict::Deny(reason) => {
                    eprintln!("DENY user={user} service={service} reason={reason}");
                    std::process::exit(1);
                }
                Verdict::Unavailable(reason) => {
                    eprintln!("UNAVAILABLE user={user} service={service} reason={reason}");
                    std::process::exit(2);
                }
            }
        }
        Some("test-camera") => {
            let mut cam = Camera::open(camera_device.as_deref()).unwrap_or_else(|e| {
                eprintln!("camera open failed: {e}");
                std::process::exit(1);
            });
            let frame = cam
                .grab_frame(Duration::from_secs(3))
                .unwrap_or_else(|e| {
                    eprintln!("camera grab failed: {e}");
                    std::process::exit(1);
                });
            println!(
                "Camera OK: {}x{} RGB888 ({} bytes)",
                frame.width,
                frame.height,
                frame.rgb.len()
            );
        }
        Some("enroll") => {
            let user = positional.get(1).cloned().unwrap_or_else(default_user);
            let mut auth = RealAuthenticator::load(RealConfig {
                models_dir,
                vault_dir: vault_dir.clone(),
                camera_device,
                liveness,
                threshold,
                quorum: DEFAULT_QUORUM_FRAMES,
                scan_timeout: Duration::from_secs(15),
                strict_integrity: true,
            })
            .unwrap_or_else(|e| {
                eprintln!("enroll init failed: {e}");
                std::process::exit(1);
            });

            println!(
                "{} user='{user}' ({samples} samples, model={}, liveness={}, vault={}): look at camera and gently vary angle...",
                if add_appearance { "Adding appearance for" } else { "Enrolling" },
                auth.model_tag(),
                liveness.as_str(),
                vault_dir.display()
            );
            match auth.enroll_user(&user, samples, Duration::from_secs(25), add_appearance) {
                Ok(n) => println!("Saved user='{user}' with {n} AAD-encrypted pose-bucketed embeddings."),
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            }
        }
        Some("check") => {
            let user = positional.get(1).cloned().unwrap_or_else(default_user);
            let mut auth = RealAuthenticator::load(RealConfig {
                models_dir,
                vault_dir,
                camera_device,
                liveness,
                threshold,
                quorum: DEFAULT_QUORUM_FRAMES,
                scan_timeout: Duration::from_secs(4),
                strict_integrity: true,
            })
            .unwrap_or_else(|e| {
                eprintln!("check init failed: {e}");
                std::process::exit(1);
            });

            match auth.verify_user(&user) {
                Verdict::Allow => println!("ALLOW (local check) user={user}"),
                Verdict::Deny(r) => {
                    eprintln!("DENY (local check) user={user} reason={r}");
                    std::process::exit(1);
                }
                Verdict::Unavailable(r) => {
                    eprintln!("UNAVAILABLE (local check) user={user} reason={r}");
                    std::process::exit(2);
                }
            }
        }
        Some("set-password") => {
            let user = positional.get(1).cloned().unwrap_or_else(default_user);
            let pw1 = read_tty_password(&format!(
                "Enter macOS login password for '{user}' (dedicated _ufaceid vault): "
            ));
            let pw2 = read_tty_password("Confirm password: ");
            if pw1.as_bytes() != pw2.as_bytes() || pw1.is_empty() {
                eprintln!("error: passwords did not match or were empty.");
                std::process::exit(1);
            }
            if !verify_os_password(&user, pw1.as_bytes()) {
                eprintln!(
                    "error: password rejected by macOS OpenDirectory for '{user}', not saved."
                );
                std::process::exit(1);
            }
            let ts = os_password_last_set_secs(&user);
            if ts <= 0 {
                eprintln!("error: could not read OpenDirectory passwordLastSetTime for '{user}', refusing fail-closed.");
                std::process::exit(1);
            }
            let vault = Vault::open(&vault_dir).unwrap_or_else(|e| {
                eprintln!("vault open failed ({}): {e}", vault_dir.display());
                std::process::exit(1);
            });
            vault
                .save_escrow_with_ts(&user, pw1.as_bytes(), ts)
                .unwrap_or_else(|e| {
                    eprintln!("failed to save escrow secret: {e}");
                    std::process::exit(1);
                });
            println!(
                "Verified against OpenDirectory and saved AAD-bound ChaCha20-Poly1305 escrow for '{user}' in {} (password_last_set={ts}).",
                vault_dir.display()
            );
        }
        Some("clear-password") => {
            let user = positional.get(1).cloned().unwrap_or_else(default_user);
            let vault = Vault::open(&vault_dir).unwrap_or_else(|e| {
                eprintln!("vault open failed: {e}");
                std::process::exit(1);
            });
            match vault.delete_escrow(&user) {
                Ok(true) => println!("Cleared lock-screen escrow for user='{user}'."),
                Ok(false) => println!("No lock-screen escrow found for user='{user}'."),
                Err(e) => {
                    eprintln!("clear-password failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("reset-lockout") => {
            let user = positional.get(1).cloned().unwrap_or_else(default_user);
            let vault = Vault::open(&vault_dir).unwrap_or_else(|e| {
                eprintln!("vault open failed: {e}");
                std::process::exit(1);
            });
            match vault.clear_lockout(&user) {
                Ok(true) => println!("Cleared lockout state for user='{user}'."),
                Ok(false) => println!("No lockout state found for user='{user}'."),
                Err(e) => {
                    eprintln!("reset-lockout failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("delete") => {
            let user = positional.get(1).cloned().unwrap_or_else(default_user);
            let vault = Vault::open(&vault_dir).unwrap_or_else(|e| {
                eprintln!("vault open failed: {e}");
                std::process::exit(1);
            });
            match vault.delete(&user) {
                Ok(true) => println!("Deleted face template for user='{user}'."),
                Ok(false) => println!("No face template found for user='{user}'."),
                Err(e) => {
                    eprintln!("delete failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        _ => {
            print_usage();
            std::process::exit(2);
        }
    }
}

/// Reads a TTY password with echo disabled directly into a `Zeroizing<String>`
/// (zero unzeroized `BufReader` intermediate heap buffers).
fn read_tty_password(prompt: &str) -> Zeroizing<String> {
    eprint!("{prompt}");
    let _ = io::stderr().flush();

    let mut tty = std::fs::File::open("/dev/tty").unwrap_or_else(|e| {
        eprintln!("\nerror: could not open /dev/tty: {e}");
        std::process::exit(1);
    });
    let fd = tty.as_raw_fd();

    let mut orig: libc::termios = unsafe { std::mem::zeroed() };
    let has_tty = unsafe { libc::tcgetattr(fd, &mut orig) == 0 };
    if has_tty {
        let mut no_echo = orig;
        no_echo.c_lflag &= !libc::ECHO;
        unsafe { libc::tcsetattr(fd, libc::TCSANOW, &no_echo) };
    }

    let mut line = read_bounded_line_zeroizing(&mut tty, 512)
        .unwrap_or_else(|_| Zeroizing::new(String::new()));

    if has_tty {
        unsafe { libc::tcsetattr(fd, libc::TCSANOW, &orig) };
    }
    eprintln!();

    while line.ends_with(['\r', '\n']) {
        line.pop();
    }
    line
}

fn need_arg(args: &mut impl Iterator<Item = String>, flag: &str) -> String {
    args.next().unwrap_or_else(|| {
        eprintln!("{flag} requires a value");
        std::process::exit(2);
    })
}

fn print_usage() {
    eprintln!("usage:");
    eprintln!("  ufaceid test-camera    [--camera DEV]");
    eprintln!("  ufaceid enroll         [USER] [--samples 8] [--add-appearance] [--models-dir DIR] [--vault-dir DIR] [--liveness passive|strict|off]");
    eprintln!("  ufaceid check          [USER] [--models-dir DIR] [--vault-dir DIR] [--liveness passive|strict|off]");
    eprintln!("  ufaceid set-password   [USER] [--vault-dir DIR]   # dedicated _ufaceid AAD-bound escrow");
    eprintln!("  ufaceid clear-password [USER] [--vault-dir DIR]");
    eprintln!("  ufaceid reset-lockout  [USER] [--vault-dir DIR]");
    eprintln!("  ufaceid delete         [USER] [--vault-dir DIR]");
    eprintln!("  ufaceid ping           [--socket PATH]");
    eprintln!("  ufaceid verify         [USER] [SERVICE] [--socket PATH]");
}
