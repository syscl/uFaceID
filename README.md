# uFaceID

**Rootless, privilege-separated 1080p Face ID for macOS and Linux GNOME, engineered in Rust + C++.**

No runtime `root` daemon. No private macOS SkyLight UI hacks. No Apple Vision or vendor-locked ML formats. No Touch ID or Apple Watch breakage. No Xcode or paid $99/year Apple Developer certificate required. No Python or OpenCV bloat.

`uFaceID` is built around a generic, platform-agnostic **Rust + C++** biometrics engine powered by **ONNX Runtime (`ort`)**, decoupled cleanly from OS-specific layers. Rather than tying recognition, landmarks, or anti-spoofing to Apple's proprietary ML stack, the exact same SHA-256-verified neural pipeline runs across **macOS (Apple Silicon `arm64` & Intel `x86_64`)** and **Linux GNOME** behind thin native system adapters, treating camera capture, neural inference, and credential storage as isolated trust domains.

---

## Quick Start: macOS

Requires Rust (`cargo`) and Xcode Command Line Tools (`xcode-select --install`).

*(On Apple Silicon, `uFaceID` accelerates via CoreML/ANE automatically. On Intel `x86_64` Macs, `scripts/install-macos.sh` automatically fetches and SHA-256-verifies  signed `osx-x64` ONNX Runtime `1.23.2` and runs on multi-threaded AVX2/FMA CPU EP by default — set `UFACEID_MACOS_COREML=1` to opt into CoreML on discrete GPUs.)*

```bash
git clone https://github.com/syscl/uFaceID.git
cd uFaceID

# 1. Build, create _ufaceid user & local Hardened Runtime cert, verify SHA-256 models, start services:
sudo bash scripts/install-macos.sh install

# 2. One-time 1080p multi-pose enrollment (gently vary center/left/right/up/down):
sudo bash scripts/install-macos.sh enroll

# Optional: merge a second appearance (e.g. with glasses on/off):
# sudo bash scripts/install-macos.sh add-appearance

# 3. Save your macOS login password into the isolated _ufaceid vault (verified via OpenDirectory):
sudo bash scripts/install-macos.sh set-password
```

Grant **Camera** when prompted on your desktop and enable `/usr/local/libexec/ufaceid/ufaceid-lockagent` once in **System Settings > Privacy & Security > Accessibility**, then verify:

```bash
sudo bash scripts/install-macos.sh status
```

**Using it:**
* Press **`Ctrl + Cmd + Q`** to lock. By default (`--wait-for-input`), your Mac stays locked with the camera off so locking while seated does not unlock right back.
* Wait ~1 second and **move the mouse, click, or tap `Shift`** while looking at the camera to unlock (pass `WAIT_FOR_INPUT=0 sudo bash scripts/install-macos.sh install` if you prefer immediate unlock after every lock).
* Uninstall anytime: `sudo bash scripts/install-macos.sh uninstall` (append `--purge-vault` to delete `/var/lib/ufaceid`).

---

## Quick Start: Linux GNOME (100% Native PAM)

Zero password escrow. Works natively across **GDM** (login & lock screen), **`polkit-1`**, and **`sudo`** alongside `fprintd` and passwords.

```bash
git clone https://github.com/syscl/uFaceID.git
cd uFaceID

# Install rootless _ufaceid systemd service, verified models, and safe PAM hooks:
sudo bash scripts/install-linux.sh install

# Optional: specify a V4L2 IR camera or hardware acceleration EP (openvino / cuda):
# sudo CAMERA_DEVICE=/dev/video2 bash scripts/install-linux.sh install
# sudo FEATURES=openvino bash scripts/install-linux.sh install

# Enroll your face (zero OS password stored):
sudo -u _ufaceid ufaceid enroll "$USER" --models-dir /usr/local/share/ufaceid/models --vault-dir /var/lib/ufaceid/vault
```

* Check status: `sudo bash scripts/install-linux.sh status`
* Uninstall: `sudo bash scripts/install-linux.sh uninstall` (append `--purge-vault` to delete `/var/lib/ufaceid`)

*(Low-power Linux CPU? Run `sudo bash scripts/download-models.sh /usr/local/share/ufaceid/models --lite` for lightweight MIT/Apache-2.0 `YuNet` + `SFace` + dual-scale PAD models.)*

---

## Why uFaceID?

Most desktop face-unlock tools cut corners in one of two ways: either they run everything (UI, camera capture, ML runtime, updater, and password store) inside one monolithic process, or they run a `root` daemon that trusts unverified user-space input. `uFaceID` was engineered from first principles to avoid both traps:

### 1. Rootless 3-Process Isolation
* **Dedicated non-root `_ufaceid` vault daemon (`ufaceidd`):** Runs as an unprivileged hidden system user (`_ufaceid`, never `root`) on both macOS and Linux. Exclusively owns `/var/lib/ufaceid/vault` (`0700 _ufaceid`, ChaCha20-Poly1305 with per-user AAD across separate `templates/`, `escrow/`, and `lockout/` buckets, excluded from macOS Time Machine, and compatible with Linux `systemd-creds` TPM 2.0 sealing). Never touches your shared `login.keychain-db`.
* **584 KB zero-ML macOS lock helper (`ufaceid-lockagent`):** Links zero ONNX Runtime and zero camera/image decoders. Keeps Apple's native Lock Screen (Touch ID, Apple Watch, Liquid Glass clock, animated wallpaper) 100% untouched without touching private SkyLight APIs.
* **Ephemeral macOS Seatbelt-confined sensor (`ufaceid-sensor`):** Spawned on demand *only* while the screen is locked and awake, communicating over a private anonymous kernel `socketpair(AF_UNIX)` (zero `/tmp` sockets). Confined via `sandbox_init` before touching the camera or ONNX Runtime: blocked from `network*`, `process-exec*`, `/var/lib/ufaceid`, Keychains, and `$HOME` writes. Exits immediately once 3 frames are captured.

### 2. Platform-Agnostic 1080p Full-RGB 5-Model ONNX Pipeline (No Apple ML Lock-In)
Instead of locking into macOS-only Vision or CoreML-only `.mlpackage` weights, `uFaceID` abstracts hardware execution cleanly through **ONNX Runtime (`ort`)** in Rust + C++. The exact same deterministic, SHA-256-verified models accelerate automatically on macOS CoreML (ANE/GPU) and Linux OpenVINO, CUDA, or multi-threaded CPU, running directly on **native `1920x1080` RGB** frames (with `720p`/`480p` fallback and automatic **Linux V4L2 IR `GREY8`** prioritization when an infrared camera is present):

* **`SCRFD-10G` (`scrfd_10g_bnkps.onnx`, `640x640`):** High-precision 5-point detector with multi-face rejection (refuses unlock when someone peers over your shoulder) and border-clip checks.
* **`2d106det.onnx` (106-point dense facial landmarks):** Computes roll-invariant Eye Aspect Ratio (**EAR**) across both macOS and Linux (~2 ms on CoreML ANE), blocking sleeping or eyes-closed unlocks.
* **`GlintR100` (`glintr100.onnx`, 512-d full 3-channel RGB ResNet-100 trained on Glint360K, 17M images):** Runs **Horizontal-Flip Test-Time Augmentation (Flip-TTA)**, preserves pre-norm `||z||_2` neural quality alongside 1080p Laplacian sharpness and exposure gating, fuses the quorum via **quality-weighted template pooling**, and scores strictly against **5-bucket pose-constrained templates** (`center`/`left`/`right`/`up`/`down`, plus `--add-appearance` for glasses on/off).
* **Dual-scale 1080p RGB Anti-Spoofing (PAD) ensemble:** Combines tight `2.7x` facial surface texture (`MiniFASNetV2`) and wide `4.0x` context (`MiniFASNetV1SE`) using Silent-Face's exact aspect-preserving crop math (~3 ms combined on CoreML ANE) to catch both surface artifacts and phone/tablet bezels, enforced with fail-closed per-branch floors.
* **Runtime FIPS 180-4 SHA-256 verification:** Every ONNX model file is hash-verified against compiled-in digests (plus `models.sha256` and permission/symlink checks) before ONNX Runtime loads a single byte.

**Measured on ARM64 macOS (native 1080p FaceTime HD Camera, Seatbelt confined):**
* Parallel 5-model CoreML cache load + 1080p ISP warmup: **`~1.65 s`** (model load hidden completely behind camera startup)
* Full 3-frame quorum (`SCRFD-10G` + `106-pt EAR` + `GlintR100` Flip-TTA + Dual-Scale `2.7x+4.0x` PAD): **`~895 ms`**
* Typical genuine cosine similarity (`glintr100-512` pooled): **`~0.94`** (threshold `0.44`)

### 3. Cryptographic Peer Auth & $0 Hardened Runtime on macOS
* **Zero paid Apple Developer tax:** Builds with Rust `cargo` and Apple Command Line Tools (no Xcode needed). On install, `scripts/install-macos.sh` creates a local self-signed Code Signing certificate in System Keychain (or uses `$CODESIGN_IDENTITY` if you have a Developer ID) and signs every binary with `--options runtime` (`CS_RUNTIME`). That blocks `DYLD_INSERT_LIBRARIES` / `task_for_pid` injection and keeps Camera & Accessibility TCC permissions stable across rebuilds.
* **5-Gate macOS Lock Screen Release (`ufaceidd --mode vault`):**
  1. Kernel `LOCAL_PEERTOKEN` (`audit_token_t`) + `SecCodeCheckValidity` + `CS_RUNTIME` flag + pinned `ufaceid-lockagent` path and signing identity + matching UID.
  2. Independent session-lock check (`CGSSessionScreenIsLocked` / `notifyd`) verified both before and after adjudication.
  3. Fail-closed OpenDirectory `passwordLastSetTime` drift check (never submits a stale password after a password change; offers a native post-unlock re-sync prompt).
  4. Encrypted persistent lockout with exponential backoff (`30s -> 60s -> 120s -> 300s -> 900s`) surviving daemon restarts.
  5. Strict AAD-bound pose-matched quorum + dual-scale PAD + per-frame floor pass.
* **Zero `sudo` privilege-escalation surface on macOS:** Because macOS ties Camera/Accessibility TCC to the Aqua user session, `ufaceidd --mode vault` refuses PAM `VERIFY` on macOS (`macos_pam_disabled`). Use Apple's native SEP-backed `pam_tid.so` in `/etc/pam.d/sudo_local` for macOS `sudo`. On **Linux GNOME**, `_ufaceid` owns the V4L2 camera directly outside the user's UID, enabling 100% native PAM across GDM, `polkit-1`, and `sudo` with zero password escrow and automatic remote/SSH session rejection.

---

## Architecture

```mermaid
flowchart TD
    subgraph MAC["macOS Rootless Split (No Private SkyLight APIs)"]
        M_VAULTD["ufaceidd --mode vault (user _ufaceid)"]
        M_VAULT["/var/lib/ufaceid/vault (0700 _ufaceid, Time Machine excluded)"]
        M_SOCK["/var/run/ufaceid/ufaceidd.sock (LOCAL_PEERTOKEN + SecCode + CS_RUNTIME)"]
        M_AGENT["ufaceid-lockagent (584 KB zero-ML, Hardened Runtime)"]
        M_SENS["ufaceid-sensor (Seatbelt confined, 1080p + 5 ONNX models)"]
        M_LW["Apple-signed com.apple.loginwindow (Stock Lock Screen)"]

        M_VAULTD --> M_VAULT
        M_AGENT -->|"1. Spawns on lock via anonymous socketpair"| M_SENS
        M_SENS -->|"2. Returns quality, pose, PAD, 512-d features and exits"| M_AGENT
        M_AGENT -->|"3. Outbound UNLOCK_SUBMIT"| M_SOCK
        M_SOCK --> M_VAULTD
        M_AGENT -->|"4. SecCode-verified AXSecureTextField injection + memset_s"| M_LW
    end

    subgraph LIN["Linux GNOME Rootless Native PAM (Zero Password Escrow)"]
        L_PAM["pam_ufaceid.so (GDM, polkit-1, sudo; blocks SSH and RHOST)"]
        L_SOCK["/run/ufaceid/ufaceidd.sock (SO_PEERCRED + pidfd)"]
        L_DAEMON["ufaceidd --mode real (user _ufaceid, group video)"]
        L_CAM["V4L2 1080p or auto-IR GREY8 + 5 ONNX models"]
        L_VAULT["/var/lib/ufaceid/vault (0700 _ufaceid + systemd-creds TPM hook)"]

        L_PAM --> L_SOCK
        L_SOCK --> L_DAEMON
        L_DAEMON --> L_CAM
        L_DAEMON --> L_VAULT
    end
```

### Workspace Layout

```text
crates/
├── ufaceid-proto/       # Zeroizing wire codec + LOCAL_PEERTOKEN/SecCode (macOS) & SO_PEERCRED/pidfd (Linux)
├── ufaceid-camera/      # Native 1080p fail-closed capture (macOS AVFoundation+CMIO / Linux V4L2+auto-IR)
├── ufaceid-ml/          # Cross-platform ONNX (ort): SCRFD-10G + 106-pt EAR + GlintR100 Flip-TTA + Dual-Scale PAD + SHA-256
├── ufaceid-vault/       # Rootless _ufaceid ChaCha20-Poly1305 vault (pose-bucketed AAD templates, escrow, persistent lockout)
├── ufaceidd/            # Rootless _ufaceid daemon (--mode vault macOS / --mode real Linux) + ufaceid CLI
├── pam-ufaceid/         # Native Unix PAM module (pam_ufaceid.so) with remote/SSH session guard
├── ufaceid-sensor/      # Ephemeral macOS Seatbelt-confined 1080p camera + ONNX worker over private socketpair
└── macos-lockagent/     # 584 KB zero-ML macOS Lock Screen helper (embedded __info_plist, Hardened Runtime)
```

---

## Honest Threat-Model Boundaries

* **2D RGB physical ceiling:** Standard laptop webcams lack structured-light IR depth sensors. Even with 1080p full-RGB dual-scale `2.7x + 4.0x` PAD, 106-point eyes-open checks, and persistent exponential lockout, a borderless high-DPI OLED video replay or 3D mask remains a known 2D RGB risk compared to Apple Face ID / Touch ID. On Linux laptops equipped with an IR camera, `uFaceID` auto-prioritizes the IR sensor (where phone and monitor screens appear black).
* **Cold boot / FileVault on macOS:** macOS does not start Aqua user LaunchAgents before first login. Enter your password normally after a cold reboot; `uFaceID` handles all subsequent lock screens automatically.
* **Hardware key sealing:** On Linux, `ufaceid-vault` supports TPM 2.0 sealed keys via `systemd-creds` (`CREDENTIALS_DIRECTORY`). On macOS without a paid Apple provisioning profile, keys are isolated by `_ufaceid` `0700` DAC permissions, `tmutil` Time Machine exclusion, and FileVault disk encryption rather than Apple's Secure Enclave Data Protection Keychain.

---

## License, Attribution & Unifying Improvements Upstream

* **Source Code (`crates/`, `scripts/`, documentation):** Licensed under **`GPL-3.0-only`** with Section 7(b) mandatory attribution notice preservation (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Any derivative work or redistribution must remain open under GPL-3.0, preserve [`NOTICE`](NOTICE), and credit **`uFaceID` (`syscl`)**.
* **Citation:** If you reference `uFaceID`'s rootless architecture, security model, or 1080p ONNX pipeline in another project, blog post, or paper, please cite this repository using [`CITATION.cff`](CITATION.cff). Rather than fragmenting into disconnected forks, pull requests and upstream improvements are strongly welcomed.
* **Pretrained ONNX Model Weights:** Downloaded separately at install time and **not** covered by GPL-3.0. See [`MODELS_LICENSE.md`](MODELS_LICENSE.md). The default Choice A models (`antelopev2`: `SCRFD-10G`, `GlintR100`, `2d106det`) are for **non-commercial personal/research use**; the dual-scale `MiniFASNet` PAD models are **Apache-2.0**, and `--lite` uses **MIT/Apache-2.0** OpenCV Zoo models.
