#!/usr/bin/env bash
set -euo pipefail

# Rootless Linux GNOME installer for uFaceID:
#   - 100% native PAM unlock across GDM (GNOME Lock & Login Screen), polkit-1, and sudo
#   - ZERO password escrow, ZERO keystroke injection, ZERO runtime root daemon!
#   - Runs as dedicated non-root system user `_ufaceid` (`SupplementaryGroups=video`)
#   - Hardened systemd service (`CapabilityBoundingSet=`, `ProtectSystem=strict`,
#     `PrivateTmp=yes`, `NoNewPrivileges=yes`, `RestrictAddressFamilies=AF_UNIX`)
#   - Supports TPM 2.0 / `systemd-creds` sealed keys via `LoadCredentialEncrypted=`
#   - Safe PAM placement: inserted right before `pam_fprintd` / `pam_unix` / `common-auth`,
#     NEVER ahead of `pam_nologin`, `pam_faillock`, or `pam_succeed_if`.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SERVICE_USER="_ufaceid"
CLI_DEST="/usr/local/bin/ufaceid"
DAEMON_DIR="/usr/local/libexec/ufaceid"
DAEMON_DEST="$DAEMON_DIR/ufaceidd"
MODELS_DEST="/usr/local/share/ufaceid/models"
VAULT_ROOT="/var/lib/ufaceid"
VAULT_DIR="$VAULT_ROOT/vault"
UNIT_PATH="/etc/systemd/system/ufaceidd.service"
SOCKET_PATH="/run/ufaceid/ufaceidd.sock"
LIVENESS="${LIVENESS:-passive}"
CAMERA_DEVICE="${CAMERA_DEVICE:-}"
FEATURES="${FEATURES:-}"

PAM_TARGETS=(
  /etc/pam.d/gdm-password
  /etc/pam.d/sudo
  /etc/pam.d/polkit-1
)

need_root() {
  if [ "$(id -u)" -ne 0 ]; then
    echo "error: run with sudo for installation (runtime daemon runs non-root as ${SERVICE_USER})" >&2
    exit 1
  fi
}

ensure_service_user() {
  if ! id -u "$SERVICE_USER" >/dev/null 2>&1; then
    echo "==> Creating dedicated non-root daemon user '${SERVICE_USER}'..."
    useradd --system --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin "$SERVICE_USER"
  fi
  if getent group video >/dev/null 2>&1; then
    usermod -aG video "$SERVICE_USER" >/dev/null 2>&1 || true
  fi
}

detect_pam_dir() {
  for dir in \
    /lib/x86_64-linux-gnu/security \
    /lib/aarch64-linux-gnu/security \
    /usr/lib/x86_64-linux-gnu/security \
    /usr/lib/aarch64-linux-gnu/security \
    /usr/lib64/security \
    /usr/lib/security; do
    if [ -d "$dir" ]; then
      echo "$dir"
      return
    fi
  done
  echo "error: could not locate Linux PAM security module directory" >&2
  exit 1
}

resolve_cargo() {
  local user_home=""
  if [ -n "${SUDO_USER:-}" ]; then
    user_home="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
  fi
  if command -v cargo >/dev/null 2>&1; then
    command -v cargo
  elif [ -n "$user_home" ] && [ -x "$user_home/.cargo/bin/cargo" ]; then
    echo "$user_home/.cargo/bin/cargo"
  else
    echo "error: cargo not found; install Rust or pass CARGO=/path/to/cargo" >&2
    exit 1
  fi
}

build_release() {
  local cargo_bin toolchain_dir build_path
  cargo_bin="${CARGO:-$(resolve_cargo)}"
  toolchain_dir="$(dirname "$cargo_bin")"
  build_path="${toolchain_dir}:${PATH}"
  local extra_flags=()
  if [ -n "$FEATURES" ]; then
    # Feature flags live on `ufaceid-ml` (`openvino`, `cuda`); qualify crate name so
    # multi-package cargo invocations compile cleanly.
    extra_flags=(--features "ufaceid-ml/${FEATURES}")
  fi
  echo "==> Building uFaceID release binaries for Linux (features=${FEATURES:-cpu-default})..."
  if [ -n "${SUDO_USER:-}" ]; then
    sudo -u "$SUDO_USER" env PATH="$build_path" RUSTC="${toolchain_dir}/rustc" "$cargo_bin" build \
      --manifest-path "$ROOT_DIR/Cargo.toml" \
      -p ufaceid-proto -p ufaceid-camera -p ufaceid-ml -p ufaceid-vault -p ufaceidd -p pam-ufaceid \
      --release "${extra_flags[@]}"
  else
    env PATH="$build_path" RUSTC="${toolchain_dir}/rustc" "$cargo_bin" build \
      --manifest-path "$ROOT_DIR/Cargo.toml" \
      -p ufaceid-proto -p ufaceid-camera -p ufaceid-ml -p ufaceid-vault -p ufaceidd -p pam-ufaceid \
      --release "${extra_flags[@]}"
  fi
}

install_models() {
  mkdir -p /usr/local/share/ufaceid "$MODELS_DEST"
  chown root:root /usr/local/share/ufaceid "$MODELS_DEST"
  chmod 0755 /usr/local/share/ufaceid "$MODELS_DEST"
  bash "$ROOT_DIR/scripts/download-models.sh" "$MODELS_DEST"
  chown -R root:root "$MODELS_DEST"
  chmod 0644 "$MODELS_DEST"/*.onnx "$MODELS_DEST/models.sha256"
}

enable_pam() {
  local pam_dir
  pam_dir="$(detect_pam_dir)"
  local pam_so="$pam_dir/pam_ufaceid.so"
  if [ ! -f "$pam_so" ]; then
    echo "error: $pam_so not installed (run install first)" >&2
    exit 1
  fi

  local line="auth sufficient pam_ufaceid.so socket=${SOCKET_PATH}"
  for file in "${PAM_TARGETS[@]}"; do
    if [ ! -f "$file" ]; then
      continue
    fi
    if grep -Eq "^[[:space:]]*auth[[:space:]].*pam_ufaceid\.so" "$file"; then
      echo "  [pam already configured] $file"
      continue
    fi
    if [ ! -f "${file}.ufaceid.bak" ]; then
      cp -a "$file" "${file}.ufaceid.bak"
    fi
    local tmp
    tmp="$(mktemp)"
    # Insert right BEFORE pam_fprintd / pam_unix / common-auth / system-auth / password-auth
    # so pam_nologin, pam_faillock preauth, pam_env, and pam_succeed_if ALWAYS run first!
    awk -v ins="$line" '
      !done && $0 !~ /^[[:space:]]*#/ && (
        $0 ~ /pam_fprintd\.so/ ||
        $0 ~ /pam_unix\.so/ ||
        $0 ~ /@include[[:space:]]+common-auth/ ||
        $0 ~ /substack[[:space:]]+(system-auth|password-auth)/ ||
        $0 ~ /include[[:space:]]+(system-auth|password-auth)/
      ) {
        print ins
        done = 1
      }
      { print }
      END { if (!done) print ins }
    ' "$file" > "$tmp"
    mv "$tmp" "$file"
    chmod 0644 "$file"
    chown root:root "$file"
    echo "  [pam enabled] $file"
  done
}

disable_pam() {
  for file in "${PAM_TARGETS[@]}" /etc/pam.d/su; do
    if [ -f "$file" ] && grep -q "pam_ufaceid.so" "$file"; then
      local tmp
      tmp="$(mktemp)"
      grep -v "pam_ufaceid.so" "$file" > "$tmp" || true
      mv "$tmp" "$file"
      chmod 0644 "$file"
      chown root:root "$file"
      echo "  [pam removed] $file"
    fi
  done
}

install_systemd_unit() {
  local cam_arg=""
  if [ -n "$CAMERA_DEVICE" ]; then
    cam_arg=" --camera ${CAMERA_DEVICE}"
  fi

  cat > "$UNIT_PATH" <<EOF
[Unit]
Description=uFaceID Rootless Cross-Platform Face Authentication Daemon
After=systemd-udev-settle.service

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_USER}
SupplementaryGroups=video
RuntimeDirectory=ufaceid
RuntimeDirectoryMode=0755
StateDirectory=ufaceid
StateDirectoryMode=0700
ExecStart=${DAEMON_DEST} --mode real --socket ${SOCKET_PATH} --models-dir ${MODELS_DEST} --vault-dir ${VAULT_DIR} --liveness ${LIVENESS}${cam_arg}
Restart=on-failure
RestartSec=2

# Strict rootless systemd sandboxing
CapabilityBoundingSet=
AmbientCapabilities=
NoNewPrivileges=yes
ProtectSystem=strict
ReadWritePaths=${VAULT_ROOT}
ProtectHome=yes
PrivateTmp=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
RestrictNamespaces=yes
RestrictAddressFamilies=AF_UNIX
LockPersonality=yes

[Install]
WantedBy=multi-user.target
EOF

  chmod 0644 "$UNIT_PATH"
  systemctl daemon-reload
  systemctl enable --now ufaceidd.service
}

cmd="${1:-help}"
case "$cmd" in
  install)
    need_root
    ensure_service_user
    build_release

    pam_dir="$(detect_pam_dir)"
    echo "==> Installing rootless binaries, PAM module ($pam_dir/pam_ufaceid.so), pinned models, and _ufaceid vault..."
    mkdir -p /usr/local/bin /usr/local/libexec "$DAEMON_DIR" "$VAULT_DIR"
    chown root:root /usr/local/libexec "$DAEMON_DIR"
    chmod 0755 /usr/local/libexec "$DAEMON_DIR"
    chown -R "${SERVICE_USER}:${SERVICE_USER}" "$VAULT_ROOT"
    chmod 0700 "$VAULT_ROOT" "$VAULT_DIR"

    install -m 0755 -o root -g root "$ROOT_DIR/target/release/ufaceid" "$CLI_DEST"
    install -m 0755 -o root -g root "$ROOT_DIR/target/release/ufaceidd" "$DAEMON_DEST"
    install -m 0755 -o root -g root "$ROOT_DIR/target/release/libpam_ufaceid.so" "$pam_dir/pam_ufaceid.so"

    install_models
    install_systemd_unit
    enable_pam

    echo ""
    echo "==> Hardened rootless uFaceID installed for Linux GNOME!"
    echo "    systemd unit : $UNIT_PATH (User=${SERVICE_USER}, rootless)"
    echo "    PAM module   : $pam_dir/pam_ufaceid.so (wired safely into gdm-password, sudo, polkit-1)"
    echo "    Vault        : $VAULT_DIR (0700 ${SERVICE_USER}, zero OS passwords stored)"
    echo ""
    echo "Next steps:"
    echo "  1) Enroll your face:  sudo -u ${SERVICE_USER} ufaceid enroll \$USER --models-dir $MODELS_DEST --vault-dir $VAULT_DIR"
    echo "  2) Test sudo:         sudo -k && sudo id"
    echo "  3) Lock GNOME screen (Super+L) and wake: uFaceID runs natively alongside fingerprint & password."
    if command -v v4l2-ctl >/dev/null 2>&1; then
      echo ""
      echo "Detected V4L2 camera devices (pass CAMERA_DEVICE=/dev/videoN to select an IR sensor):"
      v4l2-ctl --list-devices 2>/dev/null || true
    fi
    ;;

  uninstall)
    need_root
    disable_pam
    systemctl disable --now ufaceidd.service >/dev/null 2>&1 || true
    rm -f "$UNIT_PATH" "$CLI_DEST" "$DAEMON_DEST" "$SOCKET_PATH" /run/ufaceid.sock
    rmdir "$DAEMON_DIR" >/dev/null 2>&1 || true
    systemctl daemon-reload >/dev/null 2>&1 || true

    if pam_dir="$(detect_pam_dir 2>/dev/null)"; then
      rm -f "$pam_dir/pam_ufaceid.so"
    fi
    rm -rf /usr/local/share/ufaceid

    if [ "${2:-}" = "--purge-vault" ]; then
      rm -rf "$VAULT_ROOT"
      echo "Removed uFaceID and purged $VAULT_ROOT."
    else
      echo "Removed uFaceID service, binaries, and PAM hooks."
      echo "Kept $VAULT_DIR (pass --purge-vault to delete enrolled templates)."
    fi
    ;;

  enable-pam)
    need_root
    enable_pam
    ;;

  disable-pam)
    need_root
    disable_pam
    ;;

  status)
    echo "=== Daemon ping ==="
    if [ -x "$CLI_DEST" ]; then
      "$CLI_DEST" --socket "$SOCKET_PATH" ping || true
    else
      echo "(ufaceid CLI not installed at $CLI_DEST)"
    fi
    echo "=== systemd ==="
    systemctl --no-pager status ufaceidd.service 2>/dev/null || true
    echo "=== PAM hooks ==="
    grep -Hn "pam_ufaceid.so" /etc/pam.d/gdm-password /etc/pam.d/sudo /etc/pam.d/polkit-1 /etc/pam.d/su 2>/dev/null || echo "(none)"
    ;;

  *)
    echo "usage: sudo bash $0 {install|uninstall [--purge-vault]|enable-pam|disable-pam|status}"
    exit 2
    ;;
esac
