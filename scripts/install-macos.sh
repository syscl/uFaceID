#!/usr/bin/env bash
set -euo pipefail

# Rootless privilege-separated macOS installer for uFaceID:
#   - Non-root Vault Adjudicator LaunchDaemon (`_ufaceid`, `/usr/local/libexec/ufaceid/ufaceidd --mode vault`):
#       Runs as dedicated hidden system user `_ufaceid` (NEVER root!).
#       Exclusively owns `/var/lib/ufaceid/vault` (0700 _ufaceid:_ufaceid, excluded from Time Machine),
#       persistent exponential-backoff lockout, fail-closed OpenDirectory `passwordLastSetTime` checks,
#       and LOCAL_PEERTOKEN + SecCode (`CS_RUNTIME`) peer verification.
#       Refuses `sudo` PAM `VERIFY` so UID 501 can never escalate to root (use macOS built-in `pam_tid.so` for sudo).
#   - Zero-ML Aqua Lock Agent (`/usr/local/libexec/ufaceid/ufaceid-lockagent`, ~1 MB, Hardened Runtime):
#       Holds Accessibility TCC, links ZERO ONNX/camera decoders, keeps Apple's native Lock Screen
#       untouched (zero private SkyLight APIs), defaults to `--wait-for-input`.
#   - Ephemeral Seatbelt-Confined Sensor Worker (`/usr/local/libexec/ufaceid/ufaceid-sensor`, Hardened Runtime):
#       Spawned on demand ONLY while locked & awake over a private anonymous `socketpair` (zero `/tmp` sockets!).
#       Denied network, vault, Keychain, and `$HOME` writes via Seatbelt `sandbox_init`.
#       Enforces strict FIPS 180-4 SHA-256 verification on all ONNX models before loading.
#   - Free ($0) Local Self-Signed Hardened Runtime Certificate:
#       Signs binaries with `--options runtime` (`CS_RUNTIME`) and a stable Designated Requirement so
#       Camera & Accessibility TCC grants survive rebuilds without requiring a paid $99/yr Developer ID.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SERVICE_USER="_ufaceid"
LIBEXEC_DIR="/usr/local/libexec/ufaceid"
DAEMON_BIN="$LIBEXEC_DIR/ufaceidd"
AGENT_BIN="$LIBEXEC_DIR/ufaceid-lockagent"
SENSOR_BIN="$LIBEXEC_DIR/ufaceid-sensor"
CLI_DEST="/usr/local/bin/ufaceid"
MODELS_DEST="/usr/local/share/ufaceid/models"
VAULT_ROOT="/var/lib/ufaceid"
VAULT_DIR="$VAULT_ROOT/vault"
RUN_DIR="/var/run/ufaceid"
SOCKET_PATH="$RUN_DIR/ufaceidd.sock"
LOG_DIR="/var/log/ufaceid"
DAEMON_PLIST="/Library/LaunchDaemons/io.ufaceid.daemon.plist"
AGENT_PLIST="/Library/LaunchAgents/io.ufaceid.lockagent.plist"
SUDO_LOCAL="/etc/pam.d/sudo_local"
PAM_DEST="/usr/local/lib/pam/pam_ufaceid.so"
LIVENESS="${LIVENESS:-passive}"
WAIT_FOR_INPUT="${WAIT_FOR_INPUT:-1}"
LOCAL_CERT_CN="${CODESIGN_IDENTITY:-uFaceID Local Signing}"

need_root() {
  if [ "$(/usr/bin/id -u)" -ne 0 ]; then
    echo "error: run with sudo for installation (runtime daemon runs non-root as ${SERVICE_USER})" >&2
    exit 1
  fi
}

user_home_of() {
  local user="$1"
  /usr/bin/dscl . -read "/Users/$user" NFSHomeDirectory 2>/dev/null \
    | /usr/bin/awk '/^NFSHomeDirectory:/ { sub(/^NFSHomeDirectory:[[:space:]]*/, ""); print }'
}

ensure_service_user() {
  if ! /usr/bin/dscl . -read "/Groups/${SERVICE_USER}" >/dev/null 2>&1; then
    local gid=299
    while /usr/bin/dscl . -list /Groups PrimaryGroupID | /usr/bin/awk '{print $2}' | /usr/bin/grep -qx "$gid"; do
      gid=$((gid + 1))
    done
    echo "==> Creating dedicated non-root daemon group '${SERVICE_USER}' (gid=${gid})..."
    /usr/bin/dscl . -create "/Groups/${SERVICE_USER}"
    /usr/bin/dscl . -create "/Groups/${SERVICE_USER}" PrimaryGroupID "$gid"
    /usr/bin/dscl . -create "/Groups/${SERVICE_USER}" RealName "uFaceID Service Group"
    /usr/bin/dscl . -create "/Groups/${SERVICE_USER}" Password "*"
  fi

  local svc_gid
  svc_gid="$(/usr/bin/dscl . -read "/Groups/${SERVICE_USER}" PrimaryGroupID | /usr/bin/awk '{print $2}')"

  if ! /usr/bin/dscl . -read "/Users/${SERVICE_USER}" >/dev/null 2>&1; then
    local uid=299
    while /usr/bin/dscl . -list /Users UniqueID | /usr/bin/awk '{print $2}' | /usr/bin/grep -qx "$uid"; do
      uid=$((uid + 1))
    done
    echo "==> Creating dedicated non-root daemon user '${SERVICE_USER}' (uid=${uid}, gid=${svc_gid})..."
    /usr/bin/dscl . -create "/Users/${SERVICE_USER}"
    /usr/bin/dscl . -create "/Users/${SERVICE_USER}" UniqueID "$uid"
    /usr/bin/dscl . -create "/Users/${SERVICE_USER}" PrimaryGroupID "$svc_gid"
    /usr/bin/dscl . -create "/Users/${SERVICE_USER}" UserShell "/usr/bin/false"
    /usr/bin/dscl . -create "/Users/${SERVICE_USER}" NFSHomeDirectory "/var/empty"
    /usr/bin/dscl . -create "/Users/${SERVICE_USER}" RealName "uFaceID Vault Daemon"
    /usr/bin/dscl . -create "/Users/${SERVICE_USER}" Password "*"
    /usr/bin/dscl . -create "/Users/${SERVICE_USER}" IsHidden 1
  fi
}

ensure_signing_identity() {
  # If caller supplied a Developer ID / Apple Development cert, verify and use it directly.
  if [ -n "${CODESIGN_IDENTITY:-}" ]; then
    if /usr/bin/security find-identity -v -p codesigning 2>/dev/null | /usr/bin/grep -Fq "$CODESIGN_IDENTITY"; then
      SIGN_IDENTITY="$CODESIGN_IDENTITY"
      LOCKAGENT_REQ="identifier \"io.ufaceid.lockagent\" and certificate leaf[subject.CN] = \"${SIGN_IDENTITY}\""
      return
    fi
    echo "error: CODESIGN_IDENTITY='$CODESIGN_IDENTITY' not found in keychains" >&2
    exit 1
  fi

  # Check if our $0 local self-signed Code Signing certificate already exists in System Keychain.
  if /usr/bin/security find-identity -v -p codesigning /Library/Keychains/System.keychain 2>/dev/null \
    | /usr/bin/grep -Fq "$LOCAL_CERT_CN"; then
    SIGN_IDENTITY="$LOCAL_CERT_CN"
    LOCKAGENT_REQ="identifier \"io.ufaceid.lockagent\" and certificate leaf[subject.CN] = \"${LOCAL_CERT_CN}\""
    return
  fi

  echo "==> Creating \$0 local self-signed Code Signing certificate '${LOCAL_CERT_CN}' (stable TCC + Hardened Runtime)..."
  local tmpdir
  tmpdir="$(/usr/bin/mktemp -d /tmp/ufaceid-cert.XXXXXX)"
  chmod 0700 "$tmpdir"
  trap 'rm -rf "$tmpdir"' RETURN

  cat > "$tmpdir/ext.cnf" <<EOF
[req]
distinguished_name = dn
x509_extensions = v3_codesign
prompt = no

[dn]
CN = ${LOCAL_CERT_CN}

[v3_codesign]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
EOF

  if /usr/bin/openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
      -keyout "$tmpdir/key.pem" -out "$tmpdir/cert.pem" \
      -config "$tmpdir/ext.cnf" >/dev/null 2>&1 \
    && /usr/bin/openssl pkcs12 -export -inkey "$tmpdir/key.pem" -in "$tmpdir/cert.pem" \
      -passout pass:ufaceid-import -out "$tmpdir/id.p12" >/dev/null 2>&1 \
    && /usr/bin/security import "$tmpdir/id.p12" -k /Library/Keychains/System.keychain \
      -P ufaceid-import -T /usr/bin/codesign >/dev/null 2>&1 \
    && /usr/bin/security add-trusted-cert -d -r trustRoot -p codeSign \
      -k /Library/Keychains/System.keychain "$tmpdir/cert.pem" >/dev/null 2>&1; then
    SIGN_IDENTITY="$LOCAL_CERT_CN"
    LOCKAGENT_REQ="identifier \"io.ufaceid.lockagent\" and certificate leaf[subject.CN] = \"${LOCAL_CERT_CN}\""
  else
    echo "  warning: could not install local signing cert in System Keychain; falling back to ad-hoc + Hardened Runtime."
    echo "           (TCC grants will need re-approval after rebuilds.)"
    SIGN_IDENTITY="-"
    LOCKAGENT_REQ=""
  fi
}

codesign_hardened() {
  local bin="$1"
  local ident="$2"
  local entitlements="${3:-}"
  if [ -n "$entitlements" ]; then
    /usr/bin/codesign --force --options runtime --entitlements "$entitlements" --sign "$SIGN_IDENTITY" -i "$ident" "$bin" >/dev/null
  else
    /usr/bin/codesign --force --options runtime --sign "$SIGN_IDENTITY" -i "$ident" "$bin" >/dev/null
  fi
}

resolve_cargo() {
  local user_home=""
  if [ -n "${SUDO_USER:-}" ]; then
    user_home="$(user_home_of "$SUDO_USER")"
  fi
  if command -v cargo >/dev/null 2>&1; then
    command -v cargo
  elif [ -n "$user_home" ] && [ -x "$user_home/.cargo/bin/cargo" ]; then
    echo "$user_home/.cargo/bin/cargo"
  elif [ -n "$user_home" ] && [ -x "$user_home/.rustup/toolchains/stable-aarch64-apple-darwin/bin/cargo" ]; then
    echo "$user_home/.rustup/toolchains/stable-aarch64-apple-darwin/bin/cargo"
  else
    echo "error: cargo not found; install Rust or pass CARGO=/path/to/cargo" >&2
    exit 1
  fi
}

build_release() {
  local cargo_bin toolchain_dir build_path
  cargo_bin="${CARGO:-$(resolve_cargo)}"
  toolchain_dir="$(dirname "$cargo_bin")"
  build_path="${toolchain_dir}:/usr/bin:/bin:/usr/sbin:/sbin"
  echo "==> Building hardened uFaceID release binaries..."
  if [ -n "${SUDO_USER:-}" ]; then
    /usr/bin/sudo -u "$SUDO_USER" env PATH="$build_path" RUSTC="${toolchain_dir}/rustc" \
      "$cargo_bin" build --manifest-path "$ROOT_DIR/Cargo.toml" --workspace --release
  else
    env PATH="$build_path" RUSTC="${toolchain_dir}/rustc" \
      "$cargo_bin" build --manifest-path "$ROOT_DIR/Cargo.toml" --workspace --release
  fi
}

install_models() {
  mkdir -p /usr/local/share /usr/local/share/ufaceid "$MODELS_DEST"
  /usr/sbin/chown root:wheel /usr/local/share/ufaceid "$MODELS_DEST"
  chmod 0755 /usr/local/share/ufaceid "$MODELS_DEST"
  bash "$ROOT_DIR/scripts/download-models.sh" "$MODELS_DEST"
  /usr/sbin/chown -R root:wheel "$MODELS_DEST"
  chmod 0644 "$MODELS_DEST"/*.onnx "$MODELS_DEST/models.sha256"
}

remove_legacy_sudo_pam() {
  if [ -f "$SUDO_LOCAL" ] && /usr/bin/grep -q "pam_ufaceid.so" "$SUDO_LOCAL"; then
    local tmp
    tmp="$(/usr/bin/mktemp /private/var/run/ufaceid-sudo-local.XXXXXX)"
    /usr/bin/grep -v "pam_ufaceid.so" "$SUDO_LOCAL" > "$tmp" || true
    chmod 0644 "$tmp"
    /usr/sbin/chown root:wheel "$tmp"
    mv "$tmp" "$SUDO_LOCAL"
    echo "  [removed legacy pam_ufaceid.so from $SUDO_LOCAL for rootless security]"
  fi
  rm -f "$PAM_DEST"
}

install_services() {
  local target_uid=""
  local target_home=""
  if [ -n "${SUDO_USER:-}" ]; then
    target_uid="$(/usr/bin/id -u "$SUDO_USER")"
    target_home="$(user_home_of "$SUDO_USER")"
  fi

  /bin/launchctl bootout system "$DAEMON_PLIST" >/dev/null 2>&1 || true
  if [ -n "$target_uid" ]; then
    /bin/launchctl bootout "gui/$target_uid" "$AGENT_PLIST" >/dev/null 2>&1 || true
  fi

  # Remove any legacy /tmp sockets or /tmp log files from older installs!
  rm -f "$SOCKET_PATH" /var/run/ufaceid.sock /tmp/ufaceid-sensor.sock /tmp/ufaceid-lockagent.log

  local agent_log_xml=""
  if [ -n "$target_home" ] && [ -d "$target_home/Library/Logs" ]; then
    local agent_log="${target_home}/Library/Logs/ufaceid-lockagent.log"
    /usr/bin/sudo -u "$SUDO_USER" /usr/bin/touch "$agent_log"
    /usr/bin/sudo -u "$SUDO_USER" /bin/chmod 0600 "$agent_log"
    agent_log_xml="    <key>StandardOutPath</key>
    <string>${agent_log}</string>
    <key>StandardErrorPath</key>
    <string>${agent_log}</string>"
  fi

  local req_xml=""
  if [ -n "${LOCKAGENT_REQ:-}" ]; then
    local escaped_req
    escaped_req="$(/usr/bin/python3 -c 'import sys, xml.sax.saxutils as x; print(x.escape(sys.argv[1]))' "$LOCKAGENT_REQ")"
    req_xml="        <string>--lockagent-req</string>
        <string>${escaped_req}</string>"
  fi

  cat > "$DAEMON_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>io.ufaceid.daemon</string>
    <key>UserName</key>
    <string>${SERVICE_USER}</string>
    <key>GroupName</key>
    <string>${SERVICE_USER}</string>
    <key>ProgramArguments</key>
    <array>
        <string>${DAEMON_BIN}</string>
        <string>--mode</string>
        <string>vault</string>
        <string>--socket</string>
        <string>${SOCKET_PATH}</string>
        <string>--vault-dir</string>
        <string>${VAULT_DIR}</string>
        <string>--liveness</string>
        <string>${LIVENESS}</string>
        <string>--lockagent-bin</string>
        <string>${AGENT_BIN}</string>
${req_xml}
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>${LOG_DIR}/ufaceidd.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/ufaceidd.log</string>
</dict>
</plist>
EOF
  /usr/sbin/chown root:wheel "$DAEMON_PLIST"
  chmod 0644 "$DAEMON_PLIST"

  local delay_arg="--wait-for-input"
  if [ "$WAIT_FOR_INPUT" = "0" ]; then
    delay_arg="--no-delay"
  fi

  cat > "$AGENT_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>io.ufaceid.lockagent</string>
    <key>LimitLoadToSessionType</key>
    <string>Aqua</string>
    <key>ProgramArguments</key>
    <array>
        <string>${AGENT_BIN}</string>
        <string>--prompt-ax</string>
        <string>${delay_arg}</string>
        <string>--socket</string>
        <string>${SOCKET_PATH}</string>
        <string>--sensor-bin</string>
        <string>${SENSOR_BIN}</string>
        <string>--liveness</string>
        <string>${LIVENESS}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
${agent_log_xml}
</dict>
</plist>
EOF
  /usr/sbin/chown root:wheel "$AGENT_PLIST"
  chmod 0644 "$AGENT_PLIST"

  /bin/launchctl bootstrap system "$DAEMON_PLIST"
  if [ -n "$target_uid" ]; then
    /bin/launchctl bootstrap "gui/$target_uid" "$AGENT_PLIST"
  fi
}

cmd="${1:-help}"
case "$cmd" in
  install)
    need_root
    ensure_service_user
    ensure_signing_identity
    build_release

    echo "==> Installing hardened rootless uFaceID binaries, pinned models, and _ufaceid vault..."
    mkdir -p /usr/local/bin /usr/local/libexec "$LIBEXEC_DIR" "$VAULT_DIR" "$RUN_DIR" "$LOG_DIR"
    /usr/sbin/chown root:wheel /usr/local/libexec "$LIBEXEC_DIR"
    chmod 0755 /usr/local/libexec "$LIBEXEC_DIR"

    /usr/sbin/chown -R "${SERVICE_USER}:${SERVICE_USER}" "$VAULT_ROOT" "$RUN_DIR"
    chmod 0700 "$VAULT_ROOT" "$VAULT_DIR"
    chmod 0755 "$RUN_DIR"
    /usr/sbin/chown "${SERVICE_USER}:wheel" "$LOG_DIR"
    chmod 0750 "$LOG_DIR"

    # Exclude vault & keys from Time Machine backups!
    /usr/bin/tmutil addexclusion -p "$VAULT_ROOT" >/dev/null 2>&1 || true

    CAMERA_ENTITLEMENTS="$ROOT_DIR/crates/ufaceid-sensor/entitlements.plist"

    /usr/bin/install -m 0755 -o root -g wheel "$ROOT_DIR/target/release/ufaceid" "$CLI_DEST"
    codesign_hardened "$CLI_DEST" "io.ufaceid.cli" "$CAMERA_ENTITLEMENTS"

    /usr/bin/install -m 0755 -o root -g wheel "$ROOT_DIR/target/release/ufaceidd" "$DAEMON_BIN"
    codesign_hardened "$DAEMON_BIN" "io.ufaceid.daemon"

    /usr/bin/install -m 0755 -o root -g wheel "$ROOT_DIR/target/release/ufaceid-lockagent" "$AGENT_BIN"
    codesign_hardened "$AGENT_BIN" "io.ufaceid.lockagent" "$CAMERA_ENTITLEMENTS"

    /usr/bin/install -m 0755 -o root -g wheel "$ROOT_DIR/target/release/ufaceid-sensor" "$SENSOR_BIN"
    codesign_hardened "$SENSOR_BIN" "io.ufaceid.sensor" "$CAMERA_ENTITLEMENTS"

    for b in "$AGENT_BIN" "$SENSOR_BIN"; do
      if ! /usr/bin/otool -P "$b" | /usr/bin/grep -q "NSCameraUseContinuityCameraDeviceType"; then
        echo "error: $b is missing embedded __TEXT,__info_plist with NSCameraUseContinuityCameraDeviceType" >&2
        exit 1
      fi
    done

    install_models
    remove_legacy_sudo_pam
    install_services

    echo ""
    echo "==> Hardened rootless uFaceID installed on macOS!"
    echo "    Vault Daemon    : $DAEMON_BIN (user=${SERVICE_USER}, rootless, mode=vault)"
    echo "    Lock Agent      : $AGENT_BIN (zero-ML, Hardened Runtime, wait-for-input ON)"
    echo "    Sensor Worker   : $SENSOR_BIN (Seatbelt sandboxed, private socketpair, SHA-256 models)"
    echo "    Signing Identity: $SIGN_IDENTITY (CS_RUNTIME enabled)"
    echo "    Dedicated Vault : $VAULT_DIR (0700 ${SERVICE_USER}, Time Machine excluded)"
    echo "    macOS sudo auth : Use Apple's native SEP-backed pam_tid.so in /etc/pam.d/sudo_local"
    echo ""
    echo "Next steps (one-time enrollment & escrow setup):"
    echo "  1) sudo bash $0 enroll               # 8 multi-pose 1080p samples (center/left/right/up/down)"
    echo "  2) sudo bash $0 add-appearance       # optional: merge glasses-on/off appearance"
    echo "  3) sudo bash $0 set-password         # dedicated _ufaceid AAD-bound escrow"
    echo "  4) sudo bash $0 status"
    ;;

  enroll)
    need_root
    target_user="${2:-${SUDO_USER:-}}"
    if [ -z "$target_user" ]; then
      echo "error: specify username (e.g. sudo bash $0 enroll <username>)" >&2
      exit 1
    fi
    "$CLI_DEST" enroll "$target_user" --models-dir "$MODELS_DEST" --vault-dir "$VAULT_DIR" --liveness "$LIVENESS"
    /usr/sbin/chown -R "${SERVICE_USER}:${SERVICE_USER}" "$VAULT_ROOT"
    chmod 0700 "$VAULT_ROOT" "$VAULT_DIR"
    ;;

  add-appearance)
    need_root
    target_user="${2:-${SUDO_USER:-}}"
    if [ -z "$target_user" ]; then
      echo "error: specify username (e.g. sudo bash $0 add-appearance <username>)" >&2
      exit 1
    fi
    "$CLI_DEST" enroll "$target_user" --add-appearance --models-dir "$MODELS_DEST" --vault-dir "$VAULT_DIR" --liveness "$LIVENESS"
    /usr/sbin/chown -R "${SERVICE_USER}:${SERVICE_USER}" "$VAULT_ROOT"
    chmod 0700 "$VAULT_ROOT" "$VAULT_DIR"
    ;;

  set-password)
    need_root
    target_user="${2:-${SUDO_USER:-}}"
    if [ -z "$target_user" ]; then
      echo "error: specify username (e.g. sudo bash $0 set-password <username>)" >&2
      exit 1
    fi
    "$CLI_DEST" set-password "$target_user" --vault-dir "$VAULT_DIR"
    /usr/sbin/chown -R "${SERVICE_USER}:${SERVICE_USER}" "$VAULT_ROOT"
    chmod 0700 "$VAULT_ROOT" "$VAULT_DIR"
    ;;

  uninstall)
    need_root
    local_uid=""
    if [ -n "${SUDO_USER:-}" ]; then
      local_uid="$(/usr/bin/id -u "$SUDO_USER")"
    fi
    /bin/launchctl bootout system "$DAEMON_PLIST" >/dev/null 2>&1 || true
    if [ -n "$local_uid" ]; then
      /bin/launchctl bootout "gui/$local_uid" "$AGENT_PLIST" >/dev/null 2>&1 || true
    fi
    rm -f "$DAEMON_PLIST" "$AGENT_PLIST" "$CLI_DEST" "$DAEMON_BIN" "$AGENT_BIN" "$SENSOR_BIN" \
      "$SOCKET_PATH" /var/run/ufaceid.sock /tmp/ufaceid-sensor.sock /tmp/ufaceid-lockagent.log
    rmdir "$RUN_DIR" "$LIBEXEC_DIR" >/dev/null 2>&1 || true
    rm -rf /usr/local/share/ufaceid "$LOG_DIR"
    remove_legacy_sudo_pam

    if [ "${2:-}" = "--purge-vault" ]; then
      rm -rf "$VAULT_ROOT"
      echo "Removed uFaceID and purged $VAULT_ROOT."
    else
      echo "Removed uFaceID services and binaries."
      echo "Kept $VAULT_DIR (pass --purge-vault to delete enrolled templates & escrow)."
    fi
    ;;

  status)
    echo "=== Daemon ping ==="
    if [ -x "$CLI_DEST" ]; then
      "$CLI_DEST" --socket "$SOCKET_PATH" ping || true
    else
      echo "(ufaceid CLI not installed at $CLI_DEST)"
    fi
    echo "=== launchctl ==="
    /bin/launchctl print system/io.ufaceid.daemon 2>/dev/null | /usr/bin/grep -E "state =|pid =|last exit" || echo "daemon not loaded"
    if [ -n "${SUDO_USER:-}" ]; then
      /bin/launchctl print "gui/$(/usr/bin/id -u "$SUDO_USER")/io.ufaceid.lockagent" 2>/dev/null | /usr/bin/grep -E "state =|pid =|last exit" || echo "lockagent not loaded"
    fi
    echo "=== Code Signing (Hardened Runtime check) ==="
    for b in "$AGENT_BIN" "$SENSOR_BIN"; do
      if [ -x "$b" ]; then
        /usr/bin/codesign -dvv "$b" 2>&1 | /usr/bin/grep -E "CodeDirectory|Identifier=|Authority=" || true
      fi
    done
    echo "=== ${LOG_DIR}/ufaceidd.log ==="
    tail -n 15 "${LOG_DIR}/ufaceidd.log" 2>/dev/null || true
    if [ -n "${SUDO_USER:-}" ]; then
      target_home="$(user_home_of "$SUDO_USER")"
      if [ -n "$target_home" ] && [ -f "${target_home}/Library/Logs/ufaceid-lockagent.log" ]; then
        echo "=== ${target_home}/Library/Logs/ufaceid-lockagent.log ==="
        tail -n 15 "${target_home}/Library/Logs/ufaceid-lockagent.log" 2>/dev/null || true
      fi
    fi
    ;;

  *)
    echo "usage: sudo bash $0 {install|enroll [USER]|add-appearance [USER]|set-password [USER]|uninstall [--purge-vault]|status}"
    exit 2
    ;;
esac
