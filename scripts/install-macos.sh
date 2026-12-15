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
UFACEID_REPO="${UFACEID_REPO:-syscl/uFaceID}"
# Stamped by `.github/workflows/release.yml` on release assets; empty in git checkouts.
DEFAULT_RELEASE_TAG=""
RELEASE_TAG="${UFACEID_RELEASE_TAG:-$DEFAULT_RELEASE_TAG}"
SERVICE_USER="_ufaceid"
LIBEXEC_DIR="/usr/local/libexec/ufaceid"
DAEMON_BIN="$LIBEXEC_DIR/ufaceidd"
AGENT_BIN="$LIBEXEC_DIR/ufaceid-lockagent"
SENSOR_BIN="$LIBEXEC_DIR/ufaceid-sensor"
CLI_DEST="/usr/local/bin/ufaceid"
MODELS_DEST="/usr/local/share/ufaceid/models"
VAULT_ROOT="/var/lib/ufaceid"
VAULT_DIR="$VAULT_ROOT/vault"
# Bound by PID 1 `launchd` via LaunchDaemon `Sockets` (`launch_activate_socket`) so non-root
# `_ufaceid` never needs write access to `/var/run` and survives every macOS reboot cleanly.
SOCKET_PATH="/var/run/ufaceid.sock"
LOG_DIR="/var/log/ufaceid"
DAEMON_PLIST="/Library/LaunchDaemons/io.ufaceid.daemon.plist"
AGENT_PLIST="/Library/LaunchAgents/io.ufaceid.lockagent.plist"
SUDO_LOCAL="/etc/pam.d/sudo_local"
PAM_DEST="/usr/local/lib/pam/pam_ufaceid.so"
LIVENESS="${LIVENESS:-passive}"
WAIT_FOR_INPUT="${WAIT_FOR_INPUT:-1}"
LOCAL_CERT_CN="${CODESIGN_IDENTITY:-uFaceID Local Signing}"
HOST_ARCH="$(/usr/bin/uname -m)"
if [ "$HOST_ARCH" = "arm64" ]; then
  RUST_ARCH="aarch64"
else
  RUST_ARCH="$HOST_ARCH"
fi
ORT_X64_VERSION="1.23.2"
ORT_X64_DIR="${ORT_LIB_PATH:-$ROOT_DIR/target/ort-x86_64}"
ORT_X64_DYLIB_NAME="libonnxruntime.${ORT_X64_VERSION}.dylib"

RELEASE_TMPDIR=""
ENT_TMPDIR=""
cleanup_tmpdirs() {
  if [ -n "$RELEASE_TMPDIR" ]; then
    rm -rf "$RELEASE_TMPDIR"
  fi
  if [ -n "$ENT_TMPDIR" ]; then
    rm -rf "$ENT_TMPDIR"
  fi
}
trap cleanup_tmpdirs EXIT

xml_escape() {
  printf '%s' "$1" | /usr/bin/sed \
    -e 's/&/\&amp;/g' \
    -e 's/</\&lt;/g' \
    -e 's/>/\&gt;/g' \
    -e 's/"/\&quot;/g' \
    -e "s/'/\\&apos;/g"
}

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
  elif [ -n "$user_home" ] && [ -x "$user_home/.rustup/toolchains/stable-${RUST_ARCH}-apple-darwin/bin/cargo" ]; then
    echo "$user_home/.rustup/toolchains/stable-${RUST_ARCH}-apple-darwin/bin/cargo"
  elif [ -n "$user_home" ] && [ -x "$user_home/.rustup/toolchains/stable-aarch64-apple-darwin/bin/cargo" ]; then
    echo "$user_home/.rustup/toolchains/stable-aarch64-apple-darwin/bin/cargo"
  elif [ -n "$user_home" ] && [ -x "$user_home/.rustup/toolchains/stable-x86_64-apple-darwin/bin/cargo" ]; then
    echo "$user_home/.rustup/toolchains/stable-x86_64-apple-darwin/bin/cargo"
  else
    echo "error: cargo not found; install Rust or pass CARGO=/path/to/cargo" >&2
    exit 1
  fi
}

prepare_ort_x64() {
  if [ "$HOST_ARCH" != "x86_64" ]; then
    return
  fi
  if [ -n "${ORT_LIB_PATH:-}" ]; then
    echo "==> Using caller-supplied ORT_LIB_PATH=${ORT_LIB_PATH} for macOS x86_64"
    return
  fi
  if [ -n "${SUDO_USER:-}" ]; then
    /usr/bin/sudo -u "$SUDO_USER" bash "$ROOT_DIR/scripts/fetch-ort-macos-x64.sh" "$ORT_X64_DIR"
  else
    bash "$ROOT_DIR/scripts/fetch-ort-macos-x64.sh" "$ORT_X64_DIR"
  fi
}

build_release() {
  local cargo_bin toolchain_dir build_path
  cargo_bin="${CARGO:-$(resolve_cargo)}"
  toolchain_dir="$(dirname "$cargo_bin")"
  build_path="${toolchain_dir}:/usr/bin:/bin:/usr/sbin:/sbin"

  prepare_ort_x64

  local -a env_args=( "PATH=$build_path" "RUSTC=${toolchain_dir}/rustc" )
  if [ "$HOST_ARCH" = "x86_64" ]; then
    env_args+=( "ORT_LIB_PATH=${ORT_X64_DIR}" "ORT_PREFER_DYNAMIC_LINK=1" )
  fi

  echo "==> Building hardened uFaceID release binaries (${HOST_ARCH})..."
  if [ -n "${SUDO_USER:-}" ]; then
    /usr/bin/sudo -u "$SUDO_USER" env "${env_args[@]}" \
      "$cargo_bin" build --manifest-path "$ROOT_DIR/Cargo.toml" --workspace --release
  else
    env "${env_args[@]}" \
      "$cargo_bin" build --manifest-path "$ROOT_DIR/Cargo.toml" --workspace --release
  fi
}

resolve_release_tag() {
  if [ -n "$RELEASE_TAG" ] && [ "$RELEASE_TAG" != "latest" ]; then
    echo "$RELEASE_TAG"
    return
  fi
  local effective_url tag
  effective_url="$(/usr/bin/curl -fsSLI --proto '=https' --tlsv1.2 -o /dev/null -w '%{url_effective}' \
    "https://github.com/${UFACEID_REPO}/releases/latest")"
  tag="${effective_url##*/}"
  if [ -z "$tag" ] || [ "$tag" = "latest" ] || [ "$tag" = "releases" ]; then
    echo "error: could not resolve latest release tag for ${UFACEID_REPO}; pass UFACEID_RELEASE_TAG=vYY.M.MICRO" >&2
    exit 1
  fi
  echo "$tag"
}

fetch_prebuilt_release() {
  local tag archive base_url sums_file archive_file expected_sha actual_sha pkg_dir
  tag="$(resolve_release_tag)"
  archive="ufaceid-${tag}-macos-${HOST_ARCH}.tar.gz"
  base_url="https://github.com/${UFACEID_REPO}/releases/download/${tag}"

  RELEASE_TMPDIR="$(/usr/bin/mktemp -d /tmp/ufaceid-release.XXXXXX)"
  chmod 0700 "$RELEASE_TMPDIR"
  sums_file="${RELEASE_TMPDIR}/SHA256SUMS"
  archive_file="${RELEASE_TMPDIR}/${archive}"

  echo "==> Downloading prebuilt uFaceID ${tag} (${HOST_ARCH}) from ${UFACEID_REPO}..."
  /usr/bin/curl -fsSL --proto '=https' --tlsv1.2 "${base_url}/SHA256SUMS" -o "$sums_file"
  /usr/bin/curl -fsSL --proto '=https' --tlsv1.2 "${base_url}/${archive}" -o "$archive_file"

  expected_sha="$(/usr/bin/awk -v f="$archive" '{ sub(/^\*/, "", $2); if ($2 == f) { print $1; exit } }' "$sums_file")"
  if ! /usr/bin/grep -Eq '^[0-9a-fA-F]{64}$' <<< "$expected_sha"; then
    echo "error: valid SHA-256 entry for ${archive} not found in SHA256SUMS for ${tag}" >&2
    exit 1
  fi
  actual_sha="$(/usr/bin/shasum -a 256 "$archive_file" | /usr/bin/awk '{print $1}')"
  if [ "$actual_sha" != "$expected_sha" ]; then
    echo "error: SHA-256 mismatch for ${archive}!" >&2
    echo "  expected: ${expected_sha}" >&2
    echo "  actual  : ${actual_sha}" >&2
    exit 1
  fi
  echo "  [verified SHA-256] ${archive} (${actual_sha})"

  /usr/bin/tar -xzf "$archive_file" -C "$RELEASE_TMPDIR"
  pkg_dir="${RELEASE_TMPDIR}/ufaceid-${tag}-macos-${HOST_ARCH}"
  if [ ! -x "${pkg_dir}/bin/ufaceid" ] || [ ! -x "${pkg_dir}/bin/ufaceidd" ] \
    || [ ! -x "${pkg_dir}/bin/ufaceid-lockagent" ] || [ ! -x "${pkg_dir}/bin/ufaceid-sensor" ]; then
    echo "error: extracted archive ${archive} is missing expected uFaceID binaries" >&2
    exit 1
  fi

  SRC_BIN_DIR="${pkg_dir}/bin"
  CAMERA_ENTITLEMENTS="${pkg_dir}/entitlements.plist"
  DOWNLOAD_MODELS_SCRIPT="${pkg_dir}/download-models.sh"
  ORT_SRC_DIR="${pkg_dir}/bin"
  INSTALLED_VERSION_NOTE="${tag} (prebuilt)"
}

install_models() {
  mkdir -p /usr/local/share /usr/local/share/ufaceid "$MODELS_DEST"
  /usr/sbin/chown root:wheel /usr/local/share/ufaceid "$MODELS_DEST"
  chmod 0755 /usr/local/share/ufaceid "$MODELS_DEST"
  bash "$DOWNLOAD_MODELS_SCRIPT" "$MODELS_DEST"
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

  # Remove any legacy sockets or /tmp log files from older installs!
  rm -f "$SOCKET_PATH" /var/run/ufaceid/ufaceidd.sock /var/db/ufaceid/ufaceidd.sock /tmp/ufaceid-sensor.sock /tmp/ufaceid-lockagent.log
  rmdir /var/run/ufaceid /var/db/ufaceid >/dev/null 2>&1 || true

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
    escaped_req="$(xml_escape "$LOCKAGENT_REQ")"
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
    <key>Sockets</key>
    <dict>
        <key>Listeners</key>
        <dict>
            <key>SockPathName</key>
            <string>${SOCKET_PATH}</string>
            <key>SockPathMode</key>
            <integer>438</integer>
        </dict>
    </dict>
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

prompt_yes_default() {
  local question="$1"
  local ans=""
  printf "%s [Y/n] " "$question" >/dev/tty
  if ! IFS= read -r ans </dev/tty; then
    return 1
  fi
  case "$ans" in
    ""|[Yy]|[Yy][Ee][Ss]) return 0 ;;
    *) return 1 ;;
  esac
}

run_enroll() {
  local target_user="$1"
  "$CLI_DEST" enroll "$target_user" --models-dir "$MODELS_DEST" --vault-dir "$VAULT_DIR" --liveness "$LIVENESS"
  /usr/sbin/chown -R "${SERVICE_USER}:${SERVICE_USER}" "$VAULT_ROOT"
  chmod 0700 "$VAULT_ROOT" "$VAULT_DIR"
}

run_set_password() {
  local target_user="$1"
  "$CLI_DEST" set-password "$target_user" --vault-dir "$VAULT_DIR"
  /usr/sbin/chown -R "${SERVICE_USER}:${SERVICE_USER}" "$VAULT_ROOT"
  chmod 0700 "$VAULT_ROOT" "$VAULT_DIR"
}

run_install() {
  local mode_arg="${1:-}"
  local install_mode="auto"
  case "$mode_arg" in
    "") ;;
    --prebuilt) install_mode="prebuilt" ;;
    --from-source) install_mode="source" ;;
    *)
      echo "error: unknown install option '${mode_arg}' (expected --prebuilt or --from-source)" >&2
      exit 2
      ;;
  esac

  if [ "$install_mode" = "auto" ]; then
    if [ -n "$RELEASE_TAG" ] || [ ! -f "$ROOT_DIR/Cargo.toml" ]; then
      install_mode="prebuilt"
    else
      install_mode="source"
    fi
  fi

  ensure_service_user
  ensure_signing_identity

  if [ "$install_mode" = "prebuilt" ]; then
    fetch_prebuilt_release
  else
    if [ ! -f "$ROOT_DIR/Cargo.toml" ]; then
      echo "error: --from-source requires a local uFaceID git checkout (Cargo.toml not found in $ROOT_DIR)" >&2
      exit 1
    fi
    build_release
    SRC_BIN_DIR="$ROOT_DIR/target/release"
    CAMERA_ENTITLEMENTS="$ROOT_DIR/crates/ufaceid-sensor/entitlements.plist"
    DOWNLOAD_MODELS_SCRIPT="$ROOT_DIR/scripts/download-models.sh"
    ORT_SRC_DIR="$ORT_X64_DIR"
    INSTALLED_VERSION_NOTE="source"
  fi

  echo "==> Installing hardened rootless uFaceID binaries (${INSTALLED_VERSION_NOTE}), pinned models, and _ufaceid vault..."
  mkdir -p /usr/local/bin /usr/local/libexec "$LIBEXEC_DIR" "$VAULT_DIR" "$LOG_DIR"
  /usr/sbin/chown root:wheel /usr/local/libexec "$LIBEXEC_DIR"
  chmod 0755 /usr/local/libexec "$LIBEXEC_DIR"

  /usr/sbin/chown -R "${SERVICE_USER}:${SERVICE_USER}" "$VAULT_ROOT"
  chmod 0700 "$VAULT_ROOT" "$VAULT_DIR"
  /usr/sbin/chown "${SERVICE_USER}:wheel" "$LOG_DIR"
  chmod 0750 "$LOG_DIR"

  # Exclude vault & keys from Time Machine backups!
  /usr/bin/tmutil addexclusion -p "$VAULT_ROOT" >/dev/null 2>&1 || true

  # Always sign the zero-ML lockagent with strict Hardened Runtime + Library Validation ON.
  /usr/bin/install -m 0755 -o root -g wheel "${SRC_BIN_DIR}/ufaceid-lockagent" "$AGENT_BIN"
  codesign_hardened "$AGENT_BIN" "io.ufaceid.lockagent" "$CAMERA_ENTITLEMENTS"

  # On x86_64 macOS, install the dynamically-linked libonnxruntime dylib into root-owned
  # `/usr/local/libexec/ufaceid/`. If signing with a paid Apple Developer ID (TeamIdentifier
  # present), re-sign the dylib with the same Team ID so Library Validation stays ON; if using
  # the $0 local self-signed cert (TeamIdentifier=not set), preserve Microsoft's Apple-notarized
  # signature and grant `disable-library-validation` ONLY to the 3 ML binaries (keeping
  # `CS_RUNTIME` ON and `allow-dyld-environment-variables` OFF).
  ENT_TMPDIR=""
  CLI_ENTITLEMENTS="$CAMERA_ENTITLEMENTS"
  SENSOR_ENTITLEMENTS="$CAMERA_ENTITLEMENTS"
  DAEMON_ENTITLEMENTS=""
  INSTALLED_ORT_DYLIB=""

  if [ "$HOST_ARCH" = "x86_64" ]; then
    local local_ort_src=""
    if [ -f "${ORT_SRC_DIR}/${ORT_X64_DYLIB_NAME}" ]; then
      local_ort_src="${ORT_SRC_DIR}/${ORT_X64_DYLIB_NAME}"
    else
      local_ort_src="$(find "$ORT_SRC_DIR" -maxdepth 1 -type f -name 'libonnxruntime*.dylib' | head -n 1 || true)"
    fi
    if [ -n "$local_ort_src" ]; then
      local local_ort_base
      local_ort_base="$(basename "$local_ort_src")"
      INSTALLED_ORT_DYLIB="${LIBEXEC_DIR}/${local_ort_base}"
      /usr/bin/install -m 0755 -o root -g wheel "$local_ort_src" "$INSTALLED_ORT_DYLIB"
      ln -sf "$local_ort_base" "${LIBEXEC_DIR}/libonnxruntime.dylib"

      if /usr/bin/codesign -dvv "$AGENT_BIN" 2>&1 | /usr/bin/grep -Eq '^TeamIdentifier=[A-Z0-9]{10}$'; then
        /usr/bin/codesign --force --sign "$SIGN_IDENTITY" "$INSTALLED_ORT_DYLIB" >/dev/null
      else
        /usr/bin/codesign --verify --strict "$INSTALLED_ORT_DYLIB" >/dev/null 2>&1 || true
        ENT_TMPDIR="$(/usr/bin/mktemp -d /tmp/ufaceid-ent.XXXXXX)"
        chmod 0700 "$ENT_TMPDIR"
        cat > "${ENT_TMPDIR}/ml-camera.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.device.camera</key>
    <true/>
    <key>com.apple.security.cs.disable-library-validation</key>
    <true/>
</dict>
</plist>
EOF
        cat > "${ENT_TMPDIR}/ml-daemon.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.cs.disable-library-validation</key>
    <true/>
</dict>
</plist>
EOF
        CLI_ENTITLEMENTS="${ENT_TMPDIR}/ml-camera.plist"
        SENSOR_ENTITLEMENTS="${ENT_TMPDIR}/ml-camera.plist"
        DAEMON_ENTITLEMENTS="${ENT_TMPDIR}/ml-daemon.plist"
      fi
    fi
  fi

  /usr/bin/install -m 0755 -o root -g wheel "${SRC_BIN_DIR}/ufaceid" "$CLI_DEST"
  codesign_hardened "$CLI_DEST" "io.ufaceid.cli" "$CLI_ENTITLEMENTS"

  /usr/bin/install -m 0755 -o root -g wheel "${SRC_BIN_DIR}/ufaceidd" "$DAEMON_BIN"
  codesign_hardened "$DAEMON_BIN" "io.ufaceid.daemon" "$DAEMON_ENTITLEMENTS"

  /usr/bin/install -m 0755 -o root -g wheel "${SRC_BIN_DIR}/ufaceid-sensor" "$SENSOR_BIN"
  codesign_hardened "$SENSOR_BIN" "io.ufaceid.sensor" "$SENSOR_ENTITLEMENTS"

  if [ -f "$0" ] && [ "$0" != "${LIBEXEC_DIR}/manage.sh" ]; then
    /usr/bin/install -m 0755 -o root -g wheel "$0" "${LIBEXEC_DIR}/manage.sh"
  fi

  if /usr/bin/xcode-select -p >/dev/null 2>&1; then
    local b
    for b in "$AGENT_BIN" "$SENSOR_BIN"; do
      if ! /usr/bin/otool -P "$b" | /usr/bin/grep -q "NSCameraUseContinuityCameraDeviceType"; then
        echo "error: $b is missing embedded __TEXT,__info_plist with NSCameraUseContinuityCameraDeviceType" >&2
        exit 1
      fi
    done
  fi

  install_models
  remove_legacy_sudo_pam
  install_services
}

cmd="${1:-help}"
case "$cmd" in
  install)
    need_root
    run_install "${2:-}"

    echo ""
    echo "==> Hardened rootless uFaceID installed on macOS (${HOST_ARCH})!"
    echo "    Vault Daemon    : $DAEMON_BIN (user=${SERVICE_USER}, rootless, mode=vault)"
    echo "    Lock Agent      : $AGENT_BIN (zero-ML, Hardened Runtime, wait-for-input ON)"
    echo "    Sensor Worker   : $SENSOR_BIN (Seatbelt sandboxed, private socketpair, SHA-256 models)"
    if [ -n "$INSTALLED_ORT_DYLIB" ]; then
      echo "    ONNX Runtime    : $INSTALLED_ORT_DYLIB (x86_64, root-owned, AVX2 CPU EP default)"
    fi
    echo "    Signing Identity: $SIGN_IDENTITY (CS_RUNTIME enabled)"
    echo "    Dedicated Vault : $VAULT_DIR (0700 ${SERVICE_USER}, Time Machine excluded)"
    echo "    macOS sudo auth : Use Apple's native SEP-backed pam_tid.so in /etc/pam.d/sudo_local"
    echo ""
    echo "Next steps (one-time enrollment & escrow setup):"
    echo "  1) sudo bash ${LIBEXEC_DIR}/manage.sh enroll          # 8 multi-pose 1080p samples"
    echo "  2) sudo bash ${LIBEXEC_DIR}/manage.sh add-appearance  # optional: glasses on/off"
    echo "  3) sudo bash ${LIBEXEC_DIR}/manage.sh set-password    # dedicated _ufaceid AAD-bound escrow"
    echo "  4) sudo bash ${LIBEXEC_DIR}/manage.sh status"
    ;;

  setup)
    need_root
    run_install "${2:-}"

    target_user="${SUDO_USER:-}"
    manage_cmd="sudo bash ${LIBEXEC_DIR}/manage.sh"

    echo ""
    echo "=================================================="
    echo "  uFaceID Setup"
    echo "=================================================="

    if [ -n "$target_user" ] && [ -r /dev/tty ]; then
      echo ""
      echo "Step 1 of 3 — Set Up Face ID"
      echo "  Position your face in front of the camera."
      echo "  When the green camera light turns on, slowly move your head"
      echo "  in a small circle (center, left, right, up, down)."
      echo "  If macOS asks for Camera access, click Allow."
      if prompt_yes_default "  Start Face ID scan now?"; then
        run_enroll "$target_user"
      else
        echo "  Skipped. Run later: ${manage_cmd} enroll"
      fi

      echo ""
      echo "Step 2 of 3 — Enable Mac Lock Screen Unlock"
      echo "  Enter your Mac login password once so uFaceID can unlock"
      echo "  your Lock Screen when your face is recognized."
      if prompt_yes_default "  Set up Lock Screen unlock now?"; then
        run_set_password "$target_user"
      else
        echo "  Skipped. Run later: ${manage_cmd} set-password"
      fi
    else
      echo ""
      echo "Finish setup:"
      echo "  1) ${manage_cmd} enroll <username>"
      echo "  2) ${manage_cmd} set-password <username>"
    fi

    echo ""
    echo "Step 3 of 3 — One Final Permission"
    echo "  Open System Settings > Privacy & Security > Accessibility"
    echo "  and turn ON:"
    echo "    ${AGENT_BIN}"
    echo ""
    echo "All set!"
    echo "  • Press Ctrl + Cmd + Q to lock your Mac."
    echo "  • Wait ~1 second, then move the mouse or tap Shift while looking at the camera to unlock."
    echo ""
    echo "Helpful commands:"
    echo "  • Add glasses / alternate look: ${manage_cmd} add-appearance"
    echo "  • Check status:                 ${manage_cmd} status"
    echo "  • Uninstall:                    ${manage_cmd} uninstall"
    ;;

  enroll)
    need_root
    target_user="${2:-${SUDO_USER:-}}"
    if [ -z "$target_user" ]; then
      echo "error: specify username (e.g. sudo bash $0 enroll <username>)" >&2
      exit 1
    fi
    run_enroll "$target_user"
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
    run_set_password "$target_user"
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
      "${LIBEXEC_DIR}/manage.sh" "${LIBEXEC_DIR}"/libonnxruntime*.dylib \
      "$SOCKET_PATH" /var/run/ufaceid/ufaceidd.sock /var/db/ufaceid/ufaceidd.sock /tmp/ufaceid-sensor.sock /tmp/ufaceid-lockagent.log
    rmdir /var/run/ufaceid /var/db/ufaceid "$LIBEXEC_DIR" >/dev/null 2>&1 || true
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
    echo "usage: sudo bash $0 {setup|install [--prebuilt|--from-source]|enroll [USER]|add-appearance [USER]|set-password [USER]|uninstall [--purge-vault]|status}"
    exit 2
    ;;
esac
