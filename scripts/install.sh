#!/bin/sh
set -eu

# One-line bootstrapper for uFaceID prebuilt releases:
#   curl -fsSL https://github.com/syscl/uFaceID/releases/latest/download/install.sh | sh
#
# Verifies the downloaded platform installer against SHA256SUMS before running it,
# and re-attaches /dev/tty so interactive sudo, Face ID enrollment, and Lock Screen
# password prompts work cleanly even when piped from curl.

UFACEID_REPO="${UFACEID_REPO:-syscl/uFaceID}"
# Stamped by `.github/workflows/release.yml` when uploaded as a release asset.
DEFAULT_RELEASE_TAG=""
RELEASE_TAG="${UFACEID_RELEASE_TAG:-$DEFAULT_RELEASE_TAG}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Darwin)
    case "$ARCH" in
      arm64|x86_64) ;;
      *)
        echo "error: unsupported macOS architecture '$ARCH' (expected arm64 or x86_64)" >&2
        exit 1
        ;;
    esac
    ;;
  Linux)
    echo "For Linux GNOME, clone the repo and run: sudo bash scripts/install-linux.sh install" >&2
    echo "  https://github.com/${UFACEID_REPO}#quick-start-linux-gnome-100-native-pam" >&2
    exit 1
    ;;
  *)
    echo "error: unsupported operating system '$OS'" >&2
    exit 1
    ;;
esac

if [ -z "$RELEASE_TAG" ] || [ "$RELEASE_TAG" = "latest" ]; then
  EFFECTIVE_URL="$(/usr/bin/curl -fsSLI --proto '=https' --tlsv1.2 -o /dev/null -w '%{url_effective}' \
    "https://github.com/${UFACEID_REPO}/releases/latest")"
  RELEASE_TAG="${EFFECTIVE_URL##*/}"
  if [ -z "$RELEASE_TAG" ] || [ "$RELEASE_TAG" = "latest" ] || [ "$RELEASE_TAG" = "releases" ]; then
    echo "error: could not resolve latest release for ${UFACEID_REPO}; set UFACEID_RELEASE_TAG=vYY.M.MICRO" >&2
    exit 1
  fi
fi

TMPDIR_BOOT="$(/usr/bin/mktemp -d /tmp/ufaceid-bootstrap.XXXXXX)"
chmod 0700 "$TMPDIR_BOOT"
trap 'rm -rf "$TMPDIR_BOOT"' EXIT

BASE_URL="https://github.com/${UFACEID_REPO}/releases/download/${RELEASE_TAG}"
SUMS_FILE="${TMPDIR_BOOT}/SHA256SUMS"
INSTALLER_FILE="${TMPDIR_BOOT}/install-macos.sh"

echo "==> Fetching verified uFaceID ${RELEASE_TAG} macOS installer..."
/usr/bin/curl -fsSL --proto '=https' --tlsv1.2 "${BASE_URL}/SHA256SUMS" -o "$SUMS_FILE"
/usr/bin/curl -fsSL --proto '=https' --tlsv1.2 "${BASE_URL}/install-macos.sh" -o "$INSTALLER_FILE"

EXPECTED_SHA="$(/usr/bin/awk '$2 == "install-macos.sh" || $2 == "*install-macos.sh" { print $1; exit }' "$SUMS_FILE")"
if ! printf '%s\n' "$EXPECTED_SHA" | /usr/bin/grep -Eq '^[0-9a-fA-F]{64}$'; then
  echo "error: valid SHA-256 entry for install-macos.sh not found in SHA256SUMS (${RELEASE_TAG})" >&2
  exit 1
fi
ACTUAL_SHA="$(/usr/bin/shasum -a 256 "$INSTALLER_FILE" | /usr/bin/awk '{print $1}')"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  echo "error: SHA-256 mismatch for install-macos.sh!" >&2
  echo "  expected: ${EXPECTED_SHA}" >&2
  echo "  actual  : ${ACTUAL_SHA}" >&2
  exit 1
fi
chmod 0700 "$INSTALLER_FILE"

echo "==> Administrator privileges are required once to set up the rootless _ufaceid service."
if [ "$(/usr/bin/id -u)" -eq 0 ]; then
  if [ -r /dev/tty ]; then
    UFACEID_REPO="$UFACEID_REPO" UFACEID_RELEASE_TAG="$RELEASE_TAG" \
      /bin/bash "$INSTALLER_FILE" setup </dev/tty
  else
    UFACEID_REPO="$UFACEID_REPO" UFACEID_RELEASE_TAG="$RELEASE_TAG" \
      /bin/bash "$INSTALLER_FILE" setup
  fi
else
  if [ -r /dev/tty ]; then
    # shellcheck disable=SC2024
    /usr/bin/sudo env UFACEID_REPO="$UFACEID_REPO" UFACEID_RELEASE_TAG="$RELEASE_TAG" \
      /bin/bash "$INSTALLER_FILE" setup </dev/tty
  else
    /usr/bin/sudo env UFACEID_REPO="$UFACEID_REPO" UFACEID_RELEASE_TAG="$RELEASE_TAG" \
      /bin/bash "$INSTALLER_FILE" setup
  fi
fi
