#!/usr/bin/env bash
set -euo pipefail

# Fetches Microsoft's official signed `osx-x64` `libonnxruntime.1.23.2.dylib` for Intel Macs
# (needed because `ort-sys` 2.0.0-rc.13's prebuilt CDN only distributes `aarch64-apple-darwin`
# for macOS). Uses HTTP Range requests to download only the ~11.5 MB macOS x86_64 dylib entry
# from Microsoft's official NuGet package, verifies its exact SHA-256 digest fail-closed, and
# creates the `libonnxruntime.dylib` linker symlink.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEST_DIR="${1:-$ROOT_DIR/target/ort-x86_64}"

ORT_VERSION="1.23.2"
NUPKG_URL="https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ORT_VERSION}/microsoft.ml.onnxruntime.${ORT_VERSION}.nupkg"
ZIP_ENTRY="runtimes/osx-x64/native/libonnxruntime.dylib"
EXPECTED_SHA256="8c9c78de65ea3786f987c0d980e9c1b13a3a5fbc6b3e2965ba05b450e6e4c054"

DYLIB_PATH="${DEST_DIR}/libonnxruntime.${ORT_VERSION}.dylib"
SYMLINK_PATH="${DEST_DIR}/libonnxruntime.dylib"

mkdir -p "$DEST_DIR"

if [ -f "$DYLIB_PATH" ]; then
  actual="$(/usr/bin/shasum -a 256 "$DYLIB_PATH" | /usr/bin/awk '{print $1}')"
  if [ "$actual" = "$EXPECTED_SHA256" ]; then
    ln -sf "libonnxruntime.${ORT_VERSION}.dylib" "$SYMLINK_PATH"
    echo "==> Using verified cached ONNX Runtime x86_64 (${DYLIB_PATH})"
    exit 0
  fi
  echo "warning: cached ${DYLIB_PATH} failed SHA-256 check; re-downloading..." >&2
  rm -f "$DYLIB_PATH" "$SYMLINK_PATH"
fi

echo "==> Fetching Microsoft ONNX Runtime ${ORT_VERSION} (osx-x64, ~11.5 MB) from NuGet..."

TMP_OUT="${DYLIB_PATH}.tmp.$$"
trap 'rm -f "$TMP_OUT"' EXIT

/usr/bin/python3 - "$NUPKG_URL" "$ZIP_ENTRY" "$EXPECTED_SHA256" "$TMP_OUT" <<'PY'
import hashlib
import io
import struct
import sys
import urllib.request
import zipfile
import zlib

url, target_entry, expected_sha, out_path = sys.argv[1:5]


def fetch_via_range():
    head_req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head_req, timeout=20) as resp:
        size = int(resp.headers["Content-Length"])

    tail_len = min(size, 65536)
    tail_req = urllib.request.Request(url, headers={"Range": f"bytes={size - tail_len}-{size - 1}"})
    with urllib.request.urlopen(tail_req, timeout=20) as resp:
        if resp.status != 206:
            return None
        tail = resp.read()

    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        return None
    cd_size, cd_off = struct.unpack_from("<II", tail, eocd + 12)

    cd_req = urllib.request.Request(url, headers={"Range": f"bytes={cd_off}-{cd_off + cd_size - 1}"})
    with urllib.request.urlopen(cd_req, timeout=30) as resp:
        if resp.status != 206:
            return None
        cd = resp.read()

    pos = 0
    while pos + 46 <= len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        comp_method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_size = struct.unpack_from("<I", cd, pos + 20)[0]
        nlen, xlen, clen = struct.unpack_from("<HHH", cd, pos + 28)
        lh_off = struct.unpack_from("<I", cd, pos + 42)[0]
        name = cd[pos + 46 : pos + 46 + nlen].decode("utf-8", "ignore")
        if name == target_entry:
            lh_req = urllib.request.Request(
                url, headers={"Range": f"bytes={lh_off}-{lh_off + 30 + nlen + 256}"}
            )
            with urllib.request.urlopen(lh_req, timeout=20) as resp:
                if resp.status != 206:
                    return None
                lh = resp.read()
            lnlen, lxlen = struct.unpack_from("<HH", lh, 26)
            data_off = lh_off + 30 + lnlen + lxlen
            blob_req = urllib.request.Request(
                url, headers={"Range": f"bytes={data_off}-{data_off + comp_size - 1}"}
            )
            with urllib.request.urlopen(blob_req, timeout=180) as resp:
                if resp.status != 206:
                    return None
                blob = resp.read()
            if comp_method == 8:
                return zlib.decompress(blob, -15)
            if comp_method == 0:
                return blob
            return None
        pos += 46 + nlen + xlen + clen
    return None


def fetch_full_archive():
    with urllib.request.urlopen(url, timeout=300) as resp:
        buf = io.BytesIO(resp.read())
    with zipfile.ZipFile(buf) as zf:
        return zf.read(target_entry)


raw = fetch_via_range()
if raw is None:
    print("  (HTTP Range unavailable; falling back to full NuGet archive download...)", file=sys.stderr)
    raw = fetch_full_archive()

actual_sha = hashlib.sha256(raw).hexdigest()
if actual_sha != expected_sha:
    print(
        f"error: SHA-256 mismatch for {target_entry}\n"
        f"  expected: {expected_sha}\n"
        f"  actual  : {actual_sha}",
        file=sys.stderr,
    )
    sys.exit(1)

with open(out_path, "wb") as f:
    f.write(raw)
PY

chmod 0755 "$TMP_OUT"
mv -f "$TMP_OUT" "$DYLIB_PATH"
ln -sf "libonnxruntime.${ORT_VERSION}.dylib" "$SYMLINK_PATH"
trap - EXIT

echo "==> Verified ONNX Runtime ${ORT_VERSION} (osx-x64, sha256=${EXPECTED_SHA256}) at ${DYLIB_PATH}"
