#!/usr/bin/env bash
set -euo pipefail

# Choice A Frontier 1080p model downloader with strict FIPS 180-4 SHA-256 verification:
#   Default (Frontier):
#     - scrfd_10g_bnkps.onnx          (SCRFD-10GF 5-pt detector, 640x640, InsightFace non-commercial)
#     - glintr100.onnx                (GlintR100 512-d RGB ResNet-100, 17M imgs, non-commercial)
#     - 2d106det.onnx                 (106-pt dense landmarks for eyes-open attention, non-commercial)
#     - 2.7_80x80_MiniFASNetV2.onnx   (Tight 2.7x face surface PAD, Apache-2.0)
#     - 4.0_80x80_MiniFASNetV1SE.onnx (Wide 4.0x phone/tablet bezel PAD, Apache-2.0)
#   Optional `--lite` (low-power Linux CPU / permissive Apache-2.0+MIT only):
#     - face_detection_yunet_2023mar.onnx + face_recognition_sface_2021dec.onnx + dual-scale PAD

DEST="${1:-/usr/local/share/ufaceid/models}"
MODE="${2:-frontier}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOCAL_CACHE="$SCRIPT_DIR/../models"

mkdir -p "$DEST"

SHA_SCRFD10G="5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"
SHA_GLINTR100="4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf"
SHA_LM106="f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf"
SHA_PAD27="b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907"
SHA_PAD40="ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676"
SHA_YUNET="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SHA_SFACE="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    echo "error: neither shasum nor sha256sum found" >&2
    exit 1
  fi
}

verify_sha256() {
  local file="$1"
  local expected="$2"
  local actual
  actual="$(sha256_of "$file")"
  if [ "$actual" != "$expected" ]; then
    echo "ERROR: SHA-256 mismatch for $(basename "$file")!" >&2
    echo "  expected: $expected" >&2
    echo "  actual  : $actual" >&2
    rm -f "$file"
    exit 1
  fi
}

install_from_local_cache_if_valid() {
  local name="$1"
  local expected_sha="$2"
  local out="$DEST/$name"
  if [ -s "$out" ]; then
    verify_sha256 "$out" "$expected_sha"
    echo "  [verified cached] $out"
    return 0
  fi
  if [ -s "$LOCAL_CACHE/$name" ] && [ "$(sha256_of "$LOCAL_CACHE/$name")" = "$expected_sha" ]; then
    local tmp="${out}.tmp.$$"
    cp "$LOCAL_CACHE/$name" "$tmp"
    verify_sha256 "$tmp" "$expected_sha"
    chmod 0644 "$tmp"
    mv "$tmp" "$out"
    echo "  [verified repo cache] $out"
    return 0
  fi
  return 1
}

fetch_pinned() {
  local name="$1"
  local url="$2"
  local expected_sha="$3"
  local out="$DEST/$name"
  if install_from_local_cache_if_valid "$name" "$expected_sha"; then
    return
  fi
  echo "  [download + verify] $name"
  local tmp="${out}.tmp.$$"
  curl -fsSL --proto '=https' --tlsv1.2 "$url" -o "$tmp"
  verify_sha256 "$tmp" "$expected_sha"
  chmod 0644 "$tmp"
  mv "$tmp" "$out"
}

echo "==> Installing SHA-256 verified ONNX models to $DEST (mode=$MODE)"

# Dual-scale Apache-2.0 PAD ensemble (tight 2.7x skin surface + wide 4.0x phone/tablet bezel).
fetch_pinned "2.7_80x80_MiniFASNetV2.onnx" \
  "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx" \
  "$SHA_PAD27"

fetch_pinned "4.0_80x80_MiniFASNetV1SE.onnx" \
  "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV1SE.onnx" \
  "$SHA_PAD40"

if [ "$MODE" = "--lite" ]; then
  fetch_pinned "face_detection_yunet_2023mar.onnx" \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    "$SHA_YUNET"
  fetch_pinned "face_recognition_sface_2021dec.onnx" \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx" \
    "$SHA_SFACE"
else
  need_antelope=0
  install_from_local_cache_if_valid "scrfd_10g_bnkps.onnx" "$SHA_SCRFD10G" || need_antelope=1
  install_from_local_cache_if_valid "glintr100.onnx" "$SHA_GLINTR100" || need_antelope=1
  install_from_local_cache_if_valid "2d106det.onnx" "$SHA_LM106" || need_antelope=1

  if [ "$need_antelope" -eq 1 ]; then
    echo "  [download + verify] InsightFace antelopev2 (SCRFD-10G + GlintR100 512-d RGB + 2d106det 106-pt)"
    TMP_ZIP="$DEST/antelopev2.zip.$$"
    curl -fsSL --proto '=https' --tlsv1.2 \
      "https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip" \
      -o "$TMP_ZIP"
    unzip -o -j "$TMP_ZIP" "*/scrfd_10g_bnkps.onnx" "*/glintr100.onnx" "*/2d106det.onnx" -d "$DEST" >/dev/null
    rm -f "$TMP_ZIP"
    verify_sha256 "$DEST/scrfd_10g_bnkps.onnx" "$SHA_SCRFD10G"
    verify_sha256 "$DEST/glintr100.onnx" "$SHA_GLINTR100"
    verify_sha256 "$DEST/2d106det.onnx" "$SHA_LM106"
    chmod 0644 "$DEST/scrfd_10g_bnkps.onnx" "$DEST/glintr100.onnx" "$DEST/2d106det.onnx"
  fi
fi

# Generate models.sha256 manifest for strict runtime verification.
MANIFEST_TMP="$DEST/models.sha256.tmp.$$"
: > "$MANIFEST_TMP"
for f in "$DEST"/*.onnx; do
  [ -f "$f" ] || continue
  printf '%s  %s\n' "$(sha256_of "$f")" "$(basename "$f")" >> "$MANIFEST_TMP"
done
chmod 0644 "$MANIFEST_TMP"
mv "$MANIFEST_TMP" "$DEST/models.sha256"

echo ""
echo "Models verified & ready in $DEST:"
ls -lh "$DEST"/*.onnx "$DEST/models.sha256"
