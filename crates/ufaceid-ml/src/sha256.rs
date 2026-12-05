//! Zero-dependency FIPS 180-4 SHA-256 implementation and ONNX model integrity
//! verification (compiled-in digest pins + optional `models.sha256` manifest +
//! Unix permission/symlink checks).

use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use crate::MlError;

/// Compiled-in SHA-256 digests for verified Choice A Frontier (`antelopev2` + dual-scale
/// `MiniFASNet`) and lightweight (`YuNet`/`SFace`) ONNX models.
pub const PINNED_MODEL_SHA256: &[(&str, &str)] = &[
    // Choice A Frontier stack (InsightFace antelopev2 + dual-scale Silent-Face PAD)
    (
        "scrfd_10g_bnkps.onnx",
        "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    ),
    (
        "glintr100.onnx",
        "4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf",
    ),
    (
        "2d106det.onnx",
        "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf",
    ),
    (
        "2.7_80x80_MiniFASNetV2.onnx",
        "b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907",
    ),
    (
        "4.0_80x80_MiniFASNetV1SE.onnx",
        "ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676",
    ),
    // Lightweight fallback stack (OpenCV Zoo)
    (
        "face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    (
        "face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
];

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) << 3);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        for chunk in data.chunks_exact(64) {
            let mut block = [0u8; 64];
            block.copy_from_slice(chunk);
            self.compress(&block);
        }
        let rem = data.chunks_exact(64).remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        let vals = [a, b, c, d, e, f, g, h];
        for i in 0..8 {
            self.state[i] = self.state[i].wrapping_add(vals[i]);
        }
    }
}

pub fn sha256_hex_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    to_hex(&hasher.finalize())
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct CcSha256Ctx {
    state: [u32; 26],
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn CC_SHA256_Init(c: *mut CcSha256Ctx) -> std::ffi::c_int;
    fn CC_SHA256_Update(c: *mut CcSha256Ctx, data: *const std::ffi::c_void, len: u32) -> std::ffi::c_int;
    fn CC_SHA256_Final(md: *mut u8, c: *mut CcSha256Ctx) -> std::ffi::c_int;
}

pub fn sha256_hex_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; 256 * 1024];

    #[cfg(target_os = "macos")]
    {
        let mut ctx = CcSha256Ctx { state: [0u32; 26] };
        unsafe { CC_SHA256_Init(&mut ctx) };
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            unsafe { CC_SHA256_Update(&mut ctx, buf.as_ptr().cast(), n as u32) };
        }
        let mut out = [0u8; 32];
        unsafe { CC_SHA256_Final(out.as_mut_ptr(), &mut ctx) };
        Ok(to_hex(&out))
    }

    #[cfg(not(target_os = "macos"))]
    {
        let mut hasher = Sha256::new();
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        Ok(to_hex(&hasher.finalize()))
    }
}

fn to_hex(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn pinned_digest_for(filename: &str) -> Option<&'static str> {
    PINNED_MODEL_SHA256
        .iter()
        .find(|&&(name, _)| name == filename)
        .map(|&(_, hex)| hex)
}

fn manifest_digest_for(model_path: &Path, filename: &str, strict_perms: bool) -> Result<Option<String>, MlError> {
    let Some(dir) = model_path.parent() else {
        return Ok(None);
    };
    let manifest_path = dir.join("models.sha256");
    let meta = match fs::symlink_metadata(&manifest_path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(MlError::IntegrityFailed(format!(
                "cannot stat models.sha256: {e}"
            )))
        }
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(MlError::IntegrityFailed(
            "models.sha256 must be a regular file (not symlink)".into(),
        ));
    }
    if strict_perms && (meta.permissions().mode() & 0o022) != 0 {
        return Err(MlError::IntegrityFailed(
            "models.sha256 is group/world writable".into(),
        ));
    }
    let contents = fs::read_to_string(&manifest_path)
        .map_err(|e| MlError::IntegrityFailed(format!("cannot read models.sha256: {e}")))?;
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(hex), Some(name)) = (parts.next(), parts.next()) else {
            continue;
        };
        let clean_name = name.trim_start_matches('*');
        if clean_name == filename && hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(Some(hex.to_ascii_lowercase()));
        }
    }
    Ok(None)
}

/// Verifies an ONNX model file before loading it into ONNX Runtime:
///   1. Rejects symlinks and non-regular files.
///   2. In `strict_integrity` mode, rejects group/world-writable model files (`mode & 0o022 != 0`).
///   3. Always checks the compiled-in SHA-256 pin for known default models (`YuNet`, `SFace`,
///      `MiniFASNetV2`).
///   4. For custom/optional models (e.g., `det_500m.onnx`, `w600k_mbf.onnx`), verifies against
///      a sibling `models.sha256` manifest; fails closed when `strict_integrity` is `true` and
///      no digest pin exists.
pub fn verify_model_file(path: &Path, strict_integrity: bool) -> Result<(), MlError> {
    let meta = fs::symlink_metadata(path).map_err(|_| MlError::ModelMissing(path.to_path_buf()))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(MlError::IntegrityFailed(format!(
            "refusing non-regular or symlinked model: {}",
            path.display()
        )));
    }
    if strict_integrity && (meta.permissions().mode() & 0o022) != 0 {
        return Err(MlError::IntegrityFailed(format!(
            "refusing group/world-writable model file: {}",
            path.display()
        )));
    }

    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| MlError::IntegrityFailed("invalid model filename".into()))?;

    let expected = if let Some(pin) = pinned_digest_for(filename) {
        Some(pin.to_owned())
    } else {
        manifest_digest_for(path, filename, strict_integrity)?
    };

    match expected {
        Some(exp) => {
            let actual = sha256_hex_file(path)
                .map_err(|e| MlError::IntegrityFailed(format!("failed hashing model: {e}")))?;
            if actual != exp {
                return Err(MlError::IntegrityFailed(format!(
                    "SHA-256 mismatch for {filename}: expected {exp}, got {actual}"
                )));
            }
            Ok(())
        }
        None if strict_integrity => Err(MlError::IntegrityFailed(format!(
            "unpinned model '{filename}' refused in strict mode (add SHA-256 to models.sha256)"
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nist_sha256_vectors_match_exactly() {
        assert_eq!(
            sha256_hex_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn verify_model_rejects_tampered_pinned_model_and_unpinned_strict() {
        let dir = std::env::temp_dir().join(format!(
            "ufaceid-sha-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Tampered YuNet must fail even with strict_integrity = false!
        let fake_yunet = dir.join("face_detection_yunet_2023mar.onnx");
        fs::write(&fake_yunet, b"not a real yunet model").unwrap();
        fs::set_permissions(&fake_yunet, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(verify_model_file(&fake_yunet, false).is_err());

        // Custom model with valid models.sha256 manifest passes in strict mode.
        let custom = dir.join("custom_embedder.onnx");
        fs::write(&custom, b"custom-onnx-payload").unwrap();
        fs::set_permissions(&custom, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(verify_model_file(&custom, true).is_err()); // unpinned fails closed

        let digest = sha256_hex_bytes(b"custom-onnx-payload");
        let manifest = dir.join("models.sha256");
        fs::write(&manifest, format!("{digest}  custom_embedder.onnx\n")).unwrap();
        fs::set_permissions(&manifest, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(verify_model_file(&custom, true).is_ok());

        // World-writable model fails closed in strict mode.
        fs::set_permissions(&custom, fs::Permissions::from_mode(0o666)).unwrap();
        assert!(verify_model_file(&custom, true).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
