//! Dedicated, privilege-isolated encrypted store (`ChaCha20-Poly1305`) for uFaceID.
//!
//! Designed to run under a dedicated non-root service user (`_ufaceid`, `0700`) on both
//! macOS and Linux GNOME, with zero reliance on the user's shared `login.keychain-db`.
//!
//! Keeps THREE domain-separated 256-bit keys (zeroized on drop via `Zeroizing`):
//!   - `vault.key`   -> encrypts `templates/<user>.ufid` with AAD `ufaceid-template-v2:<user>`
//!   - `escrow.key`  -> encrypts `escrow/<user>.ufid`    with AAD `ufaceid-escrow-v2:<user>`
//!   - `lockout.key` -> encrypts `lockout/<user>.ufid`   with AAD `ufaceid-lockout-v1:<user>`
//!
//! Cross-platform key-sealing hook (`SecretSeal`):
//!   If `UFACEID_CREDENTIAL_DIR` or systemd's `CREDENTIALS_DIRECTORY` contains sealed
//!   keys (e.g., Linux TPM 2.0 `systemd-creds` / `LoadCredentialEncrypted=`), those keys
//!   are preferred over on-disk key files.

use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use chacha20poly1305::aead::{Aead, Generate, Key, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Nonce};
use zeroize::Zeroizing;

const MAGIC: &[u8; 4] = b"UFID";
const ESCROW_V2_MAGIC: &[u8; 4] = b"UFE2";
const LOCKOUT_V1_MAGIC: &[u8; 4] = b"UFL1";
const VERSION_V1: u8 = 1;
const VERSION_V2: u8 = 2;
const POSE_BUCKET_COUNT: usize = 5;
const NONCE_LEN: usize = 12;

pub struct EscrowRecord {
    /// Unix timestamp (seconds) from macOS OpenDirectory `passwordLastSetTime`.
    pub password_last_set_secs: i64,
    pub secret: Zeroizing<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LockoutRecord {
    pub consecutive_failures: u32,
    pub lockout_level: u32,
    /// Unix epoch seconds until which authentication is locked out (0 = not locked).
    pub locked_until_unix_secs: i64,
}

impl LockoutRecord {
    /// Computes exponential backoff lockout duration in seconds: 30s -> 60s -> 120s -> 300s -> 900s.
    pub fn backoff_secs_for_level(level: u32) -> i64 {
        match level {
            0 => 30,
            1 => 60,
            2 => 120,
            3 => 300,
            _ => 900,
        }
    }

    pub fn is_locked_at(&self, now_unix_secs: i64) -> bool {
        self.locked_until_unix_secs > 0 && now_unix_secs < self.locked_until_unix_secs
    }

    pub fn record_failure(&mut self, max_failures: u32, now_unix_secs: i64) -> bool {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        if self.consecutive_failures >= max_failures {
            let secs = Self::backoff_secs_for_level(self.lockout_level);
            self.locked_until_unix_secs = now_unix_secs.saturating_add(secs);
            self.consecutive_failures = 0;
            self.lockout_level = self.lockout_level.saturating_add(1).min(8);
            true
        } else {
            false
        }
    }

    pub fn clear(&mut self) {
        self.consecutive_failures = 0;
        self.lockout_level = 0;
        self.locked_until_unix_secs = 0;
    }

    fn encode(&self) -> [u8; 20] {
        let mut buf = [0u8; 20];
        buf[0..4].copy_from_slice(LOCKOUT_V1_MAGIC);
        buf[4..8].copy_from_slice(&self.consecutive_failures.to_le_bytes());
        buf[8..12].copy_from_slice(&self.lockout_level.to_le_bytes());
        buf[12..20].copy_from_slice(&self.locked_until_unix_secs.to_le_bytes());
        buf
    }

    fn decode(data: &[u8]) -> Result<Self, VaultError> {
        if data.len() != 20 || &data[0..4] != LOCKOUT_V1_MAGIC {
            return Err(VaultError::CorruptTemplate("bad lockout record"));
        }
        Ok(Self {
            consecutive_failures: u32::from_le_bytes([data[4], data[5], data[6], data[7]]),
            lockout_level: u32::from_le_bytes([data[8], data[9], data[10], data[11]]),
            locked_until_unix_secs: i64::from_le_bytes([
                data[12], data[13], data[14], data[15], data[16], data[17], data[18], data[19],
            ]),
        })
    }
}

#[derive(Debug)]
pub enum VaultError {
    Io(io::Error),
    InvalidUser,
    CorruptTemplate(&'static str),
    Crypto(&'static str),
    InsecurePermissions(&'static str),
    ModelMismatch { expected: String, actual: String },
}

impl fmt::Display for VaultError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VaultError::Io(e) => write!(f, "vault io error: {e}"),
            VaultError::InvalidUser => write!(f, "invalid username"),
            VaultError::CorruptTemplate(m) => write!(f, "corrupt template: {m}"),
            VaultError::Crypto(m) => write!(f, "vault crypto error: {m}"),
            VaultError::InsecurePermissions(m) => write!(f, "insecure vault permissions: {m}"),
            VaultError::ModelMismatch { expected, actual } => {
                write!(
                    f,
                    "template model mismatch: stored={expected}, active={actual}"
                )
            }
        }
    }
}

impl std::error::Error for VaultError {}

impl From<io::Error> for VaultError {
    fn from(e: io::Error) -> Self {
        VaultError::Io(e)
    }
}

#[derive(Debug, Clone)]
pub struct UserTemplate {
    pub model_tag: String,
    pub dim: usize,
    pub centroid: Vec<f32>,
    pub samples: Vec<Vec<f32>>,
    /// Per-pose centroids (`Center=0, Left=1, Right=2, Up=3, Down=4`) for pose-constrained
    /// matching without unconstrained `max`-across-all-buckets FAR inflation.
    pub pose_centroids: [Option<Vec<f32>>; POSE_BUCKET_COUNT],
}

impl UserTemplate {
    /// Builds a template from one or more finite, L2-normalized embedding samples (all Center).
    pub fn from_samples(
        model_tag: impl Into<String>,
        samples: Vec<Vec<f32>>,
    ) -> Result<Self, VaultError> {
        let tagged = samples.into_iter().map(|s| (s, 0u8)).collect();
        Self::from_pose_samples(model_tag, tagged)
    }

    /// Builds a pose-bucketed template from `(embedding, pose_bucket)` pairs.
    pub fn from_pose_samples(
        model_tag: impl Into<String>,
        samples: Vec<(Vec<f32>, u8)>,
    ) -> Result<Self, VaultError> {
        let (first, _) = samples
            .first()
            .ok_or(VaultError::CorruptTemplate("empty sample set"))?;
        let dim = first.len();
        if dim == 0
            || samples
                .iter()
                .any(|(s, _)| s.len() != dim || s.iter().any(|v| !v.is_finite()))
        {
            return Err(VaultError::CorruptTemplate(
                "inconsistent or non-finite embedding dimensions",
            ));
        }

        let mut norm_samples = Vec::with_capacity(samples.len());
        let mut mean = vec![0.0f32; dim];
        let mut bucket_sums: [Option<Vec<f32>>; POSE_BUCKET_COUNT] = Default::default();

        for (raw, pose) in samples {
            let unit = l2_normalize(&raw);
            for (m, &v) in mean.iter_mut().zip(unit.iter()) {
                *m += v;
            }
            let b = (pose as usize).min(POSE_BUCKET_COUNT - 1);
            let sum = bucket_sums[b].get_or_insert_with(|| vec![0.0f32; dim]);
            for (m, &v) in sum.iter_mut().zip(unit.iter()) {
                *m += v;
            }
            norm_samples.push(unit);
        }

        let centroid = l2_normalize(&mean);
        let pose_centroids = bucket_sums.map(|opt| opt.map(|v| l2_normalize(&v)));

        Ok(Self {
            model_tag: model_tag.into(),
            dim,
            centroid,
            samples: norm_samples,
            pose_centroids,
        })
    }

    /// Merges an additional appearance (e.g., glasses on/off) into an existing template
    /// without erasing previously enrolled pose buckets.
    pub fn merge_appearance(
        &mut self,
        extra: Vec<(Vec<f32>, u8)>,
    ) -> Result<(), VaultError> {
        if extra.is_empty() {
            return Ok(());
        }
        if extra
            .iter()
            .any(|(s, _)| s.len() != self.dim || s.iter().any(|v| !v.is_finite()))
        {
            return Err(VaultError::CorruptTemplate(
                "incompatible appearance embedding dimensions",
            ));
        }

        for (raw, pose) in extra {
            let unit = l2_normalize(&raw);
            let b = (pose as usize).min(POSE_BUCKET_COUNT - 1);
            match &mut self.pose_centroids[b] {
                Some(existing) => {
                    let merged: Vec<f32> = existing
                        .iter()
                        .zip(unit.iter())
                        .map(|(&a, &c)| 0.65 * a + 0.35 * c)
                        .collect();
                    *existing = l2_normalize(&merged);
                }
                None => {
                    self.pose_centroids[b] = Some(unit.clone());
                }
            }
            if self.samples.len() < 24 {
                self.samples.push(unit);
            }
        }

        let mut mean = vec![0.0f32; self.dim];
        for s in &self.samples {
            for (m, &v) in mean.iter_mut().zip(s.iter()) {
                *m += v;
            }
        }
        self.centroid = l2_normalize(&mean);
        Ok(())
    }

    /// Pose-constrained cosine similarity: compares against `0.60 * global_centroid +
    /// 0.40 * matching_pose_bucket` (falling back to centroid-anchored best sample when
    /// that pose bucket wasn't enrolled). Prevents unconstrained `max` FAR inflation.
    pub fn match_similarity_pose(&self, probe: &[f32], pose_bucket: u8) -> Option<f32> {
        if probe.len() != self.dim || probe.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let unit = l2_normalize(probe);
        if unit.iter().all(|&v| v == 0.0) {
            return None;
        }
        let centroid_sim = dot(&unit, &self.centroid);
        let b = (pose_bucket as usize).min(POSE_BUCKET_COUNT - 1);
        let secondary = if let Some(pose_vec) = &self.pose_centroids[b] {
            dot(&unit, pose_vec).max(centroid_sim)
        } else {
            let mut best = centroid_sim;
            for sample in &self.samples {
                let s = dot(&unit, sample);
                if s > best {
                    best = s;
                }
            }
            best
        };
        Some((0.60 * centroid_sim + 0.40 * secondary).clamp(-1.0, 1.0))
    }

    /// Centroid-anchored cosine similarity (Center pose default).
    pub fn best_similarity(&self, probe: &[f32]) -> Option<f32> {
        self.match_similarity_pose(probe, 0)
    }

    fn encode_plain(&self) -> Zeroizing<Vec<u8>> {
        let tag_bytes = self.model_tag.as_bytes();
        let present_mask: u8 = self
            .pose_centroids
            .iter()
            .enumerate()
            .fold(0u8, |acc, (i, opt)| if opt.is_some() { acc | (1u8 << i) } else { acc });
        let pose_count = present_mask.count_ones() as usize;

        let mut out = Zeroizing::new(Vec::with_capacity(
            12 + tag_bytes.len() + (1 + self.samples.len() + pose_count) * self.dim * 4,
        ));
        out.extend_from_slice(MAGIC);
        out.push(VERSION_V2);
        out.extend_from_slice(&(tag_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(tag_bytes);
        out.extend_from_slice(&(self.dim as u16).to_le_bytes());
        out.extend_from_slice(&(self.samples.len() as u16).to_le_bytes());
        out.push(present_mask);
        for &v in &self.centroid {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for sample in &self.samples {
            for &v in sample {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for opt in &self.pose_centroids {
            if let Some(vec) = opt {
                for &v in vec {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }

    fn decode_plain(data: &[u8]) -> Result<Self, VaultError> {
        if data.len() < 11 || &data[..4] != MAGIC {
            return Err(VaultError::CorruptTemplate("bad magic or version"));
        }
        let version = data[4];
        if version != VERSION_V1 && version != VERSION_V2 {
            return Err(VaultError::CorruptTemplate("unsupported template version"));
        }
        let mut pos = 5;
        let tag_len = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        if pos + tag_len + 4 + usize::from(version == VERSION_V2) > data.len() {
            return Err(VaultError::CorruptTemplate("truncated header"));
        }
        let model_tag = std::str::from_utf8(&data[pos..pos + tag_len])
            .map_err(|_| VaultError::CorruptTemplate("invalid utf8 model tag"))?
            .to_owned();
        pos += tag_len;

        let dim = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        let sample_count = u16::from_le_bytes([data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;

        let present_mask = if version == VERSION_V2 {
            let m = data[pos];
            pos += 1;
            if (m & !0x1F) != 0 {
                return Err(VaultError::CorruptTemplate("invalid pose mask"));
            }
            m
        } else {
            0u8
        };
        let pose_count = present_mask.count_ones() as usize;

        let expected_floats = dim
            .checked_mul(1 + sample_count + pose_count)
            .ok_or(VaultError::CorruptTemplate("overflow"))?;
        let expected_bytes = expected_floats
            .checked_mul(4)
            .ok_or(VaultError::CorruptTemplate("overflow"))?;
        if dim == 0 || pos + expected_bytes != data.len() {
            return Err(VaultError::CorruptTemplate("length mismatch"));
        }

        let read_vec = |offset: &mut usize| -> Result<Vec<f32>, VaultError> {
            let mut v = Vec::with_capacity(dim);
            for _ in 0..dim {
                let bytes = [
                    data[*offset],
                    data[*offset + 1],
                    data[*offset + 2],
                    data[*offset + 3],
                ];
                *offset += 4;
                let f = f32::from_le_bytes(bytes);
                if !f.is_finite() {
                    return Err(VaultError::CorruptTemplate("non-finite float"));
                }
                v.push(f);
            }
            Ok(v)
        };

        let centroid = read_vec(&mut pos)?;
        let mut samples = Vec::with_capacity(sample_count);
        for _ in 0..sample_count {
            samples.push(read_vec(&mut pos)?);
        }
        let mut pose_centroids: [Option<Vec<f32>>; POSE_BUCKET_COUNT] = Default::default();
        for (i, slot) in pose_centroids.iter_mut().enumerate() {
            if (present_mask & (1u8 << i)) != 0 {
                *slot = Some(read_vec(&mut pos)?);
            }
        }

        Ok(Self {
            model_tag,
            dim,
            centroid,
            samples,
            pose_centroids,
        })
    }
}

pub struct Vault {
    dir: PathBuf,
    template_key: Zeroizing<[u8; 32]>,
    escrow_key: Zeroizing<[u8; 32]>,
    lockout_key: Zeroizing<[u8; 32]>,
}

impl Vault {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, VaultError> {
        let dir = dir.as_ref().to_path_buf();
        ensure_private_dir(&dir)?;
        ensure_private_dir(&dir.join("templates"))?;
        ensure_private_dir(&dir.join("escrow"))?;
        ensure_private_dir(&dir.join("lockout"))?;

        let cred_dir = sealed_credential_dir();
        let template_key = load_or_create_key(cred_dir.as_deref(), &dir, "vault.key")?;
        let escrow_key = load_or_create_key(cred_dir.as_deref(), &dir, "escrow.key")?;
        let lockout_key = load_or_create_key(cred_dir.as_deref(), &dir, "lockout.key")?;

        Ok(Self {
            dir,
            template_key,
            escrow_key,
            lockout_key,
        })
    }

    pub fn default_dir() -> PathBuf {
        if let Some(p) = std::env::var_os("UFACEID_VAULT_DIR") {
            return PathBuf::from(p);
        }
        // Dedicated `_ufaceid`-owned vault directory (unreadable by unprivileged console users).
        PathBuf::from("/var/lib/ufaceid/vault")
    }

    pub fn save(&self, user: &str, template: &UserTemplate) -> Result<(), VaultError> {
        let path = self.record_path("templates", user)?;
        let plain = template.encode_plain();
        let aad = format!("ufaceid-template-v2:{user}");
        let blob = seal_aead(&self.template_key, plain.as_slice(), aad.as_bytes())?;
        write_file_atomic_0600(&path, &blob)?;
        Ok(())
    }

    pub fn load(&self, user: &str) -> Result<Option<UserTemplate>, VaultError> {
        let path = self.record_path("templates", user)?;
        let Some(blob) = read_optional(&path)? else {
            return Ok(None);
        };
        let aad = format!("ufaceid-template-v2:{user}");
        let plain = open_aead(&self.template_key, &blob, aad.as_bytes())?;
        Ok(Some(UserTemplate::decode_plain(&plain)?))
    }

    pub fn delete(&self, user: &str) -> Result<bool, VaultError> {
        let path = self.record_path("templates", user)?;
        remove_optional(&path)
    }

    /// Saves the AAD-bound ChaCha20-Poly1305 lock-screen escrow together with macOS
    /// `passwordLastSetTime` (`UFE2` format, strictly requiring AAD `ufaceid-escrow-v2:<user>`).
    pub fn save_escrow_with_ts(
        &self,
        user: &str,
        secret: &[u8],
        password_last_set_secs: i64,
    ) -> Result<(), VaultError> {
        if secret.is_empty() || secret.len() > 256 {
            return Err(VaultError::Crypto("invalid secret length"));
        }
        let path = self.record_path("escrow", user)?;
        let aad = format!("ufaceid-escrow-v2:{user}");
        let mut plain = Zeroizing::new(Vec::with_capacity(12 + secret.len()));
        plain.extend_from_slice(ESCROW_V2_MAGIC);
        plain.extend_from_slice(&password_last_set_secs.to_le_bytes());
        plain.extend_from_slice(secret);

        let blob = seal_aead(&self.escrow_key, plain.as_slice(), aad.as_bytes())?;
        write_file_atomic_0600(&path, &blob)?;
        Ok(())
    }

    /// Decrypts the dedicated lock-screen escrow record (`UFE2` magic enforced fail-closed).
    pub fn load_escrow_record(&self, user: &str) -> Result<Option<EscrowRecord>, VaultError> {
        let path = self.record_path("escrow", user)?;
        let Some(blob) = read_optional(&path)? else {
            return Ok(None);
        };
        let aad = format!("ufaceid-escrow-v2:{user}");
        let plain = open_aead(&self.escrow_key, &blob, aad.as_bytes())?;

        if plain.len() <= 12 || &plain[..4] != ESCROW_V2_MAGIC {
            return Err(VaultError::CorruptTemplate(
                "escrow record missing UFE2 header",
            ));
        }
        let ts = i64::from_le_bytes([
            plain[4], plain[5], plain[6], plain[7], plain[8], plain[9], plain[10], plain[11],
        ]);
        let secret = Zeroizing::new(plain[12..].to_vec());
        Ok(Some(EscrowRecord {
            password_last_set_secs: ts,
            secret,
        }))
    }

    pub fn load_escrow(&self, user: &str) -> Result<Option<Zeroizing<Vec<u8>>>, VaultError> {
        Ok(self.load_escrow_record(user)?.map(|r| r.secret))
    }

    pub fn has_escrow(&self, user: &str) -> bool {
        self.record_path("escrow", user)
            .map(|p| p.exists())
            .unwrap_or(false)
    }

    pub fn delete_escrow(&self, user: &str) -> Result<bool, VaultError> {
        let path = self.record_path("escrow", user)?;
        remove_optional(&path)
    }

    /// Loads encrypted persistent lockout state for `user` (survives daemon restarts).
    pub fn load_lockout(&self, user: &str) -> Result<LockoutRecord, VaultError> {
        let path = self.record_path("lockout", user)?;
        let Some(blob) = read_optional(&path)? else {
            return Ok(LockoutRecord::default());
        };
        let aad = format!("ufaceid-lockout-v1:{user}");
        let plain = open_aead(&self.lockout_key, &blob, aad.as_bytes())?;
        LockoutRecord::decode(&plain)
    }

    /// Persists encrypted lockout state for `user`.
    pub fn save_lockout(&self, user: &str, rec: &LockoutRecord) -> Result<(), VaultError> {
        let path = self.record_path("lockout", user)?;
        let aad = format!("ufaceid-lockout-v1:{user}");
        let plain = rec.encode();
        let blob = seal_aead(&self.lockout_key, &plain, aad.as_bytes())?;
        write_file_atomic_0600(&path, &blob)?;
        Ok(())
    }

    pub fn clear_lockout(&self, user: &str) -> Result<bool, VaultError> {
        let path = self.record_path("lockout", user)?;
        remove_optional(&path)
    }

    fn record_path(&self, bucket: &str, user: &str) -> Result<PathBuf, VaultError> {
        if !is_valid_vault_user(user) {
            return Err(VaultError::InvalidUser);
        }
        Ok(self.dir.join(bucket).join(format!("{user}.ufid")))
    }
}

fn is_valid_vault_user(user: &str) -> bool {
    !user.is_empty()
        && user.len() <= 64
        && !user.starts_with('.')
        && !user.contains("..")
        && user
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn seal_aead(key_bytes: &[u8; 32], plaintext: &[u8], aad: &[u8]) -> Result<Vec<u8>, VaultError> {
    let key = Key::<ChaCha20Poly1305>::from(*key_bytes);
    let cipher = ChaCha20Poly1305::new(&key);
    let nonce = Nonce::generate();
    let ct = cipher
        .encrypt(
            &nonce,
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|_| VaultError::Crypto("encryption failed"))?;

    let mut blob = Vec::with_capacity(NONCE_LEN + ct.len());
    blob.extend_from_slice(nonce.as_slice());
    blob.extend_from_slice(&ct);
    Ok(blob)
}

fn open_aead(
    key_bytes: &[u8; 32],
    blob: &[u8],
    aad: &[u8],
) -> Result<Zeroizing<Vec<u8>>, VaultError> {
    if blob.len() <= NONCE_LEN {
        return Err(VaultError::CorruptTemplate("ciphertext too short"));
    }
    let nonce =
        Nonce::try_from(&blob[..NONCE_LEN]).map_err(|_| VaultError::Crypto("invalid nonce"))?;
    let key = Key::<ChaCha20Poly1305>::from(*key_bytes);
    let cipher = ChaCha20Poly1305::new(&key);
    let plain = cipher
        .decrypt(
            &nonce,
            Payload {
                msg: &blob[NONCE_LEN..],
                aad,
            },
        )
        .map_err(|_| VaultError::Crypto("decryption/auth tag failed"))?;
    Ok(Zeroizing::new(plain))
}

fn ensure_private_dir(path: &Path) -> Result<(), VaultError> {
    fs::create_dir_all(path)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(VaultError::InsecurePermissions("vault path is not a real directory"));
    }
    if (meta.permissions().mode() & 0o077) != 0 {
        return Err(VaultError::InsecurePermissions("vault directory is group/world accessible"));
    }
    Ok(())
}

fn sealed_credential_dir() -> Option<PathBuf> {
    std::env::var_os("UFACEID_CREDENTIAL_DIR")
        .or_else(|| std::env::var_os("CREDENTIALS_DIRECTORY"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

fn load_or_create_key(
    cred_dir: Option<&Path>,
    vault_dir: &Path,
    name: &str,
) -> Result<Zeroizing<[u8; 32]>, VaultError> {
    // 1. Prefer externally sealed credentials (e.g., Linux systemd-creds TPM 2.0).
    if let Some(cdir) = cred_dir {
        let sealed_path = cdir.join(name);
        if sealed_path.exists() {
            return read_exact_key_file(&sealed_path, false);
        }
    }

    // 2. Fallback to private 0600 key file inside the dedicated 0700 vault directory.
    let path = vault_dir.join(name);
    match fs::symlink_metadata(&path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(VaultError::InsecurePermissions("key path is not a regular file"));
            }
            if (meta.permissions().mode() & 0o077) != 0 {
                return Err(VaultError::InsecurePermissions("key file is group/world accessible"));
            }
            read_exact_key_file(&path, true)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let key = Key::<ChaCha20Poly1305>::generate();
            let mut arr = Zeroizing::new([0u8; 32]);
            arr.copy_from_slice(key.as_slice());
            write_file_atomic_0600(&path, &*arr)?;
            Ok(arr)
        }
        Err(e) => Err(VaultError::Io(e)),
    }
}

fn read_exact_key_file(path: &Path, strict_mode: bool) -> Result<Zeroizing<[u8; 32]>, VaultError> {
    if strict_mode {
        let meta = fs::symlink_metadata(path)?;
        if (meta.permissions().mode() & 0o077) != 0 {
            return Err(VaultError::InsecurePermissions("key file mode too permissive"));
        }
    }
    let bytes = Zeroizing::new(fs::read(path)?);
    if bytes.len() != 32 {
        return Err(VaultError::Crypto("corrupt key length"));
    }
    let mut arr = Zeroizing::new([0u8; 32]);
    arr.copy_from_slice(&bytes);
    Ok(arr)
}

fn read_optional(path: &Path) -> Result<Option<Vec<u8>>, VaultError> {
    match fs::read(path) {
        Ok(b) => Ok(Some(b)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(VaultError::Io(e)),
    }
}

fn remove_optional(path: &Path) -> Result<bool, VaultError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(VaultError::Io(e)),
    }
}

/// Atomically writes `bytes` with mode `0600` at creation time (`O_CREAT | O_EXCL`),
/// a CSPRNG-derived unique temporary name, and `fsync` prior to `rename`.
fn write_file_atomic_0600(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing parent directory"))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid file name"))?;

    let nonce = Nonce::generate();
    let mut suffix = String::with_capacity(24);
    for &b in nonce.as_slice() {
        suffix.push_str(&format!("{b:02x}"));
    }
    let tmp = parent.join(format!(".{file_name}.{suffix}.tmp"));

    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)?;

    let write_res = (|| -> io::Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    drop(f);

    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return vec![0.0; v.len()];
    }
    let inv = (1.0 / norm) as f32;
    v.iter().map(|&x| x * inv).collect()
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_vault_dir(tag: &str) -> PathBuf {
        let nonce = Nonce::generate();
        let hex: String = nonce.as_slice().iter().map(|b| format!("{b:02x}")).collect();
        std::env::temp_dir().join(format!("ufaceid-vault-test-{tag}-{hex}"))
    }

    #[test]
    fn templates_escrow_aad_and_collision_isolation() {
        let dir = temp_vault_dir("aad");
        let vault = Vault::open(&dir).unwrap();

        let tpl = UserTemplate::from_samples(
            "sface-128",
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.99, 0.14, 0.0, 0.0]],
        )
        .unwrap();
        vault.save("alice", &tpl).unwrap();

        let loaded = vault.load("alice").unwrap().unwrap();
        assert_eq!(loaded.model_tag, "sface-128");
        assert!(loaded.best_similarity(&[1.0, 0.0, 0.0, 0.0]).unwrap() > 0.99);
        assert!(loaded.best_similarity(&[f32::NAN, 0.0, 0.0, 0.0]).is_none());

        // Cross-user template swap MUST fail AAD verification!
        fs::copy(
            dir.join("templates/alice.ufid"),
            dir.join("templates/bob.ufid"),
        )
        .unwrap();
        assert!(vault.load("bob").is_err());

        // Username ending in `.escrow` must NOT collide with `alice`'s escrow!
        vault.save_escrow_with_ts("alice", b"TopSecret!123", 1_700_000_000).unwrap();
        vault.save("alice.escrow", &tpl).unwrap();

        let rec = vault.load_escrow_record("alice").unwrap().unwrap();
        assert_eq!(&*rec.secret, b"TopSecret!123");
        assert_eq!(rec.password_last_set_secs, 1_700_000_000);
        assert!(vault.load("alice.escrow").unwrap().is_some());

        // Cross-user escrow swap MUST fail AAD verification!
        fs::copy(
            dir.join("escrow/alice.ufid"),
            dir.join("escrow/bob.ufid"),
        )
        .unwrap();
        assert!(vault.load_escrow_record("bob").is_err());

        // Verify strict 0600 key permissions.
        let key_mode = fs::metadata(dir.join("escrow.key")).unwrap().permissions().mode() & 0o777;
        assert_eq!(key_mode, 0o600);

        // Reject invalid dot usernames.
        assert!(vault.save(".", &tpl).is_err());
        assert!(vault.save("..", &tpl).is_err());
        assert!(vault.save(".hidden", &tpl).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lockout_persists_with_exponential_backoff_across_reopen() {
        let dir = temp_vault_dir("lockout");
        {
            let vault = Vault::open(&dir).unwrap();
            let mut rec = vault.load_lockout("alice").unwrap();
            assert!(!rec.is_locked_at(1000));
            for i in 0..4 {
                assert!(!rec.record_failure(5, 1000 + i));
            }
            assert!(rec.record_failure(5, 1005));
            assert_eq!(rec.locked_until_unix_secs, 1035); // level 0 -> 30s
            vault.save_lockout("alice", &rec).unwrap();
        }
        // Re-open vault (simulating daemon restart) -> lockout MUST persist!
        {
            let vault = Vault::open(&dir).unwrap();
            let mut rec = vault.load_lockout("alice").unwrap();
            assert!(rec.is_locked_at(1020));
            assert!(!rec.is_locked_at(1035));
            // Trigger second lockout -> 60s exponential backoff
            for _ in 0..4 {
                assert!(!rec.record_failure(5, 1040));
            }
            assert!(rec.record_failure(5, 1041));
            assert_eq!(rec.locked_until_unix_secs, 1101);
            vault.save_lockout("alice", &rec).unwrap();
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
