//! Shared frontier model discovery, 5-pose quality-gated enrollment (`RealAuthenticator`),
//! and zero-camera / zero-ONNX macOS vault adjudicator (`VaultAdjudicator`).

use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ufaceid_camera::Camera;
use ufaceid_ml::liveness::{LivenessCheck, LivenessFrame, LivenessMode, evaluate_liveness};
use ufaceid_ml::{EngineConfig, FaceEngine, FaceSample, cosine, pool_weighted_embeddings};
use ufaceid_proto::{SensorSample, Verdict};
use ufaceid_vault::{EscrowRecord, UserTemplate, Vault};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn ufaceid_od_verify_password(
        username: *const std::ffi::c_char,
        pw: *const u8,
        len: usize,
    ) -> bool;
    fn ufaceid_od_password_last_set(username: *const std::ffi::c_char) -> i64;
}

/// Verifies `password` against macOS OpenDirectory (fail-closed `false` on non-macOS).
pub fn verify_os_password(user: &str, password: &[u8]) -> bool {
    #[cfg(target_os = "macos")]
    {
        let Ok(c_user) = std::ffi::CString::new(user) else {
            return false;
        };
        unsafe { ufaceid_od_verify_password(c_user.as_ptr(), password.as_ptr(), password.len()) }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (user, password);
        false
    }
}

/// Reads macOS OpenDirectory `passwordLastSetTime` (Unix seconds, or `0` if unavailable).
pub fn os_password_last_set_secs(user: &str) -> i64 {
    #[cfg(target_os = "macos")]
    {
        let Ok(c_user) = std::ffi::CString::new(user) else {
            return 0;
        };
        unsafe { ufaceid_od_password_last_set(c_user.as_ptr()) }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = user;
        0
    }
}

pub const DEFAULT_QUORUM_FRAMES: usize = 3;
pub const DEFAULT_PAD_THRESHOLD: f32 = 0.65;
pub const MAX_CONSECUTIVE_FAILURES: u32 = 5;
const MIN_ENROLL_DET_SCORE: f32 = 0.72;
const MIN_ENROLL_COHESION_COS: f32 = 0.45;
const SYSTEM_MODELS_DIR: &str = "/usr/local/share/ufaceid/models";

pub fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn default_models_dir() -> PathBuf {
    let sys = PathBuf::from(SYSTEM_MODELS_DIR);
    if sys.is_dir() {
        return sys;
    }
    if ufaceid_proto::current_euid() != 0 {
        if let Some(p) = std::env::var_os("UFACEID_MODELS_DIR") {
            return PathBuf::from(p);
        }
    }
    sys
}

/// Resolves the strongest available frontier detector, embedder, 106-point dense landmark
/// model, and multi-scale PAD ensemble from `models_dir`.
pub fn resolve_engine_config(
    models_dir: &Path,
    liveness: LivenessMode,
    threshold: Option<f32>,
    strict_integrity: bool,
) -> Result<EngineConfig, String> {
    let detector_path = first_existing(
        models_dir,
        &[
            "scrfd_10g_bnkps.onnx",
            "det_10g.onnx",
            "det_2.5g.onnx",
            "scrfd_2.5g_bnkps.onnx",
            "det_500m.onnx",
            "face_detection_yunet_2023mar.onnx",
            "yunet.onnx",
        ],
    )
    .ok_or_else(|| {
        format!(
            "no detector ONNX model found in {} (run scripts/download-models.sh)",
            models_dir.display()
        )
    })?;

    let embedder_path = first_existing(
        models_dir,
        &[
            "adaface_ir101_webface12m.onnx",
            "glintr100.onnx",
            "adaface_ir50_webface4m.onnx",
            "w600k_r50.onnx",
            "auraface_v1.onnx",
            "w600k_mbf.onnx",
            "face_recognition_sface_2021dec.onnx",
            "sface.onnx",
        ],
    )
    .ok_or_else(|| {
        format!(
            "no embedder ONNX model found in {} (run scripts/download-models.sh)",
            models_dir.display()
        )
    })?;

    let landmarks106_path = first_existing(models_dir, &["2d106det.onnx"]);

    let mut pad_paths = Vec::new();
    for name in [
        "2.7_80x80_MiniFASNetV2.onnx",
        "4.0_80x80_MiniFASNetV1SE.onnx",
        "pad_highres.onnx",
        "minifasnetv2.onnx",
        "pad.onnx",
    ] {
        let p = models_dir.join(name);
        if p.exists() {
            pad_paths.push(p);
        }
    }

    Ok(EngineConfig {
        detector_path,
        embedder_path,
        landmarks106_path,
        pad_paths,
        embedder_norm: None,
        liveness,
        match_threshold: threshold,
        pad_threshold: DEFAULT_PAD_THRESHOLD,
        strict_integrity,
        require_attention: true,
    })
}

fn first_existing(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names.iter().map(|n| dir.join(n)).find(|p| p.exists())
}

/// Calibrated 1:1 cosine thresholds for quality-weighted Flip-TTA 3-frame quorum.
pub fn default_threshold_for_model_tag(model_tag: &str) -> f32 {
    if model_tag.starts_with("sface") {
        0.45
    } else {
        0.44
    }
}

/// Evaluates whether the OpenDirectory password timestamp matches the escrowed record
/// **fail-closed**: returns `Ok(())` ONLY when both timestamps are positive and equal.
pub fn check_password_drift_fail_closed(stored_ts: i64, live_ts: i64) -> Result<(), &'static str> {
    if stored_ts <= 0 {
        return Err("escrow_missing_timestamp");
    }
    if live_ts <= 0 {
        return Err("od_timestamp_unavailable");
    }
    if stored_ts != live_ts {
        return Err("password_changed");
    }
    Ok(())
}

pub struct RealConfig {
    pub models_dir: PathBuf,
    pub vault_dir: PathBuf,
    pub camera_device: Option<String>,
    pub liveness: LivenessMode,
    pub threshold: Option<f32>,
    pub quorum: usize,
    pub scan_timeout: Duration,
    pub strict_integrity: bool,
}

/// Full local 1080p camera + ONNX + encrypted vault engine (used by Linux `_ufaceid` systemd
/// daemon and the `ufaceid enroll`/`check` CLI).
pub struct RealAuthenticator {
    engine: FaceEngine,
    vault: Vault,
    camera_device: Option<String>,
    quorum: usize,
    scan_timeout: Duration,
}

impl RealAuthenticator {
    pub fn load(cfg: RealConfig) -> Result<Self, String> {
        let engine_cfg = resolve_engine_config(
            &cfg.models_dir,
            cfg.liveness,
            cfg.threshold,
            cfg.strict_integrity,
        )?;
        let pad_desc = if engine_cfg.pad_paths.is_empty() {
            "none".to_owned()
        } else {
            engine_cfg
                .pad_paths
                .iter()
                .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
                .collect::<Vec<_>>()
                .join("+")
        };
        eprintln!(
            "ufaceid: loading detector={} embedder={} attn106={} pad=[{}] liveness={} strict_integrity={}",
            engine_cfg.detector_path.display(),
            engine_cfg.embedder_path.display(),
            engine_cfg
                .landmarks106_path
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("none"),
            pad_desc,
            cfg.liveness.as_str(),
            cfg.strict_integrity
        );
        let engine = FaceEngine::load(engine_cfg).map_err(|e| e.to_string())?;
        let vault = Vault::open(&cfg.vault_dir).map_err(|e| e.to_string())?;
        Ok(Self {
            engine,
            vault,
            camera_device: cfg.camera_device,
            quorum: cfg.quorum.max(2),
            scan_timeout: cfg.scan_timeout,
        })
    }

    pub fn model_tag(&self) -> &str {
        self.engine.model_tag()
    }

    pub fn has_escrow(&self, user: &str) -> bool {
        self.vault.has_escrow(user)
    }

    pub fn load_escrow_record(&self, user: &str) -> Result<Option<EscrowRecord>, String> {
        self.vault.load_escrow_record(user).map_err(|e| e.to_string())
    }

    pub fn save_escrow_with_ts(
        &mut self,
        user: &str,
        secret: &[u8],
        password_last_set_secs: i64,
    ) -> Result<(), String> {
        self.vault
            .save_escrow_with_ts(user, secret, password_last_set_secs)
            .map_err(|e| e.to_string())
    }

    pub fn verify_user(&mut self, user: &str) -> Verdict {
        let now = now_unix_secs();
        let mut lockout = match self.vault.load_lockout(user) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("ufaceid: lockout load error for {user}: {e}");
                return Verdict::Unavailable("vault_error".to_owned());
            }
        };
        if lockout.is_locked_at(now) {
            return Verdict::Deny("locked_out".to_owned());
        }

        let template = match self.vault.load(user) {
            Ok(Some(t)) => t,
            Ok(None) => return Verdict::Deny("not_enrolled".to_owned()),
            Err(e) => {
                eprintln!("ufaceid: vault load error for {user}: {e}");
                return Verdict::Unavailable("vault_error".to_owned());
            }
        };

        if template.model_tag != self.engine.model_tag() {
            eprintln!(
                "ufaceid: template for {user} was enrolled with '{}' but active model is '{}'; re-enroll required",
                template.model_tag,
                self.engine.model_tag()
            );
            return Verdict::Deny("model_mismatch".to_owned());
        }

        let start = Instant::now();
        let samples = match self.capture_samples(
            self.quorum,
            self.scan_timeout,
            Duration::from_millis(60),
            false,
            None,
        ) {
            Ok(s) => s,
            Err(reason) => return reason,
        };

        let result = self
            .engine
            .verify_quorum(&samples, |emb, pose| {
                template.match_similarity_pose(emb, pose as u8)
            });
        let elapsed_ms = start.elapsed().as_millis();

        match result {
            Ok(pooled_sim) => {
                let _ = self.vault.clear_lockout(user);
                eprintln!(
                    "ufaceid: user={user} MATCH pooled_sim={pooled_sim:.3} (>= {:.3}) frames={} elapsed={elapsed_ms}ms",
                    self.engine.match_threshold(),
                    samples.len()
                );
                Verdict::Allow
            }
            Err(reason) => {
                let locked_now = lockout.record_failure(MAX_CONSECUTIVE_FAILURES, now_unix_secs());
                if let Err(e) = self.vault.save_lockout(user, &lockout) {
                    eprintln!("ufaceid: failed saving persistent lockout for {user}: {e}");
                }
                if locked_now {
                    eprintln!(
                        "ufaceid: user={user} LOCKED OUT until unix={}",
                        lockout.locked_until_unix_secs
                    );
                } else {
                    eprintln!(
                        "ufaceid: user={user} DENY reason={reason} frames={} elapsed={elapsed_ms}ms",
                        samples.len()
                    );
                }
                Verdict::Deny(reason.to_owned())
            }
        }
    }

    /// Captures quality-, eyes-open-, PAD-, and cohesion-gated multi-pose embeddings at 1080p
    /// and saves (or merges via `add_appearance = true`) the AAD-encrypted pose-bucketed template.
    pub fn enroll_user(
        &mut self,
        user: &str,
        target_samples: usize,
        timeout: Duration,
        add_appearance: bool,
    ) -> Result<usize, String> {
        let needed = target_samples.max(4);
        let mut progress = |idx: usize, total: usize, sample: &FaceSample| {
            let ear_txt = sample
                .ear
                .map(|(l, r)| format!(" ear={:.2}/{:.2}", l, r))
                .unwrap_or_default();
            eprintln!(
                "  captured {idx}/{total} [{}] (det={:.2} sharp={:.0} norm={:.1}{}{}) ... gently vary angle (center/left/right/up/down)",
                sample.pose.as_str(),
                sample.face.score,
                sample.sharpness,
                sample.raw_norm,
                ear_txt,
                sample
                    .pad_score
                    .map(|p| format!(" pad={p:.2}"))
                    .unwrap_or_default()
            );
        };

        let samples = self
            .capture_samples(
                needed,
                timeout,
                Duration::from_millis(350),
                true,
                Some(&mut progress),
            )
            .map_err(|v| format!("enrollment failed: {v:?}"))?;

        let tagged: Vec<(Vec<f32>, u8)> = samples
            .into_iter()
            .map(|s| (s.embedding, s.pose as u8))
            .collect();
        let batch_tpl = UserTemplate::from_pose_samples(self.engine.model_tag(), tagged.clone())
            .map_err(|e| e.to_string())?;

        // Enforce intra-batch identity cohesion so a second face or misdetection cannot poison the template.
        for (idx, s) in batch_tpl.samples.iter().enumerate() {
            let c = cosine(s, &batch_tpl.centroid);
            if c < MIN_ENROLL_COHESION_COS {
                return Err(format!(
                    "enrollment rejected: inconsistent face sample #{idx} (cohesion={c:.2} < {MIN_ENROLL_COHESION_COS:.2}); ensure only one face is in view"
                ));
            }
        }

        let final_tpl = if add_appearance {
            match self.vault.load(user).map_err(|e| e.to_string())? {
                Some(mut existing) => {
                    if existing.model_tag != self.engine.model_tag() {
                        return Err(format!(
                            "cannot add appearance: existing template model '{}' != active '{}'; re-enroll cleanly",
                            existing.model_tag,
                            self.engine.model_tag()
                        ));
                    }
                    let cross_sim = cosine(&existing.centroid, &batch_tpl.centroid);
                    if cross_sim < 0.35 {
                        return Err(format!(
                            "cannot add appearance: new batch similarity to enrolled face too low ({cross_sim:.2} < 0.35)"
                        ));
                    }
                    existing
                        .merge_appearance(tagged)
                        .map_err(|e| e.to_string())?;
                    existing
                }
                None => batch_tpl,
            }
        } else {
            batch_tpl
        };

        let count = final_tpl.samples.len();
        self.vault.save(user, &final_tpl).map_err(|e| e.to_string())?;
        let _ = self.vault.clear_lockout(user);
        Ok(count)
    }

    fn capture_samples(
        &mut self,
        needed: usize,
        timeout: Duration,
        inter_sample_delay: Duration,
        enrollment_gates: bool,
        mut on_sample: Option<&mut dyn FnMut(usize, usize, &FaceSample)>,
    ) -> Result<Vec<FaceSample>, Verdict> {
        let t0 = Instant::now();
        let mut cam = match Camera::open(self.camera_device.as_deref()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("ufaceid: camera open failed: {e}");
                return Err(Verdict::Unavailable("camera_unavailable".to_owned()));
            }
        };

        if let Err(e) = cam.warmup(1, Duration::from_millis(3500)) {
            eprintln!("ufaceid: camera warmup failed: {e}");
            return Err(Verdict::Unavailable("camera_timeout".to_owned()));
        }
        let cam_ready_ms = t0.elapsed().as_millis();

        let deadline = Instant::now() + timeout;
        let mut collected = Vec::with_capacity(needed);
        let mut ml_ms: u128 = 0;

        while collected.len() < needed && Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let frame = match cam.grab_frame(remaining.min(Duration::from_millis(600))) {
                Ok(f) => f,
                Err(_) => continue,
            };

            let t_ml = Instant::now();
            match self.engine.process_frame(&frame.rgb, frame.width, frame.height) {
                Ok(Some(sample)) => {
                    ml_ms += t_ml.elapsed().as_millis();
                    if enrollment_gates {
                        if sample.face.score < MIN_ENROLL_DET_SCORE {
                            thread::sleep(Duration::from_millis(60));
                            continue;
                        }
                        if self.engine.liveness_mode() != LivenessMode::Off {
                            match sample.pad_score {
                                Some(p) if p.is_finite() && p >= DEFAULT_PAD_THRESHOLD => {}
                                _ => {
                                    eprintln!("  [enrollment] rejected frame failing dual-scale PAD check");
                                    thread::sleep(Duration::from_millis(120));
                                    continue;
                                }
                            }
                        }
                    }
                    collected.push(sample);
                    if let Some(cb) = on_sample.as_deref_mut() {
                        cb(collected.len(), needed, collected.last().unwrap());
                    }
                    if collected.len() < needed {
                        thread::sleep(inter_sample_delay);
                    }
                }
                Ok(None) => {
                    ml_ms += t_ml.elapsed().as_millis();
                    thread::sleep(Duration::from_millis(40));
                }
                Err(e) => {
                    eprintln!("ufaceid: inference error: {e}");
                    return Err(Verdict::Unavailable("ml_error".to_owned()));
                }
            }
        }

        drop(cam);
        eprintln!(
            "ufaceid: timing cam_ready={cam_ready_ms}ms ml_total={ml_ms}ms frames={}",
            collected.len()
        );

        if collected.len() < needed {
            return Err(Verdict::Deny("no_face".to_owned()));
        }
        Ok(collected)
    }
}

/// Zero-camera, zero-ONNX, zero-`/tmp`-socket vault adjudicator used by the non-root
/// `_ufaceid` macOS LaunchDaemon (`--mode vault`).
pub struct VaultAdjudicator {
    vault: Vault,
    min_liveness: LivenessMode,
    threshold_override: Option<f32>,
    quorum: usize,
}

impl VaultAdjudicator {
    pub fn open(
        vault_dir: PathBuf,
        min_liveness: LivenessMode,
        threshold_override: Option<f32>,
        quorum: usize,
    ) -> Result<Self, String> {
        let vault = Vault::open(&vault_dir).map_err(|e| e.to_string())?;
        Ok(Self {
            vault,
            min_liveness,
            threshold_override,
            quorum: quorum.max(2),
        })
    }

    pub fn load_escrow_record(&self, user: &str) -> Result<Option<EscrowRecord>, String> {
        self.vault.load_escrow_record(user).map_err(|e| e.to_string())
    }

    pub fn save_escrow_with_ts(
        &mut self,
        user: &str,
        secret: &[u8],
        password_last_set_secs: i64,
    ) -> Result<(), String> {
        self.vault
            .save_escrow_with_ts(user, secret, password_last_set_secs)
            .map_err(|e| e.to_string())
    }

    pub fn adjudicate_submitted(
        &mut self,
        user: &str,
        model_tag: &str,
        samples: &[SensorSample],
    ) -> Verdict {
        let now = now_unix_secs();
        let mut lockout = match self.vault.load_lockout(user) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("ufaceidd: lockout load error for {user}: {e}");
                return Verdict::Unavailable("vault_error".to_owned());
            }
        };
        if lockout.is_locked_at(now) {
            return Verdict::Deny("locked_out".to_owned());
        }

        if samples.len() < self.quorum {
            return Verdict::Deny("insufficient_frames".to_owned());
        }

        let template = match self.vault.load(user) {
            Ok(Some(t)) => t,
            Ok(None) => return Verdict::Deny("not_enrolled".to_owned()),
            Err(e) => {
                eprintln!("ufaceidd: vault load error for {user}: {e}");
                return Verdict::Unavailable("vault_error".to_owned());
            }
        };

        if template.model_tag != model_tag {
            eprintln!(
                "ufaceidd: template model '{}' != submitted model '{}'; re-enroll required",
                template.model_tag, model_tag
            );
            return Verdict::Deny("model_mismatch".to_owned());
        }

        let live_frames: Vec<LivenessFrame<'_>> = samples
            .iter()
            .map(|s| LivenessFrame {
                embedding: &s.embedding,
                landmarks: s.landmarks,
                pad_score: s.pad_score,
            })
            .collect();

        if let LivenessCheck::Failed(reason) =
            evaluate_liveness(self.min_liveness, &live_frames, DEFAULT_PAD_THRESHOLD)
        {
            return self.record_failure(user, &mut lockout, reason, samples.len());
        }

        let threshold = self
            .threshold_override
            .unwrap_or_else(|| default_threshold_for_model_tag(model_tag));
        let per_frame_floor = (threshold - 0.06).max(0.25);

        // Enforce strict per-frame floor using pose-constrained similarity.
        for s in samples {
            let Some(sim) = template.match_similarity_pose(&s.embedding, s.pose_bucket) else {
                return Verdict::Deny("model_mismatch".to_owned());
            };
            if sim < per_frame_floor {
                return self.record_failure(user, &mut lockout, "no_match", samples.len());
            }
        }

        // Quality-weighted quorum embedding pooling (IJB-C SOTA template pooling).
        let Some(pooled) = pool_weighted_embeddings(
            samples
                .iter()
                .map(|s| (s.embedding.as_slice(), s.quality)),
        ) else {
            return Verdict::Deny("invalid_embedding".to_owned());
        };
        let dominant_pose = samples[samples.len() / 2].pose_bucket;
        let Some(pooled_sim) = template.match_similarity_pose(&pooled, dominant_pose) else {
            return Verdict::Deny("model_mismatch".to_owned());
        };

        if pooled_sim >= threshold {
            let _ = self.vault.clear_lockout(user);
            eprintln!(
                "ufaceidd: user={user} MATCH model={model_tag} pooled_sim={pooled_sim:.3} (>= {threshold:.3}) frames={}",
                samples.len()
            );
            Verdict::Allow
        } else {
            self.record_failure(user, &mut lockout, "no_match", samples.len())
        }
    }

    fn record_failure(
        &mut self,
        user: &str,
        lockout: &mut ufaceid_vault::LockoutRecord,
        reason: &str,
        frames: usize,
    ) -> Verdict {
        let locked_now = lockout.record_failure(MAX_CONSECUTIVE_FAILURES, now_unix_secs());
        if let Err(e) = self.vault.save_lockout(user, lockout) {
            eprintln!("ufaceidd: failed persisting lockout for {user}: {e}");
        }
        if locked_now {
            eprintln!(
                "ufaceidd: user={user} LOCKED OUT until unix={}",
                lockout.locked_until_unix_secs
            );
        } else {
            eprintln!("ufaceidd: user={user} DENY reason={reason} frames={frames}");
        }
        Verdict::Deny(reason.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_with(emb: Vec<f32>, shift: f32, pad: Option<f32>, pose: u8) -> SensorSample {
        SensorSample {
            landmarks: [
                [100.0 + shift, 100.0],
                [180.0 + shift, 100.0],
                [140.0 + shift, 130.0],
                [115.0 + shift, 160.0],
                [165.0 + shift, 160.0],
            ],
            pad_score: pad,
            quality: 1.5,
            pose_bucket: pose,
            embedding: emb,
        }
    }

    #[test]
    fn fail_closed_password_drift_checks() {
        assert_eq!(check_password_drift_fail_closed(1000, 1000), Ok(()));
        assert_eq!(
            check_password_drift_fail_closed(1000, 2000),
            Err("password_changed")
        );
        assert_eq!(
            check_password_drift_fail_closed(1000, 0),
            Err("od_timestamp_unavailable")
        );
        assert_eq!(
            check_password_drift_fail_closed(0, 1000),
            Err("escrow_missing_timestamp")
        );
    }

    #[test]
    fn vault_adjudicator_enforces_pose_pooling_pad_lockout_and_escrow_isolation() {
        let dir = std::env::temp_dir().join(format!(
            "ufaceidd-adj-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let vault = Vault::open(&dir).unwrap();
        let tpl = UserTemplate::from_pose_samples(
            "glintr100-512",
            vec![
                (vec![1.0, 0.0, 0.0, 0.0], 0),
                (vec![0.99, 0.14, 0.0, 0.0], 1),
            ],
        )
        .unwrap();
        vault.save("alice", &tpl).unwrap();

        let mut adj = VaultAdjudicator::open(dir.clone(), LivenessMode::Passive, None, 3).unwrap();

        let no_pad = vec![
            sample_with(vec![1.0, 0.0, 0.0, 0.0], 0.0, None, 0),
            sample_with(vec![0.99, 0.14, 0.0, 0.0], 2.0, None, 1),
            sample_with(vec![1.0, 0.0, 0.0, 0.0], 4.0, None, 0),
        ];
        assert_eq!(
            adj.adjudicate_submitted("alice", "glintr100-512", &no_pad),
            Verdict::Deny("pad_model_missing".into())
        );

        let good = vec![
            sample_with(vec![1.0, 0.0, 0.0, 0.0], 0.0, Some(0.92), 0),
            sample_with(vec![0.99, 0.14, 0.0, 0.0], 2.0, Some(0.89), 1),
            sample_with(vec![1.0, 0.0, 0.0, 0.0], 4.0, Some(0.91), 0),
        ];
        assert_eq!(
            adj.adjudicate_submitted("alice", "glintr100-512", &good),
            Verdict::Allow
        );

        let bad = vec![
            sample_with(vec![0.0, 0.0, 1.0, 0.0], 0.0, Some(0.90), 0),
            sample_with(vec![0.0, 0.1, 0.99, 0.0], 2.0, Some(0.90), 0),
            sample_with(vec![0.0, 0.0, 1.0, 0.0], 4.0, Some(0.90), 0),
        ];
        for _ in 0..5 {
            assert_eq!(
                adj.adjudicate_submitted("alice", "glintr100-512", &bad),
                Verdict::Deny("no_match".into())
            );
        }
        adj.save_escrow_with_ts("alice", b"NewPass!", 1_700_000_000)
            .unwrap();
        assert_eq!(
            adj.adjudicate_submitted("alice", "glintr100-512", &good),
            Verdict::Deny("locked_out".into())
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
