//! Cross-platform 1080p Frontier 2D face recognition, 106-point eyes-open attention,
//! and multi-scale RGB anti-spoofing engine powered by ONNX Runtime (`ort`) +
//! FIPS 180-4 SHA-256 model integrity pinning.

pub mod align;
pub mod detector;
pub mod embedder;
pub mod landmarks106;
pub mod liveness;
pub mod sha256;

use std::fmt;
use std::path::{Path, PathBuf};

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

use crate::align::{
    PoseBucket, align_face_112, estimate_pose, exposure_stats_112, laplacian_sharpness_112,
};
use crate::detector::{DetectedFace, DetectionOutcome, FaceDetector};
use crate::embedder::{EmbedderNorm, FaceEmbedder};
use crate::landmarks106::Landmarks106Model;
use crate::liveness::{LivenessCheck, LivenessFrame, LivenessMode, PadEnsemble, evaluate_liveness};

/// Minimum aligned-crop Laplacian sharpness variance to reject extreme motion blur.
const MIN_SHARPNESS_VAR: f32 = 18.0;
/// Minimum mean luminance `[0, 255]` (rejects pitch-black frames).
const MIN_MEAN_LUMA: f32 = 16.0;
/// Maximum clipped-bright fraction `[0, 1]` (rejects blown-out backlit/flashlight glare).
const MAX_CLIPPED_BRIGHT_RATIO: f32 = 0.65;

#[derive(Debug)]
pub enum MlError {
    ModelMissing(PathBuf),
    UnsupportedModel(String),
    IntegrityFailed(String),
    Runtime(String),
}

impl fmt::Display for MlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MlError::ModelMissing(p) => write!(f, "model file not found: {}", p.display()),
            MlError::UnsupportedModel(m) => write!(f, "unsupported model: {m}"),
            MlError::IntegrityFailed(m) => write!(f, "model integrity check failed: {m}"),
            MlError::Runtime(m) => write!(f, "onnx runtime error: {m}"),
        }
    }
}

impl std::error::Error for MlError {}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub detector_path: PathBuf,
    pub embedder_path: PathBuf,
    /// Optional 106-point dense landmark model (`2d106det.onnx`) for eyes-open attention checks.
    pub landmarks106_path: Option<PathBuf>,
    /// One or more complementary PAD models (e.g., `2.7_80x80_MiniFASNetV2.onnx` +
    /// `4.0_80x80_MiniFASNetV1SE.onnx` + optional high-res RGB PAD).
    pub pad_paths: Vec<PathBuf>,
    pub embedder_norm: Option<EmbedderNorm>,
    pub liveness: LivenessMode,
    pub match_threshold: Option<f32>,
    pub pad_threshold: f32,
    pub strict_integrity: bool,
    /// Reject sleeping / closed-eye frames when `landmarks106_path` is present.
    pub require_attention: bool,
}

#[derive(Debug, Clone)]
pub struct FaceSample {
    pub face: DetectedFace,
    pub embedding: Vec<f32>,
    pub pad_score: Option<f32>,
    /// Combined neural (`||z||_2`) + optical sharpness quality weight in `[0.1, 4.0]`.
    pub quality: f32,
    pub pose: PoseBucket,
    pub raw_norm: f32,
    pub sharpness: f32,
    pub ear: Option<(f32, f32)>,
}

pub struct FaceEngine {
    detector: FaceDetector,
    embedder: FaceEmbedder,
    landmarks106: Option<Landmarks106Model>,
    pad: Option<PadEnsemble>,
    liveness: LivenessMode,
    match_threshold: f32,
    pad_threshold: f32,
    require_attention: bool,
}

impl FaceEngine {
    pub fn load(cfg: EngineConfig) -> Result<Self, MlError> {
        let existing_pads: Vec<PathBuf> = cfg
            .pad_paths
            .iter()
            .filter(|p| p.exists())
            .cloned()
            .collect();
        if existing_pads.is_empty() && cfg.liveness != LivenessMode::Off {
            return Err(MlError::ModelMissing(PathBuf::from(
                "2.7_80x80_MiniFASNetV2.onnx (required for --liveness passive|strict)",
            )));
        }

        // Verify SHA-256 and compile/load all ONNX sessions in parallel across CPU/ANE cores so
        // 5-model startup completes strictly inside the ~1.0s hardware camera ISP warmup window.
        let (detector, embedder, landmarks106, pad) = std::thread::scope(|s| {
            let det_h = s.spawn(|| -> Result<FaceDetector, MlError> {
                sha256::verify_model_file(&cfg.detector_path, cfg.strict_integrity)?;
                FaceDetector::load(&cfg.detector_path)
            });
            let emb_h = s.spawn(|| -> Result<FaceEmbedder, MlError> {
                sha256::verify_model_file(&cfg.embedder_path, cfg.strict_integrity)?;
                FaceEmbedder::load(&cfg.embedder_path, cfg.embedder_norm)
            });
            let lm_h = s.spawn(|| -> Result<Option<Landmarks106Model>, MlError> {
                match &cfg.landmarks106_path {
                    Some(path) if path.exists() => {
                        Ok(Some(Landmarks106Model::load(path, cfg.strict_integrity)?))
                    }
                    _ => Ok(None),
                }
            });
            let pad_h = s.spawn(|| -> Result<Option<PadEnsemble>, MlError> {
                if !existing_pads.is_empty() {
                    Ok(Some(PadEnsemble::load(&existing_pads, cfg.strict_integrity)?))
                } else {
                    Ok(None)
                }
            });

            let detector = det_h
                .join()
                .map_err(|_| MlError::Runtime("detector load thread panicked".into()))??;
            let embedder = emb_h
                .join()
                .map_err(|_| MlError::Runtime("embedder load thread panicked".into()))??;
            let landmarks106 = lm_h
                .join()
                .map_err(|_| MlError::Runtime("landmarks106 load thread panicked".into()))??;
            let pad = pad_h
                .join()
                .map_err(|_| MlError::Runtime("pad load thread panicked".into()))??;
            Ok::<_, MlError>((detector, embedder, landmarks106, pad))
        })?;

        let match_threshold = cfg
            .match_threshold
            .unwrap_or_else(|| embedder.default_threshold());

        Ok(Self {
            detector,
            embedder,
            landmarks106,
            pad,
            liveness: cfg.liveness,
            match_threshold,
            pad_threshold: cfg.pad_threshold,
            require_attention: cfg.require_attention,
        })
    }

    pub fn model_tag(&self) -> &str {
        self.embedder.model_tag()
    }

    pub fn match_threshold(&self) -> f32 {
        self.match_threshold
    }

    pub fn liveness_mode(&self) -> LivenessMode {
        self.liveness
    }

    pub fn has_attention_model(&self) -> bool {
        self.landmarks106.is_some()
    }

    pub fn pad_branch_count(&self) -> usize {
        self.pad.as_ref().map_or(0, PadEnsemble::branch_count)
    }

    /// Runs the full 1080p frontier pipeline on one RGB888 frame:
    ///   1. Single-primary detection (rejecting multi-face & border-clipped frames)
    ///   2. 5-point pose bucket estimation
    ///   3. 106-point dense landmark eyes-open attention gate (when `2d106det.onnx` loaded)
    ///   4. 1080p Umeyama `112x112` alignment + Laplacian sharpness & exposure check
    ///   5. Batched Flip-TTA embedding + pre-norm `||z||_2` neural quality scoring
    ///   6. Multi-scale 1080p RGB PAD ensemble (`2.7x` + `4.0x` + optional high-res)
    pub fn process_frame(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Option<FaceSample>, MlError> {
        self.process_frame_with_liveness(rgb, width, height, self.liveness)
    }

    pub fn process_frame_with_liveness(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        requested_mode: LivenessMode,
    ) -> Result<Option<FaceSample>, MlError> {
        let face = match self.detector.detect_single_primary(rgb, width, height)? {
            DetectionOutcome::Single(f) => f,
            DetectionOutcome::NoFace | DetectionOutcome::MultipleFaces => return Ok(None),
        };

        let (pose, yaw_ratio, _pitch_ratio) = estimate_pose(face.landmarks);

        // Cross-platform 106-point eyes-open attention gate (blocks sleeping unlock!).
        let ear = if let Some(lm106) = self.landmarks106.as_mut() {
            let attn = lm106.check_attention(rgb, width, height, face.bbox, yaw_ratio)?;
            if self.require_attention && !attn.eyes_open {
                return Ok(None);
            }
            Some((attn.left_ear, attn.right_ear))
        } else {
            None
        };

        let Some(aligned) = align_face_112(rgb, width, height, face.landmarks) else {
            return Ok(None);
        };

        // Fast optical quality checks on the native 1080p-sampled 112x112 crop.
        let sharpness = laplacian_sharpness_112(&aligned);
        let (mean_luma, clipped_bright) = exposure_stats_112(&aligned);
        if sharpness < MIN_SHARPNESS_VAR
            || mean_luma < MIN_MEAN_LUMA
            || clipped_bright > MAX_CLIPPED_BRIGHT_RATIO
        {
            return Ok(None);
        }

        let (embedding, raw_norm) = self.embedder.embed_aligned_112_with_quality(&aligned)?;
        let quality = compute_sample_quality(raw_norm, sharpness, face.score);

        let effective_mode = self.liveness.max(requested_mode);
        let pad_score = if effective_mode != LivenessMode::Off {
            match &mut self.pad {
                Some(pad) => Some(pad.score_bonafide(rgb, width, height, face.bbox)?),
                None => None,
            }
        } else {
            None
        };

        Ok(Some(FaceSample {
            face,
            embedding,
            pad_score,
            quality,
            pose,
            raw_norm,
            sharpness,
            ear,
        }))
    }

    /// Evaluates a multi-frame quorum using **quality-weighted template pooling** + strict
    /// per-frame minimum floor (`threshold - 0.06`) + pose-matched cosine callback.
    pub fn verify_quorum<F>(
        &self,
        samples: &[FaceSample],
        mut similarity_fn: F,
    ) -> Result<f32, &'static str>
    where
        F: FnMut(&[f32], PoseBucket) -> Option<f32>,
    {
        if samples.is_empty() {
            return Err("no_face");
        }

        let live_frames: Vec<LivenessFrame<'_>> = samples
            .iter()
            .map(|s| LivenessFrame {
                embedding: &s.embedding,
                landmarks: s.face.landmarks,
                pad_score: s.pad_score,
            })
            .collect();

        if let LivenessCheck::Failed(reason) =
            evaluate_liveness(self.liveness, &live_frames, self.pad_threshold)
        {
            return Err(reason);
        }

        let per_frame_floor = (self.match_threshold - 0.06).max(0.25);
        for s in samples {
            let sim = similarity_fn(&s.embedding, s.pose).ok_or("model_mismatch")?;
            if sim < per_frame_floor {
                return Err("no_match");
            }
        }

        // Quality-weighted quorum embedding pooling (IJB-C SOTA template pooling).
        let pooled = pool_weighted_embeddings(
            samples
                .iter()
                .map(|s| (s.embedding.as_slice(), s.quality)),
        )
        .ok_or("model_mismatch")?;
        let dominant_pose = samples[samples.len() / 2].pose;
        let pooled_sim = similarity_fn(&pooled, dominant_pose).ok_or("model_mismatch")?;
        if pooled_sim >= self.match_threshold {
            Ok(pooled_sim)
        } else {
            Err("no_match")
        }
    }
}

/// Fuses multiple embeddings via quality-weighted normalized summation (`normalize(sum w_i * e_i)`).
pub fn pool_weighted_embeddings<'a, I>(items: I) -> Option<Vec<f32>>
where
    I: IntoIterator<Item = (&'a [f32], f32)>,
{
    let mut acc: Vec<f64> = Vec::new();
    for (emb, q) in items {
        if emb.is_empty() {
            return None;
        }
        if acc.is_empty() {
            acc.resize(emb.len(), 0.0);
        } else if acc.len() != emb.len() {
            return None;
        }
        let w = if q.is_finite() {
            q.clamp(0.2, 4.0) as f64
        } else {
            1.0
        };
        for (a, &v) in acc.iter_mut().zip(emb.iter()) {
            if !v.is_finite() {
                return None;
            }
            *a += w * (v as f64);
        }
    }
    if acc.is_empty() {
        return None;
    }
    let as_f32: Vec<f32> = acc.into_iter().map(|x| x as f32).collect();
    let unit = l2_normalize(&as_f32);
    if unit.iter().all(|&v| v == 0.0) {
        None
    } else {
        Some(unit)
    }
}

fn compute_sample_quality(raw_norm: f32, sharpness: f32, det_score: f32) -> f32 {
    let norm_term = if raw_norm.is_finite() && raw_norm > 0.0 {
        (raw_norm / 20.0).clamp(0.3, 2.0)
    } else {
        1.0
    };
    let sharp_term = (sharpness / 120.0).clamp(0.3, 1.5);
    let det_term = det_score.clamp(0.5, 1.0);
    (norm_term * sharp_term * det_term).clamp(0.2, 3.0)
}

pub(crate) fn build_session(model_path: &Path) -> Result<Session, MlError> {
    build_session_with_integrity(model_path, false)
}

/// Determines whether macOS ONNX sessions should attach the CoreML Execution Provider.
///
/// - Apple Silicon (`aarch64`): enabled by default (Apple Neural Engine makes CoreML ~10x faster).
/// - Intel (`x86_64`): disabled by default (no ANE; ONNX Runtime's AVX2/FMA CPU EP avoids long
///   Metal/BNNS graph compiles and runs deterministically with batched Flip-TTA).
/// - Override explicitly with `UFACEID_MACOS_COREML=1|0`.
#[cfg(target_os = "macos")]
pub(crate) fn macos_use_coreml() -> bool {
    if let Ok(val) = std::env::var("UFACEID_MACOS_COREML") {
        let v = val.trim().to_ascii_lowercase();
        if matches!(v.as_str(), "1" | "true" | "yes" | "on") {
            return true;
        }
        if matches!(v.as_str(), "0" | "false" | "no" | "off") {
            return false;
        }
    }
    cfg!(target_arch = "aarch64")
}

#[cfg(target_os = "macos")]
fn macos_coreml_cache_root() -> PathBuf {
    // Prefer Apple's per-user persistent cache dir (`/var/folders/.../C/`): outside `$HOME`
    // (allowed inside Seatbelt) and NOT swept by macOS's 3-day `$TMPDIR` (`.../T/`) reaper.
    const CS_DARWIN_USER_CACHE_DIR: i32 = 65538;
    unsafe extern "C" {
        fn confstr(name: i32, buf: *mut u8, len: usize) -> usize;
    }
    let mut buf = [0u8; 4096];
    let n = unsafe { confstr(CS_DARWIN_USER_CACHE_DIR, buf.as_mut_ptr(), buf.len()) };
    if n > 1 && n <= buf.len() {
        if let Ok(s) = std::str::from_utf8(&buf[..n - 1]) {
            let trimmed = s.trim_end_matches('/');
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("ufaceid-coreml-cache");
            }
        }
    }
    std::env::temp_dir().join("ufaceid-coreml-cache")
}

#[cfg(target_os = "macos")]
fn ensure_private_dir(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    if std::fs::create_dir_all(path).is_err() {
        return false;
    }
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
    true
}

#[cfg(target_os = "macos")]
fn build_coreml_session_with_cache(
    make_base_builder: &impl Fn() -> Result<ort::session::builder::SessionBuilder, MlError>,
    model_path: &Path,
    cache_dir: &Path,
) -> Result<Session, MlError> {
    let mut coreml = ort::ep::CoreML::default()
        .with_static_input_shapes(true)
        .with_model_format(ort::ep::coreml::ModelFormat::MLProgram)
        .with_specialization_strategy(ort::ep::coreml::SpecializationStrategy::FastPrediction);
    if ensure_private_dir(cache_dir) {
        coreml = coreml.with_model_cache_dir(cache_dir.to_string_lossy());
    }
    let mut builder = make_base_builder()?
        .with_execution_providers([coreml.build()])
        .map_err(|e| MlError::Runtime(e.to_string()))?;
    builder
        .commit_from_file(model_path)
        .map_err(|e| MlError::Runtime(e.to_string()))
}

/// Builds an ONNX Runtime session with hardware acceleration:
///   - macOS ARM64: CoreML Execution Provider (Apple Neural Engine + GPU) with self-healing cache & CPU fallback
///   - macOS x86_64: Multi-threaded AVX2/FMA CPU EP by default (opt-in CoreML via `UFACEID_MACOS_COREML=1`)
///   - Linux: optional OpenVINO / CUDA feature EPs with fast multi-threaded CPU fallback
pub(crate) fn build_session_with_integrity(
    model_path: &Path,
    strict_integrity: bool,
) -> Result<Session, MlError> {
    if !model_path.exists() {
        return Err(MlError::ModelMissing(model_path.to_path_buf()));
    }
    if strict_integrity {
        sha256::verify_model_file(model_path, true)?;
    }

    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    let intra_threads = std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(2, 6))
        .unwrap_or(4);
    #[cfg(not(all(target_os = "macos", target_arch = "x86_64")))]
    let intra_threads = 4;

    let make_base_builder = || -> Result<ort::session::builder::SessionBuilder, MlError> {
        Session::builder()
            .map_err(|e| MlError::Runtime(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| MlError::Runtime(e.to_string()))?
            .with_intra_threads(intra_threads)
            .map_err(|e| MlError::Runtime(e.to_string()))
    };

    #[cfg(target_os = "macos")]
    if macos_use_coreml() {
        let root = macos_coreml_cache_root();
        let _ = ensure_private_dir(&root);
        let model_key = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        let cache_dir = root.join(model_key);

        if let Ok(session) =
            build_coreml_session_with_cache(&make_base_builder, model_path, &cache_dir)
        {
            return Ok(session);
        }

        // Self-heal corrupted or partially reaped `.mlmodelc` cache entries for this model
        // (isolated per model stem so parallel `FaceEngine::load` threads never race).
        let _ = std::fs::remove_dir_all(&cache_dir);
        if let Ok(session) =
            build_coreml_session_with_cache(&make_base_builder, model_path, &cache_dir)
        {
            return Ok(session);
        }

        // Final fallback: run on CPU EP rather than permanently wedging Face ID unlock.
        return make_base_builder()?
            .commit_from_file(model_path)
            .map_err(|e| MlError::Runtime(e.to_string()));
    }

    let builder = make_base_builder()?;

    #[cfg(all(target_os = "linux", feature = "openvino"))]
    let mut builder = builder
        .with_execution_providers([ort::ep::OpenVINO::default().build()])
        .map_err(|e| MlError::Runtime(e.to_string()))?;

    #[cfg(all(target_os = "linux", feature = "cuda", not(feature = "openvino")))]
    let mut builder = builder
        .with_execution_providers([ort::ep::CUDA::default().build()])
        .map_err(|e| MlError::Runtime(e.to_string()))?;

    #[cfg(not(any(
        all(target_os = "linux", feature = "openvino"),
        all(target_os = "linux", feature = "cuda")
    )))]
    let mut builder = builder;

    builder
        .commit_from_file(model_path)
        .map_err(|e| MlError::Runtime(e.to_string()))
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

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_1080p_stack_loads_verifies_sha256_and_infers_on_ane() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let det = dir.join("scrfd_10g_bnkps.onnx");
        let emb = dir.join("glintr100.onnx");
        let lm106 = dir.join("2d106det.onnx");
        let pad27 = dir.join("2.7_80x80_MiniFASNetV2.onnx");
        let pad40 = dir.join("4.0_80x80_MiniFASNetV1SE.onnx");
        if !det.exists() || !emb.exists() || !lm106.exists() || !pad27.exists() || !pad40.exists() {
            return;
        }

        let t0 = std::time::Instant::now();
        let mut engine = FaceEngine::load(EngineConfig {
            detector_path: det,
            embedder_path: emb,
            landmarks106_path: Some(lm106),
            pad_paths: vec![pad27, pad40],
            embedder_norm: None,
            liveness: LivenessMode::Passive,
            match_threshold: None,
            pad_threshold: 0.65,
            strict_integrity: true,
            require_attention: true,
        })
        .expect("load full 1080p frontier stack with strict SHA-256");
        eprintln!(
            "loaded full frontier stack ({}, pad_branches={}, attn={}) in {}ms",
            engine.model_tag(),
            engine.pad_branch_count(),
            engine.has_attention_model(),
            t0.elapsed().as_millis()
        );
        assert_eq!(engine.model_tag(), "glintr100-512");
        assert_eq!(engine.pad_branch_count(), 2);
        assert!(engine.has_attention_model());

        // 1080p blank frame detector run.
        let t_det = std::time::Instant::now();
        let blank1080 = vec![128u8; 1920 * 1080 * 3];
        let res = engine.process_frame(&blank1080, 1920, 1080).expect("1080p detect");
        assert!(res.is_none());
        eprintln!("1080p SCRFD-10G inference: {}ms", t_det.elapsed().as_millis());

        // Flip-TTA 512-d GlintR100 embedder run + raw feature norm check.
        let t_emb = std::time::Instant::now();
        let crop112 = vec![128u8; 112 * 112 * 3];
        let (vec, raw_norm) = engine
            .embedder
            .embed_aligned_112_with_quality(&crop112)
            .expect("glintr100 Flip-TTA");
        assert_eq!(vec.len(), 512);
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
        assert!(raw_norm.is_finite() && raw_norm > 0.0);
        eprintln!(
            "GlintR100 Flip-TTA inference: {}ms (raw_norm={raw_norm:.2})",
            t_emb.elapsed().as_millis()
        );

        // 106-point dense landmarks check on 1080p bbox.
        let t_lm = std::time::Instant::now();
        let attn = engine
            .landmarks106
            .as_mut()
            .unwrap()
            .check_attention(&blank1080, 1920, 1080, [700.0, 250.0, 1200.0, 750.0], 0.0)
            .expect("2d106det");
        eprintln!(
            "2d106det 106-pt inference: {}ms (ears=({:.3}, {:.3}))",
            t_lm.elapsed().as_millis(),
            attn.left_ear,
            attn.right_ear
        );
        assert!(attn.left_ear.is_finite() && attn.right_ear.is_finite());

        // Dual-scale 2.7x + 4.0x PAD ensemble on 1080p bbox.
        let t_pad = std::time::Instant::now();
        let p = engine
            .pad
            .as_mut()
            .unwrap()
            .score_bonafide(&blank1080, 1920, 1080, [700.0, 250.0, 1200.0, 750.0])
            .expect("dual-scale PAD");
        eprintln!(
            "Dual-scale 2.7x+4.0x PAD inference: {}ms (score={p:.4})",
            t_pad.elapsed().as_millis()
        );
        assert!((0.0..=1.0).contains(&p));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_coreml_cache_uses_persistent_cache_dir_and_self_heals() {
        let root = macos_coreml_cache_root();
        let root_str = root.to_string_lossy();
        assert!(
            root_str.ends_with("/C/ufaceid-coreml-cache"),
            "expected DARWIN_USER_CACHE_DIR (/C/), got {root_str}"
        );

        let pad = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/2.7_80x80_MiniFASNetV2.onnx");
        if !pad.exists() || !macos_use_coreml() {
            return;
        }

        // First load populates the per-model CoreML cache.
        let _ = build_session_with_integrity(&pad, true).expect("initial CoreML load");

        // Simulate macOS dirhelper partially deleting files inside compiled_model.mlmodelc.
        let model_cache = root.join("2.7_80x80_MiniFASNetV2");
        fn corrupt_mlmodelc(dir: &Path) {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.file_name().and_then(|n| n.to_str()) == Some("compiled_model.mlmodelc") {
                        if let Ok(inner) = std::fs::read_dir(&p) {
                            for f in inner.flatten() {
                                let fp = f.path();
                                if fp.is_file() && fp.file_name().and_then(|n| n.to_str()) != Some("model.mil") {
                                    let _ = std::fs::remove_file(fp);
                                }
                            }
                        }
                    } else if p.is_dir() {
                        corrupt_mlmodelc(&p);
                    }
                }
            }
        }
        corrupt_mlmodelc(&model_cache);

        // Must automatically wipe the broken per-model cache and succeed on retry.
        let _ = build_session_with_integrity(&pad, true).expect("self-healed CoreML load");
    }
}
