//! Cross-platform ONNX face recognition embedder (`112x112` aligned RGB crop -> 512-d / 128-d
//! L2-normalized vector + pre-normalization neural quality norm `||z||_2`) with batched
//! Horizontal-Flip Test-Time Augmentation (`Flip-TTA`).
//!
//! Supports:
//!   - **GlintR100** (`glintr100.onnx`, InsightFace `antelopev2`, Glint360K 17M imgs): RGB `(x - 127.5) / 127.5`, 512-d
//!   - **ArcFace** (`w600k_r50.onnx`, `w600k_mbf.onnx`): RGB `(x - 127.5) / 127.5`, 512-d
//!   - **AuraFace** (`auraface*.onnx`, Apache-2.0): RGB `(x - 127.5) / 127.5`, 512-d
//!   - **AdaFace** (`adaface_ir101_*.onnx`, `adaface_ir50_*.onnx`): BGR `(x / 255.0 - 0.5) / 0.5`, 512-d
//!   - **SFace** (`face_recognition_sface_2021dec.onnx`, Apache-2.0): BGR `[0, 255]`, 128-d

use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;

use crate::align::horizontal_flip_rgb;
use crate::{MlError, build_session, l2_normalize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedderNorm {
    GlintR100Rgb,
    ArcFaceRgb,
    AuraFaceRgb,
    AdaFaceBgr,
    SFaceBgr255,
}

impl EmbedderNorm {
    pub fn infer_from_path(path: &Path) -> Self {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name.contains("sface") {
            Self::SFaceBgr255
        } else if name.contains("adaface") {
            Self::AdaFaceBgr
        } else if name.contains("glintr100") {
            Self::GlintR100Rgb
        } else if name.contains("auraface") {
            Self::AuraFaceRgb
        } else {
            Self::ArcFaceRgb
        }
    }

    /// Calibrated 1:1 unlock cosine thresholds for 3-frame quality-weighted Flip-TTA quorum.
    pub fn default_match_threshold(self) -> f32 {
        match self {
            Self::SFaceBgr255 => 0.45,
            Self::GlintR100Rgb | Self::ArcFaceRgb | Self::AuraFaceRgb | Self::AdaFaceBgr => 0.44,
        }
    }

    fn tag_prefix(self) -> &'static str {
        match self {
            Self::GlintR100Rgb => "glintr100",
            Self::ArcFaceRgb => "arcface",
            Self::AuraFaceRgb => "auraface",
            Self::AdaFaceBgr => "adaface",
            Self::SFaceBgr255 => "sface",
        }
    }
}

pub struct FaceEmbedder {
    session: Session,
    norm: EmbedderNorm,
    dim: usize,
    model_tag: String,
    supports_batch2: bool,
}

impl FaceEmbedder {
    pub fn load(model_path: &Path, norm: Option<EmbedderNorm>) -> Result<Self, MlError> {
        let session = build_session(model_path)?;
        let norm = norm.unwrap_or_else(|| EmbedderNorm::infer_from_path(model_path));
        let dim = session
            .outputs()
            .first()
            .and_then(|o| o.dtype().tensor_shape())
            .and_then(|s| s.last().copied())
            .filter(|&d| d > 0)
            .map(|d| d as usize)
            .unwrap_or(512);
        // On macOS CoreML EP (Apple Silicon ANE), static batch=1 avoids expensive dynamic-shape
        // recompilations (2 x static batch=1 is ~100x faster than dynamic batch=2!).
        // On CPU EP (Intel x86_64 macOS & Linux), batched batch=2 Flip-TTA improves BLAS cache reuse.
        #[cfg(target_os = "macos")]
        let allow_dynamic_batch2 = !crate::macos_use_coreml();
        #[cfg(not(target_os = "macos"))]
        let allow_dynamic_batch2 = true;

        let batch_is_dynamic = allow_dynamic_batch2
            && session
                .inputs()
                .first()
                .and_then(|i| i.dtype().tensor_shape())
                .and_then(|s| s.first().copied())
                .is_some_and(|b| b <= 0 || b == 2);
        let model_tag = format!("{}-{dim}", norm.tag_prefix());

        Ok(Self {
            session,
            norm,
            dim,
            model_tag,
            supports_batch2: batch_is_dynamic,
        })
    }

    pub fn model_tag(&self) -> &str {
        &self.model_tag
    }

    pub fn default_threshold(&self) -> f32 {
        self.norm.default_match_threshold()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Computes an L2-normalized Flip-TTA embedding from an aligned `112x112` RGB888 crop.
    pub fn embed_aligned_112(&mut self, aligned_rgb_112: &[u8]) -> Result<Vec<f32>, MlError> {
        let (vec, _) = self.embed_aligned_112_with_quality(aligned_rgb_112)?;
        Ok(vec)
    }

    /// Computes `(unit_embedding, raw_feature_norm)` using Horizontal-Flip Test-Time
    /// Augmentation (`embed(crop) + embed(hflip(crop))`), reducing EER by ~10-20% under
    /// asymmetric lighting and glasses while returning the pre-normalization `||z||_2`
    /// neural image-quality proxy.
    pub fn embed_aligned_112_with_quality(
        &mut self,
        aligned_rgb_112: &[u8],
    ) -> Result<(Vec<f32>, f32), MlError> {
        const HW: usize = 112 * 112;
        if aligned_rgb_112.len() != HW * 3 {
            return Err(MlError::Runtime("expected 112x112 RGB888 crop".into()));
        }

        let flipped = horizontal_flip_rgb(aligned_rgb_112, 112, 112);

        if self.supports_batch2 {
            let mut batch = vec![0.0f32; 2 * 3 * HW];
            fill_nchw(self.norm, aligned_rgb_112, &mut batch[..3 * HW]);
            fill_nchw(self.norm, &flipped, &mut batch[3 * HW..]);

            if let Ok(input) = Tensor::from_array(([2usize, 3, 112, 112], batch)) {
                if let Ok(outputs) = self.session.run(ort::inputs![input]) {
                    if let Ok((_, slice)) = outputs[0].try_extract_tensor::<f32>() {
                        if slice.len() == self.dim * 2 {
                            return Ok(fuse_tta_pair(&slice[..self.dim], &slice[self.dim..]));
                        }
                    }
                }
            }
            // Fall back cleanly if the model or EP prefers static batch=1.
            self.supports_batch2 = false;
        }

        let z0 = self.run_single(aligned_rgb_112)?;
        let z1 = self.run_single(&flipped)?;
        Ok(fuse_tta_pair(&z0, &z1))
    }

    fn run_single(&mut self, aligned_rgb_112: &[u8]) -> Result<Vec<f32>, MlError> {
        const HW: usize = 112 * 112;
        let mut nchw = vec![0.0f32; 3 * HW];
        fill_nchw(self.norm, aligned_rgb_112, &mut nchw);
        let input = Tensor::from_array(([1usize, 3, 112, 112], nchw))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let outputs = self
            .session
            .run(ort::inputs![input])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (_, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        if slice.is_empty() {
            return Err(MlError::Runtime("empty embedding output".into()));
        }
        Ok(slice.to_vec())
    }
}

fn fill_nchw(norm: EmbedderNorm, rgb: &[u8], out: &mut [f32]) {
    const HW: usize = 112 * 112;
    match norm {
        EmbedderNorm::GlintR100Rgb | EmbedderNorm::ArcFaceRgb | EmbedderNorm::AuraFaceRgb => {
            for i in 0..HW {
                out[i] = (rgb[i * 3] as f32 - 127.5) / 127.5;
                out[HW + i] = (rgb[i * 3 + 1] as f32 - 127.5) / 127.5;
                out[2 * HW + i] = (rgb[i * 3 + 2] as f32 - 127.5) / 127.5;
            }
        }
        EmbedderNorm::AdaFaceBgr => {
            for i in 0..HW {
                out[i] = (rgb[i * 3 + 2] as f32 / 255.0 - 0.5) / 0.5;
                out[HW + i] = (rgb[i * 3 + 1] as f32 / 255.0 - 0.5) / 0.5;
                out[2 * HW + i] = (rgb[i * 3] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
        EmbedderNorm::SFaceBgr255 => {
            for i in 0..HW {
                out[i] = rgb[i * 3 + 2] as f32;
                out[HW + i] = rgb[i * 3 + 1] as f32;
                out[2 * HW + i] = rgb[i * 3] as f32;
            }
        }
    }
}

fn vec_norm(v: &[f32]) -> f32 {
    v.iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt() as f32
}

fn fuse_tta_pair(z0: &[f32], z1: &[f32]) -> (Vec<f32>, f32) {
    let raw_norm = 0.5 * (vec_norm(z0) + vec_norm(z1));
    let u0 = l2_normalize(z0);
    let u1 = l2_normalize(z1);
    let summed: Vec<f32> = u0.iter().zip(u1.iter()).map(|(&a, &b)| a + b).collect();
    (l2_normalize(&summed), raw_norm)
}
