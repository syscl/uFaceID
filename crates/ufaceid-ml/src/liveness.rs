//! Multi-scale 1080p RGB Presentation-Attack Detection (PAD) & liveness verification.
//!
//! Combines complementary spatial scales from the native 1080p RGB frame:
//!   - **Tight surface branch (`2.7x`, `MiniFASNetV2`)**: facial skin & micro-texture cues
//!   - **Wide bezel/context branch (`4.0x`, `MiniFASNetV1SE`)**: phone/tablet borders,
//!     hands holding a display, and screen-vs-room lighting discontinuity
//!   - **Optional high-resolution RGB PAD (`pad_highres.onnx`)**: pluggable `224x224` /
//!     `256x256` / `384x384` cross-domain RGB PAD model when present
//!
//! Uses exact Silent-Face aspect-preserving crop geometry (`crop_silent_face_rgb`) and
//! fail-closed per-branch + per-frame outlier floors.

use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;

use crate::align::crop_silent_face_rgb;
use crate::{MlError, build_session_with_integrity, cosine, l2_normalize};

/// Minimum bonafide probability any single PAD branch or quorum frame must clear in Passive/Strict mode.
const MIN_SINGLE_FRAME_PAD: f32 = 0.25;
/// Scale-invariant minimum motion ratio (`max_motion_px / interocular_px`) in Strict mode.
const MIN_STRICT_MOTION_IOD_RATIO: f32 = 0.015;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LivenessMode {
    Off = 0,
    Passive = 1,
    Strict = 2,
}

impl LivenessMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "passive" => Some(Self::Passive),
            "strict" => Some(Self::Strict),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Passive => "passive",
            Self::Strict => "strict",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum PadColorNorm {
    /// Silent-Face MiniFASNet: BGR in raw `[0, 255]`, 3-class softmax (class 1 = bonafide).
    SilentFaceBgr255,
    /// ImageNet-normalized RGB `(x/255 - mean) / std`, 2- or 3-class softmax or 1-logit sigmoid.
    ImageNetRgb,
}

/// Single ONNX passive anti-spoofing branch (e.g. `2.7_80x80_MiniFASNetV2.onnx` or `4.0_80x80_MiniFASNetV1SE.onnx`).
pub struct PassivePadModel {
    session: Session,
    scale: f32,
    side: u32,
    weight: f32,
    norm: PadColorNorm,
    label: String,
}

impl PassivePadModel {
    pub fn load(model_path: &Path) -> Result<Self, MlError> {
        Self::load_branch(model_path, 2.7, 1.0, PadColorNorm::SilentFaceBgr255, true)
    }

    pub fn load_with_integrity(model_path: &Path, strict_integrity: bool) -> Result<Self, MlError> {
        let (scale, weight, norm) = infer_pad_branch_spec(model_path);
        Self::load_branch(model_path, scale, weight, norm, strict_integrity)
    }

    pub fn load_branch(
        model_path: &Path,
        scale: f32,
        weight: f32,
        norm: PadColorNorm,
        strict_integrity: bool,
    ) -> Result<Self, MlError> {
        let session = build_session_with_integrity(model_path, strict_integrity)?;
        let side = session
            .inputs()
            .first()
            .and_then(|i| i.dtype().tensor_shape())
            .and_then(|dims| {
                if dims.len() == 4 && dims[2] > 0 {
                    Some(dims[2] as u32)
                } else {
                    None
                }
            })
            .unwrap_or(80);
        let label = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("pad")
            .to_owned();
        Ok(Self {
            session,
            scale,
            side,
            weight,
            norm,
            label,
        })
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    /// Returns bonafide probability in `[0.0, 1.0]` using exact aspect-preserving crop from native 1080p.
    pub fn score_bonafide(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        bbox: [f32; 4],
    ) -> Result<f32, MlError> {
        let crop = crop_silent_face_rgb(rgb, width, height, bbox, self.scale, self.side)
            .ok_or_else(|| MlError::Runtime("failed to crop PAD region".into()))?;
        let hw = (self.side * self.side) as usize;
        let mut nchw = vec![0.0f32; 3 * hw];

        match self.norm {
            PadColorNorm::SilentFaceBgr255 => {
                for i in 0..hw {
                    nchw[i] = crop[i * 3 + 2] as f32;
                    nchw[hw + i] = crop[i * 3 + 1] as f32;
                    nchw[2 * hw + i] = crop[i * 3] as f32;
                }
            }
            PadColorNorm::ImageNetRgb => {
                const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
                const STD: [f32; 3] = [0.229, 0.224, 0.225];
                for i in 0..hw {
                    nchw[i] = (crop[i * 3] as f32 / 255.0 - MEAN[0]) / STD[0];
                    nchw[hw + i] = (crop[i * 3 + 1] as f32 / 255.0 - MEAN[1]) / STD[1];
                    nchw[2 * hw + i] = (crop[i * 3 + 2] as f32 / 255.0 - MEAN[2]) / STD[2];
                }
            }
        }

        let input = Tensor::from_array((
            [1usize, 3, self.side as usize, self.side as usize],
            nchw,
        ))
        .map_err(|e| MlError::Runtime(e.to_string()))?;
        let outputs = self
            .session
            .run(ort::inputs![input])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (_, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
            return Err(MlError::Runtime(
                "unexpected PAD output shape or non-finite logits".into(),
            ));
        }

        let prob = match self.norm {
            PadColorNorm::SilentFaceBgr255 => {
                if logits.len() != 3 {
                    return Err(MlError::Runtime(
                        "expected 3-class Silent-Face PAD logits".into(),
                    ));
                }
                softmax(logits)[1]
            }
            PadColorNorm::ImageNetRgb => match logits.len() {
                1 => 1.0 / (1.0 + (-logits[0]).exp()),
                2 => softmax(logits)[1],
                3 => softmax(logits)[1],
                _ => {
                    return Err(MlError::Runtime(
                        "unsupported high-res PAD output class count".into(),
                    ));
                }
            },
        };
        Ok(prob.clamp(0.0, 1.0))
    }
}

/// Multi-scale fail-closed PAD ensemble (`2.7x` surface + `4.0x` bezel + optional high-res RGB).
pub struct PadEnsemble {
    branches: Vec<PassivePadModel>,
}

impl PadEnsemble {
    pub fn load(paths: &[std::path::PathBuf], strict_integrity: bool) -> Result<Self, MlError> {
        let mut branches = Vec::with_capacity(paths.len());
        for p in paths {
            branches.push(PassivePadModel::load_with_integrity(p, strict_integrity)?);
        }
        Ok(Self { branches })
    }

    pub fn branch_count(&self) -> usize {
        self.branches.len()
    }

    /// Evaluates every active PAD scale on the native 1080p RGB frame and fuses them fail-closed:
    /// if ANY branch flags a blatant spoof (`< MIN_SINGLE_FRAME_PAD`), the fused score is capped
    /// to that minimum so a cropped phone replay cannot bypass one scale via the other.
    pub fn score_bonafide(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        bbox: [f32; 4],
    ) -> Result<f32, MlError> {
        if self.branches.is_empty() {
            return Err(MlError::Runtime("empty PAD ensemble".into()));
        }
        let mut weighted_sum = 0.0f32;
        let mut weight_total = 0.0f32;
        let mut min_score = 1.0f32;

        for branch in &mut self.branches {
            let s = branch.score_bonafide(rgb, width, height, bbox)?;
            if s < min_score {
                min_score = s;
            }
            weighted_sum += s * branch.weight;
            weight_total += branch.weight;
        }

        let fused = if weight_total > 0.0 {
            weighted_sum / weight_total
        } else {
            min_score
        };
        if min_score < MIN_SINGLE_FRAME_PAD {
            Ok(min_score.min(fused))
        } else {
            Ok(fused.clamp(0.0, 1.0))
        }
    }
}

fn infer_pad_branch_spec(path: &Path) -> (f32, f32, PadColorNorm) {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.contains("4.0") || name.contains("v1se") {
        (4.0, 0.45, PadColorNorm::SilentFaceBgr255)
    } else if name.contains("highres") || name.contains("efficientnet") || name.contains("convnext") {
        (2.2, 0.60, PadColorNorm::ImageNetRgb)
    } else {
        (2.7, 0.55, PadColorNorm::SilentFaceBgr255)
    }
}

#[derive(Debug, Clone)]
pub struct LivenessFrame<'a> {
    pub embedding: &'a [f32],
    pub landmarks: [[f32; 2]; 5],
    pub pad_score: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LivenessCheck {
    Passed { median_pad: Option<f32>, max_motion_px: f32 },
    Failed(&'static str),
}

pub fn evaluate_liveness(
    mode: LivenessMode,
    frames: &[LivenessFrame<'_>],
    pad_threshold: f32,
) -> LivenessCheck {
    if frames.len() < 2 {
        return LivenessCheck::Failed("insufficient_frames");
    }

    let mut norm_embs: Vec<Vec<f32>> = Vec::with_capacity(frames.len());
    let mut iod_sum = 0.0f32;
    for f in frames {
        if f.embedding.is_empty() || f.embedding.iter().any(|v| !v.is_finite()) {
            return LivenessCheck::Failed("invalid_embedding");
        }
        for pt in &f.landmarks {
            if !pt[0].is_finite() || !pt[1].is_finite() {
                return LivenessCheck::Failed("invalid_landmarks");
            }
        }
        let norm = l2_normalize(f.embedding);
        if norm.iter().all(|&v| v == 0.0) {
            return LivenessCheck::Failed("invalid_embedding");
        }
        norm_embs.push(norm);
        iod_sum += interocular_distance(f.landmarks);
    }
    let mean_iod = (iod_sum / frames.len() as f32).max(16.0);

    let mut min_pair_cos = 1.0f32;
    let mut max_motion_px = 0.0f32;

    for i in 0..frames.len() - 1 {
        if norm_embs[i].len() != norm_embs[i + 1].len() {
            return LivenessCheck::Failed("invalid_embedding");
        }
        let c = cosine(&norm_embs[i], &norm_embs[i + 1]);
        if !c.is_finite() {
            return LivenessCheck::Failed("invalid_embedding");
        }
        if c < min_pair_cos {
            min_pair_cos = c;
        }
        let shift = mean_landmark_shift(frames[i].landmarks, frames[i + 1].landmarks);
        if shift > max_motion_px {
            max_motion_px = shift;
        }
    }

    if min_pair_cos < 0.35 {
        return LivenessCheck::Failed("temporal_inconsistency");
    }

    if min_pair_cos >= 0.99995 && max_motion_px < 0.20 {
        return LivenessCheck::Failed("static_frozen_replay");
    }

    if mode == LivenessMode::Off {
        return LivenessCheck::Passed {
            median_pad: None,
            max_motion_px,
        };
    }

    let mut scores: Vec<f32> = Vec::with_capacity(frames.len());
    for f in frames {
        let Some(p) = f.pad_score else {
            return LivenessCheck::Failed("pad_model_missing");
        };
        if !p.is_finite() || !(0.0..=1.0).contains(&p) || p < MIN_SINGLE_FRAME_PAD {
            return LivenessCheck::Failed("spoof_detected");
        }
        scores.push(p);
    }

    scores.sort_by(|a, b| a.total_cmp(b));
    let median_pad = scores[scores.len() / 2];
    if !median_pad.is_finite() || median_pad < pad_threshold {
        return LivenessCheck::Failed("spoof_detected");
    }

    let min_motion_px = (mean_iod * MIN_STRICT_MOTION_IOD_RATIO).max(0.8);
    if mode == LivenessMode::Strict && max_motion_px < min_motion_px {
        return LivenessCheck::Failed("no_live_motion");
    }

    LivenessCheck::Passed {
        median_pad: Some(median_pad),
        max_motion_px,
    }
}

fn interocular_distance(lm: [[f32; 2]; 5]) -> f32 {
    let dx = lm[1][0] - lm[0][0];
    let dy = lm[1][1] - lm[0][1];
    (dx * dx + dy * dy).sqrt()
}

fn mean_landmark_shift(a: [[f32; 2]; 5], b: [[f32; 2]; 5]) -> f32 {
    let sum: f32 = (0..5)
        .map(|i| {
            let dx = a[i][0] - b[i][0];
            let dy = a[i][1] - b[i][1];
            (dx * dx + dy * dy).sqrt()
        })
        .sum();
    sum / 5.0
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return vec![0.0; logits.len()];
    }
    exps.into_iter().map(|e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_frozen_replay_nan_outlier_spoof_and_enforces_iod_motion() {
        let emb = [1.0f32, 0.0, 0.0];
        let lm = [
            [100.0, 100.0],
            [180.0, 100.0],
            [140.0, 130.0],
            [115.0, 160.0],
            [165.0, 160.0],
        ];
        let frozen = vec![
            LivenessFrame { embedding: &emb, landmarks: lm, pad_score: Some(0.95) },
            LivenessFrame { embedding: &emb, landmarks: lm, pad_score: Some(0.95) },
        ];
        assert_eq!(
            evaluate_liveness(LivenessMode::Off, &frozen, 0.65),
            LivenessCheck::Failed("static_frozen_replay")
        );

        let emb2 = [0.999f32, 0.0447, 0.0];
        let mut lm2 = lm;
        for pt in &mut lm2 {
            pt[0] += 2.0;
        }
        let outlier_spoof = vec![
            LivenessFrame { embedding: &emb, landmarks: lm, pad_score: Some(0.95) },
            LivenessFrame { embedding: &emb2, landmarks: lm2, pad_score: Some(0.05) },
            LivenessFrame { embedding: &emb, landmarks: lm, pad_score: Some(0.92) },
        ];
        assert_eq!(
            evaluate_liveness(LivenessMode::Passive, &outlier_spoof, 0.65),
            LivenessCheck::Failed("spoof_detected")
        );

        let valid_strict = vec![
            LivenessFrame { embedding: &emb, landmarks: lm, pad_score: Some(0.90) },
            LivenessFrame { embedding: &emb2, landmarks: lm2, pad_score: Some(0.88) },
        ];
        assert!(matches!(
            evaluate_liveness(LivenessMode::Strict, &valid_strict, 0.65),
            LivenessCheck::Passed { .. }
        ));
    }
}
