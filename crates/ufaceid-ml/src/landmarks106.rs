//! InsightFace 106-point dense facial landmark predictor (`2d106det.onnx`)
//! providing cross-platform (macOS ANE + Linux OpenVINO/CUDA/CPU) roll-invariant
//! Eye Aspect Ratio (`EAR`) eyes-open attention verification.

use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;

use crate::align::crop_centered_square_rgb;
use crate::{MlError, build_session_with_integrity};

/// Standard InsightFace `2d106det` eye contour index ranges (each includes eyelid polygon + pupil).
/// Because `compute_contour_ear` measures major-axis chord length and perpendicular caliper width,
/// interior pupil vertices do not distort the convex eyelid thickness.
const LEFT_EYE_RANGE: std::ops::RangeInclusive<usize> = 33..=42;
const RIGHT_EYE_RANGE: std::ops::RangeInclusive<usize> = 87..=96;

#[derive(Debug, Clone, Copy)]
pub struct AttentionCheck {
    pub left_ear: f32,
    pub right_ear: f32,
    pub eyes_open: bool,
}

pub struct Landmarks106Model {
    session: Session,
    side: u32,
}

impl Landmarks106Model {
    pub fn load(model_path: &Path, strict_integrity: bool) -> Result<Self, MlError> {
        let session = build_session_with_integrity(model_path, strict_integrity)?;
        Ok(Self { session, side: 192 })
    }

    /// Predicts 106 dense landmarks on a native 1080p/720p RGB frame and evaluates
    /// roll-invariant Eye Aspect Ratio (EAR) for eyes-open attention gating.
    pub fn check_attention(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        bbox: [f32; 4],
        yaw_ratio: f32,
    ) -> Result<AttentionCheck, MlError> {
        let crop = crop_centered_square_rgb(rgb, width, height, bbox, 1.5, self.side)
            .ok_or_else(|| MlError::Runtime("failed cropping 192x192 region for 2d106det".into()))?;
        let hw = (self.side * self.side) as usize;
        let mut nchw = vec![0.0f32; 3 * hw];
        // InsightFace `2d106det.onnx` expects RGB in raw [0, 255].
        for i in 0..hw {
            nchw[i] = crop[i * 3] as f32;
            nchw[hw + i] = crop[i * 3 + 1] as f32;
            nchw[2 * hw + i] = crop[i * 3 + 2] as f32;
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
        let (_, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        if slice.len() < 212 || slice[..212].iter().any(|v| !v.is_finite()) {
            return Err(MlError::Runtime(
                "unexpected 2d106det output shape or non-finite values".into(),
            ));
        }

        let half = (self.side as f32) * 0.5;
        let mut pts = [[0.0f32; 2]; 106];
        for i in 0..106 {
            pts[i] = [(slice[i * 2] + 1.0) * half, (slice[i * 2 + 1] + 1.0) * half];
        }

        let left_ear = compute_contour_ear(&pts[LEFT_EYE_RANGE]);
        let right_ear = compute_contour_ear(&pts[RIGHT_EYE_RANGE]);

        let min_ear = left_ear.min(right_ear);
        let max_ear = left_ear.max(right_ear);
        // On frontal gaze require both eyes open (blocks sleeping unlock); on stronger yaw turns
        // where one eye foreshortens, require the primary visible eye to be clearly open.
        let eyes_open = if yaw_ratio.abs() <= 0.28 {
            min_ear >= 0.10 && max_ear >= 0.14
        } else {
            max_ear >= 0.12
        };

        Ok(AttentionCheck {
            left_ear,
            right_ear,
            eyes_open,
        })
    }
}

/// Computes roll-invariant Eye Aspect Ratio (EAR = perpendicular opening / corner-to-corner chord)
/// over an eye contour point set. Invariant to in-plane head tilt (`±45°`) and interior pupil points.
pub fn compute_contour_ear(points: &[[f32; 2]]) -> f32 {
    if points.len() < 4 {
        return 0.0;
    }
    let mut corner_a = points[0];
    let mut corner_b = points[1];
    let mut max_dist_sq = -1.0f32;
    for i in 0..points.len() {
        for j in (i + 1)..points.len() {
            let dx = points[j][0] - points[i][0];
            let dy = points[j][1] - points[i][1];
            let d2 = dx * dx + dy * dy;
            if d2 > max_dist_sq {
                max_dist_sq = d2;
                corner_a = points[i];
                corner_b = points[j];
            }
        }
    }
    let length = max_dist_sq.sqrt();
    if !length.is_finite() || length <= 1.0 {
        return 0.0;
    }

    // Unit normal perpendicular to corner-to-corner chord.
    let nx = -(corner_b[1] - corner_a[1]) / length;
    let ny = (corner_b[0] - corner_a[0]) / length;

    let mut min_proj = f32::INFINITY;
    let mut max_proj = f32::NEG_INFINITY;
    for p in points {
        let proj = (p[0] - corner_a[0]) * nx + (p[1] - corner_a[1]) * ny;
        if proj < min_proj {
            min_proj = proj;
        }
        if proj > max_proj {
            max_proj = proj;
        }
    }
    ((max_proj - min_proj) / length).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ear_distinguishes_open_vs_closed_eye_invariant_to_roll() {
        // Open eye: 20px wide, 6px tall -> EAR = 0.30
        let open = [
            [0.0, 0.0],
            [20.0, 0.0],
            [10.0, 3.0],
            [10.0, -3.0],
            [10.0, 0.0], // interior pupil point must not change caliper EAR
        ];
        assert!((compute_contour_ear(&open) - 0.30).abs() < 1e-4);

        // Rotate open eye by 30 degrees -> EAR must remain ~0.30!
        let theta = 30.0f32.to_radians();
        let (c, s) = (theta.cos(), theta.sin());
        let rotated: Vec<[f32; 2]> = open
            .iter()
            .map(|p| [p[0] * c - p[1] * s, p[0] * s + p[1] * c])
            .collect();
        assert!((compute_contour_ear(&rotated) - 0.30).abs() < 1e-4);

        // Closed eye: 20px wide, 1px tall -> EAR = 0.05
        let closed = [[0.0, 0.0], [20.0, 0.0], [10.0, 0.5], [10.0, -0.5]];
        assert!(compute_contour_ear(&closed) < 0.08);
    }
}
