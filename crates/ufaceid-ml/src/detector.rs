//! Platform-agnostic ONNX face detector outputting bounding box + 5 facial landmarks.
//!
//! Automatically supports the two best open-source 5-point detectors:
//!   - **YuNet** (`face_detection_yunet_2023mar.onnx`, MIT, ~230 KB, 12 output tensors)
//!   - **SCRFD** (`det_2.5g.onnx` / `det_10g.onnx`, InsightFace, 9 output tensors)

use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;

use crate::align::letterbox_rgb;
use crate::{MlError, build_session};

#[derive(Debug, Clone)]
pub enum DetectionOutcome {
    NoFace,
    MultipleFaces,
    Single(DetectedFace),
}

#[derive(Debug, Clone)]
pub struct DetectedFace {
    /// `[x1, y1, x2, y2]` in source-image top-left pixel coordinates.
    pub bbox: [f32; 4],
    pub score: f32,
    /// 5 landmarks: `[left_eye, right_eye, nose, left_mouth, right_mouth]` (source pixels).
    pub landmarks: [[f32; 2]; 5],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DetectorKind {
    YuNet,
    Scrfd,
}

pub struct FaceDetector {
    session: Session,
    kind: DetectorKind,
    input_w: u32,
    input_h: u32,
    score_threshold: f32,
    nms_threshold: f32,
    min_face_px: f32,
}

impl FaceDetector {
    pub fn load(model_path: &Path) -> Result<Self, MlError> {
        let session = build_session(model_path)?;
        let out_count = session.outputs().len();
        let kind = match out_count {
            12 => DetectorKind::YuNet,
            9 => DetectorKind::Scrfd,
            other => {
                return Err(MlError::UnsupportedModel(format!(
                    "expected YuNet (12 outputs) or SCRFD (9 outputs), got {other} outputs"
                )));
            }
        };

        let (default_w, default_h) = match kind {
            // 640x360 matches 16:9 1080p webcams natively with 2x sharper landmarks than 320x320.
            DetectorKind::YuNet => (640u32, 360u32),
            DetectorKind::Scrfd => (640u32, 640u32),
        };
        let (input_h, input_w) = infer_hw(&session).unwrap_or((default_h, default_w));

        Ok(Self {
            session,
            kind,
            input_w,
            input_h,
            score_threshold: 0.65,
            nms_threshold: 0.40,
            min_face_px: 56.0,
        })
    }

    /// Strict single-face detection for security unlock & enrollment:
    ///   - Scales minimum face size cleanly with camera resolution (`>= 10%` of short edge)
    ///   - Rejects clipped faces whose 5 landmarks sit on frame borders
    ///   - Rejects frames containing a second prominent face (`area >= 25%` of primary)
    pub fn detect_single_primary(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
    ) -> Result<DetectionOutcome, MlError> {
        let mut faces = self.detect_all(rgb, width, height)?;
        let min_px = ((width.min(height) as f32) * 0.10).max(self.min_face_px);
        let max_x = (width as f32) - 4.0;
        let max_y = (height as f32) - 4.0;

        faces.retain(|f| {
            let bw = f.bbox[2] - f.bbox[0];
            let bh = f.bbox[3] - f.bbox[1];
            let inside = f
                .landmarks
                .iter()
                .all(|p| p[0] >= 4.0 && p[0] <= max_x && p[1] >= 4.0 && p[1] <= max_y);
            bw >= min_px && bh >= min_px && inside
        });

        if faces.is_empty() {
            return Ok(DetectionOutcome::NoFace);
        }

        faces.sort_by(|a, b| {
            let area_a = (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]);
            let area_b = (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]);
            area_b.total_cmp(&area_a)
        });

        let primary = &faces[0];
        let primary_area = (primary.bbox[2] - primary.bbox[0]) * (primary.bbox[3] - primary.bbox[1]);
        if let Some(second) = faces.get(1) {
            let second_area = (second.bbox[2] - second.bbox[0]) * (second.bbox[3] - second.bbox[1]);
            if second_area >= primary_area * 0.25 {
                return Ok(DetectionOutcome::MultipleFaces);
            }
        }
        Ok(DetectionOutcome::Single(faces.remove(0)))
    }

    pub fn detect_largest(&mut self, rgb: &[u8], width: u32, height: u32) -> Result<Option<DetectedFace>, MlError> {
        match self.detect_single_primary(rgb, width, height)? {
            DetectionOutcome::Single(f) => Ok(Some(f)),
            DetectionOutcome::NoFace | DetectionOutcome::MultipleFaces => Ok(None),
        }
    }

    pub fn detect_all(&mut self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<DetectedFace>, MlError> {
        let (lb, scale, pad_x, pad_y) = letterbox_rgb(rgb, width, height, self.input_w, self.input_h);
        let hw = (self.input_w * self.input_h) as usize;
        let mut nchw = vec![0.0f32; 3 * hw];

        match self.kind {
            DetectorKind::YuNet => {
                // YuNet expects BGR in raw [0, 255].
                for i in 0..hw {
                    nchw[i] = lb[i * 3 + 2] as f32;
                    nchw[hw + i] = lb[i * 3 + 1] as f32;
                    nchw[2 * hw + i] = lb[i * 3] as f32;
                }
            }
            DetectorKind::Scrfd => {
                // SCRFD expects RGB normalized via (x - 127.5) / 128.0.
                for i in 0..hw {
                    nchw[i] = (lb[i * 3] as f32 - 127.5) / 128.0;
                    nchw[hw + i] = (lb[i * 3 + 1] as f32 - 127.5) / 128.0;
                    nchw[2 * hw + i] = (lb[i * 3 + 2] as f32 - 127.5) / 128.0;
                }
            }
        }

        let input = Tensor::from_array((
            [1usize, 3, self.input_h as usize, self.input_w as usize],
            nchw,
        ))
        .map_err(|e| MlError::Runtime(e.to_string()))?;

        let kind = self.kind;
        let input_w = self.input_w;
        let input_h = self.input_h;
        let score_threshold = self.score_threshold;

        let outputs = self
            .session
            .run(ort::inputs![input])
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut raw = match kind {
            DetectorKind::YuNet => decode_yunet(&outputs, input_w, input_h, score_threshold)?,
            DetectorKind::Scrfd => decode_scrfd(&outputs, input_w, input_h, score_threshold)?,
        };
        drop(outputs);

        // Map letterboxed coordinates back into source image pixels.
        let max_x = width as f32;
        let max_y = height as f32;
        for f in &mut raw {
            f.bbox[0] = ((f.bbox[0] - pad_x) / scale).clamp(0.0, max_x);
            f.bbox[1] = ((f.bbox[1] - pad_y) / scale).clamp(0.0, max_y);
            f.bbox[2] = ((f.bbox[2] - pad_x) / scale).clamp(0.0, max_x);
            f.bbox[3] = ((f.bbox[3] - pad_y) / scale).clamp(0.0, max_y);
            for pt in &mut f.landmarks {
                pt[0] = ((pt[0] - pad_x) / scale).clamp(0.0, max_x);
                pt[1] = ((pt[1] - pad_y) / scale).clamp(0.0, max_y);
            }
        }

        Ok(nms(raw, self.nms_threshold))
    }
}

fn decode_yunet(
    outputs: &ort::session::SessionOutputs<'_>,
    input_w: u32,
    input_h: u32,
    score_threshold: f32,
) -> Result<Vec<DetectedFace>, MlError> {
    let mut faces = Vec::new();
    for stride in [8u32, 16, 32] {
        let cols = (input_w / stride) as usize;
        let rows = (input_h / stride) as usize;
        let s = stride as f32;

        let cls = extract_by_name(outputs, &format!("cls_{stride}"))?;
        let obj = extract_by_name(outputs, &format!("obj_{stride}"))?;
        let bbox = extract_by_name(outputs, &format!("bbox_{stride}"))?;
        let kps = extract_by_name(outputs, &format!("kps_{stride}"))?;

        let cells = rows * cols;
        if cls.len() < cells || obj.len() < cells || bbox.len() < cells * 4 || kps.len() < cells * 10 {
            continue;
        }

        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let score = (cls[idx].clamp(0.0, 1.0) * obj[idx].clamp(0.0, 1.0)).sqrt();
                if score < score_threshold {
                    continue;
                }
                let b = &bbox[idx * 4..idx * 4 + 4];
                let cx = (c as f32 + b[0]) * s;
                let cy = (r as f32 + b[1]) * s;
                let bw = b[2].exp() * s;
                let bh = b[3].exp() * s;

                let k = &kps[idx * 10..idx * 10 + 10];
                let mut landmarks = [[0.0f32; 2]; 5];
                for p in 0..5 {
                    landmarks[p] = [
                        (c as f32 + k[p * 2]) * s,
                        (r as f32 + k[p * 2 + 1]) * s,
                    ];
                }

                faces.push(DetectedFace {
                    bbox: [cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh],
                    score,
                    landmarks,
                });
            }
        }
    }
    Ok(faces)
}

fn decode_scrfd(
    outputs: &ort::session::SessionOutputs<'_>,
    input_w: u32,
    input_h: u32,
    score_threshold: f32,
) -> Result<Vec<DetectedFace>, MlError> {
    // Group the 9 SCRFD outputs by feature-map cell count (num_anchors = 2) and channel width (1 / 4 / 10).
    let mut tensors: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(9);
    for (_, value) in outputs.iter() {
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let last = *shape.last().unwrap_or(&1) as usize;
        let n = data.len() / last.max(1);
        tensors.push((n, last, data.to_vec()));
    }

    let mut faces = Vec::new();
    for stride in [8u32, 16, 32] {
        let cols = (input_w / stride) as usize;
        let rows = (input_h / stride) as usize;
        let expected_n = rows * cols * 2;
        let s = stride as f32;

        let Some(scores) = tensors.iter().find(|t| t.0 == expected_n && t.1 == 1).map(|t| t.2.as_slice()) else {
            continue;
        };
        let Some(bboxes) = tensors.iter().find(|t| t.0 == expected_n && t.1 == 4).map(|t| t.2.as_slice()) else {
            continue;
        };
        let Some(kpss) = tensors.iter().find(|t| t.0 == expected_n && t.1 == 10).map(|t| t.2.as_slice()) else {
            continue;
        };

        for r in 0..rows {
            for c in 0..cols {
                let ax = (c as f32) * s;
                let ay = (r as f32) * s;
                for a in 0..2 {
                    let idx = (r * cols + c) * 2 + a;
                    let score = scores[idx];
                    if score < score_threshold {
                        continue;
                    }
                    let b = &bboxes[idx * 4..idx * 4 + 4];
                    let k = &kpss[idx * 10..idx * 10 + 10];
                    let mut landmarks = [[0.0f32; 2]; 5];
                    for p in 0..5 {
                        landmarks[p] = [ax + k[p * 2] * s, ay + k[p * 2 + 1] * s];
                    }
                    faces.push(DetectedFace {
                        bbox: [ax - b[0] * s, ay - b[1] * s, ax + b[2] * s, ay + b[3] * s],
                        score,
                        landmarks,
                    });
                }
            }
        }
    }
    Ok(faces)
}

fn extract_by_name<'a, 'r>(
    outputs: &'a ort::session::SessionOutputs<'r>,
    name: &str,
) -> Result<&'a [f32], MlError> {
    let val = outputs
        .get(name)
        .ok_or_else(|| MlError::Runtime(format!("missing detector output '{name}'")))?;
    let (_, slice) = val
        .try_extract_tensor::<f32>()
        .map_err(|e| MlError::Runtime(e.to_string()))?;
    Ok(slice)
}

fn infer_hw(session: &Session) -> Option<(u32, u32)> {
    let dims = session.inputs().first()?.dtype().tensor_shape()?;
    if dims.len() == 4 && dims[2] > 0 && dims[3] > 0 {
        Some((dims[2] as u32, dims[3] as u32))
    } else {
        None
    }
}

fn nms(mut faces: Vec<DetectedFace>, iou_threshold: f32) -> Vec<DetectedFace> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<DetectedFace> = Vec::new();
    for cand in faces {
        if kept.iter().all(|k| iou(k.bbox, cand.bbox) < iou_threshold) {
            kept.push(cand);
        }
    }
    kept
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1e-6 { 0.0 } else { inter / union }
}
