//! Pure-Rust 5-point Umeyama Procrustes similarity alignment and bilinear
//! RGB image resampling (zero OpenCV / image-crate dependencies).

/// Canonical InsightFace / ArcFace / AdaFace / SFace 112x112 5-point template
/// in top-left pixel coordinates:
///   [left_eye, right_eye, nose_tip, left_mouth, right_mouth] (viewer's perspective).
pub const ARCFACE_REF_112: [[f64; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// Closed-form 4-DOF 2D similarity transform:
///   `x' = a * x - b * y + tx`
///   `y' = b * x + a * y + ty`
#[derive(Debug, Clone, Copy)]
pub struct Similarity2D {
    pub a: f64,
    pub b: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Similarity2D {
    /// Solves the exact 2D Umeyama Procrustes transform minimizing
    /// `sum_i ||T(src[i]) - dst[i]||^2`.
    pub fn estimate(src: &[[f64; 2]; 5], dst: &[[f64; 2]; 5]) -> Option<Self> {
        let mut sx_mean = 0.0;
        let mut sy_mean = 0.0;
        let mut dx_mean = 0.0;
        let mut dy_mean = 0.0;
        for i in 0..5 {
            sx_mean += src[i][0];
            sy_mean += src[i][1];
            dx_mean += dst[i][0];
            dy_mean += dst[i][1];
        }
        sx_mean /= 5.0;
        sy_mean /= 5.0;
        dx_mean /= 5.0;
        dy_mean /= 5.0;

        let mut denom = 0.0;
        let mut num_a = 0.0;
        let mut num_b = 0.0;
        for i in 0..5 {
            let sx = src[i][0] - sx_mean;
            let sy = src[i][1] - sy_mean;
            let dx = dst[i][0] - dx_mean;
            let dy = dst[i][1] - dy_mean;
            denom += sx * sx + sy * sy;
            num_a += sx * dx + sy * dy;
            num_b += sx * dy - sy * dx;
        }
        if denom <= 1e-8 {
            return None;
        }

        let a = num_a / denom;
        let b = num_b / denom;
        let tx = dx_mean - (a * sx_mean - b * sy_mean);
        let ty = dy_mean - (b * sx_mean + a * sy_mean);
        Some(Self { a, b, tx, ty })
    }

    pub fn inverse(&self) -> Option<Self> {
        let det = self.a * self.a + self.b * self.b;
        if det <= 1e-12 {
            return None;
        }
        let ia = self.a / det;
        let ib = -self.b / det;
        let itx = -(ia * self.tx - ib * self.ty);
        let ity = -(ib * self.tx + ia * self.ty);
        Some(Self {
            a: ia,
            b: ib,
            tx: itx,
            ty: ity,
        })
    }

    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        )
    }
}

/// Canonicalizes 5 landmarks into viewer-left/viewer-right eye & mouth order
/// and verifies basic upright geometry (eyes separated, mouth below eyes).
pub fn canonicalize_five_points(pts: [[f32; 2]; 5]) -> Option<[[f64; 2]; 5]> {
    let e0 = [pts[0][0] as f64, pts[0][1] as f64];
    let e1 = [pts[1][0] as f64, pts[1][1] as f64];
    let (left_eye, right_eye) = if e0[0] <= e1[0] { (e0, e1) } else { (e1, e0) };

    let nose = [pts[2][0] as f64, pts[2][1] as f64];

    let m0 = [pts[3][0] as f64, pts[3][1] as f64];
    let m1 = [pts[4][0] as f64, pts[4][1] as f64];
    let (left_mouth, right_mouth) = if m0[0] <= m1[0] { (m0, m1) } else { (m1, m0) };

    let interocular = ((right_eye[0] - left_eye[0]).powi(2)
        + (right_eye[1] - left_eye[1]).powi(2))
    .sqrt();
    if interocular < 10.0 {
        return None;
    }
    let eye_mid_y = 0.5 * (left_eye[1] + right_eye[1]);
    let mouth_mid_y = 0.5 * (left_mouth[1] + right_mouth[1]);
    if mouth_mid_y <= eye_mid_y {
        return None;
    }

    Some([left_eye, right_eye, nose, left_mouth, right_mouth])
}

/// Warps an RGB888 frame onto a canonical `112x112` RGB888 aligned face crop.
pub fn align_face_112(
    rgb: &[u8],
    width: u32,
    height: u32,
    landmarks: [[f32; 2]; 5],
) -> Option<Vec<u8>> {
    let expected = (width as usize).checked_mul(height as usize)?.checked_mul(3)?;
    if width == 0 || height == 0 || rgb.len() < expected {
        return None;
    }
    let src_pts = canonicalize_five_points(landmarks)?;
    let fwd = Similarity2D::estimate(&src_pts, &ARCFACE_REF_112)?;
    let inv = fwd.inverse()?;

    let mut out = vec![0u8; 112 * 112 * 3];
    for dy in 0..112usize {
        for dx in 0..112usize {
            let (sx, sy) = inv.apply(dx as f64, dy as f64);
            let px = sample_bilinear_clamped(rgb, width, height, sx, sy);
            let off = (dy * 112 + dx) * 3;
            out[off] = px[0];
            out[off + 1] = px[1];
            out[off + 2] = px[2];
        }
    }
    Some(out)
}

/// Resizes an RGB888 image with aspect-ratio-preserving letterbox into `(dst_w, dst_h)`.
/// Returns `(rgb_buf, scale, pad_x, pad_y)` so detections map cleanly back to source pixels.
pub fn letterbox_rgb(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> (Vec<u8>, f32, f32, f32) {
    let expected = (src_w as usize).saturating_mul(src_h as usize).saturating_mul(3);
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || rgb.len() < expected {
        return (vec![0u8; (dst_w as usize).saturating_mul(dst_h as usize).saturating_mul(3)], 1.0, 0.0, 0.0);
    }
    let scale = (dst_w as f32 / src_w as f32).min(dst_h as f32 / src_h as f32);
    let new_w = ((src_w as f32 * scale).round() as u32).clamp(1, dst_w);
    let new_h = ((src_h as f32 * scale).round() as u32).clamp(1, dst_h);
    let pad_x = (dst_w - new_w) / 2;
    let pad_y = (dst_h - new_h) / 2;

    let mut out = vec![0u8; (dst_w * dst_h * 3) as usize];
    if new_w == src_w && new_h == src_h {
        // Fast path: 1:1 row copy when camera frame already fits detector input (e.g. 640x480 -> 640x640).
        let row_bytes = (src_w * 3) as usize;
        for y in 0..src_h {
            let src_off = (y * src_w * 3) as usize;
            let dst_off = (((y + pad_y) * dst_w + pad_x) * 3) as usize;
            out[dst_off..dst_off + row_bytes].copy_from_slice(&rgb[src_off..src_off + row_bytes]);
        }
        return (out, 1.0, pad_x as f32, pad_y as f32);
    }
    for y in 0..new_h {
        let sy = ((y as f64 + 0.5) / scale as f64) - 0.5;
        let dst_row = (y + pad_y) * dst_w;
        for x in 0..new_w {
            let sx = ((x as f64 + 0.5) / scale as f64) - 0.5;
            let px = sample_bilinear_clamped(rgb, src_w, src_h, sx, sy);
            let off = ((dst_row + x + pad_x) * 3) as usize;
            out[off] = px[0];
            out[off + 1] = px[1];
            out[off + 2] = px[2];
        }
    }
    (out, scale, pad_x as f32, pad_y as f32)
}

/// Coarse 5-bucket head pose estimated directly from the 5 canonical facial landmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PoseBucket {
    Center = 0,
    Left = 1,
    Right = 2,
    Up = 3,
    Down = 4,
}

impl PoseBucket {
    pub const COUNT: usize = 5;

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Left,
            2 => Self::Right,
            3 => Self::Up,
            4 => Self::Down,
            _ => Self::Center,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Center => "center",
            Self::Left => "left",
            Self::Right => "right",
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

/// Estimates coarse `(PoseBucket, yaw_ratio, pitch_ratio)` from 5-point facial landmarks.
///   - `yaw_ratio`: negative when nose shifts toward viewer-left eye, positive toward viewer-right eye.
///   - `pitch_ratio`: negative when looking up (nose closer to eye line), positive when looking down.
pub fn estimate_pose(landmarks: [[f32; 2]; 5]) -> (PoseBucket, f32, f32) {
    let Some([le, re, nose, lm, rm]) = canonicalize_five_points(landmarks) else {
        return (PoseBucket::Center, 0.0, 0.0);
    };
    let eye_mid_x = 0.5 * (le[0] + re[0]);
    let eye_mid_y = 0.5 * (le[1] + re[1]);
    let mouth_mid_y = 0.5 * (lm[1] + rm[1]);

    let iod = ((re[0] - le[0]).hypot(re[1] - le[1])).max(1.0) as f32;
    let face_h = (mouth_mid_y - eye_mid_y).max(1.0) as f32;

    let yaw_ratio = ((nose[0] - eye_mid_x) as f32) / iod;
    // Neutral frontal face has nose ~0.52 of the way from eye midpoint to mouth midpoint.
    let pitch_ratio = (((nose[1] - eye_mid_y) as f32) / face_h) - 0.52;

    let bucket = if yaw_ratio.abs() >= 0.14 && yaw_ratio.abs() >= pitch_ratio.abs() {
        if yaw_ratio < 0.0 {
            PoseBucket::Left
        } else {
            PoseBucket::Right
        }
    } else if pitch_ratio <= -0.10 {
        PoseBucket::Up
    } else if pitch_ratio >= 0.11 {
        PoseBucket::Down
    } else {
        PoseBucket::Center
    };

    (bucket, yaw_ratio, pitch_ratio)
}

/// Horizontally mirrors an RGB888 image (used for batched Flip-TTA embedding).
pub fn horizontal_flip_rgb(rgb: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; w * h * 3];
    if rgb.len() < w * h * 3 {
        return out;
    }
    for y in 0..h {
        let row = y * w * 3;
        for x in 0..w {
            let src = row + x * 3;
            let dst = row + (w - 1 - x) * 3;
            out[dst] = rgb[src];
            out[dst + 1] = rgb[src + 1];
            out[dst + 2] = rgb[src + 2];
        }
    }
    out
}

/// Computes Laplacian variance sharpness on the central luminance region of an aligned `112x112`
/// face crop (rejects severe motion blur and out-of-focus re-photographed frames).
pub fn laplacian_sharpness_112(rgb: &[u8]) -> f32 {
    const W: usize = 112;
    const H: usize = 112;
    if rgb.len() < W * H * 3 {
        return 0.0;
    }
    let mut luma = [0.0f32; W * H];
    for i in 0..(W * H) {
        luma[i] = 0.299 * rgb[i * 3] as f32
            + 0.587 * rgb[i * 3 + 1] as f32
            + 0.114 * rgb[i * 3 + 2] as f32;
    }
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for y in 16..(H - 16) {
        for x in 16..(W - 16) {
            let c = luma[y * W + x];
            let lap = (luma[(y - 1) * W + x]
                + luma[(y + 1) * W + x]
                + luma[y * W + (x - 1)]
                + luma[y * W + (x + 1)]
                - 4.0 * c) as f64;
            sum += lap;
            sum_sq += lap * lap;
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean = sum / count as f64;
    ((sum_sq / count as f64) - mean * mean).max(0.0) as f32
}

/// Computes mean luminance `[0, 255]` and clipped-bright pixel fraction `[0, 1]` on a `112x112` crop.
pub fn exposure_stats_112(rgb: &[u8]) -> (f32, f32) {
    const N: usize = 112 * 112;
    if rgb.len() < N * 3 {
        return (0.0, 1.0);
    }
    let mut sum = 0.0f64;
    let mut bright = 0usize;
    for i in 0..N {
        let y = 0.299 * rgb[i * 3] as f32
            + 0.587 * rgb[i * 3 + 1] as f32
            + 0.114 * rgb[i * 3 + 2] as f32;
        sum += y as f64;
        if y >= 248.0 {
            bright += 1;
        }
    }
    ((sum / N as f64) as f32, bright as f32 / N as f32)
}

/// Exact Silent-Face-Anti-Spoofing aspect-preserving box crop directly from native 1080p RGB:
/// `eff_scale = min((src_h - 1) / bh, (src_w - 1) / bw, scale)`, resizing the cropped
/// `(new_w, new_h)` region cleanly into `target_side x target_side`.
pub fn crop_silent_face_rgb(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    bbox: [f32; 4],
    scale: f32,
    target_side: u32,
) -> Option<Vec<u8>> {
    let expected = (src_w as usize).checked_mul(src_h as usize)?.checked_mul(3)?;
    if src_w < 2 || src_h < 2 || target_side == 0 || rgb.len() < expected {
        return None;
    }
    let w = src_w as f32;
    let h = src_h as f32;
    let bw = (bbox[2] - bbox[0]).max(1.0);
    let bh = (bbox[3] - bbox[1]).max(1.0);
    if bw < 8.0 || bh < 8.0 {
        return None;
    }

    let eff_scale = scale.min((h - 1.0) / bh).min((w - 1.0) / bw);
    let new_w = (bw * eff_scale).clamp(8.0, w - 1.0);
    let new_h = (bh * eff_scale).clamp(8.0, h - 1.0);

    let cx = 0.5 * (bbox[0] + bbox[2]);
    let cy = 0.5 * (bbox[1] + bbox[3]);
    let x1 = (cx - 0.5 * new_w).clamp(0.0, (w - new_w).max(0.0));
    let y1 = (cy - 0.5 * new_h).clamp(0.0, (h - new_h).max(0.0));

    let mut out = vec![0u8; (target_side * target_side * 3) as usize];
    let step_x = new_w as f64 / target_side as f64;
    let step_y = new_h as f64 / target_side as f64;
    for dy in 0..target_side {
        let sy = y1 as f64 + (dy as f64 + 0.5) * step_y - 0.5;
        for dx in 0..target_side {
            let sx = x1 as f64 + (dx as f64 + 0.5) * step_x - 0.5;
            let px = sample_bilinear_clamped(rgb, src_w, src_h, sx, sy);
            let off = ((dy * target_side + dx) * 3) as usize;
            out[off] = px[0];
            out[off + 1] = px[1];
            out[off + 2] = px[2];
        }
    }
    Some(out)
}

/// Extracts a centered expanded square crop (`max(bw, bh) * scale`) for `2d106det` (`1.5x`, `192x192`).
pub fn crop_centered_square_rgb(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    bbox: [f32; 4],
    scale: f32,
    target_side: u32,
) -> Option<Vec<u8>> {
    crop_expanded_square_rgb(rgb, src_w, src_h, bbox, scale, target_side)
}

/// Extracts an unaligned expanded square crop around `bbox = [x1, y1, x2, y2]`
/// strictly clamped inside the source frame and resized to `target_side x target_side`.
/// Used for passive anti-spoofing (MiniFASNetV2 uses `scale = 2.7`, `target_side = 80`).
pub fn crop_expanded_square_rgb(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    bbox: [f32; 4],
    scale: f32,
    target_side: u32,
) -> Option<Vec<u8>> {
    let expected = (src_w as usize).checked_mul(src_h as usize)?.checked_mul(3)?;
    if src_w == 0 || src_h == 0 || target_side == 0 || rgb.len() < expected {
        return None;
    }
    let w = src_w as f32;
    let h = src_h as f32;
    let bw = bbox[2] - bbox[0];
    let bh = bbox[3] - bbox[1];
    if bw < 8.0 || bh < 8.0 {
        return None;
    }

    let side = (bw.max(bh) * scale).min(w).min(h).max(8.0);
    let cx = 0.5 * (bbox[0] + bbox[2]);
    let cy = 0.5 * (bbox[1] + bbox[3]);
    let x1 = (cx - 0.5 * side).clamp(0.0, (w - side).max(0.0));
    let y1 = (cy - 0.5 * side).clamp(0.0, (h - side).max(0.0));

    let mut out = vec![0u8; (target_side * target_side * 3) as usize];
    let step = side as f64 / target_side as f64;
    for dy in 0..target_side {
        let sy = y1 as f64 + (dy as f64 + 0.5) * step - 0.5;
        for dx in 0..target_side {
            let sx = x1 as f64 + (dx as f64 + 0.5) * step - 0.5;
            let px = sample_bilinear_clamped(rgb, src_w, src_h, sx, sy);
            let off = ((dy * target_side + dx) * 3) as usize;
            out[off] = px[0];
            out[off + 1] = px[1];
            out[off + 2] = px[2];
        }
    }
    Some(out)
}

#[inline]
fn sample_bilinear_clamped(rgb: &[u8], w: u32, h: u32, x: f64, y: f64) -> [u8; 3] {
    let max_x = (w - 1) as f64;
    let max_y = (h - 1) as f64;
    let cx = x.clamp(0.0, max_x);
    let cy = y.clamp(0.0, max_y);

    let x0 = cx.floor() as u32;
    let y0 = cy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - x0 as f64;
    let fy = cy - y0 as f64;

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let i00 = ((y0 * w + x0) * 3) as usize;
    let i10 = ((y0 * w + x1) * 3) as usize;
    let i01 = ((y1 * w + x0) * 3) as usize;
    let i11 = ((y1 * w + x1) * 3) as usize;

    let mut out = [0u8; 3];
    for c in 0..3 {
        let v = w00 * rgb[i00 + c] as f64
            + w10 * rgb[i10 + c] as f64
            + w01 * rgb[i01 + c] as f64
            + w11 * rgb[i11 + c] as f64;
        out[c] = v.round().clamp(0.0, 255.0) as u8;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_recovers_rotation_scale_translation() {
        let angle = 0.25_f64;
        let scale = 1.8_f64;
        let a = scale * angle.cos();
        let b = scale * angle.sin();
        let (tx, ty) = (120.0, 45.0);

        let mut src = [[0.0; 2]; 5];
        for i in 0..5 {
            let [x, y] = ARCFACE_REF_112[i];
            src[i] = [a * x - b * y + tx, b * x + a * y + ty];
        }

        let est = Similarity2D::estimate(&src, &ARCFACE_REF_112).unwrap();
        for i in 0..5 {
            let (px, py) = est.apply(src[i][0], src[i][1]);
            assert!((px - ARCFACE_REF_112[i][0]).abs() < 1e-6);
            assert!((py - ARCFACE_REF_112[i][1]).abs() < 1e-6);
        }
    }
}
