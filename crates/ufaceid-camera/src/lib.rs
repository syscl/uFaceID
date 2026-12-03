//! Cross-platform camera capture returning tightly-packed RGB888 frames.
//!
//! - macOS: native `AVFoundation` + CoreMediaIO physical-camera filter (rejects virtual/Continuity cameras).
//! - Linux: native V4L2 (`v4l`) supporting both standard RGB webcams and IR sensors.

use std::fmt;
use std::time::Duration;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;

/// Tightly-packed top-down RGB888 image (`rgb.len() == width * height * 3`).
#[derive(Clone)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl Frame {
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let idx = ((y * self.width + x) * 3) as usize;
        [self.rgb[idx], self.rgb[idx + 1], self.rgb[idx + 2]]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CameraError {
    PermissionDenied,
    NoPhysicalCamera,
    Timeout,
    Backend(String),
}

impl fmt::Display for CameraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CameraError::PermissionDenied => write!(f, "camera permission denied"),
            CameraError::NoPhysicalCamera => write!(f, "no physical camera available"),
            CameraError::Timeout => write!(f, "timed out waiting for camera frame"),
            CameraError::Backend(msg) => write!(f, "camera error: {msg}"),
        }
    }
}

impl std::error::Error for CameraError {}

pub struct Camera {
    #[cfg(target_os = "macos")]
    inner: macos::MacCamera,
    #[cfg(target_os = "linux")]
    inner: linux::LinuxCamera,
}

impl Camera {
    /// Ensures OS camera permission is granted (on macOS, prompts once if `NotDetermined`
    /// without activating the camera hardware LED).
    pub fn ensure_permission() -> bool {
        #[cfg(target_os = "macos")]
        {
            macos::ensure_permission()
        }
        #[cfg(not(target_os = "macos"))]
        {
            true
        }
    }

    /// Opens the default physical camera (built-in FaceTime / Apple camera preferred on macOS;
    /// first working V4L2 capture device on Linux).
    pub fn open(device_hint: Option<&str>) -> Result<Self, CameraError> {
        #[cfg(target_os = "macos")]
        {
            let _ = device_hint;
            Ok(Self {
                inner: macos::MacCamera::open()?,
            })
        }
        #[cfg(target_os = "linux")]
        {
            Ok(Self {
                inner: linux::LinuxCamera::open(device_hint)?,
            })
        }
    }

    /// Waits for the next fresh camera frame up to `timeout`.
    pub fn grab_frame(&mut self, timeout: Duration) -> Result<Frame, CameraError> {
        self.inner.grab_frame(timeout)
    }

    /// Discards initial auto-exposure / white-balance warm-up frames.
    pub fn warmup(&mut self, frames: usize, per_frame_timeout: Duration) -> Result<(), CameraError> {
        for _ in 0..frames {
            let _ = self.grab_frame(per_frame_timeout)?;
        }
        Ok(())
    }
}
