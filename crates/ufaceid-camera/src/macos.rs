use std::ffi::c_void;
use std::time::Duration;

use crate::{CameraError, Frame};

const CAM_OK: i32 = 0;
const CAM_ERR_PERMISSION: i32 = -2;
const CAM_ERR_NO_DEVICE: i32 = -3;
const CAM_ERR_TIMEOUT: i32 = -4;

unsafe extern "C" {
    fn ufaceid_cam_ensure_permission() -> i32;
    fn ufaceid_cam_open(out_handle: *mut *mut c_void) -> i32;
    fn ufaceid_cam_grab(
        handle: *mut c_void,
        timeout_ms: u32,
        out_width: *mut u32,
        out_height: *mut u32,
        out_rgb: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn ufaceid_cam_free_buf(ptr: *mut u8);
    fn ufaceid_cam_close(handle: *mut c_void);
    #[cfg(test)]
    fn ufaceid_cam_selected_device_name(out_buf: *mut std::ffi::c_char, cap: usize) -> i32;
}

pub(crate) fn ensure_permission() -> bool {
    unsafe { ufaceid_cam_ensure_permission() == 1 }
}

pub(crate) struct MacCamera {
    handle: *mut c_void,
}

unsafe impl Send for MacCamera {}

impl MacCamera {
    pub(crate) fn open() -> Result<Self, CameraError> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { ufaceid_cam_open(&mut handle) };
        match rc {
            CAM_OK if !handle.is_null() => Ok(Self { handle }),
            CAM_ERR_PERMISSION => Err(CameraError::PermissionDenied),
            CAM_ERR_NO_DEVICE => Err(CameraError::NoPhysicalCamera),
            code => Err(CameraError::Backend(format!("AVFoundation open failed ({code})"))),
        }
    }

    pub(crate) fn grab_frame(&mut self, timeout: Duration) -> Result<Frame, CameraError> {
        let timeout_ms = timeout.as_millis().clamp(1, u32::MAX as u128) as u32;
        let mut width: u32 = 0;
        let mut height: u32 = 0;
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: usize = 0;

        let rc = unsafe {
            ufaceid_cam_grab(
                self.handle,
                timeout_ms,
                &mut width,
                &mut height,
                &mut ptr,
                &mut len,
            )
        };

        match rc {
            CAM_OK if !ptr.is_null() && len == (width as usize) * (height as usize) * 3 => {
                let rgb = unsafe { std::slice::from_raw_parts(ptr, len).to_vec() };
                unsafe { ufaceid_cam_free_buf(ptr) };
                Ok(Frame { width, height, rgb })
            }
            CAM_ERR_TIMEOUT => Err(CameraError::Timeout),
            code => {
                if !ptr.is_null() {
                    unsafe { ufaceid_cam_free_buf(ptr) };
                }
                Err(CameraError::Backend(format!("AVFoundation grab failed ({code})")))
            }
        }
    }
}

impl Drop for MacCamera {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { ufaceid_cam_close(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_selects_physical_camera_and_rejects_continuity() {
        let mut buf = [0 as std::ffi::c_char; 256];
        let found = unsafe { ufaceid_cam_selected_device_name(buf.as_mut_ptr(), buf.len()) };
        let name = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        eprintln!("selected_physical_camera: found={found} name='{name}'");
        assert_eq!(found, 1, "expected built-in physical camera to be selected");
        let lower = name.to_ascii_lowercase();
        assert!(!lower.contains("iphone"), "must reject Continuity Camera: {name}");
        assert!(!lower.contains("virtual"), "must reject virtual camera: {name}");
    }
}
