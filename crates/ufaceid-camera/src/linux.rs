use std::time::Duration;

use v4l::buffer::Type;
use v4l::io::mmap::Stream;
use v4l::io::traits::CaptureStream;
use v4l::video::Capture;
use v4l::{Device, FourCC};

use crate::{CameraError, Frame};

const BLOCKED_VIRTUAL_DRIVERS: &[&str] = &["v4l2loopback", "vivid", "vicodec", "vimc", "akvcam"];

enum PixelFmt {
    Rgb24,
    Yuyv,
    Grey8,
}

pub(crate) struct LinuxCamera {
    fd: i32,
    stream: Stream<'static>,
    width: u32,
    height: u32,
    fmt: PixelFmt,
}

impl LinuxCamera {
    pub(crate) fn open(device_hint: Option<&str>) -> Result<Self, CameraError> {
        if let Some(path) = device_hint {
            return Self::try_open(path, false);
        }

        // First scan for built-in V4L2 IR (`GREY8`) sensors (immune to OLED/LCD screen replays!).
        for i in 0..16 {
            let path = format!("/dev/video{i}");
            if let Ok(cam) = Self::try_open(&path, true) {
                return Ok(cam);
            }
        }
        // Fallback to standard physical RGB/YUYV webcams at 1080p -> 720p.
        for i in 0..16 {
            let path = format!("/dev/video{i}");
            if let Ok(cam) = Self::try_open(&path, false) {
                return Ok(cam);
            }
        }
        Err(CameraError::NoPhysicalCamera)
    }

    fn try_open(path: &str, ir_only: bool) -> Result<Self, CameraError> {
        let dev = Device::with_path(path).map_err(|e| CameraError::Backend(e.to_string()))?;

        // Fail-closed virtual V4L2 camera driver filter (blocks v4l2loopback / vivid spoofing).
        let caps = dev
            .query_caps()
            .map_err(|e| CameraError::Backend(e.to_string()))?;
        let driver = caps.driver.to_ascii_lowercase();
        let card = caps.card.to_ascii_lowercase();
        if BLOCKED_VIRTUAL_DRIVERS.iter().any(|&b| driver.contains(b))
            || card.contains("virtual")
            || card.contains("loopback")
        {
            return Err(CameraError::NoPhysicalCamera);
        }

        let mut fmt = dev
            .format()
            .map_err(|e| CameraError::Backend(e.to_string()))?;

        let candidates: &[(FourCC, PixelFmt)] = if ir_only {
            // Only accept genuine IR capture nodes (card mentions IR/Infrared and native GREY).
            if !card.contains("ir") && !card.contains("infrared") {
                return Err(CameraError::NoPhysicalCamera);
            }
            &[(FourCC::new(b"GREY"), PixelFmt::Grey8)]
        } else {
            &[
                (FourCC::new(b"RGB3"), PixelFmt::Rgb24),
                (FourCC::new(b"YUYV"), PixelFmt::Yuyv),
                (FourCC::new(b"GREY"), PixelFmt::Grey8),
            ]
        };

        let mut chosen = None;
        'outer: for (target_w, target_h) in [(1920u32, 1080u32), (1280u32, 720u32), (640u32, 480u32)] {
            for &(fourcc, ref kind_ref) in candidates {
                let mut req = fmt.clone();
                req.width = target_w;
                req.height = target_h;
                req.fourcc = fourcc;
                if let Ok(applied) = dev.set_format(&req) {
                    if applied.fourcc == fourcc && applied.width >= 320 && applied.height >= 240 {
                        fmt = applied;
                        chosen = Some(match kind_ref {
                            PixelFmt::Rgb24 => PixelFmt::Rgb24,
                            PixelFmt::Yuyv => PixelFmt::Yuyv,
                            PixelFmt::Grey8 => PixelFmt::Grey8,
                        });
                        break 'outer;
                    }
                }
            }
        }
        let kind = chosen.ok_or_else(|| CameraError::Backend("unsupported pixel format".into()))?;
        let fd = dev.handle().fd();
        let stream = Stream::with_buffers(&dev, Type::VideoCapture, 4)
            .map_err(|e| CameraError::Backend(e.to_string()))?;

        Ok(Self {
            fd,
            stream,
            width: fmt.width,
            height: fmt.height,
            fmt: kind,
        })
    }

    pub(crate) fn grab_frame(&mut self, timeout: Duration) -> Result<Frame, CameraError> {
        let timeout_ms = timeout.as_millis().min(i32::MAX as u128) as i32;
        let mut pfd = libc::pollfd {
            fd: self.fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc == 0 {
            return Err(CameraError::Timeout);
        }
        if rc < 0 {
            return Err(CameraError::Backend(
                std::io::Error::last_os_error().to_string(),
            ));
        }

        let (buf, _meta) = self
            .stream
            .next()
            .map_err(|e| CameraError::Backend(e.to_string()))?;
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or_else(|| CameraError::Backend("frame dimension overflow".into()))?;
        let rgb = match self.fmt {
            PixelFmt::Rgb24 => {
                if buf.len() < pixels * 3 {
                    return Err(CameraError::Backend("short RGB24 frame".into()));
                }
                buf[..pixels * 3].to_vec()
            }
            PixelFmt::Yuyv => {
                if buf.len() < pixels * 2 {
                    return Err(CameraError::Backend("short YUYV frame".into()));
                }
                yuyv_to_rgb(buf, pixels)
            }
            PixelFmt::Grey8 => {
                if buf.len() < pixels {
                    return Err(CameraError::Backend("short GREY8 frame".into()));
                }
                let mut out = Vec::with_capacity(pixels * 3);
                for &g in buf.iter().take(pixels) {
                    out.extend_from_slice(&[g, g, g]);
                }
                out
            }
        };
        Ok(Frame {
            width: self.width,
            height: self.height,
            rgb,
        })
    }
}

fn yuyv_to_rgb(yuyv: &[u8], pixels: usize) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(pixels * 3);
    for chunk in yuyv.chunks_exact(4).take(pixels / 2) {
        let y0 = chunk[0] as f32;
        let u = chunk[1] as f32 - 128.0;
        let y1 = chunk[2] as f32;
        let v = chunk[3] as f32 - 128.0;
        for y in [y0, y1] {
            let r = (y + 1.402 * v).clamp(0.0, 255.0) as u8;
            let g = (y - 0.344136 * u - 0.714136 * v).clamp(0.0, 255.0) as u8;
            let b = (y + 1.772 * u).clamp(0.0, 255.0) as u8;
            rgb.extend_from_slice(&[r, g, b]);
        }
    }
    rgb
}
