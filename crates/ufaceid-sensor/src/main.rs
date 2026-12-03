//! `ufaceid-sensor`: ephemeral, Seatbelt-confined 1080p camera + frontier ONNX worker.
//!
//! Security & Performance properties:
//!   - Holds ZERO vault access, ZERO escrow secrets, ZERO Accessibility permissions,
//!     and ZERO network access (denied via macOS Seatbelt `sandbox_init`).
//!   - Communicates exclusively over an inherited anonymous kernel `socketpair` FD
//!     passed by `ufaceid-lockagent` (no `/tmp` sockets).
//!   - Pins `/usr/local/share/ufaceid/models` with fail-closed FIPS 180-4 SHA-256
//!     model integrity verification before loading ONNX Runtime.
//!   - Overlaps 5-model CoreML/ONNX initialization (`SCRFD-10G`, `GlintR100`, `2d106det`,
//!     dual-scale `2.7x` + `4.0x` PAD) in parallel with FaceTime 1080p ISP warmup so
//!     model load latency is hidden behind camera hardware startup!

use std::io::Write;
use std::os::unix::io::FromRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use ufaceid_camera::Camera;
use ufaceid_ml::liveness::LivenessMode;
use ufaceid_ml::{EngineConfig, FaceEngine};
use ufaceid_proto::{MAX_SUBMIT_SAMPLES, SensorSample, encode_sensor_samples};

const PINNED_MODELS_DIR: &str = "/usr/local/share/ufaceid/models";

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn ufaceid_sensor_apply_sandbox() -> i32;
}

fn apply_confinement() -> Result<(), &'static str> {
    #[cfg(target_os = "macos")]
    {
        if unsafe { ufaceid_sensor_apply_sandbox() } != 0 {
            return Err("sandbox_init_failed");
        }
    }
    Ok(())
}

fn resolve_models(dir: &Path, liveness: LivenessMode) -> Result<EngineConfig, String> {
    let pick = |names: &[&str]| names.iter().map(|n| dir.join(n)).find(|p| p.exists());
    let detector_path = pick(&[
        "scrfd_10g_bnkps.onnx",
        "det_10g.onnx",
        "det_2.5g.onnx",
        "scrfd_2.5g_bnkps.onnx",
        "det_500m.onnx",
        "face_detection_yunet_2023mar.onnx",
        "yunet.onnx",
    ])
    .ok_or_else(|| format!("no detector ONNX in {}", dir.display()))?;

    let embedder_path = pick(&[
        "adaface_ir101_webface12m.onnx",
        "glintr100.onnx",
        "adaface_ir50_webface4m.onnx",
        "w600k_r50.onnx",
        "auraface_v1.onnx",
        "w600k_mbf.onnx",
        "face_recognition_sface_2021dec.onnx",
        "sface.onnx",
    ])
    .ok_or_else(|| format!("no embedder ONNX in {}", dir.display()))?;

    let landmarks106_path = pick(&["2d106det.onnx"]);

    let mut pad_paths = Vec::new();
    for name in [
        "2.7_80x80_MiniFASNetV2.onnx",
        "4.0_80x80_MiniFASNetV1SE.onnx",
        "pad_highres.onnx",
        "minifasnetv2.onnx",
        "pad.onnx",
    ] {
        let p = dir.join(name);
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
        match_threshold: None,
        pad_threshold: 0.65,
        strict_integrity: true,
        require_attention: true,
    })
}

fn main() {
    let mut ipc_fd: Option<i32> = None;
    let mut quorum: usize = 3;
    let mut liveness = LivenessMode::Passive;
    let mut timeout_ms: u64 = 5500;
    let mut grant_camera = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--ipc-fd" => {
                let v = args.next().unwrap_or_else(|| std::process::exit(2));
                ipc_fd = Some(v.parse().unwrap_or_else(|_| std::process::exit(2)));
            }
            "--quorum" => {
                let v = args.next().unwrap_or_else(|| std::process::exit(2));
                quorum = v
                    .parse::<usize>()
                    .unwrap_or(3)
                    .clamp(2, MAX_SUBMIT_SAMPLES);
            }
            "--liveness" => {
                let v = args.next().unwrap_or_else(|| std::process::exit(2));
                liveness = match LivenessMode::parse(&v) {
                    Some(LivenessMode::Strict) => LivenessMode::Strict,
                    Some(LivenessMode::Passive) | Some(LivenessMode::Off) => LivenessMode::Passive,
                    None => std::process::exit(2),
                };
            }
            "--timeout-ms" => {
                let v = args.next().unwrap_or_else(|| std::process::exit(2));
                timeout_ms = v.parse::<u64>().unwrap_or(5500).clamp(1500, 12_000);
            }
            "--grant-camera" => grant_camera = true,
            _ => {
                eprintln!("ufaceid-sensor: unknown or disallowed argument '{arg}'");
                std::process::exit(2);
            }
        }
    }

    if let Err(e) = apply_confinement() {
        eprintln!("ufaceid-sensor: confinement failed ({e}), aborting fail-closed");
        std::process::exit(1);
    }

    if grant_camera {
        let ok = Camera::ensure_permission();
        if ok {
            println!("  Camera: GRANTED");
        } else {
            println!("  Camera: NOT GRANTED (allow uFaceID in System Settings > Privacy & Security > Camera)");
        }
        return;
    }

    let Some(fd) = ipc_fd.filter(|&f| f >= 3) else {
        eprintln!("ufaceid-sensor: --ipc-fd <fd>=3 required");
        std::process::exit(2);
    };

    let mut stream = unsafe { UnixStream::from_raw_fd(fd) };
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));

    let models_dir = PathBuf::from(PINNED_MODELS_DIR);
    let engine_cfg = match resolve_models(&models_dir, liveness) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ufaceid-sensor: model resolution failed: {e}");
            let _ = stream.write_all(b"ERR models_missing\n");
            std::process::exit(1);
        }
    };

    // Load SHA-256-verified frontier ONNX models in parallel with FaceTime 1080p ISP warmup!
    let t0 = Instant::now();
    let engine_handle = thread::spawn(move || FaceEngine::load(engine_cfg));

    let mut cam = match Camera::open(None) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ufaceid-sensor: camera open failed: {e}");
            let _ = stream.write_all(b"ERR camera_unavailable\n");
            std::process::exit(1);
        }
    };

    if let Err(e) = cam.warmup(1, Duration::from_millis(3500)) {
        eprintln!("ufaceid-sensor: camera warmup failed: {e}");
        let _ = stream.write_all(b"ERR camera_timeout\n");
        std::process::exit(1);
    }

    let mut engine = match engine_handle.join() {
        Ok(Ok(e)) => e,
        Ok(Err(e)) => {
            drop(cam);
            eprintln!("ufaceid-sensor: ONNX load/integrity check failed: {e}");
            let _ = stream.write_all(b"ERR model_integrity_failed\n");
            std::process::exit(1);
        }
        Err(_) => {
            drop(cam);
            let _ = stream.write_all(b"ERR ml_load_panicked\n");
            std::process::exit(1);
        }
    };
    let ready_ms = t0.elapsed().as_millis();

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut out: Vec<SensorSample> = Vec::with_capacity(quorum);
    let mut ml_ms: u128 = 0;

    while out.len() < quorum && Instant::now() < deadline {
        let rem = deadline.saturating_duration_since(Instant::now());
        let Ok(frame) = cam.grab_frame(rem.min(Duration::from_millis(600))) else {
            continue;
        };
        let t_ml = Instant::now();
        match engine.process_frame_with_liveness(&frame.rgb, frame.width, frame.height, liveness) {
            Ok(Some(sample)) => {
                ml_ms += t_ml.elapsed().as_millis();
                out.push(SensorSample {
                    landmarks: sample.face.landmarks,
                    pad_score: sample.pad_score,
                    quality: sample.quality,
                    pose_bucket: sample.pose as u8,
                    embedding: sample.embedding,
                });
                if out.len() < quorum {
                    thread::sleep(Duration::from_millis(60));
                }
            }
            Ok(None) => {
                ml_ms += t_ml.elapsed().as_millis();
                thread::sleep(Duration::from_millis(40));
            }
            Err(e) => {
                eprintln!("ufaceid-sensor: ml error: {e}");
                let _ = stream.write_all(b"ERR ml_error\n");
                std::process::exit(1);
            }
        }
    }
    drop(cam);

    eprintln!(
        "ufaceid-sensor: ready={ready_ms}ms ml_total={ml_ms}ms model={} pad_branches={} attn106={} frames={} liveness={}",
        engine.model_tag(),
        engine.pad_branch_count(),
        engine.has_attention_model(),
        out.len(),
        liveness.as_str()
    );
    if out.len() < quorum {
        let _ = stream.write_all(b"ERR no_face\n");
        std::process::exit(1);
    }

    let payload = encode_sensor_samples(engine.model_tag(), &out);
    let _ = stream.write_all(payload.as_bytes());
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn seatbelt_confinement_initializes_cleanly_on_macos() {
        assert!(apply_confinement().is_ok());
        if let Ok(home) = std::env::var("HOME") {
            let probe = PathBuf::from(home).join(".ufaceid-sandbox-write-test");
            let write_res = std::fs::write(&probe, b"blocked");
            assert!(write_res.is_err(), "sandbox must block writes to $HOME");
        }
        let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
        if models_dir.join("scrfd_10g_bnkps.onnx").exists() {
            let cfg = resolve_models(&models_dir, LivenessMode::Passive).expect("resolve frontier");
            let mut engine = FaceEngine::load(cfg).expect("load frontier stack inside Seatbelt");
            let blank = vec![128u8; 1920 * 1080 * 3];
            let res = engine
                .process_frame_with_liveness(&blank, 1920, 1080, LivenessMode::Passive)
                .expect("1080p process_frame inside Seatbelt");
            assert!(res.is_none());
        }
    }
}
