# Third-Party ONNX Model Weights & Licensing

`uFaceID`'s original source code (`crates/`, `scripts/`, documentation) is licensed
under **`GPL-3.0-only`** (see `LICENSE` and `NOTICE`).

Pretrained ONNX model weights are **NOT bundled in this repository** and are **NOT
licensed under GPL-3.0-only**. They are fetched separately by `scripts/download-models.sh`
and remain subject to their respective upstream licenses:

| Model File | Role | Upstream Source | License / Usage Terms |
| :--- | :--- | :--- | :--- |
| `scrfd_10g_bnkps.onnx` | 5-point frontier face detector (`640×640`) | InsightFace `antelopev2` (`deepinsight/insightface`) | **Non-Commercial Research Only** (InsightFace / WIDER FACE terms) |
| `glintr100.onnx` | 512-d RGB ResNet-100 embedder (Glint360K, 17M imgs) | InsightFace `antelopev2` (`deepinsight/insightface`) | **Non-Commercial Research Only** (Glint360K dataset terms) |
| `2d106det.onnx` | 106-point dense landmarks (eyes-open attention) | InsightFace `antelopev2` (`deepinsight/insightface`) | **Non-Commercial Research Only** (InsightFace terms) |
| `2.7_80x80_MiniFASNetV2.onnx` | Tight `2.7×` face surface PAD | Silent-Face-Anti-Spoofing / `yakhyo/face-anti-spoofing` | **Apache-2.0** |
| `4.0_80x80_MiniFASNetV1SE.onnx` | Wide `4.0×` phone/tablet bezel & context PAD | Silent-Face-Anti-Spoofing / `yakhyo/face-anti-spoofing` | **Apache-2.0** |
| `face_detection_yunet_2023mar.onnx` *(optional `--lite`)* | Lightweight 5-point detector | OpenCV Zoo (`opencv/opencv_zoo`) | **MIT** |
| `face_recognition_sface_2021dec.onnx` *(optional `--lite`)* | Lightweight 128-d embedder | OpenCV Zoo (`opencv/opencv_zoo`) | **Apache-2.0** |

**Important:** Because the default Choice A Frontier stack downloads InsightFace
`antelopev2` weights (`scrfd_10g_bnkps.onnx`, `glintr100.onnx`, `2d106det.onnx`),
installations using those weights are strictly for **personal, educational, or
non-commercial research use**. For commercial deployments, replace those weights
with commercially cleared ONNX models (e.g., `YuNet` + `AuraFace-v1` + `MiniFASNet`).
