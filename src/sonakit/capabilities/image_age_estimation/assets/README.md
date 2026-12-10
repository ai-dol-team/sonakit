# Offline YOLO person/face + official MiVOLO v2 bundle

| Artifact | Source revision | License |
| --- | --- | --- |
| `yolov8x_person_face.pt` (build only), exported `.onnx` | `iitolstykh/YOLO-Face-Person-Detector` `b3d071aedccd46a3b2d4b40609da6880a815f395` | AGPL-3.0 |
| `model.safetensors`, `config.json`, `preprocessor_config.json` | `iitolstykh/mivolo_v2` `e8bdd8aec21ae468cbfe73b41f52550105ad8fbf` | CC-BY-NC-4.0 |
| Official MiVOLO implementation | WildChlamydia/MiVOLO `37475e3f8818b5f22448003feec3e64b01bfb188` | Apache-2.0 |
| Official HF model/config/processor classes | same HF v2 revision as weights | HF repository marked CC-BY-NC-4.0 |

The authors of MiVOLO are Maksim Kuprashevich and Irina Tolstykh; retain attribution and
license texts. Sources:

- https://huggingface.co/iitolstykh/mivolo_v2
- https://github.com/WildChlamydia/MiVOLO
- https://huggingface.co/iitolstykh/YOLO-Face-Person-Detector

Commercial use of the v2 weights requires separate authorization. This implementation
performs no paid procurement and makes no claim of existing commercial authorization.

`manifest.json` pins every model/config artifact and official source file, including
its original URL, size and SHA-256 hash. `scripts/download_age_models.py` verifies
vendored sources and downloads weights only during preparation/build. The detector is
exported using `scripts/export_age_detector.py` and the pinned `model-export` dependency
group. Export metadata excludes timestamps; the resulting ONNX size and SHA-256 must
match the application manifest. The build removes source `.pt` weights and export-only
dependencies before packaging. Runtime verifies
both installed sources and local weights before loading the model. No runtime downloads,
unpinned remote code, monkey patches, source modifications or alternate-model fallbacks.
The actual code is packaged in `vendor/mivolo-runtime`; see its README for provenance.

The official processor accepts BGR rectangular face crops and preserves aspect ratio,
letterboxes to 384x384 with black padding, converts BGR to RGB, rescales by 255 and applies
ImageNet mean/std normalization in NCHW FP32. Face crops are not landmark-aligned.
YOLO input follows official single-image rectangular letterboxing: maximum edge 640,
minimum stride-32 padding, confidence 0.4 and class-aware NMS at IoU 0.7. The ONNX graph
supports dynamic spatial dimensions.
The official `assign_faces` routine associates faces with people. Paired body crops
mask faces and other people before official preprocessing. Missing or unusable body
crops use the official `images=[None]` representation. The original six-channel
architecture remains intact. Runtime imports ONNX Runtime, not Ultralytics.

Inference uses at most two people per forward pass, reduced to one under memory
pressure. Model weights and preprocessed tensors use channels-last memory layout
with FP32 arithmetic. Raw crops are processed one person at a time and released
before the next crop, while only fixed-size tensors accumulate for the batch.

The v2 age head outputs regression age, scaled by the official config as
`raw_age * (max_age - min_age) + avg_age` (0, 122 and 61 respectively). SonaKit consumes
`age_output` directly; it does not reinterpret gender scores or create minor probabilities.
Person eligibility follows the detection configuration loaded through
`SONAKIT_AGE_ESTIMATION_CONFIG_PATH`. Facial, body-only and paired estimates
require evaluation against verified age labels.
