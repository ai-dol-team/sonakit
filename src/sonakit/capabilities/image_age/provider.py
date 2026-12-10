"""Offline YuNet detection and pinned official MiVOLO v2 face-only inference."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .models import AgeReason

ASSETS = Path(__file__).parent / "assets"
MANIFEST = json.loads((ASSETS / "manifest.json").read_text())
MODEL_VERSION = MANIFEST["model_version"]
DETECTION_EDGE = 1024
DETECTION_TOP_K = 5000


@dataclass(frozen=True)
class FaceCandidate:
    box: tuple[int, int, int, int]
    score: float
    landmarks: np.ndarray
    clipped: bool = False


@dataclass(frozen=True)
class FaceScan:
    faces: list[FaceCandidate]
    reasons: list[AgeReason]


def verify_models(directory: Path) -> None:
    # Trust only the application-pinned manifest, including for a mounted model directory.
    for name, spec in MANIFEST["artifacts"].items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != spec["size"]:
            raise RuntimeError(f"Age model missing or invalid: {name}; run download_age_models.py")
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != spec["sha256"]:
                raise RuntimeError(f"Age model checksum mismatch: {name}")


def verify_sources() -> None:
    # Verify vendored source bytes before importing model implementations. The package
    # entrypoints are empty; find_spec of these top-level names does not execute them.
    roots = {}
    for package in ("mivolo", "mivolo_v2"):
        spec = importlib.util.find_spec(package)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"Pinned MiVOLO source package missing: {package}")
        roots[package] = Path(spec.origin).parent
    for name, artifact in MANIFEST["source_artifacts"].items():
        package, relative = name.split("/", 1)
        path = roots[package] / relative
        if (
            not path.is_file()
            or path.stat().st_size != artifact["size"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]
        ):
            raise RuntimeError(f"Pinned MiVOLO source integrity check failed: {name}")


class LocalAgeProvider:
    def __init__(self, directory: Path):
        verify_models(directory)
        verify_sources()
        import torch
        from mivolo_v2.configuration_mivolo import MiVOLOConfig
        from mivolo_v2.mivolo_image_processor import MiVOLOImageProcessor
        from mivolo_v2.modeling_mivolo import MiVOLOForImageClassification

        torch.set_num_threads(1)
        self._torch = torch
        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create(
            str(directory / "face_detection_yunet_2023mar.onnx"),
            "",
            (320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            # OpenCV's NMS uses zero for no pre-NMS truncation. Apply our own visible
            # budget below so dense images cannot be silently treated as complete.
            top_k=0,
        )
        config = MiVOLOConfig.from_pretrained(str(directory), local_files_only=True)
        self._processor = MiVOLOImageProcessor.from_pretrained(
            str(directory),
            local_files_only=True,
        )
        self._age, loading = MiVOLOForImageClassification.from_pretrained(
            str(directory),
            config=config,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float32,
            output_loading_info=True,
        )
        if any(
            loading[key]
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise RuntimeError(
                "Official MiVOLO v2 checkpoint does not match the pinned architecture"
            )
        self._age.to(device="cpu", dtype=torch.float32).eval()
        # Use the official processor's missing-modality path. No person crop is invented.
        self._missing_body = self._processor(images=[None])["pixel_values"]
        self._detect_view(np.zeros((320, 320, 3), dtype=np.uint8))
        self._infer(np.zeros((384, 384, 3), dtype=np.uint8))

    def _detect_view(self, bgr: np.ndarray) -> np.ndarray:
        height, width = bgr.shape[:2]
        padded = cv2.copyMakeBorder(bgr, 0, (-height) % 32, 0, (-width) % 32, cv2.BORDER_CONSTANT)
        with self._lock:
            self._detector.setInputSize((padded.shape[1], padded.shape[0]))
            _, rows = self._detector.detect(padded)
        if rows is None:
            return np.empty((0, 15), dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != 15 or not np.isfinite(rows).all():
            raise ValueError("Invalid face detector output")
        if (rows[:, 2:4] <= 0).any() or (rows[:, 14] < 0).any() or (rows[:, 14] > 1).any():
            raise ValueError("Invalid face detector geometry or score")
        return rows

    def scan(self, rgb: np.ndarray, *, max_faces: int, max_tiles: int, deadline: float) -> FaceScan:
        height, width = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        views = [(0, 0, width, height)]
        reasons: list[AgeReason] = []
        if max(width, height) > DETECTION_EDGE:
            # An overview plus overlapping original-resolution tiles protects small faces.
            xs = list(range(0, max(1, width - DETECTION_EDGE + 1), 896))
            ys = list(range(0, max(1, height - DETECTION_EDGE + 1), 896))
            xs = sorted(set([*xs, max(0, width - DETECTION_EDGE)]))
            ys = sorted(set([*ys, max(0, height - DETECTION_EDGE)]))
            tiles = [(x, y, min(width, x + 1024), min(height, y + 1024)) for y in ys for x in xs]
            if len(tiles) > max_tiles:
                reasons.append(AgeReason.DETECTION_LIMIT)
            views.extend(tiles[:max_tiles])
        candidates: list[FaceCandidate] = []
        for left, top, right, bottom in views:
            if len(candidates) >= DETECTION_TOP_K:
                reasons.append(AgeReason.DETECTION_LIMIT)
                break
            if monotonic() >= deadline:
                reasons.append(AgeReason.TIME_LIMIT)
                break
            view = bgr[top:bottom, left:right]
            scale = min(1.0, DETECTION_EDGE / max(view.shape[:2]))
            if scale < 1:
                view = cv2.resize(
                    view,
                    (max(1, round(view.shape[1] * scale)), max(1, round(view.shape[0] * scale))),
                )
            rows = self._detect_view(view)
            if len(rows) >= DETECTION_TOP_K:
                reasons.append(AgeReason.DETECTION_LIMIT)
            for row in rows[: DETECTION_TOP_K - len(candidates)]:
                x, y, w, h = row[:4] / scale
                x, y = float(x) + left, float(y) + top
                x1, y1 = max(0, math.floor(x)), max(0, math.floor(y))
                x2, y2 = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
                if x2 <= x1 or y2 <= y1:
                    continue
                points = row[4:14].reshape(5, 2) / scale + [left, top]
                candidates.append(
                    FaceCandidate(
                        (x1, y1, x2 - x1, y2 - y1),
                        float(row[14]),
                        points,
                        x < left or y < top or x + w > right or y + h > bottom,
                    )
                )
        if len(candidates) >= DETECTION_TOP_K:
            reasons.append(AgeReason.DETECTION_LIMIT)
        if not candidates:
            return FaceScan([], list(dict.fromkeys(reasons)))
        # Merge duplicates across tiles before applying the face-processing limit.
        indices = cv2.dnn.NMSBoxes(
            [list(face.box) for face in candidates], [face.score for face in candidates], 0.0, 0.3
        )
        faces = [candidates[int(i)] for i in np.asarray(indices).reshape(-1)]
        if len(faces) > max_faces:
            reasons.append(AgeReason.FACE_LIMIT)
        if monotonic() >= deadline:
            reasons.append(AgeReason.TIME_LIMIT)
        return FaceScan(faces[:max_faces], list(dict.fromkeys(reasons)))

    def estimate(self, rgb: np.ndarray, face: FaceCandidate) -> float:
        x, y, w, h = face.box
        # Official v2 uses rectangular face crops, with no landmark alignment or body crop.
        bgr = cv2.cvtColor(rgb[y : y + h, x : x + w], cv2.COLOR_RGB2BGR)
        return self._infer(bgr)

    def _infer(self, bgr: np.ndarray) -> float:
        face_input = self._processor(images=[bgr])["pixel_values"]
        with self._torch.inference_mode():
            output = self._age(faces_input=face_input, body_input=self._missing_body)
        return validate_age_output(output.age_output.detach().cpu().numpy())


def validate_age_output(raw: np.ndarray) -> float:
    values = np.asarray(raw)
    if values.shape != (1, 1) or not np.isfinite(values).all():
        raise ValueError("Invalid MiVOLO v2 age output")
    age = float(values[0, 0])
    if not 0 <= age <= 122:
        raise ValueError("MiVOLO v2 age output is outside its supported range")
    return age


def quality_reasons(rgb: np.ndarray, face: FaceCandidate) -> list[AgeReason]:
    x, y, w, h = face.box
    reasons = []
    if face.score < 0.8:
        reasons.append(AgeReason.LOW_SCORE)
    if min(w, h) < 64:
        reasons.append(AgeReason.SMALL)
    if face.clipped:
        reasons.append(AgeReason.CLIPPED)
    points = face.landmarks
    # YuNet: right eye, left eye, nose, right mouth corner, left mouth corner.
    eye_vector = points[1] - points[0]
    distance = float(np.linalg.norm(eye_vector))
    if distance < 20:
        reasons.append(AgeReason.SMALL)
    if distance > 0:
        horizontal = eye_vector / distance
        vertical = np.array([-horizontal[1], horizontal[0]])
        relative_nose = (points[2] - (points[0] + points[1]) / 2) / distance
        if (
            abs(math.degrees(math.atan2(eye_vector[1], eye_vector[0]))) > 25
            or abs(float(relative_nose @ horizontal)) > 0.35
            or not 0.15 <= float(relative_nose @ vertical) <= 1.1
            or (points[:, 0] < x).any()
            or (points[:, 0] > x + w).any()
            or (points[:, 1] < y).any()
            or (points[:, 1] > y + h).any()
        ):
            reasons.append(AgeReason.POSE)
    gray = cv2.cvtColor(rgb[y : y + h, x : x + w], cv2.COLOR_RGB2GRAY)
    normalized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    if float(cv2.Laplacian(normalized, cv2.CV_64F).var()) < 30:
        reasons.append(AgeReason.BLUR)
    mean = float(normalized.mean())
    clipped_fraction = float(((normalized < 10) | (normalized > 245)).mean())
    if mean < 25 or mean > 230 or clipped_fraction > 0.5:
        reasons.append(AgeReason.LIGHT)
    return list(dict.fromkeys(reasons))
