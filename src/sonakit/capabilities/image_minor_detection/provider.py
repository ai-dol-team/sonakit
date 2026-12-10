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

from .models import DEFAULT_POLICY, AgePolicy, MinorDetectionReason

ASSETS = Path(__file__).parent / "assets"
MANIFEST = json.loads((ASSETS / "manifest.json").read_text())
MODEL_VERSION = MANIFEST["model_version"]
DETECTION_EDGE = 1024
TILE_STEP = 896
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
    reasons: list[MinorDetectionReason]
    detector_wait_seconds: float = 0


def detection_tiles(
    width: int, height: int, max_tiles: int
) -> tuple[list[tuple[int, int, int, int]], bool]:
    """Fit a full-image grid, keeping native resolution wherever the tile budget allows."""
    columns = max(1, 1 + math.ceil((width - DETECTION_EDGE) / TILE_STEP))
    rows = max(1, 1 + math.ceil((height - DETECTION_EDGE) / TILE_STEP))
    if columns == rows == 1:
        return [], False

    best_scale, best_columns, best_rows = 0.0, 1, 1
    for nx in range(1, min(columns, max_tiles) + 1):
        ny = min(rows, max_tiles // nx)
        scale = min(
            1.0,
            (DETECTION_EDGE + (nx - 1) * TILE_STEP) / width,
            (DETECTION_EDGE + (ny - 1) * TILE_STEP) / height,
        )
        if scale > best_scale or (scale == best_scale and nx * ny < best_columns * best_rows):
            best_scale, best_columns, best_rows = scale, nx, ny

    if best_columns == best_rows == 1:
        return [], True  # the overview already describes this grid at the same scale
    edge = math.ceil(DETECTION_EDGE / best_scale)
    tile_width, tile_height = min(edge, width), min(edge, height)
    xs = [round(i * (width - tile_width) / max(1, best_columns - 1)) for i in range(best_columns)]
    ys = [round(i * (height - tile_height) / max(1, best_rows - 1)) for i in range(best_rows)]
    return [(x, y, x + tile_width, y + tile_height) for y in ys for x in xs], best_scale < 1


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

    def _detect_view(self, bgr: np.ndarray) -> tuple[np.ndarray, float]:
        height, width = bgr.shape[:2]
        padded = cv2.copyMakeBorder(bgr, 0, (-height) % 32, 0, (-width) % 32, cv2.BORDER_CONSTANT)
        queued_at = monotonic()
        with self._lock:
            wait_seconds = monotonic() - queued_at
            self._detector.setInputSize((padded.shape[1], padded.shape[0]))
            _, rows = self._detector.detect(padded)
        if rows is None:
            return np.empty((0, 15), dtype=np.float32), wait_seconds
        if rows.ndim != 2 or rows.shape[1] != 15 or not np.isfinite(rows).all():
            raise ValueError("Invalid face detector output")
        if (rows[:, 2:4] <= 0).any() or (rows[:, 14] < 0).any() or (rows[:, 14] > 1).any():
            raise ValueError("Invalid face detector geometry or score")
        return rows, wait_seconds

    def scan(self, rgb: np.ndarray, *, max_faces: int, max_tiles: int, deadline: float) -> FaceScan:
        height, width = rgb.shape[:2]
        tiles, reduced = detection_tiles(width, height, max_tiles)
        views = [(0, 0, width, height), *tiles]
        reasons = [MinorDetectionReason.DETECTION_LIMIT] if reduced else []
        candidates: list[FaceCandidate] = []
        detector_wait = 0.0
        for left, top, right, bottom in views:
            if len(candidates) >= DETECTION_TOP_K:
                reasons.append(MinorDetectionReason.DETECTION_LIMIT)
                break
            if monotonic() >= deadline:
                reasons.append(MinorDetectionReason.TIME_LIMIT)
                break
            view = rgb[top:bottom, left:right]
            scale = min(1.0, DETECTION_EDGE / max(view.shape[:2]))
            if scale < 1:
                view = cv2.resize(
                    view,
                    (max(1, round(view.shape[1] * scale)), max(1, round(view.shape[0] * scale))),
                )
            rows, wait_seconds = self._detect_view(cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            detector_wait += wait_seconds
            sx = (right - left) / view.shape[1]
            sy = (bottom - top) / view.shape[0]
            if len(rows) >= DETECTION_TOP_K:
                reasons.append(MinorDetectionReason.DETECTION_LIMIT)
            for row in rows[: DETECTION_TOP_K - len(candidates)]:
                x, y, w, h = row[:4] * [sx, sy, sx, sy]
                x, y = float(x) + left, float(y) + top
                x1, y1 = max(0, math.floor(x)), max(0, math.floor(y))
                x2, y2 = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
                if x2 <= x1 or y2 <= y1:
                    continue
                points = row[4:14].reshape(5, 2) * [sx, sy] + [left, top]
                candidates.append(
                    FaceCandidate(
                        (x1, y1, x2 - x1, y2 - y1),
                        float(row[14]),
                        points,
                        x < left or y < top or x + w > right or y + h > bottom,
                    )
                )
        if len(candidates) >= DETECTION_TOP_K:
            reasons.append(MinorDetectionReason.DETECTION_LIMIT)
        if monotonic() >= deadline:
            reasons.append(MinorDetectionReason.TIME_LIMIT)
        if not candidates:
            return FaceScan([], list(dict.fromkeys(reasons)), detector_wait)
        # Prefer a fully contained face over a duplicate cut off by a tile seam.
        ranks = [face.score + (0 if face.clipped else 1) for face in candidates]
        indices = cv2.dnn.NMSBoxes([list(face.box) for face in candidates], ranks, 0.0, 0.3)
        faces = [candidates[int(i)] for i in np.asarray(indices).reshape(-1)]
        faces.sort(key=lambda face: face.score, reverse=True)
        if len(faces) > max_faces:
            reasons.append(MinorDetectionReason.FACE_LIMIT)
        if monotonic() >= deadline:
            reasons.append(MinorDetectionReason.TIME_LIMIT)
        return FaceScan(faces[:max_faces], list(dict.fromkeys(reasons)), detector_wait)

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


def quality_reasons(
    rgb: np.ndarray, face: FaceCandidate, policy: AgePolicy = DEFAULT_POLICY
) -> list[MinorDetectionReason]:
    x, y, w, h = face.box
    reasons = []
    if face.score < policy.min_detection_score:
        reasons.append(MinorDetectionReason.LOW_SCORE)
    if min(w, h) < policy.min_face_side:
        reasons.append(MinorDetectionReason.SMALL)
    if face.clipped:
        reasons.append(MinorDetectionReason.CLIPPED)
    points = face.landmarks
    # YuNet: right eye, left eye, nose, right mouth corner, left mouth corner.
    eye_vector = points[1] - points[0]
    distance = float(np.linalg.norm(eye_vector))
    if distance < policy.min_eye_distance:
        reasons.append(MinorDetectionReason.SMALL)
    if distance > 0:
        horizontal = eye_vector / distance
        vertical = np.array([-horizontal[1], horizontal[0]])
        relative_nose = (points[2] - (points[0] + points[1]) / 2) / distance
        if (
            abs(math.degrees(math.atan2(eye_vector[1], eye_vector[0]))) > policy.max_roll_degrees
            or abs(float(relative_nose @ horizontal)) > policy.max_nose_offset
            or not policy.min_nose_drop <= float(relative_nose @ vertical) <= policy.max_nose_drop
            or (points[:, 0] < x).any()
            or (points[:, 0] > x + w).any()
            or (points[:, 1] < y).any()
            or (points[:, 1] > y + h).any()
        ):
            reasons.append(MinorDetectionReason.POSE)
    gray = cv2.cvtColor(rgb[y : y + h, x : x + w], cv2.COLOR_RGB2GRAY)
    normalized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    if float(cv2.Laplacian(normalized, cv2.CV_64F).var()) < policy.min_sharpness:
        reasons.append(MinorDetectionReason.BLUR)
    mean = float(normalized.mean())
    clipped_fraction = float(((normalized < 10) | (normalized > 245)).mean())
    if (
        not policy.min_mean_luma <= mean <= policy.max_mean_luma
        or clipped_fraction > policy.max_clipped_luma_fraction
    ):
        reasons.append(MinorDetectionReason.LIGHT)
    return list(dict.fromkeys(reasons))
