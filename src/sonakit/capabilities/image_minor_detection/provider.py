"""Pinned YOLO person/face detection and official MiVOLO v2 paired inference."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .models import DEFAULT_POLICY, AgePolicy, MinorDetectionReason

ASSETS = Path(__file__).parent / "assets"
MANIFEST = json.loads((ASSETS / "manifest.json").read_text())
MODEL_VERSION = MANIFEST["model_version"]
DETECTION_EDGE = 640
DETECTION_STRIDE = 32
DETECTION_TOP_K = 256


@dataclass(frozen=True)
class FaceCandidate:
    box: tuple[int, int, int, int]
    score: float
    body_box: tuple[int, int, int, int] | None = None
    occluders: tuple[tuple[tuple[int, int, int, int], bool], ...] = ()


@dataclass(frozen=True)
class FaceScan:
    faces: list[FaceCandidate]
    reasons: list[MinorDetectionReason]
    detector_wait_seconds: float = 0
    unassessed_person_count: int = 0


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
        import onnxruntime as ort
        import torch
        from mivolo_v2.configuration_mivolo import MiVOLOConfig
        from mivolo_v2.mivolo_image_processor import MiVOLOImageProcessor
        from mivolo_v2.modeling_mivolo import MiVOLOForImageClassification

        torch.set_num_threads(1)
        self._torch = torch
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._detector = ort.InferenceSession(
            str(directory / "yolov8x_person_face.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        names = json.loads(self._detector.get_modelmeta().custom_metadata_map["names"])
        if names != {"0": "person", "1": "face"}:
            raise RuntimeError("Expected pinned YOLO person and face classes")
        config = MiVOLOConfig.from_pretrained(str(directory), local_files_only=True)
        self._processor = MiVOLOImageProcessor.from_pretrained(
            str(directory), local_files_only=True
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
            raise RuntimeError("MiVOLO checkpoint differs from the pinned architecture")
        self._age.to(device="cpu", dtype=torch.float32).eval()
        self._detect(np.zeros((640, 640, 3), dtype=np.uint8), DEFAULT_POLICY.min_detection_score)
        self._infer(
            np.zeros((384, 384, 3), dtype=np.uint8), np.zeros((384, 384, 3), dtype=np.uint8)
        )

    def _detect(self, bgr: np.ndarray, min_score: float) -> np.ndarray:
        height, width = bgr.shape[:2]
        scale = min(DETECTION_EDGE / height, DETECTION_EDGE / width)
        scaled_width = max(1, round(width * scale))
        scaled_height = max(1, round(height * scale))
        padded_width = math.ceil(scaled_width / DETECTION_STRIDE) * DETECTION_STRIDE
        padded_height = math.ceil(scaled_height / DETECTION_STRIDE) * DETECTION_STRIDE
        left = round((padded_width - scaled_width) / 2 - 0.1)
        top = round((padded_height - scaled_height) / 2 - 0.1)
        canvas = np.full((padded_height, padded_width, 3), 114, dtype=np.uint8)
        canvas[top : top + scaled_height, left : left + scaled_width] = cv2.resize(
            bgr, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR
        )
        tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= 255.0
        output = self._detector.run(None, {self._detector.get_inputs()[0].name: tensor})[0]
        if output.ndim != 3 or output.shape[:2] != (1, 6) or not np.isfinite(output).all():
            raise ValueError("Invalid YOLO detection output")
        predictions = output[0].T
        classes = predictions[:, 4:].argmax(axis=1)
        scores = predictions[:, 4:].max(axis=1)
        usable = (scores > min_score) & (predictions[:, 2] > 0) & (predictions[:, 3] > 0)
        predictions, classes, scores = predictions[usable], classes[usable], scores[usable]
        xywh = predictions[:, :4].copy()
        xywh[:, :2] -= xywh[:, 2:4] / 2
        kept = []
        for category in (0, 1):
            positions = np.flatnonzero(classes == category)
            selected = cv2.dnn.NMSBoxes(
                xywh[positions].tolist(), scores[positions].tolist(), min_score, 0.7
            )
            kept.extend(positions[np.asarray(selected, dtype=int).reshape(-1)])
        if not kept:
            return np.empty((0, 6), dtype=np.float32)
        selected = np.asarray(kept, dtype=int)
        selected = selected[np.argsort(-scores[selected], kind="stable")]
        boxes = xywh[selected].copy()
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / scale, 0, width)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / scale, 0, height)
        valid = (boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)
        return np.column_stack((boxes[valid], scores[selected][valid], classes[selected][valid]))

    def scan(
        self,
        rgb: np.ndarray,
        *,
        max_faces: int,
        deadline: float,
        min_score: float = DEFAULT_POLICY.min_detection_score,
    ) -> FaceScan:
        from mivolo.data.misc import assign_faces

        if monotonic() >= deadline:
            return FaceScan([], [MinorDetectionReason.TIME_LIMIT])
        rows = self._detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), min_score)
        reasons = []
        if len(rows) > DETECTION_TOP_K:
            reasons.append(MinorDetectionReason.DETECTION_LIMIT)
        rows = rows[:DETECTION_TOP_K]
        face_rows, body_rows = rows[rows[:, 5] == 1], rows[rows[:, 5] == 0]
        if len(face_rows) > max_faces:
            reasons.append(MinorDetectionReason.FACE_LIMIT)
        assignments, unassigned = assign_faces(
            [self._torch.tensor(row[:4], dtype=self._torch.float32) for row in body_rows],
            [self._torch.tensor(row[:4], dtype=self._torch.float32) for row in face_rows],
        )
        face_boxes = [self._box(row) for row in face_rows]
        body_boxes = [self._box(row) for row in body_rows]
        faces = []
        for index, row in enumerate(face_rows[:max_faces]):
            body_index = assignments[index]
            body = body_boxes[body_index] if body_index is not None else None
            occluders = tuple((box, False) for box in face_boxes) + tuple(
                (box, True) for i, box in enumerate(body_boxes) if i != body_index
            )
            faces.append(FaceCandidate(face_boxes[index], float(row[4]), body, occluders))
        if monotonic() >= deadline:
            reasons.append(MinorDetectionReason.TIME_LIMIT)
        return FaceScan(faces, reasons, unassessed_person_count=len(unassigned))

    @staticmethod
    def _box(row) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = map(int, row[:4])
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid clipped YOLO box")
        return x1, y1, x2 - x1, y2 - y1

    @staticmethod
    def _body_crop(rgb: np.ndarray, face: FaceCandidate) -> np.ndarray | None:
        if face.body_box is None:
            return None
        x, y, width, height = face.body_box
        if min(width, height) < 50:
            return None
        crop = rgb[y : y + height, x : x + width].copy()
        for (ox, oy, ow, oh), is_person in face.occluders:
            left, top = max(0, ox - x), max(0, oy - y)
            right, bottom = min(width, ox + ow - x), min(height, oy + oh - y)
            if right <= left or bottom <= top:
                continue
            if is_person:
                left = 0 if left / width < 0.3 else left
                top = 0 if top / height < 0.3 else top
                right = width if (width - right) / width < 0.3 else right
                bottom = height if (height - bottom) / height < 0.3 else bottom
            crop[top:bottom, left:right] = 0
        if np.count_nonzero(crop) / crop.size < 0.4:
            return None
        return cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)

    def estimate(self, rgb: np.ndarray, face: FaceCandidate) -> float:
        x, y, width, height = face.box
        face_crop = cv2.cvtColor(rgb[y : y + height, x : x + width], cv2.COLOR_RGB2BGR)
        body_crop = None
        if face.body_box is not None:
            body_crop = self._body_crop(rgb, face)
        return self._infer(face_crop, body_crop)

    def _infer(self, face_crop: np.ndarray, body_crop: np.ndarray | None) -> float:
        face_input = self._processor(images=[face_crop])["pixel_values"]
        body_input = self._processor(images=[body_crop])["pixel_values"]
        with self._torch.inference_mode():
            output = self._age(faces_input=face_input, body_input=body_input)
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
    if min(w, h) < policy.min_face_side:
        reasons.append(MinorDetectionReason.SMALL)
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
