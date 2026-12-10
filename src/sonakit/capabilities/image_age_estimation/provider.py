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

from .models import DEFAULT_POLICY, AgePolicy, InferenceMode

ASSETS = Path(__file__).parent / "assets"
MANIFEST = json.loads((ASSETS / "manifest.json").read_text())
MODEL_VERSION = MANIFEST["model_version"]
DETECTION_EDGE = 640
DETECTION_STRIDE = 32
DETECTION_TOP_K = 256
AGE_BATCH_SIZE = 2


def age_batch_memory(batch_count: int) -> int:
    """Reserve crop, tensor and activation workspace independently of shared model weights."""
    if not 1 <= batch_count <= AGE_BATCH_SIZE:
        raise ValueError("Age batch size is outside the bounded inference capacity")
    return batch_count * 128 * 1024 * 1024


@dataclass(frozen=True)
class PersonCandidate:
    face_box: tuple[int, int, int, int] | None
    body_box: tuple[int, int, int, int] | None
    face_score: float | None
    body_score: float | None
    occluders: tuple[tuple[tuple[int, int, int, int], bool], ...] = ()

    def eligible(self, width: int, height: int, policy: AgePolicy) -> bool:
        area = width * height
        return (
            self.face_box is not None
            and self.face_box[2] * self.face_box[3] >= area * policy.min_face_area_ratio
        ) or (
            self.body_box is not None
            and self.body_box[2] * self.body_box[3] >= area * policy.min_person_area_ratio
        )


@dataclass(frozen=True)
class PersonScan:
    persons: list[PersonCandidate]


@dataclass(frozen=True)
class AgeEstimate:
    age: float
    mode: InferenceMode


class DetectionBudgetExceeded(RuntimeError):
    """The detector returned more objects than the bounded association budget."""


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
        self._age.to(device="cpu", dtype=torch.float32, memory_format=torch.channels_last).eval()
        self._detect(np.zeros((640, 640, 3), dtype=np.uint8), DEFAULT_POLICY.min_detection_score)
        self._infer_batch(
            [np.zeros((384, 384, 3), dtype=np.uint8)],
            [np.zeros((384, 384, 3), dtype=np.uint8)],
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
        deadline: float,
        min_score: float = DEFAULT_POLICY.min_detection_score,
    ) -> PersonScan:
        from mivolo.data.misc import assign_faces

        if monotonic() >= deadline:
            raise TimeoutError("Detection deadline exceeded")
        rows = self._detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), min_score)
        if len(rows) > DETECTION_TOP_K:
            raise DetectionBudgetExceeded
        face_rows, body_rows = rows[rows[:, 5] == 1], rows[rows[:, 5] == 0]
        assignments, unassigned = assign_faces(
            [self._torch.tensor(row[:4], dtype=self._torch.float32) for row in body_rows],
            [self._torch.tensor(row[:4], dtype=self._torch.float32) for row in face_rows],
        )
        face_boxes = [self._box(row) for row in face_rows]
        body_boxes = [self._box(row) for row in body_rows]
        persons = []
        for index, row in enumerate(face_rows):
            body_index = assignments[index]
            body = body_boxes[body_index] if body_index is not None else None
            occluders = tuple((box, False) for box in face_boxes) + tuple(
                (box, True) for i, box in enumerate(body_boxes) if i != body_index
            )
            persons.append(
                PersonCandidate(
                    face_boxes[index],
                    body,
                    float(row[4]),
                    float(body_rows[body_index][4]) if body_index is not None else None,
                    occluders,
                )
            )
        for body_index in unassigned:
            occluders = tuple((box, False) for box in face_boxes) + tuple(
                (box, True) for i, box in enumerate(body_boxes) if i != body_index
            )
            persons.append(
                PersonCandidate(
                    None, body_boxes[body_index], None, float(body_rows[body_index][4]), occluders
                )
            )
        if monotonic() >= deadline:
            raise TimeoutError("Detection deadline exceeded")
        return PersonScan(persons)

    @staticmethod
    def _box(row) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = map(int, row[:4])
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid clipped YOLO box")
        return x1, y1, x2 - x1, y2 - y1

    @staticmethod
    def _body_crop(rgb: np.ndarray, person: PersonCandidate) -> np.ndarray | None:
        if person.body_box is None:
            return None
        x, y, width, height = person.body_box
        if min(width, height) < 50:
            return None
        crop = rgb[y : y + height, x : x + width].copy()
        for (ox, oy, ow, oh), is_person in person.occluders:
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

    def estimate_batch(
        self, rgb: np.ndarray, persons: list[PersonCandidate]
    ) -> list[AgeEstimate | None]:
        if len(persons) > AGE_BATCH_SIZE:
            raise ValueError("Age batch size is outside the bounded inference capacity")
        results: list[AgeEstimate | None] = [None] * len(persons)
        face_inputs = []
        body_inputs = []
        usable = []
        modes = []
        for index, person in enumerate(persons):
            face_crop = None
            if person.face_box is not None:
                x, y, width, height = person.face_box
                face_crop = cv2.cvtColor(rgb[y : y + height, x : x + width], cv2.COLOR_RGB2BGR)
            body_crop = self._body_crop(rgb, person)
            if face_crop is None and body_crop is None:
                continue
            mode = InferenceMode.FACE_BODY
            if face_crop is None:
                mode = InferenceMode.BODY_ONLY
            elif body_crop is None:
                mode = InferenceMode.FACE_ONLY
            face_inputs.append(self._processor(images=[face_crop])["pixel_values"])
            body_inputs.append(self._processor(images=[body_crop])["pixel_values"])
            del face_crop, body_crop
            usable.append(index)
            modes.append(mode)
        if usable:
            ages = self._forward_age_batch(
                self._torch.cat(face_inputs), self._torch.cat(body_inputs), len(usable)
            )
            for index, age, mode in zip(usable, ages, modes, strict=True):
                results[index] = AgeEstimate(age, mode)
        return results

    def _infer_batch(
        self,
        face_crops: list[np.ndarray | None],
        body_crops: list[np.ndarray | None],
    ) -> list[float]:
        count = len(face_crops)
        if not 1 <= count <= AGE_BATCH_SIZE or len(body_crops) != count:
            raise ValueError("Invalid age inference batch")
        face_input = self._processor(images=face_crops)["pixel_values"]
        body_input = self._processor(images=body_crops)["pixel_values"]
        return self._forward_age_batch(face_input, body_input, count)

    def _forward_age_batch(self, face_input, body_input, count: int) -> list[float]:
        face_input = face_input.contiguous(memory_format=self._torch.channels_last)
        body_input = body_input.contiguous(memory_format=self._torch.channels_last)
        with self._torch.inference_mode():
            output = self._age(faces_input=face_input, body_input=body_input)
        return validate_age_outputs(output.age_output.detach().cpu().numpy(), count)


def validate_age_outputs(raw: np.ndarray, batch_size: int) -> list[float]:
    values = np.asarray(raw)
    if values.shape != (batch_size, 1) or not np.isfinite(values).all():
        raise ValueError("Invalid MiVOLO v2 age output")
    if not ((values >= 0) & (values <= 122)).all():
        raise ValueError("MiVOLO v2 age output is outside its supported range")
    return [float(age) for age in values[:, 0]]
