"""Evaluate the local age pipeline using a JSONL manifest with identity-disjoint splits."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from sonakit.capabilities.image_minor_screening.models import (
    DEFAULT_POLICY,
    AgePolicy,
    MinorScreeningResponse,
)
from sonakit.capabilities.image_minor_screening.service import (
    MAX_FACES,
    MAX_TILES,
    screen_image,
    validate_runtime,
)
from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError

Age = Annotated[float, Field(ge=0, le=122, allow_inf_nan=False)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Origin = Annotated[int, Field(ge=0)]
Extent = Annotated[int, Field(gt=0)]
Box = tuple[Origin, Origin, Extent, Extent]
Split = Literal["calibration", "holdout"]
IOU_THRESHOLD = 0.50
SIZE_BANDS = ("<32", "32-47", "48-63", "64-95", ">=96")
RISK_AGE = 18


class Person(BaseModel):
    """One person in the scene. A hidden face may have a null box."""

    model_config = ConfigDict(extra="forbid")
    identity: Label
    age: Age | None
    box: Box | None


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image: Path
    split: Split
    people: list[Person]
    groups: dict[Label, Label] = Field(default_factory=dict)


@dataclass(frozen=True)
class Outcome:
    example: Example
    cluster: int
    elapsed_ms: float
    result: MinorScreeningResponse | None = None
    error: str | None = None

    @property
    def decision(self) -> str:
        return self.result.status if self.result is not None else "unknown"

    @property
    def has_minor(self) -> bool:
        return any(
            person.age is not None and person.age < RISK_AGE for person in self.example.people
        )

    @property
    def all_adults(self) -> bool:
        return bool(self.example.people) and all(
            person.age is not None and person.age >= RISK_AGE for person in self.example.people
        )


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def read_manifest(path: Path) -> tuple[list[Example], str]:
    identity_splits: dict[str, Split] = {}
    # Fingerprint normalized labels and actual image bytes, so replacing a file changes the run ID.
    rows = []
    fingerprints = []
    image_hashes: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            example = Example.model_validate_json(line)
            example.image = path.parent / example.image
            identities = [person.identity for person in example.people]
            if len(set(identities)) != len(identities):
                raise ValueError("one row lists a person more than once")
            for identity in identities:
                if identity_splits.setdefault(identity, example.split) != example.split:
                    raise ValueError("a person appears in both calibration and holdout")
            with example.image.open("rb") as image:
                image_sha = hashlib.file_digest(image, "sha256").hexdigest()
            if image_sha in image_hashes:
                raise ValueError("duplicate image bytes")
            image_hashes.add(image_sha)
            fingerprints.append(
                {"labels": example.model_dump(exclude={"image"}), "image": image_sha}
            )
            rows.append(example)
        except (ValueError, OSError) as exc:
            raise ValueError(f"{path.name} line {number}: {exc}") from exc
    if {example.split for example in rows} != {"calibration", "holdout"}:
        raise ValueError("The manifest must provide both calibration and holdout rows.")
    return rows, canonical_sha256(fingerprints)


def identity_clusters(examples: list[Example]) -> list[int]:
    """Treat photos linked by any common person, including group photos, as one unit."""
    parents = list(range(len(examples)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    first_photo: dict[str, int] = {}
    for index, example in enumerate(examples):
        for person in example.people:
            parents[find(index)] = find(first_photo.setdefault(person.identity, index))
    return [find(index) for index in range(len(examples))]


def iou(a: Box, b: Box) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    intersection = width * height
    return intersection / (aw * ah + bw * bh - intersection)


def match_faces(
    truth: list[Box], predictions: list[Box], threshold: float = IOU_THRESHOLD
) -> tuple[dict[int, int], int]:
    """Maximize the number of one-to-one matches and prefer higher IoU when visiting edges."""
    overlaps = [[iou(box, prediction) for prediction in predictions] for box in truth]
    candidates = [
        sorted(
            (index for index, score in enumerate(scores) if score >= threshold),
            key=lambda index: -scores[index],
        )
        for scores in overlaps
    ]
    matched_predictions: dict[int, int] = {}

    def assign(truth_index: int, seen: set[int]) -> bool:
        for prediction in candidates[truth_index]:
            if prediction in seen:
                continue
            seen.add(prediction)
            owner = matched_predictions.get(prediction)
            if owner is None or assign(owner, seen):
                matched_predictions[prediction] = truth_index
                return True
        return False

    for index in sorted(range(len(truth)), key=lambda index: len(candidates[index])):
        assign(index, set())
    duplicate_predictions = {
        index for items in candidates for index in items
    } - matched_predictions.keys()
    return {
        truth_index: prediction for prediction, truth_index in matched_predictions.items()
    }, len(duplicate_predictions)


def size_band(box: Box) -> str:
    side = min(box[2:])
    for stop, band in zip((32, 48, 64, 96), SIZE_BANDS, strict=False):
        if side < stop:
            return band
    return SIZE_BANDS[-1]


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[math.ceil(fraction * len(ordered)) - 1], 4)


def rate(observations: Iterable[tuple[int, bool]]) -> dict[str, object]:
    """Image-weighted rate with a bounded interval over independent identity components."""
    counts: Counter[int] = Counter()
    events = 0
    for cluster, outcome in observations:
        counts[cluster] += 1
        events += outcome
    total = counts.total()
    interval = None
    fraction = events / total if total else None
    if fraction is not None:
        # Weighted Hoeffding interval. Each component's rate lies in [0, 1].
        weights_squared = sum((count / total) ** 2 for count in counts.values())
        radius = math.sqrt(math.log(40) * weights_squared / 2)
        interval = [max(0.0, fraction - radius), min(1.0, fraction + radius)]
    return {
        "events": events,
        "total": total,
        "fraction": fraction,
        "identity_components": len(counts),
        "ci95": interval,
    }


def evaluate_example(
    example: Example, cluster: int, run: Callable[[bytes], MinorScreeningResponse]
) -> Outcome:
    started = time.monotonic()
    try:
        with example.image.open("rb") as image:
            data = image.read(get_settings().max_upload_bytes + 1)
        result = run(data)
    except CapabilityError as exc:
        return Outcome(example, cluster, (time.monotonic() - started) * 1000, error=exc.code)
    elapsed_ms = (time.monotonic() - started) * 1000
    for person in example.people:
        if person.box is None:
            continue
        x, y, width, height = person.box
        if x + width > result.width or y + height > result.height:
            raise ValueError(f"Label box outside {example.image.name}'s oriented dimensions.")
    return Outcome(example, cluster, elapsed_ms, result=result)


def risk_metrics(rows: list[Outcome]) -> dict[str, object]:
    return {
        "underage_false_pass": rate(
            (row.cluster, row.decision == "no_minor_detected") for row in rows if row.has_minor
        ),
        "adult_false_block": rate(
            (row.cluster, row.decision == "minor_suspected") for row in rows if row.all_adults
        ),
        "adult_not_cleared": rate(
            (row.cluster, row.decision != "no_minor_detected") for row in rows if row.all_adults
        ),
        "unknown": rate((row.cluster, row.decision == "unknown") for row in rows),
        "analysis_complete": rate(
            (row.cluster, row.result is not None and row.result.analysis_complete) for row in rows
        ),
        "ground_truth_age_unavailable_images": sum(
            bool(row.example.people) and not (row.has_minor or row.all_adults) for row in rows
        ),
        "errors": dict(Counter(row.error for row in rows if row.error)),
    }


def detection_metrics(rows: list[Outcome]) -> dict[str, object]:
    recall: dict[str, list[tuple[int, bool]]] = defaultdict(list)
    localization_error = []
    matched_ious = []
    quality_reasons: Counter[str] = Counter()
    image_reasons: Counter[str] = Counter()
    duplicate_count = unmatched_count = prediction_count = missed_minor_false_pass = 0
    for row in rows:
        visible = [person for person in row.example.people if person.box is not None]
        truth = [person.box for person in visible]
        predictions = [face.box for face in row.result.faces] if row.result is not None else []
        matched, duplicates = match_faces(truth, predictions)
        duplicate_count += duplicates
        unmatched_count += len(predictions) - len(matched) - duplicates
        prediction_count += len(predictions)
        missed_minor = any(
            person.age is not None and person.age < RISK_AGE and person.box is None
            for person in row.example.people
        )
        for index, box in enumerate(truth):
            recall[size_band(box)].append((row.cluster, index in matched))
            if index not in matched:
                person = visible[index]
                missed_minor |= person.age is not None and person.age < RISK_AGE
                continue
            prediction = predictions[matched[index]]
            matched_ious.append(iou(box, prediction))
            x, y, w, h = box
            px, py, pw, ph = prediction
            localization_error.append(math.hypot(x + w / 2 - px - pw / 2, y + h / 2 - py - ph / 2))
        missed_minor_false_pass += missed_minor and row.decision == "no_minor_detected"
        if row.result is not None:
            image_reasons.update(row.result.reasons)
            for face in row.result.faces:
                quality_reasons.update(face.reasons)
    return {
        "box_iou_threshold": IOU_THRESHOLD,
        "recall_by_face_short_edge_px": {band: rate(recall[band]) for band in SIZE_BANDS},
        "returned_boxes": prediction_count,
        "duplicate_boxes": duplicate_count,
        "other_unmatched_boxes": unmatched_count,
        "matched_mean_iou": statistics.mean(matched_ious) if matched_ious else None,
        "matched_center_error_px_p50": percentile(localization_error, 0.50),
        "matched_center_error_px_p95": percentile(localization_error, 0.95),
        "underage_false_pass_with_unmatched_minor_images": missed_minor_false_pass,
        "per_face_reasons": dict(quality_reasons),
        "per_image_reasons": dict(image_reasons),
    }


def make_report(rows: list[Outcome]) -> dict[str, object]:
    groups: dict[str, dict[str, list[Outcome]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for name, value in row.example.groups.items():
            groups[name][value].append(row)
    return {
        "images": len(rows),
        "overall": risk_metrics(rows),
        "groups": {
            name: {value: risk_metrics(group) for value, group in values.items()}
            for name, values in groups.items()
        },
        "detection": detection_metrics(rows),
        "local_processing_ms_p50": percentile([row.elapsed_ms for row in rows], 0.50),
        "local_processing_ms_p95": percentile([row.elapsed_ms for row in rows], 0.95),
        "model_versions": sorted(
            {row.result.model_version for row in rows if row.result is not None}
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", required=True, choices=("calibration", "holdout"))
    parser.add_argument("--policy", type=Path, help="JSON overrides to the default AgePolicy")
    parser.add_argument(
        "--expect-policy-sha256", help="Previously recorded calibration policy digest"
    )
    args = parser.parse_args()
    try:
        examples, dataset_sha = read_manifest(args.manifest)
        policy = (
            AgePolicy.model_validate_json(args.policy.read_bytes())
            if args.policy
            else DEFAULT_POLICY
        )
        policy_dict = policy.model_dump()
        policy_sha = canonical_sha256(policy_dict)
        if args.expect_policy_sha256 and policy_sha != args.expect_policy_sha256:
            raise ValueError("Policy digest does not match the frozen calibration policy.")
        selected = [row for row in examples if row.split == args.split]
        settings = get_settings()

        def run(data: bytes) -> MinorScreeningResponse:
            return screen_image(data, policy=policy)

        with contextlib.redirect_stdout(sys.stderr):
            validate_runtime()
            outcomes = [
                evaluate_example(example, cluster, run)
                for example, cluster in zip(selected, identity_clusters(selected), strict=True)
            ]
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")

    report = {
        "split": args.split,
        "dataset_sha256": dataset_sha,
        "policy": policy_dict,
        "policy_sha256": policy_sha,
        "budgets": {
            "max_upload_bytes": settings.max_upload_bytes,
            "max_image_pixels": settings.max_image_pixels,
            "max_image_dimension": settings.max_image_dimension,
            "max_tiles": MAX_TILES,
            "max_faces": MAX_FACES,
            "processing_timeout_seconds": settings.image_request_timeout_seconds,
        },
        **make_report(outcomes),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
