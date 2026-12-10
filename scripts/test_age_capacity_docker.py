"""Measure tiled face coverage and resource limits through the production HTTP API."""

from __future__ import annotations

import argparse
import json
import math
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from uuid import uuid4

from PIL import Image
from test_age_docker import encode, expect_error, post, server
from test_age_photo_docker import begin_slow_upload, worker_high_water_kib

from sonakit.capabilities.image_minor_screening.provider import detection_tiles
from sonakit.capabilities.image_minor_screening.service import MAX_TILES

Box = tuple[int, int, int, int]
# Face rectangle annotated on the 512 × 512 NASA reference in display coordinates.
FACE = (177, 69, 98, 116)
PATCH = (150, 40, 300, 215)
SIZE_GROUPS = ((12, 48, 80), (16, 64, 96), (20, 24, 32))


@dataclass(frozen=True)
class Reference:
    size: int
    location: str
    box: Box


def percentile(samples: list[int | float], quantile: float) -> int | float | None:
    if not samples:
        return None
    return sorted(samples)[math.ceil(quantile * len(samples)) - 1]


def report(case: str, **values) -> None:
    print(json.dumps({"case": case, **values}, sort_keys=True), flush=True)


def verify_grid(width: int, height: int) -> None:
    tiles, reduced = detection_tiles(width, height, MAX_TILES)
    assert not reduced
    x_spans = sorted({(x, right) for x, _, right, _ in tiles})
    y_spans = sorted({(y, bottom) for _, y, _, bottom in tiles})
    assert len(x_spans) * len(y_spans) == len(tiles)
    overlaps = []
    for spans, extent in ((x_spans, width), (y_spans, height)):
        assert spans[0][0] == 0 and spans[-1][1] == extent
        overlaps.extend(
            stop - next_start for (_, stop), (next_start, _) in zip(spans, spans[1:], strict=False)
        )
    min_overlap = min(overlaps)
    assert min_overlap >= 64
    report("native_grid", dimensions=[width, height], tiles=len(tiles), min_overlap_px=min_overlap)


def place_faces(
    photo: Image.Image, patch: Image.Image, placements: list[tuple[int, str, int, int]]
) -> tuple[Image.Image, list[Reference]]:
    labels = []
    for size, location, center_x, center_y in placements:
        scale = size / FACE[2]
        resized = patch.resize(
            (round(patch.width * scale), round(patch.height * scale)),
            Image.Resampling.LANCZOS,
        )
        offset_x = round((FACE[0] - PATCH[0]) * resized.width / patch.width)
        offset_y = round((FACE[1] - PATCH[1]) * resized.height / patch.height)
        face_width = round(FACE[2] * resized.width / patch.width)
        face_height = round(FACE[3] * resized.height / patch.height)
        left, top = center_x - face_width // 2, center_y - face_height // 2
        photo.paste(resized, (left - offset_x, top - offset_y))
        labels.append(Reference(size, location, (left, top, face_width, face_height)))
    return photo, labels


def sample_placements(width: int, height: int, sizes: tuple[int, ...]):
    for index, size in enumerate(sizes):
        offset = 170 * index
        yield size, "top_left", 70 + offset, 85
        yield size, "top_right", width - 70 - offset, 85
        yield size, "bottom_left", 70 + offset, height - 85
        yield size, "bottom_right", width - 70 - offset, height - 85
        yield size, "bottom", width // 2 + offset, height - 85
        yield size, "tile_seam", 1024, height // 2 + offset


def intersection_over_union(first: Box, second: Box) -> float:
    x1, y1, width1, height1 = first
    x2, y2, width2, height2 = second
    overlap = max(0, min(x1 + width1, x2 + width2) - max(x1, x2)) * max(
        0, min(y1 + height1, y2 + height2) - max(y1, y2)
    )
    return overlap / (width1 * height1 + width2 * height2 - overlap)


def match_faces(labels: list[Reference], faces: list[dict]) -> dict:
    detections = [tuple(face["box"]) for face in faces]
    pairs = sorted(
        (
            (intersection_over_union(label.box, prediction), actual, predicted)
            for actual, label in enumerate(labels)
            for predicted, prediction in enumerate(detections)
        ),
        reverse=True,
    )
    matches = {}
    used_predictions = set()
    for iou, actual, predicted in pairs:
        if iou < 0.5:
            break
        if actual in matches or predicted in used_predictions:
            continue
        matches[actual] = (predicted, iou)
        used_predictions.add(predicted)

    records = []
    for index, label in enumerate(labels):
        result = {"size": label.size, "location": label.location}
        if index in matches:
            predicted, iou = matches[index]
            expected_x, expected_y, expected_w, expected_h = label.box
            x, y, width, height = detections[predicted]
            center_error = math.hypot(
                x + width / 2 - (expected_x + expected_w / 2),
                y + height / 2 - (expected_y + expected_h / 2),
            )
            result.update(iou=round(iou, 4), center_error_px=round(center_error, 2))
        records.append(result)
    duplicate_indices = {
        predicted for iou, _, predicted in pairs if iou >= 0.5 and predicted not in used_predictions
    }
    return {
        "labels": records,
        "duplicates": len(duplicate_indices),
        "unmatched_detections": len(detections) - len(used_predictions),
        "center_error_p95_px": percentile(
            [item["center_error_px"] for item in records if "iou" in item], 0.95
        ),
    }


def timed_post(base: str, name: str, payload: bytes) -> dict:
    started = monotonic()
    status, body, _ = post(base, payload, request_id=str(uuid4()))
    return {
        "name": name,
        "code": status,
        "ms": round((monotonic() - started) * 1000),
        "complete": body.get("analysis_complete", False),
        "response": body,
    }


def inspect_coverage(base: str, name: str, size: tuple[int, int], labels, payload) -> dict:
    row = timed_post(base, name, payload)
    result = row.pop("response")
    assert row["code"] == 200, result
    assert (result["width"], result["height"]) == size
    assert result["face_count"] == len(result["faces"])
    for face in result["faces"]:
        x, y, width, height = face["box"]
        assert 0 <= x < x + width <= size[0] and 0 <= y < y + height <= size[1]
    if not row["complete"]:
        assert result["reasons"]
        assert result["status"] in {"minor_suspected", "unknown"}
    measurement = match_faces(labels, result["faces"])
    report(name, **row, reasons=result["reasons"], **measurement)
    return {**row, **measurement}


def jpeg_for_display(photo: Image.Image, exif_rotated: bool) -> bytes:
    if not exif_rotated:
        return encode(photo, "JPEG", quality=90)
    exif = Image.Exif()
    exif[274] = 6
    with photo.transpose(Image.Transpose.ROTATE_90) as encoded_orientation:
        return encode(encoded_orientation, "JPEG", quality=90, exif=exif)


def coverage(base: str, patch: Image.Image) -> bytes:
    photo_rows = []
    for width, height in ((4000, 3000), (3000, 4000)):
        verify_grid(width, height)
        for index, sizes in enumerate(SIZE_GROUPS):
            photo, truth = place_faces(
                Image.new("RGB", (width, height), "gray"),
                patch,
                list(sample_placements(width, height, sizes)),
            )
            with photo:
                payload = jpeg_for_display(photo, width < height)
            row = inspect_coverage(
                base, f"faces_{width}x{height}_{index + 1}", (width, height), truth, payload
            )
            assert row["complete"], row
            photo_rows.append(row)

    labels = [label for row in photo_rows for label in row["labels"]]
    report(
        "face_size_summary",
        matched_by_size={
            size: {
                "matched": sum(label["size"] == size and "iou" in label for label in labels),
                "total": sum(label["size"] == size for label in labels),
            }
            for size in sorted({label["size"] for label in labels})
        },
        complete=sum(row["complete"] for row in photo_rows),
        attempted=len(photo_rows),
        duplicates=sum(row["duplicates"] for row in photo_rows),
        unmatched_detections=sum(row["unmatched_detections"] for row in photo_rows),
        center_error_p95_px=percentile(
            [label["center_error_px"] for label in labels if "iou" in label], 0.95
        ),
        http_p95_ms=percentile([row["ms"] for row in photo_rows], 0.95),
    )

    crowd, truth = place_faces(
        Image.new("RGB", (4000, 3000), "gray"),
        patch,
        [(56, "crowd", 480 + 149 * x, 450 + 160 * y) for x in range(9) for y in range(4)],
    )
    with crowd:
        payload = jpeg_for_display(crowd, False)
    inspect_coverage(base, "crowd_36", (4000, 3000), truth, payload)
    return payload


def summarize(name: str, rows: list[dict]) -> None:
    codes = Counter(row["code"] for row in rows)
    recipients = [row for row in rows if row["code"] == 200]
    assert all(row["code"] in {200, 503} for row in rows), rows
    report(
        name,
        count=len(rows),
        statuses=dict(codes),
        p95_ms=percentile([row["ms"] for row in rows], 0.95),
        successful_p95_ms=percentile([row["ms"] for row in recipients], 0.95),
        completed=sum(row["complete"] for row in recipients),
        busy_reasons=dict(Counter(row["response"]["detail"] for row in rows if row["code"] == 503)),
        successful_reasons=dict(
            Counter(reason for row in recipients for reason in row["response"]["reasons"])
        ),
        worker_peak_rss_kib=worker_high_water_kib(),
    )


def assert_upload_caps(base: str) -> None:
    with Image.new("RGB", (8000, 5001), "gray") as oversized_pixels:
        expect_error(post(base, encode(oversized_pixels, "JPEG")), 413, "image_too_large")
    with Image.new("RGB", (16385, 1), "gray") as oversized_side:
        expect_error(post(base, encode(oversized_side, "PNG")), 413, "image_too_large")
    expect_error(
        post(base, b"x" * (20 * 1024 * 1024 + 1)),
        413,
        "image_too_large",
    )
    report("hard_caps", status=413, limits=["20MiB", "40MP", "16384px"])


def resource_load(base: str, ordinary: bytes, crowd: bytes) -> None:
    with Image.new("RGB", (6300, 4800), "gray") as midrange:
        medium = encode(midrange, "JPEG", quality=90)
    with Image.new("RGB", (7900, 5000), "gray") as near_limit:
        large = encode(near_limit, "JPEG", quality=90)
    with Image.new("RGBA", (7900, 5000), (128, 128, 128, 128)) as near_limit_alpha:
        large_alpha = encode(near_limit_alpha, "PNG")
    report(
        "payloads",
        ordinary_bytes=len(ordinary),
        crowd_bytes=len(crowd),
        midrange_bytes=len(medium),
        near_40mp_bytes=len(large),
        near_40mp_alpha_bytes=len(large_alpha),
    )
    for name, payload in (
        ("ordinary", ordinary),
        ("around_30mp", medium),
        ("near_40mp", large),
        ("near_40mp_alpha", large_alpha),
        ("crowd", crowd),
    ):
        summarize(name, [timed_post(base, name, payload) for _ in range(3)])

    slow = begin_slow_upload(base)
    try:
        rows = []
        jobs = [("small", ordinary), ("crowd", crowd), ("large", large)] * 2
        for _ in range(3):
            barrier = threading.Barrier(len(jobs))

            def request(job, barrier=barrier):
                barrier.wait()
                return timed_post(base, *job)

            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                rows.extend(pool.map(request, jobs))
        summarize("mixed_with_slow_upload", rows)
        for kind in ("small", "crowd", "large"):
            summarize(f"mixed_{kind}", [row for row in rows if row["name"] == kind])
    finally:
        slow.close()
    followup = timed_post(base, "recovery", ordinary)
    assert followup["code"] == 200 and followup["complete"], followup
    summarize("recovery", [followup])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.fixture) as source:
        reference = source.convert("RGB")
    ordinary = encode(reference, "JPEG")
    patch = reference.crop(PATCH)
    with server() as base:
        crowd = coverage(base, patch)
    with server() as base:
        assert_upload_caps(base)
        resource_load(base, ordinary, crowd)


if __name__ == "__main__":
    main()
