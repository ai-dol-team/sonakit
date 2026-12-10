"""Measure public age results and resource limits through the production HTTP API."""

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

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from test_age_docker import encode, expect_error, post, server
from test_age_photo_docker import begin_slow_upload, worker_high_water_kib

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
        yield size, "interior", 1024, height // 2 + offset


def timed_post(base: str, name: str, payload: bytes) -> dict:
    started = monotonic()
    status, body, _ = post(base, payload, request_id=str(uuid4()))
    return {
        "name": name,
        "code": status,
        "ms": round((monotonic() - started) * 1000),
        "completed": status == 200,
        "response": body,
    }


def inspect_coverage(base: str, name: str, size: tuple[int, int], labels, payload) -> dict:
    row = timed_post(base, name, payload)
    result = row.pop("response")
    if row["code"] != 200:
        assert row["code"] in {422, 500, 503, 504} and "people" not in result, result
        row.update(error_code=result["code"], reason=result.get("reason"))
    else:
        assert set(result) == {"people"}
        for person in result["people"]:
            assert set(person) == {"bounding_box", "estimated_age_years"}
            x, y, width, height = person["bounding_box"]
            assert 0 <= x < x + width <= 1 + 1e-12
            assert 0 <= y < y + height <= 1 + 1e-12
        row.update(
            people=len(result["people"]),
            evaluated_people=sum(p["estimated_age_years"] is not None for p in result["people"]),
        )
    row["reference_people"] = len(labels)
    row["oriented_size"] = size
    report(name, **row)
    return row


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
            photo_rows.append(row)

    report(
        "people_coverage_summary",
        complete=sum(row["completed"] for row in photo_rows),
        attempted=len(photo_rows),
        detected_people=sum(row.get("people", 0) for row in photo_rows),
        evaluated_people=sum(row.get("evaluated_people", 0) for row in photo_rows),
        reference_people=sum(row["reference_people"] for row in photo_rows),
        http_p95_ms=percentile([row["ms"] for row in photo_rows], 0.95),
    )

    crowd, truth = place_faces(
        Image.new("RGB", (4000, 3000), "gray"),
        patch,
        [(56, "crowd", 480 + 149 * x, 450 + 160 * y) for x in range(9) for y in range(4)],
    )
    with crowd:
        payload = jpeg_for_display(crowd, False)
    row = inspect_coverage(base, "crowd_36", (4000, 3000), truth, payload)
    report("crowd_detection_limit", returned=row["completed"], code=row.get("error_code"))
    return payload


def coverage_near_pixel_limit(base: str, patch: Image.Image) -> None:
    width, height = 7900, 5000
    photo, truth = place_faces(
        Image.new("RGB", (width, height), "gray"),
        patch,
        list(sample_placements(width, height, (24, 48, 96))),
    )
    with photo:
        payload = jpeg_for_display(photo, False)
    row = inspect_coverage(base, "near_40mp", (width, height), truth, payload)
    report("full_image_resize_coverage", people=row.get("people"), complete=row["completed"])


def coverage_conditions(base: str, reference: Image.Image, patch: Image.Image) -> None:
    # Two overlapping face rectangles with one near the left edge.
    photo, truth = place_faces(
        Image.new("RGB", (4000, 3000), "gray"),
        patch,
        [(96, "left_edge", 48, 1400), (96, "overlap", 136, 1420)],
    )
    with photo:
        inspect_coverage(base, "edge_overlap", photo.size, truth, jpeg_for_display(photo, False))

    occluded = reference.copy()
    x, y, width, height = FACE
    ImageDraw.Draw(occluded).rectangle(
        (x, y + height // 2, x + width, y + height), fill=(127, 127, 127)
    )
    for name, photo in (
        ("frontal_reference", reference.copy()),
        ("low_light", ImageEnhance.Brightness(reference).enhance(0.2)),
        ("blur", reference.filter(ImageFilter.GaussianBlur(10))),
        ("lower_face_occluded", occluded),
    ):
        with photo:
            inspect_coverage(
                base,
                name,
                photo.size,
                [Reference(width, name, FACE)],
                jpeg_for_display(photo, False),
            )


def summarize(name: str, rows: list[dict]) -> None:
    codes = Counter(row["code"] for row in rows)
    recipients = [row for row in rows if row["code"] == 200]
    assert all(row["code"] in {200, 422, 503, 504} for row in rows), rows
    report(
        name,
        count=len(rows),
        statuses=dict(codes),
        p95_ms=percentile([row["ms"] for row in rows], 0.95),
        successful_p95_ms=percentile([row["ms"] for row in recipients], 0.95),
        completed=len(recipients),
        error_codes=dict(Counter(row["response"]["code"] for row in rows if row["code"] != 200)),
        busy_reasons=dict(
            Counter(
                row["response"].get("reason", row["response"]["code"])
                for row in rows
                if row["code"] == 503
            )
        ),
        successful_estimated_people=sum(
            p["estimated_age_years"] is not None
            for row in recipients
            for p in row["response"]["people"]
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
    parser.add_argument("--coverage-only", action="store_true")
    parser.add_argument("--near-pixel-limit", action="store_true", help="Requires extra RAM.")
    args = parser.parse_args()
    with Image.open(args.fixture) as source:
        reference = source.convert("RGB")
    ordinary = encode(reference, "JPEG")
    patch = reference.crop(PATCH)
    with server() as base:
        crowd = coverage(base, patch)
        coverage_conditions(base, reference, patch)
        if args.near_pixel_limit:
            coverage_near_pixel_limit(base, patch)
    if not args.coverage_only:
        with server() as base:
            assert_upload_caps(base)
            resource_load(base, ordinary, crowd)


if __name__ == "__main__":
    main()
