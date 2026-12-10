"""Exercise still-photo input and mixed load in the installed, offline Docker image."""

from __future__ import annotations

import argparse
import http.client
import json
import math
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pillow_heif
from PIL import Image
from test_age_docker import ENDPOINT, encode, expect_error, post, server, validate_success


def heic(image: Image.Image) -> bytes:
    output = BytesIO()
    pillow_heif.encode(image.mode, image.size, image.tobytes(), output, quality=88, tile_size=512)
    return output.getvalue()


def validate_photos(base: str, image: Image.Image, photos: Path) -> None:
    patch = image.crop((150, 40, 300, 215))
    photo = Image.new("RGB", (4000, 3000), "gray")
    positions = ((950, 320), (1700, 2790), (3790, 2800))
    for point in positions:
        photo.paste(patch, point)
    for image_format, payload in (("JPEG", encode(photo, "JPEG")), ("HEIC", heic(photo))):
        result = validate_success(
            post(base, payload, filename="source.jpg", content_type="image/jpeg"),
            photo.size,
            expected_faces=3,
        )
        assert result["analysis_complete"], result
        for left, top in positions:
            assert any(
                left < x < left + 75 and top < y < top + 75
                for x, y, _, _ in (face["box"] for face in result["faces"])
            ), result
        print(
            json.dumps({"coverage": image_format, "positions": positions, "faces": 3}), flush=True
        )

    for name, size in {
        "arrow.heic": (3024, 4032),
        "pug.heic": (4032, 3024),
        "ios18.heic": (3024, 4032),
        "live.heic": (3024, 4032),
    }.items():
        payload = (photos / name).read_bytes()
        display_size = size
        reply = post(base, payload)
        if reply[0] == 200:
            result = validate_success(reply, display_size)
            assert result["analysis_complete"], (name, result)
        else:
            # Some format fixtures contain no assessable human face.
            code = reply[1].get("code")
            assert code in {"minor_detection_no_face", "minor_detection_face_quality"}, reply
            failure = expect_error(reply, 422, code)
            result = failure["diagnostics"]
            assert (result["width"], result["height"]) == display_size
        print(json.dumps({"photo": name, "size": display_size, "status": reply[0]}), flush=True)

    for name, code, error in (
        ("live.mov", 415, "unsupported_image_format"),
        ("48mp.heic", 413, "image_too_large"),
        ("multiple.heic", 400, "invalid_image"),
        ("truncated.heic", 400, "invalid_image"),
    ):
        expect_error(post(base, (photos / name).read_bytes()), code, error)
        print(json.dumps({"photo": name, "status": code}), flush=True)

    # Small TIFF with a DNG version tag exercises raw handling within the same byte limit.
    raw = BytesIO()
    image.save(raw, format="TIFF", tiffinfo={50706: b"\x01\x04\x00\x00"})
    expect_error(post(base, raw.getvalue()), 415, "unsupported_image_format")
    still = heic(image)
    expect_error(post(base, still[:8] + b"msf1" + still[12:]), 400, "invalid_image")
    print(json.dumps({"photo": "synthetic DNG and HEIF sequence", "status": [415, 400]}))


def begin_slow_upload(base: str) -> http.client.HTTPConnection:
    connection = http.client.HTTPConnection(base.split("://", 1)[1], timeout=10)
    connection.putrequest("POST", ENDPOINT)
    connection.putheader("Content-Length", "4096")
    connection.putheader("X-Request-ID", str(uuid4()))
    connection.putheader("Content-Type", "multipart/form-data; boundary=hold")
    connection.endheaders(
        b'--hold\r\nContent-Disposition: form-data; name="file"; filename="hold.heic"\r\n\r\n'
        b"unfinished"
    )
    return connection


def worker_high_water_kib() -> int:
    values = []
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            if b"gunicorn" in (path.parent / "cmdline").read_bytes():
                line = next(
                    line for line in path.read_text().splitlines() if line.startswith("VmHWM:")
                )
                values.append(int(line.split()[1]))
        except (OSError, StopIteration):
            continue
    return max(values, default=0)


def benchmark(base: str, small: bytes, large: bytes) -> None:
    slow = begin_slow_upload(base)
    try:
        time.sleep(0.15)
        started = time.monotonic()
        code, _, _ = post(base, small, request_id=str(uuid4()))
        assert code == 200
        print(json.dumps({"slow_upload_small_jpeg_ms": round((time.monotonic() - started) * 1000)}))
        results = []
        for _ in range(3):
            barrier = threading.Barrier(8)

            def request(index: int, barrier=barrier):
                kind = "HEIC" if index % 2 else "JPEG"
                barrier.wait()
                start = time.monotonic()
                request_id = str(uuid4())
                status, body, _ = post(
                    base, large if kind == "HEIC" else small, request_id=request_id
                )
                return {
                    "request_id": request_id,
                    "format": kind,
                    "status": status,
                    "ms": round((time.monotonic() - start) * 1000),
                    "complete": body.get(
                        "analysis_complete", body.get("diagnostics", {}).get("analysis_complete")
                    ),
                    "code": body.get("code"),
                }

            with ThreadPoolExecutor(max_workers=8) as pool:
                results.extend(pool.map(request, range(8)))
        for row in results:
            assert row["status"] in {200, 503} or row["code"] in {
                "minor_detection_no_face",
                "minor_detection_face_quality",
            }, row
        assert any(row["format"] == "JPEG" and row["status"] == 200 for row in results), results
        assert any(row["format"] == "HEIC" and row["status"] in {200, 422} for row in results), (
            results
        )
        times = sorted(row["ms"] for row in results)
        print(
            json.dumps(
                {
                    "mixed": results,
                    "statuses": dict(Counter(row["status"] for row in results)),
                    "http_p95_ms": times[math.ceil(0.95 * len(times)) - 1],
                    "worker_peak_rss_kib": worker_high_water_kib(),
                }
            ),
            flush=True,
        )
    finally:
        slow.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    with Image.open(args.fixture) as source:
        fixture = source.convert("RGB")
    if args.benchmark:
        with server(SONAKIT_LOG_LEVEL="INFO") as url:
            benchmark(url, encode(fixture, "JPEG"), (args.photos / "pug.heic").read_bytes())
    else:
        with server() as url:
            validate_photos(url, fixture, args.photos)
