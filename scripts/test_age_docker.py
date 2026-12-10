"""Test the minor screening API inside a network-isolated production container.

Mount this file and tests/fixtures/age/astronaut.png read-only into the container.
Only the Python standard library and the production Pillow dependency are required.
Each server subprocess imports the installed application and its actual model weights.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageFilter

REQUEST_ID = "4bf92f35-77b3-4daa-b3ce-929d0e0e4736"
ENDPOINT = "/api/v1/image/minors/detect"


def encode(image: Image.Image, image_format: str = "PNG", **kwargs) -> bytes:
    output = BytesIO()
    image.save(output, format=image_format, **kwargs)
    return output.getvalue()


def post(
    base: str,
    payload: bytes | None,
    *,
    request_id: str | None = REQUEST_ID,
    filename: str = "source.bin",
    content_type: str = "application/octet-stream",
):
    boundary = f"sonakit-{uuid4()}"
    body = b""
    if payload is not None:
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n'
            ).encode()
            + payload
            + b"\r\n"
        )
    body += f"--{boundary}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if request_id is not None:
        headers["X-Request-ID"] = request_id
    request = urllib.request.Request(base + ENDPOINT, body, headers, method="POST")
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response), response.headers


@contextlib.contextmanager
def server(*, log=None, **overrides):
    with socket.socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        port = port_socket.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    environment = {
        **os.environ,
        "SONAKIT_LOG_LEVEL": "ERROR",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        **overrides,
    }
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gunicorn",
            "sonakit.app:app",
            "--bind",
            f"127.0.0.1:{port}",
            "--workers",
            "1",
            "--worker-class",
            "uvicorn.workers.UvicornWorker",
            "--timeout",
            "120",
            "--log-level",
            "error",
        ],
        env=environment,
        stdout=log,
        stderr=log,
    )
    try:
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"Real application startup failed: exit {process.returncode}")
            try:
                with urllib.request.urlopen(base + "/api/v1/health", timeout=1) as response:
                    assert json.load(response) == {"status": "ok"}
                break
            except (urllib.error.URLError, TimeoutError):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Application health timed out") from None
                time.sleep(0.1)
        yield base
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def validate_success(reply, dimensions, *, expected_people=None):
    code, data, headers = reply
    assert code == 200, (code, data)
    assert headers["X-Request-ID"] == REQUEST_ID
    assert type(data["has_suspected_minor"]) is bool
    assert (data["width"], data["height"]) == dimensions
    assert data["age_threshold"] == int(os.environ.get("SONAKIT_MINOR_AGE_THRESHOLD", "18"))
    assert "mivolo-v2-e8bdd8a" in data["model_version"] and "yolov8x-onnx" in data["model_version"]
    assert "person-screening-v2" in data["policy_version"]
    people = data["persons"]
    evaluated = [p for p in people if p["estimated_age"] is not None]
    assert data["evaluated_person_count"] == len(evaluated)
    assert data["skipped_person_count"] == len(people) - len(evaluated)
    if expected_people is not None:
        assert len(people) == expected_people, data
    for person in people:
        assert person["face_box"] is not None or person["body_box"] is not None
        for name in ("face_box", "body_box"):
            box = person[name]
            if box is not None:
                x, y, width, height = box
                assert 0 <= x < x + width <= data["width"] and 0 <= y < y + height <= data["height"]
        if person["estimated_age"] is None:
            assert person["skip_reason"] in {"below_area_threshold", "no_usable_crop"}
            assert person["inference_mode"] is None
        else:
            assert 0 <= person["estimated_age"] <= 122 and person["skip_reason"] is None
            assert person["inference_mode"] in {"face_body", "face_only", "body_only"}
    assert data["has_suspected_minor"] == any(
        p["estimated_age"] < data["age_threshold"] for p in evaluated
    )
    assert "decision" not in data
    return data


def expect_error(reply, code, error):
    actual, body, headers = reply
    assert actual == code, (actual, body)
    assert body["code"] == error and "has_suspected_minor" not in body, body
    if error != "invalid_request_id":
        assert body["request_id"] == REQUEST_ID
        assert headers["X-Request-ID"] == REQUEST_ID
    return body


def run(fixture: Path):
    results = []

    def passed(name):
        results.append(name)
        print(json.dumps({"case": name, "result": "passed"}), flush=True)

    with Image.open(fixture) as source:
        photo = source.convert("RGB")
    group = Image.new("RGB", (1600, 512), "gray")
    group.paste(photo, (0, 0))
    group.paste(photo, (1024, 0))

    with server() as base:
        for image_format in ("PNG", "JPEG", "WEBP"):
            for name, image, expected in (("single", photo, 1), ("group", group, 2)):
                data = validate_success(
                    post(base, encode(image, image_format)), image.size, expected_people=expected
                )
                assert all(face["estimated_age"] is not None for face in data["persons"]), data
                passed(f"real_{name}_{image_format.lower()}")
        blank = Image.new("RGB", (320, 240), "gray")
        empty = validate_success(post(base, encode(blank)), blank.size, expected_people=0)
        assert empty["has_suspected_minor"] is False and empty["evaluated_person_count"] == 0
        passed("no_person_returns_false_with_zero_evaluated")
        for name, altered in (
            ("blur", photo.filter(ImageFilter.GaussianBlur(5))),
            ("small", photo.resize((160, 160))),
        ):
            data = validate_success(post(base, encode(altered)), altered.size)
            assert all(
                p["skip_reason"] in {None, "below_area_threshold", "no_usable_crop"}
                for p in data["persons"]
            )
            passed(f"no_extra_quality_gate_{name}")
        # The stored raster is rotated; EXIF 6 restores the original visual orientation.
        exif = Image.Exif()
        exif[274] = 6
        stored = group.transpose(Image.Transpose.ROTATE_90)
        data = validate_success(
            post(base, encode(stored, "JPEG", exif=exif)), group.size, expected_people=2
        )
        assert all(face["estimated_age"] is not None for face in data["persons"])
        passed("exif_orientation_original_coordinates")
        for name, payload, code, error in (
            ("corrupt", b"not an image", 400, "invalid_image"),
            ("empty", b"", 400, "invalid_image"),
            ("unsupported", encode(photo, "GIF"), 415, "unsupported_image_format"),
            ("oversize_upload", b"x" * (20 * 1024 * 1024 + 1), 413, "image_too_large"),
            ("oversize_dimensions", encode(Image.new("RGB", (16385, 1))), 413, "image_too_large"),
            ("oversize_pixels", encode(Image.new("RGB", (6400, 6400))), 413, "image_too_large"),
            ("missing_file", None, 422, "missing_file"),
        ):
            expect_error(post(base, payload), code, error)
            passed(name)
        animated = BytesIO()
        blank.save(
            animated,
            format="WEBP",
            save_all=True,
            append_images=[Image.new("RGB", blank.size, "white")],
            duration=100,
            loop=0,
        )
        expect_error(post(base, animated.getvalue()), 400, "invalid_image")
        passed("animated_webp_rejected")
        for request_id in (None, "not-a-uuid"):
            expect_error(
                post(base, encode(photo), request_id=request_id), 400, "invalid_request_id"
            )
        passed("request_id_required")
        with urllib.request.urlopen(base + "/openapi.json", timeout=5) as response:
            operation = json.load(response)["paths"][ENDPOINT]["post"]
        assert "503" in operation["responses"]
        assert "multipart/form-data" in operation["requestBody"]["content"]
        passed("openapi_contract")

    with server(SONAKIT_IMAGE_REQUEST_TIMEOUT_SECONDS="0.2") as base:
        reply = post(base, encode(group))
        if reply[0] == 504:
            expect_error(reply, 504, "minor_detection_timeout")
            assert "has_suspected_minor" not in reply[1] and "diagnostics" not in reply[1]
        else:
            expect_error(reply, 503, "resource_busy")
        passed("short_deadline_never_reports_complete_analysis")

    environment = {
        **os.environ,
        "SONAKIT_AGE_MODEL_DIR": "/nonexistent-sonakit-age-models",
        "SONAKIT_LOG_LEVEL": "ERROR",
        "HF_HUB_OFFLINE": "1",
    }
    failure = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sonakit.capabilities.image_minor_detection.service "
            "import validate_runtime; validate_runtime()",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert failure.returncode != 0
    assert "Age detection requires verified local models" in failure.stderr
    passed("missing_weights_fail_startup")
    print(
        json.dumps(
            {
                "result": "passed",
                "passed_cases": len(results),
                "cases": results,
                "scope": "real-model production HTTP functionality; age accuracy not evaluated",
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    run(parser.parse_args().fixture)
