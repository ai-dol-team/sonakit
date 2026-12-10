"""Real HTTP regression suite for an offline SonaKit Docker container.

Run inside the production image with this file mounted read-only. No development
packages, cloud calls or third-party inference APIs are used. --start-server starts
Gunicorn with the production Uvicorn worker; HTTP stays on container loopback.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw


class Suite:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.passed: list[str] = []

    def request(self, path, *, body=None, content_type=None, expected=200, request_id=True):
        headers = {}
        if request_id:
            headers["X-Request-ID"] = str(uuid4())
        if content_type:
            headers["Content-Type"] = content_type
        request = urllib.request.Request(self.base_url + path, data=body, headers=headers)
        try:
            response = self.opener.open(request, timeout=75)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = response.read()
            assert response.status == expected, (path, response.status, data[:1200])
            if request_id and expected != 400:
                assert response.headers.get("X-Request-ID") == headers["X-Request-ID"]
            return response.headers, data

    def json(self, path, payload=None, **kwargs):
        headers, body = self.request(
            path,
            body=json.dumps(payload).encode() if payload is not None else None,
            content_type="application/json" if payload is not None else None,
            **kwargs,
        )
        return headers, json.loads(body)

    def upload(self, path, data, *, fields=None, filename="source.bin", **kwargs):
        boundary = "sonakit-" + uuid4().hex
        parts = []
        for key, value in (fields or {}).items():
            values = value if isinstance(value, list) else [value]
            for item in values:
                parts.extend(
                    [
                        (
                            f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n'
                        ).encode(),
                        str(item).encode(),
                        b"\r\n",
                    ]
                )
        parts.extend(
            [
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                f'filename="{filename}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n".encode(),
                data,
                f"\r\n--{boundary}--\r\n".encode(),
            ]
        )
        return self.request(
            path,
            body=b"".join(parts),
            content_type=f"multipart/form-data; boundary={boundary}",
            **kwargs,
        )

    def case(self, name):
        self.passed.append(name)
        print("PASS " + name, flush=True)


def image_bytes(image_format="PNG", *, alpha=False):
    image = Image.new(
        "RGBA" if alpha else "RGB", (640, 360), (35, 95, 125, 100) if alpha else (35, 95, 125)
    )
    draw = ImageDraw.Draw(image)
    for x in range(0, 640, 20):
        draw.rectangle(
            (x, 50, x + 12, 300), fill=(x % 255, 120, 60, 160) if alpha else (x % 255, 120, 60)
        )
    output = io.BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


def verify_image(body, image_format, size=(640, 360)):
    with Image.open(io.BytesIO(body)) as image:
        image.load()
        assert image.format == image_format, image.format
        assert image.size == size, image.size
        assert not image.getexif()


def run(suite):
    _, health = suite.json("/api/v1/health")
    assert health == {"status": "ok"}
    _, capabilities = suite.json("/api/v1/capabilities")
    expected = {
        "image_watermark",
        "image_compression",
        "image_conversion",
        "image_nudity",
        "image_minor_detection",
        "qr_code",
        "video_thumbnail",
    }
    assert {item["name"] for item in capabilities["capabilities"]} == expected
    _, schema = suite.json("/openapi.json")
    paths = schema["paths"]
    assert len(paths) == 11
    assert "/api/v1/image/minors/detect" in paths
    suite.case("platform discovery and OpenAPI including minor screening")

    suite.upload("/api/v1/image/compress", image_bytes(), request_id=False, expected=400)
    suite.case("request ID required on existing capabilities")

    for language, text in [
        ("English", "Docker local test"),
        ("Chinese", "本地容器验证"),
        ("Czech", "Místní ověření"),
        ("German", "Lokale Prüfung"),
        ("Spanish", "Prueba local"),
        ("French", "Vérification locale"),
        ("Italian", "Verifica locale"),
        ("Japanese", "ローカル検証"),
        ("Polish", "Test lokalny"),
        ("Portuguese", "Teste local"),
        ("Russian", "Локальная проверка"),
        ("Hindi", "स्थानीय परीक्षण"),
        ("Telugu", "స్థానిక పరీక్ష"),
        ("Tamil", "உள்ளூர் சோதனை"),
    ]:
        headers, body = suite.upload(
            "/api/v1/image/watermark", image_bytes(), fields={"text": text}
        )
        verify_image(body, "PNG")
        assert headers["X-Watermark-Layout"] == "tiled"
        assert int(headers["X-Watermark-Count"]) > 0
        assert body != image_bytes()
        suite.case("multilingual watermark: " + language)
    headers, body = suite.upload(
        "/api/v1/image/watermark",
        image_bytes("WEBP", alpha=True),
        fields={
            "text": "Single",
            "layout": "single",
            "position": "top_left",
            "rotation_degrees": "0",
        },
    )
    verify_image(body, "WEBP")
    assert headers["X-Watermark-Position"] == "top_left"
    assert headers["X-Watermark-Count"] == "1"
    suite.case("single watermark and WebP transparency")

    for image_format in ("PNG", "JPEG", "WEBP"):
        source = image_bytes(image_format)
        headers, body = suite.upload("/api/v1/image/compress", source, fields={"quality": "70"})
        verify_image(body, image_format)
        assert int(headers["X-Source-Bytes"]) == len(source)
        assert int(headers["X-Output-Bytes"]) == len(body)
        assert headers["X-Output-Format"] == image_format
        suite.case("compression: " + image_format)
    for target in ("jpeg", "png", "webp"):
        headers, body = suite.upload(
            "/api/v1/image/convert",
            image_bytes("PNG", alpha=True),
            fields={"target_format": target, "background_color": "#123456"},
        )
        verify_image(body, target.upper())
        assert headers["X-Output-Format"] == target.upper()
        with Image.open(io.BytesIO(body)) as converted:
            if target in {"png", "webp"}:
                assert converted.mode == "RGBA"
                assert converted.getpixel((0, 0))[3] == 100
            else:
                assert converted.mode == "RGB"
        suite.case("conversion with transparent source: " + target)

    payload = "SonaKit Docker 离线回归 2026"
    _, qr = suite.request(
        "/api/v1/qrcode/generate",
        body=json.dumps({"text": payload}).encode(),
        content_type="application/json",
    )
    with Image.open(io.BytesIO(qr)) as image:
        assert image.format == "PNG"
    _, body = suite.upload("/api/v1/qrcode/recognize", qr)
    recognized = json.loads(body)
    assert recognized["count"] == 1
    assert recognized["codes"][0]["text"] == payload
    assert len(recognized["codes"][0]["points"]) == 4
    suite.case("QR generate and recognize Unicode round trip")
    _, body = suite.upload("/api/v1/qrcode/recognize", image_bytes(), expected=400)
    assert json.loads(body)["code"] == "qr_code_not_found"
    suite.case("no QR returns explicit not-found error")

    for image_format in ("PNG", "JPEG", "WEBP"):
        source = image_bytes(image_format, alpha=image_format != "JPEG")
        _, body = suite.upload("/api/v1/image/nudity/detect", source, fields={"min_score": "0.9"})
        detection = json.loads(body)
        assert (detection["width"], detection["height"]) == (640, 360)
        assert detection["model"] == "640m"
        assert detection["count"] == len(detection["detections"])
        headers, censored = suite.upload(
            "/api/v1/image/nudity/censor", source, fields={"min_score": "0.9"}
        )
        verify_image(censored, image_format)
        assert int(headers["X-Censored-Count"]) >= 0
        suite.case("real local NudeNet detect/censor: " + image_format)

    _, invalid = suite.upload(
        "/api/v1/image/convert", image_bytes(), fields={"target_format": "gif"}, expected=422
    )
    assert json.loads(invalid)["code"] == "validation_error"
    _, bad = suite.upload("/api/v1/image/compress", b"not an image", expected=400)
    assert json.loads(bad)["code"] == "invalid_image"
    suite.case("existing image API validation and error contract")

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            return

    with tempfile.TemporaryDirectory(prefix="sonakit-video-test-") as directory:
        clip = Path(directory) / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x360:rate=10",
                "-t",
                "4",
                "-c:v",
                "mpeg4",
                "-q:v",
                "3",
                "-movflags",
                "+faststart",
                str(clip),
            ],
            check=True,
            timeout=30,
        )
        server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), functools.partial(QuietHandler, directory=directory)
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/clip.mp4"
            for strategy in ("near_start", "random_cover"):
                headers, body = suite.request(
                    "/api/v1/video/thumbnail",
                    body=json.dumps(
                        {
                            "video_url": url,
                            "frame_selection_strategy": strategy,
                            "max_output_width": 320,
                        }
                    ).encode(),
                    content_type="application/json",
                )
                verify_image(body, "JPEG", size=(320, 180))
                assert float(headers["X-Source-Duration-Seconds"]) == 4
                assert 0 <= float(headers["X-Frame-Time-Seconds"]) < 4
                suite.case("real ffprobe/ffmpeg loopback video: " + strategy)
            _, invalid = suite.json(
                "/api/v1/video/thumbnail", {"video_url": "file:///tmp/clip.mp4"}, expected=422
            )
            assert invalid["code"] == "validation_error"
            _, missing = suite.json(
                "/api/v1/video/thumbnail",
                {"video_url": url.replace("clip.mp4", "missing.mp4")},
                expected=502,
            )
            assert missing["code"] == "video_probe_failed"
            suite.case("video URL validation and remote read failure")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:62795")
    parser.add_argument("--start-server", action="store_true")
    args = parser.parse_args()
    suite = Suite(args.base_url)
    process = None
    try:
        if args.start_server:
            port = urllib.parse.urlsplit(args.base_url).port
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
                    "--access-logfile",
                    "-",
                    "--error-logfile",
                    "-",
                    "--log-level",
                    "error",
                ],
                env={**os.environ, "SONAKIT_LOG_LEVEL": "ERROR"},
            )
        deadline = time.monotonic() + 45
        while True:
            try:
                suite.json("/api/v1/health")
                break
            except urllib.error.URLError:
                if time.monotonic() >= deadline or (process and process.poll() is not None):
                    raise RuntimeError("Actual application failed to start") from None
                time.sleep(0.1)
        run(suite)
        print(
            json.dumps(
                {"result": "passed", "case_count": len(suite.passed), "cases": suite.passed},
                ensure_ascii=False,
            ),
            flush=True,
        )
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    main()
