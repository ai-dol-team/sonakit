"""Exercise shared scheduling through real HTTP and CPU/memory container limits."""

from __future__ import annotations

import http.client
import json
import math
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from PIL import Image
from pillow_heif import register_heif_opener
from test_age_docker import encode, post, server


def send(base, path, data, content_type):
    request = urllib.request.Request(
        base + path, data, {"Content-Type": content_type, "X-Request-ID": str(uuid4())}
    )
    try:
        result = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        result = exc
    with result:
        code = result.status
        raw = result.read()
        body = json.loads(raw) if result.headers.get_content_type() == "application/json" else {}
        return code, body


def percentile(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1] if values else None


def main():
    register_heif_opener()
    picture = Image.open("/astronaut.png").convert("RGB")
    small = encode(picture, "JPEG")
    large = encode(picture.resize((4000, 3000)), "HEIF", quality=75)
    with tempfile.TemporaryDirectory() as directory:
        clip = Path(directory) / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=s=640x360:d=3",
                "-c:v",
                "mpeg4",
                str(clip),
            ],
            check=True,
        )
        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=directory)
        ) as origin:
            thread = threading.Thread(target=origin.serve_forever, daemon=True)
            thread.start()
            try:
                execute(origin.server_port, small, large)
            finally:
                origin.shutdown()
                thread.join()
    overload(small)


def overload(small):
    with server(SONAKIT_IMAGE_REQUEST_TIMEOUT_SECONDS="0.65") as base:
        parallel = 12
        barrier = threading.Barrier(parallel)

        def request(_):
            barrier.wait(timeout=5)
            return send(base, "/api/v1/image/minor/screen", small, "image/jpeg")

        with ThreadPoolExecutor(max_workers=parallel) as workers:
            results = list(workers.map(request, range(parallel)))
        reasons = Counter(body.get("reason") for status, body in results if status == 503)
        assert reasons["deadline_prediction"] > 0, results
        recovered, _ = send(
            base, "/api/v1/qrcode/generate", b'{"text":"scheduler recovered"}', "application/json"
        )
        assert recovered == 200
        print(json.dumps({"short_deadline_overload": dict(reasons), "recovered": recovered}))


def execute(port, small, large):
    age_url = {
        "source": {
            "type": "url",
            "url": (
                "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/"
                "skimage/data/astronaut.png"
            ),
        }
    }
    video_url = {"video_url": f"http://127.0.0.1:{port}/clip.mp4", "max_output_width": 320}
    multipart = (
        b'--mix\r\nContent-Disposition: form-data; name="file"; filename="photo.jpg"\r\n\r\n'
        + small
        + b"\r\n--mix--\r\n"
    )
    with server(SONAKIT_LOG_LEVEL="INFO") as base:
        address = base.split("://", 1)[1]
        slow = http.client.HTTPConnection(address, timeout=55)
        slow.putrequest("POST", "/api/v1/image/minor/screen")
        slow.putheader("X-Request-ID", str(uuid4()))
        slow.putheader("Content-Type", "image/jpeg")
        slow.putheader("Content-Length", "2048")
        slow.endheaders(b"partial upload")
        try:
            jobs = [
                ("age_small", "/api/v1/image/minor/screen", small, "image/jpeg"),
                ("age_large_heic", "/api/v1/image/minor/screen", large, "image/heic"),
                (
                    "age_url",
                    "/api/v1/image/minor/screen",
                    json.dumps(age_url).encode(),
                    "application/json",
                ),
                (
                    "nudity",
                    "/api/v1/image/nudity/detect",
                    multipart,
                    "multipart/form-data; boundary=mix",
                ),
                (
                    "compression",
                    "/api/v1/image/compress",
                    multipart,
                    "multipart/form-data; boundary=mix",
                ),
                (
                    "video",
                    "/api/v1/video/thumbnail",
                    json.dumps(video_url).encode(),
                    "application/json",
                ),
            ]
            rows = []
            started = time.monotonic()
            for _ in range(3):
                barrier = threading.Barrier(len(jobs))

                def request(job, barrier=barrier):
                    name, path, data, content_type = job
                    barrier.wait(timeout=10)
                    sent = time.monotonic()
                    code, body = send(base, path, data, content_type)
                    return (
                        name,
                        code,
                        body.get("reason"),
                        round((time.monotonic() - sent) * 1000),
                        (code == 200 and body.get("analysis_complete", True)),
                    )

                with ThreadPoolExecutor(max_workers=len(jobs)) as workers:
                    rows.extend(workers.map(request, jobs))
            elapsed = time.monotonic() - started
        finally:
            slow.close()
        recovered = post(base, small)[0]
        assert recovered == 200
        assert not any(code >= 500 and code != 503 for _, code, _, _, _ in rows), rows
        results = {
            "requests": len(rows),
            "status": dict(Counter(code for _, code, _, _, _ in rows)),
            "complete_per_second": round(sum(row[4] for row in rows) / elapsed, 3),
            "complete": sum(row[4] for row in rows),
            "success_p95_ms": percentile([row[3] for row in rows if row[1] == 200], 0.95),
            "success_p99_ms": percentile([row[3] for row in rows if row[1] == 200], 0.99),
            "rejected": dict(Counter(reason for _, code, reason, _, _ in rows if code == 503)),
            "memory_peak_bytes": int(Path("/sys/fs/cgroup/memory.peak").read_text()),
            "oom": Path("/sys/fs/cgroup/memory.events").read_text().splitlines(),
            "rows": rows,
            "recovered": recovered,
        }
        print(json.dumps({"shared_scheduler_result": results}), flush=True)


if __name__ == "__main__":
    main()
