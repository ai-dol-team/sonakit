"""Exercise shared scheduling through real HTTP and CPU/memory container limits."""

from __future__ import annotations

import argparse
import http.client
import json
import math
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from PIL import Image
from pillow_heif import register_heif_opener
from test_age_docker import ENDPOINT, encode, server

PHOTO_URL = (
    "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png"
)
CGROUP = Path("/sys/fs/cgroup")


@dataclass(frozen=True)
class Job:
    name: str
    path: str
    data: bytes
    media_type: str
    estimation: bool = False


@dataclass(frozen=True)
class Result:
    name: str
    request_id: str
    status: int
    reason: str | None
    elapsed_ms: int
    complete: bool
    estimation: bool


def send(base: str, job: Job) -> Result:
    request_id = str(uuid4())
    request = urllib.request.Request(
        base + job.path, job.data, {"Content-Type": job.media_type, "X-Request-ID": request_id}
    )
    started = time.monotonic()
    try:
        response = urllib.request.urlopen(request, timeout=65)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        raw = response.read()
        payload = (
            json.loads(raw) if response.headers.get_content_type() == "application/json" else {}
        )
        body = payload if isinstance(payload, dict) else {}
        return Result(
            job.name,
            request_id,
            response.status,
            body.get("reason") or body.get("code"),
            round((time.monotonic() - started) * 1000),
            response.status == 200 and (not job.estimation or isinstance(body.get("people"), list)),
            job.estimation,
        )


def percentile(values, quantile):
    return sorted(values)[math.ceil(len(values) * quantile) - 1] if values else None


def summarize(rows: list[Result], elapsed: float) -> dict:
    successful = [row.elapsed_ms for row in rows if row.status == 200]
    complete = sum(row.complete for row in rows)
    screen = [row for row in rows if row.estimation]
    return {
        "requests": len(rows),
        "elapsed_seconds": round(elapsed, 3),
        "status": dict(Counter(row.status for row in rows)),
        "complete_per_second": round(complete / elapsed, 3),
        "complete": complete,
        "complete_fraction": round(complete / len(rows), 4),
        "estimation_http_200": sum(row.status == 200 for row in screen),
        "estimation_complete": sum(row.complete for row in screen),
        "estimation_errors": dict(Counter(row.reason for row in screen if row.status != 200)),
        "success_p95_ms": percentile(successful, 0.95),
        "success_p99_ms": percentile(successful, 0.99),
        "all_p95_ms": percentile([row.elapsed_ms for row in rows], 0.95),
        "all_p99_ms": percentile([row.elapsed_ms for row in rows], 0.99),
        "rejected": dict(Counter(row.reason for row in rows if row.status == 503)),
    }


def load(base: str, jobs: list[Job], concurrency: int, *, burst: bool = False):
    barrier = threading.Barrier(concurrency) if burst else None

    def request(job):
        if barrier is not None:
            barrier.wait(timeout=10)
        return send(base, job)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as workers:
        rows = list(workers.map(request, jobs))
    return rows, summarize(rows, time.monotonic() - started)


def stage_timings(log_path: Path, rows: list[Result]) -> dict:
    by_id = {row.request_id: row for row in rows}
    durations = defaultdict(list)
    queues = defaultdict(list)
    estimates = defaultdict(list)
    attempted = defaultdict(list)
    for line in log_path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        row = by_id.get(event.get("request_id"))
        if row is None:
            continue
        event_name = event.get("event")
        if event_name in {"resource.stage.completed", "age.stage.completed"}:
            stage = event["stage"]
        elif event_name == "age.image.decoded":
            stage = "decode"
        else:
            continue
        for key in (stage, f"{stage}/{row.name}"):
            durations[key].append(event["duration_ms"])
            if "queue_ms" in event:
                queues[key].append(event["queue_ms"])
            if "initial_estimate_ms" in event:
                estimates[key].append(event["initial_estimate_ms"])
            if "attempted" in event:
                attempted[key].append(event["attempted"])

    return {
        stage: {
            "samples": len(samples),
            "duration_p50_ms": percentile(samples, 0.50),
            "duration_p95_ms": percentile(samples, 0.95),
            **({"queue_p95_ms": percentile(queues[stage], 0.95)} if queues[stage] else {}),
            **(
                {"initial_estimate_p50_ms": percentile(estimates[stage], 0.50)}
                if estimates[stage]
                else {}
            ),
            **({"attempted_faces": dict(Counter(attempted[stage]))} if attempted[stage] else {}),
        }
        for stage, samples in sorted(durations.items())
    }


def group(picture: Image.Image, faces: int) -> bytes:
    canvas = Image.new("RGB", (picture.width * faces, picture.height))
    for index in range(faces):
        canvas.paste(picture, (index * picture.width, 0))
    return encode(canvas, "JPEG")


def workload(picture: Image.Image, port: int, detection_path: str) -> list[Job]:
    small = encode(picture, "JPEG")
    large = encode(picture.resize((4000, 3000)), "HEIF", quality=75)
    multipart = (
        b'--mix\r\nContent-Disposition: form-data; name="file"; filename="photo.jpg"\r\n\r\n'
        + small
        + b"\r\n--mix--\r\n"
    )
    age_url = {"source": {"type": "url", "url": PHOTO_URL}}
    video_url = {"video_url": f"http://127.0.0.1:{port}/clip.mp4", "max_output_width": 320}
    return [
        Job("small_jpeg", detection_path, small, "image/jpeg", estimation=True),
        Job("large_heic", detection_path, large, "image/heic", estimation=True),
        Job(
            "public_url",
            detection_path,
            json.dumps(age_url).encode(),
            "application/json",
            estimation=True,
        ),
        Job("group_two", detection_path, group(picture, 2), "image/jpeg", estimation=True),
        Job("group_four", detection_path, group(picture, 4), "image/jpeg", estimation=True),
        Job(
            "nudity",
            "/api/v1/image/nudity/detect",
            multipart,
            "multipart/form-data; boundary=mix",
        ),
        Job("video", "/api/v1/video/thumbnail", json.dumps(video_url).encode(), "application/json"),
        Job(
            "compression",
            "/api/v1/image/compress",
            multipart,
            "multipart/form-data; boundary=mix",
        ),
    ]


def hold_upload(base: str, detection_path: str) -> http.client.HTTPConnection:
    slow = http.client.HTTPConnection(base.split("://", 1)[1], timeout=55)
    slow.putrequest("POST", detection_path)
    slow.putheader("X-Request-ID", str(uuid4()))
    slow.putheader("Content-Type", "image/jpeg")
    slow.putheader("Content-Length", "2048")
    slow.endheaders(b"partial upload")
    return slow


def cgroup_counters(name: str) -> Counter[str]:
    lines = (CGROUP / name).read_text().splitlines()
    return Counter({key: int(value) for key, value in (line.split() for line in lines)})


def run_benchmark(args, directory: Path, jobs: list[Job]) -> dict:
    memory_before = cgroup_counters("memory.events")
    cpu_before = cgroup_counters("cpu.stat")
    steady_log = directory / "sustained.log"
    with steady_log.open("w") as log, server(log=log, SONAKIT_LOG_LEVEL="INFO") as base:
        # Warm the observed inference path and measure single- and multi-face requests in isolation.
        serial_jobs = [job for job in jobs if job.name in {"small_jpeg", "group_two", "group_four"}]
        serial = [send(base, job) for _ in range(args.serial_rounds) for job in serial_jobs]
        assert all(row.complete for row in serial), serial

        # Keep a single slow upload alive alongside the first part of the sustained load.
        slow = hold_upload(base, args.detection_path)
        try:
            steady_rows, sustained = load(base, jobs * args.rounds, args.concurrency)
        finally:
            slow.close()
        steady_recovery = send(base, jobs[0])
        assert steady_recovery.complete, steady_recovery
    sustained["recovered"] = asdict(steady_recovery)
    sustained["stages"] = stage_timings(steady_log, steady_rows)
    sustained["rows"] = [asdict(row) for row in steady_rows]

    burst_log = directory / "burst.log"
    with (
        burst_log.open("w") as log,
        server(
            log=log,
            SONAKIT_LOG_LEVEL="INFO",
            SONAKIT_IMAGE_REQUEST_TIMEOUT_SECONDS=str(args.burst_budget),
        ) as base,
    ):
        burst_rows, burst = load(
            base, [jobs[0]] * args.burst_concurrency, args.burst_concurrency, burst=True
        )
        recovery_request = Job(
            "recovery",
            "/api/v1/qrcode/generate",
            b'{"text":"scheduler recovered"}',
            "application/json",
        )
        recovery = send(base, recovery_request)
        assert recovery.complete, recovery
    burst["recovered"] = asdict(recovery)
    burst["stages"] = stage_timings(burst_log, burst_rows)
    burst["rows"] = [asdict(row) for row in burst_rows]
    return {
        "cpu_max": (CGROUP / "cpu.max").read_text().strip(),
        "cpu_stat_delta": dict(cgroup_counters("cpu.stat") - cpu_before),
        "memory_max_bytes": int((CGROUP / "memory.max").read_text()),
        "memory_peak_bytes": int((CGROUP / "memory.peak").read_text()),
        "memory_events_delta": {
            name: value - memory_before[name]
            for name, value in cgroup_counters("memory.events").items()
        },
        "serial_estimation": {
            "stages": stage_timings(steady_log, serial),
            "rows": [asdict(row) for row in serial],
        },
        "sustained": sustained,
        "burst": burst,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--detection-path", default=ENDPOINT, help="Image detection path on the tested image."
    )
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--serial-rounds", type=int, default=3)
    parser.add_argument("--burst-concurrency", type=int, default=12)
    parser.add_argument("--burst-budget", type=float, default=0.65)
    args = parser.parse_args()
    if min(args.rounds, args.concurrency, args.serial_rounds, args.burst_concurrency) < 1:
        parser.error("Round and concurrency counts must be positive.")

    register_heif_opener()
    fixture = Path("/astronaut.png")
    with Image.open(fixture) as source:
        picture = source.convert("RGB")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        clip = directory / "clip.mp4"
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
                jobs = workload(picture, origin.server_port, args.detection_path)
                results = run_benchmark(args, directory, jobs)
            finally:
                origin.shutdown()
                thread.join()
        report = {
            "configuration": vars(args),
            "fixture_sha256": sha256(fixture.read_bytes()).hexdigest(),
            "photo_url": PHOTO_URL,
            **results,
        }
        print(json.dumps({"shared_scheduler_result": report}), flush=True)
        events = results["memory_events_delta"]
        assert events["oom"] == events["oom_kill"] == 0, events


if __name__ == "__main__":
    main()
