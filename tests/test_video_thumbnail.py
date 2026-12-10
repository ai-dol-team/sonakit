from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from time import monotonic

import anyio
import pytest
from aiohttp import web
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image

from sonakit.capabilities.video_thumbnail import module
from sonakit.capabilities.video_thumbnail import service as video_thumbnail_runtime
from sonakit.capabilities.video_thumbnail.models import VideoThumbnailRequest
from sonakit.capabilities.video_thumbnail.router import video_thumbnail_service
from sonakit.capabilities.video_thumbnail.service import (
    VideoProbe,
    VideoThumbnail,
    VideoThumbnailService,
    validate_runtime,
)
from sonakit.core.config import Settings
from sonakit.core.errors import CapabilityError
from sonakit.core.resources import get_scheduler


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(module.router, prefix=f"/api/v1{module.prefix}")

    @app.exception_handler(CapabilityError)
    async def handle_capability_error(_request: Request, exc: CapabilityError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "detail": exc.detail},
        )

    with TestClient(app) as test_client:
        yield test_client


def test_thumbnail_returns_jpeg_and_frame_metadata(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def create_thumbnail(_: VideoThumbnailRequest, **kwargs) -> VideoThumbnail:
        return VideoThumbnail(b"jpeg-bytes", 12.345, "random_cover", 60.0)

    monkeypatch.setattr(video_thumbnail_service, "create_thumbnail", create_thumbnail)
    response = client.post(
        "/api/v1/video/thumbnail",
        json={
            "video_url": "https://media.example.com/video.mp4",
            "frame_selection_strategy": "random_cover",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["content-disposition"] == 'inline; filename="thumbnail.jpg"'
    assert response.headers["x-frame-time-seconds"] == "12.345"
    assert response.headers["x-frame-strategy"] == "random_cover"
    assert response.headers["x-source-duration-seconds"] == "60.000"
    assert response.content == b"jpeg-bytes"


@pytest.mark.parametrize(
    "payload",
    [
        {"video_url": "file:///tmp/video.mp4"},
        {"video_url": "https://media.example.com/video.mp4", "max_output_width": 200},
        {
            "video_url": "https://media.example.com/video.mp4",
            "random_min_ratio": 0.9,
            "random_max_ratio": 0.2,
        },
        {"video_url": "https://media.example.com/video.mp4", "unexpected": True},
    ],
)
def test_thumbnail_rejects_invalid_request(client: TestClient, payload: dict[str, object]) -> None:
    response = client.post("/api/v1/video/thumbnail", json=payload)

    assert response.status_code == 422


def test_thumbnail_reports_missing_processor(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def create_thumbnail(_: VideoThumbnailRequest, **kwargs) -> VideoThumbnail:
        raise CapabilityError(
            "video_processor_unavailable",
            "Required video processor 'ffprobe' is unavailable.",
            503,
        )

    monkeypatch.setattr(video_thumbnail_service, "create_thumbnail", create_thumbnail)
    response = client.post(
        "/api/v1/video/thumbnail",
        json={"video_url": "https://media.example.com/video.mp4"},
    )

    assert response.status_code == 503
    assert response.json()["code"] == "video_processor_unavailable"


def test_thumbnail_reports_remote_processing_failure(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def create_thumbnail(_: VideoThumbnailRequest, **kwargs) -> VideoThumbnail:
        raise CapabilityError(
            "video_thumbnail_failed", "A video frame could not be extracted.", 502
        )

    monkeypatch.setattr(video_thumbnail_service, "create_thumbnail", create_thumbnail)
    response = client.post(
        "/api/v1/video/thumbnail",
        json={"video_url": "https://media.example.com/video.mp4"},
    )

    assert response.status_code == 502
    assert response.json()["code"] == "video_thumbnail_failed"


def test_thumbnail_runtime_requires_both_processors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video_thumbnail_runtime.shutil, "which", lambda _: None)

    with pytest.raises(RuntimeError, match="ffmpeg, ffprobe"):
        validate_runtime()


@asynccontextmanager
async def staged_test_source(*_):
    yield "/tmp/staged-clip"


@pytest.mark.anyio
async def test_thumbnail_retries_candidate_frames_after_extraction_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = VideoThumbnailService()
    request = VideoThumbnailRequest(video_url="https://media.example.com/video.mp4")
    attempts: list[float] = []

    async def probe_source(_: str, __: dict[str, str], ___: float) -> VideoProbe:
        return VideoProbe(duration=10.0, stream_index=0, decode_pixels=640 * 512)

    async def extract_frame(
        source: str,
        second: float,
        *_,
    ) -> bytes:
        assert source == "/tmp/staged-clip"
        attempts.append(second)
        if len(attempts) == 1:
            raise CapabilityError("video_thumbnail_failed", "Frame unavailable.", 502)
        return b"jpeg"

    monkeypatch.setattr(service, "_stage_source", staged_test_source)
    monkeypatch.setattr(service, "_probe_source", probe_source)
    monkeypatch.setattr(service, "_extract_frame", extract_frame)
    result = await service.create_thumbnail(request)

    assert len(attempts) == 2
    assert result.content == b"jpeg"
    assert result.strategy == "near_start"


@pytest.mark.anyio
async def test_thumbnail_does_not_retry_after_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    service = VideoThumbnailService()
    request = VideoThumbnailRequest(video_url="https://media.example.com/video.mp4")
    attempts = 0

    async def probe_source(_: str, __: dict[str, str], ___: float) -> VideoProbe:
        return VideoProbe(duration=10.0, stream_index=0, decode_pixels=640 * 512)

    async def extract_frame(
        *_,
    ) -> bytes:
        nonlocal attempts
        attempts += 1
        raise CapabilityError("video_thumbnail_timed_out", "Video frame extraction timed out.", 504)

    monkeypatch.setattr(service, "_stage_source", staged_test_source)
    monkeypatch.setattr(service, "_probe_source", probe_source)
    monkeypatch.setattr(service, "_extract_frame", extract_frame)

    with pytest.raises(CapabilityError, match="timed out") as error:
        await service.create_thumbnail(request)

    assert error.value.status_code == 504
    assert attempts == 1


@pytest.mark.anyio
async def test_thumbnail_deadline_covers_capacity_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    class SlowScheduler:
        @asynccontextmanager
        async def stage(self, *args, **kwargs):
            await anyio.sleep_forever()
            yield

    monkeypatch.setattr(video_thumbnail_runtime, "get_scheduler", SlowScheduler)
    service = VideoThumbnailService(Settings(video_thumbnail_total_timeout_seconds=1))
    with pytest.raises(CapabilityError, match="total processing deadline") as error:
        await service.create_thumbnail(
            VideoThumbnailRequest(video_url="https://media.example.com/video.mp4")
        )

    assert error.value.status_code == 504


@pytest.mark.anyio
async def test_thumbnail_timeout_cleanup_tolerates_exited_process() -> None:
    class ExitedProcess:
        stdout = asyncio.StreamReader()
        stderr = asyncio.StreamReader()
        returncode = None

        def kill(self) -> None:
            raise ProcessLookupError

        async def wait(self) -> int:
            return 0

    process = ExitedProcess()
    process.stdout.feed_eof()
    process.stderr.feed_eof()
    await VideoThumbnailService._terminate_process(process)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_processor_drains_diagnostics_without_rejecting_output() -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import sys; sys.stderr.buffer.write(b'x' * 150000); sys.stdout.buffer.write(b'jpeg')",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    output, diagnostics = await VideoThumbnailService()._communicate(
        process, monotonic() + 5, 4, "extract", {}
    )

    assert output == b"jpeg"
    assert process.returncode == 0
    assert diagnostics.total_bytes == 150_000
    assert (
        diagnostics.dropped_bytes == 150_000 - 2 * video_thumbnail_runtime.DIAGNOSTIC_SAMPLE_BYTES
    )


@pytest.mark.anyio
@pytest.mark.parametrize("fallback_succeeds", [True, False])
async def test_thumbnail_reduces_size_once_after_jpeg_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback_succeeds: bool
) -> None:
    service = VideoThumbnailService()
    source = tmp_path / "staged.mp4"
    source.touch()
    jpeg = b"\xff\xd8image\xff\xd9"
    attempts: list[tuple[str, str, str, str]] = []
    processes: list[asyncio.subprocess.Process] = []
    monkeypatch.setattr(video_thumbnail_runtime, "FRAME_OUTPUT_BYTES", len(jpeg))

    async def start_process(binary: str, *args: str, source_fd: int) -> asyncio.subprocess.Process:
        assert binary == "ffmpeg"
        seek = args.index("-ss")
        fine_seek = args.index("-ss", seek + 1)
        attempts.append(
            (
                args[seek + 1],
                args[fine_seek + 1],
                args[args.index("-q:v") + 1],
                args[args.index("-vf") + 1],
            )
        )
        fits = fallback_succeeds and len(attempts) == 2
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(bytes.fromhex(sys.argv[1]) * int(sys.argv[2]))",
            (jpeg if fits else b"x").hex(),
            "1" if fits else "150000",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        processes.append(process)
        return process

    async def probe_source(*_) -> VideoProbe:
        return VideoProbe(duration=10.0, stream_index=0, decode_pixels=640 * 512)

    monkeypatch.setattr(service, "_start_process", start_process)
    monkeypatch.setattr(service, "_probe_source", probe_source)
    request = VideoThumbnailRequest(video_url="https://media.example.com/video.mp4")
    if fallback_succeeds:
        result = await service._create_thumbnail(request, str(source), {}, monotonic() + 5, None)
        assert result.content == jpeg
    else:
        with pytest.raises(CapabilityError) as error:
            await service._create_thumbnail(request, str(source), {}, monotonic() + 5, None)
        assert error.value.status_code == 502
        assert error.value.code == "video_output_too_large"

    first, fallback = attempts
    assert first[:2] == fallback[:2]
    assert int(fallback[2]) > int(first[2])
    assert "iw*0.75" in fallback[3] and "ih*0.75" in fallback[3]
    assert all(process.returncode is not None for process in processes)


@pytest.mark.anyio
@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg unavailable"
)
async def test_portrait_h264_uses_probed_stream_and_respects_output_bounds(tmp_path: Path) -> None:
    source = tmp_path / "portrait.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=1080x1920:d=0.5",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=1920x1200:d=0.5",
            "-map",
            "0:v",
            "-map",
            "1:v",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "ultrafast",
            str(source),
        ],
        check=True,
        timeout=10,
    )
    service = VideoThumbnailService(Settings(video_thumbnail_max_output_height=1440))

    async def origin(_request):
        return web.FileResponse(source)

    async with video_origin(origin) as url:
        result = await service.create_thumbnail(VideoThumbnailRequest(video_url=url))

    with Image.open(BytesIO(result.content)) as image:
        assert image.size == (810, 1440)
        red, green, blue = image.getpixel((0, 0))
        assert blue > 200 and red < 20 and green < 20


@asynccontextmanager
async def video_origin(handler):
    app = web.Application()
    app.router.add_get("/sample", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        _, port = runner.addresses[0]
        yield f"http://127.0.0.1:{port}/sample"
    finally:
        await runner.cleanup()


@pytest.mark.anyio
async def test_slow_origin_leaves_shared_cpu_available_and_uses_staged_storage() -> None:
    waiting = anyio.Event()
    resume = anyio.Event()
    service = VideoThumbnailService(Settings(video_thumbnail_max_source_bytes=6))
    paths = []

    async def origin(request):
        assert request.raw_path == "/sample?key=%2F%2b"
        response = web.StreamResponse(headers={"Content-Length": "6"})
        await response.prepare(request)
        await response.write(b"abc")
        waiting.set()
        await resume.wait()
        await response.write(b"def")
        return response

    async def download(url):
        async with service._stage_source(url, monotonic() + 3) as source:
            staged = Path(source)
            assert staged.read_bytes() == b"abcdef"
            paths.append(staged)

    async with video_origin(origin) as url, anyio.create_task_group() as jobs:
        jobs.start_soon(download, f"{url}?key=%2F%2b")
        try:
            with anyio.fail_after(1):
                await waiting.wait()
                async with get_scheduler().stage("qr_generate", cpu=1, deadline=monotonic() + 0.5):
                    assert not paths
        finally:
            resume.set()
    assert len(paths) == 1 and not paths[0].exists()


@pytest.mark.anyio
async def test_staged_video_rejects_an_oversized_chunked_response() -> None:
    async def origin(request):
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b"abcdef")
        return response

    service = VideoThumbnailService(Settings(video_thumbnail_max_source_bytes=5))
    async with video_origin(origin) as url:
        with pytest.raises(CapabilityError) as error:
            async with service._stage_source(url, monotonic() + 3):
                pytest.fail("oversized file reached FFprobe")
    assert error.value.status_code == 413
    assert error.value.code == "video_source_too_large"


def test_random_cover_candidates_stay_within_requested_window() -> None:
    service = VideoThumbnailService()
    request = VideoThumbnailRequest(
        video_url="https://media.example.com/video.mp4",
        frame_selection_strategy="random_cover",
        random_min_ratio=0.2,
        random_max_ratio=0.8,
        random_candidate_count=3,
    )

    candidates = service._build_candidates(request, 100.0)

    assert len(candidates) >= 4
    assert all(0 <= second < 100 for second, _ in candidates)
    assert any(strategy == "random_cover" for _, strategy in candidates)
