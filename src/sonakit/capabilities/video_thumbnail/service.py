from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import logging
import math
import random
import shutil
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter
from typing import Literal
from urllib.parse import urlsplit

import aiohttp
from anyio import CancelScope, fail_after, to_thread
from fastapi import Request
from yarl import URL

from sonakit.capabilities.video_thumbnail.models import VideoThumbnailRequest
from sonakit.core.config import Settings, get_settings
from sonakit.core.errors import CapabilityError
from sonakit.core.resources import (
    CONNECT_TIMEOUT_SECONDS,
    IO_IDLE_SECONDS,
    REAP_TIMEOUT_SECONDS,
    get_scheduler,
)

logger = logging.getLogger(__name__)

FrameStrategy = Literal["near_start", "random_early_window", "random_cover"]
MIB = 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 256 * 1024
DOWNLOAD_BUFFER_BYTES = 2 * MIB
PROBE_OUTPUT_BYTES = 64 * 1024
FRAME_OUTPUT_BYTES = 8 * MIB
JPEG_QUALITY = 3


@dataclass(frozen=True, slots=True)
class VideoThumbnail:
    content: bytes
    frame_time_seconds: float
    strategy: FrameStrategy
    duration_seconds: float


@dataclass(frozen=True, slots=True)
class VideoProbe:
    duration: float
    width: int
    height: int


class VideoThumbnailService:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._random = random.SystemRandom()

    async def create_thumbnail(
        self, request: VideoThumbnailRequest, *, http_request: Request | None = None
    ) -> VideoThumbnail:
        url_metadata = _url_metadata(request.video_url)
        timeout = self._settings.video_thumbnail_total_timeout_seconds
        deadline = monotonic() + timeout
        if http_request is not None:
            deadline = min(deadline, getattr(http_request.state, "resource_deadline", deadline))
        try:
            with fail_after(max(0, deadline - monotonic())):
                async with self._stage_source(request.video_url, deadline) as source:
                    return await self._create_thumbnail(
                        request, source, url_metadata, deadline, http_request
                    )
        except TimeoutError as exc:
            raise _deadline_error() from exc

    @asynccontextmanager
    async def _stage_source(self, url: str, deadline: float) -> AsyncIterator[str]:
        scheduler = get_scheduler()
        maximum = self._settings.video_thumbnail_max_source_bytes
        async with AsyncExitStack() as storage:
            with TemporaryDirectory(prefix="sonakit-video-") as directory:
                path = Path(directory) / "video.source"
                async with scheduler.stage(
                    "video_download",
                    memory=DOWNLOAD_BUFFER_BYTES,
                    connections=1,
                    fds=2,
                    deadline=deadline,
                ):
                    await self._download_source(url, path, maximum, deadline, storage)
                yield str(path)

    async def _download_source(
        self, url: str, path: Path, maximum: int, deadline: float, storage: AsyncExitStack
    ) -> None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise _deadline_error()
        timeout = aiohttp.ClientTimeout(
            total=remaining,
            connect=min(CONNECT_TIMEOUT_SECONDS, remaining),
            sock_read=min(IO_IDLE_SECONDS, remaining),
        )
        try:
            source = URL(url, encoded=True)
            if source.raw_host is not None and not source.raw_host.isascii():
                source = source.with_host(source.raw_host)
            async with (
                aiohttp.ClientSession(
                    timeout=timeout,
                    auto_decompress=False,
                    trust_env=False,
                    cookie_jar=aiohttp.DummyCookieJar(),
                    headers={"Accept-Encoding": "identity"},
                ) as session,
                session.get(source, max_redirects=3) as response,
            ):
                if (
                    response.status != 200
                    or response.headers.get("Content-Encoding", "identity").lower().strip()
                    != "identity"
                ):
                    raise _download_error()
                length = response.content_length
                if length is not None and length > maximum:
                    raise _source_too_large()
                scheduler = get_scheduler()
                reserved = (
                    length
                    if length is not None
                    else min(
                        maximum,
                        scheduler.sample.disk,
                        max(0, scheduler.sample.memory_headroom - DOWNLOAD_BUFFER_BYTES),
                    )
                )
                # Staged data can be charged as memory by tmpfs or cgroup page-cache accounting.
                disk = await storage.enter_async_context(
                    scheduler.stage(
                        "video_staging", memory=reserved, disk=reserved, deadline=deadline
                    )
                )
                received = 0
                with path.open("wb") as destination:
                    async for chunk in response.content.iter_chunked(DOWNLOAD_CHUNK_BYTES):
                        received += len(chunk)
                        if received > maximum:
                            raise _source_too_large()
                        if received > reserved:
                            if length is None:
                                raise CapabilityError(
                                    "resource_busy",
                                    "Insufficient capacity to stage the video.",
                                    503,
                                    reason="staging_capacity",
                                )
                            raise _download_error()
                        await to_thread.run_sync(destination.write, chunk)
                if received == 0 or (length is not None and length != received):
                    raise _download_error()
                disk.reduce(memory=received, disk=received)
                disk.account_buffer(received)
        except TimeoutError as exc:
            if monotonic() >= deadline:
                raise _deadline_error() from exc
            raise CapabilityError(
                "video_download_timed_out", "Video download timed out.", 504
            ) from exc
        except (aiohttp.ClientError, ValueError):
            # aiohttp exceptions can contain the source URL and its signed parameters.
            raise _download_error() from None
        except OSError as exc:
            if exc.errno in {errno.ENOSPC, errno.EDQUOT}:
                raise CapabilityError(
                    "resource_busy",
                    "Insufficient space to stage the video.",
                    503,
                    reason="disk_capacity",
                ) from None
            raise _download_error() from None

    async def _create_thumbnail(
        self,
        request: VideoThumbnailRequest,
        source: str,
        url_metadata: dict[str, str],
        deadline: float,
        http_request: Request | None,
    ) -> VideoThumbnail:
        probe = await self._probe_source(source, url_metadata, deadline)
        duration_seconds = probe.duration
        candidates = self._build_candidates(request, duration_seconds)
        last_error: CapabilityError | None = None
        for second, strategy in candidates:
            try:
                content = await self._extract_frame(
                    source,
                    second,
                    request.max_output_width,
                    url_metadata,
                    deadline,
                    probe,
                    http_request,
                )
            except CapabilityError as error:
                if error.status_code in {503, 504}:
                    raise
                last_error = error
                logger.warning(
                    "event=video_thumbnail.attempt_failed host=%s url_hash=%s "
                    "frame_time_seconds=%.3f "
                    "strategy=%s code=%s",
                    url_metadata["host"],
                    url_metadata["url_hash"],
                    second,
                    strategy,
                    error.code,
                )
                continue

            logger.info(
                "event=video_thumbnail.completed host=%s url_hash=%s frame_time_seconds=%.3f "
                "strategy=%s duration_seconds=%.3f output_bytes=%d",
                url_metadata["host"],
                url_metadata["url_hash"],
                second,
                strategy,
                duration_seconds,
                len(content),
            )
            return VideoThumbnail(content, second, strategy, duration_seconds)

        if last_error is not None:
            raise last_error
        raise CapabilityError("video_thumbnail_failed", "No video frame could be extracted.", 502)

    async def _probe_source(
        self,
        source: str,
        url_metadata: dict[str, str],
        deadline: float,
    ) -> VideoProbe:
        started_at = perf_counter()
        async with get_scheduler().stage(
            "video_probe", cpu=1, memory=96 * MIB, fds=6, deadline=deadline
        ):
            with Path(source).open("rb") as staged:
                source_fd = staged.fileno()
                process = await self._start_process(
                    "ffprobe",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "fd",
                    "-threads",
                    "1",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "format=duration:stream=width,height",
                    "-of",
                    "json",
                    "-fd",
                    str(source_fd),
                    "fd:",
                    source_fd=source_fd,
                )
            stdout, _ = await self._communicate(process, deadline, PROBE_OUTPUT_BYTES)
        if process.returncode != 0:
            raise CapabilityError("video_probe_failed", "The video could not be probed.", 502)

        try:
            payload = json.loads(stdout.decode("utf-8"))
            duration_seconds = float((payload.get("format") or {}).get("duration"))
            stream = payload["streams"][0]
            width, height = int(stream["width"]), int(stream["height"])
        except (UnicodeDecodeError, TypeError, ValueError, KeyError, IndexError) as exc:
            raise CapabilityError(
                "video_duration_unavailable", "Video duration is unavailable.", 502
            ) from exc

        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise CapabilityError("video_duration_invalid", "Video duration is invalid.", 422)
        if duration_seconds > self._settings.video_thumbnail_max_duration_seconds:
            raise CapabilityError(
                "video_duration_exceeded",
                "Video duration exceeds the allowed limit.",
                422,
            )
        if width <= 0 or height <= 0:
            raise CapabilityError("video_dimensions_invalid", "Video dimensions are invalid.", 422)

        logger.info(
            "event=video_thumbnail.probed host=%s url_hash=%s duration_seconds=%.3f "
            "duration_ms=%.3f",
            url_metadata["host"],
            url_metadata["url_hash"],
            duration_seconds,
            (perf_counter() - started_at) * 1000,
        )
        return VideoProbe(duration_seconds, width, height)

    async def _extract_frame(
        self,
        source: str,
        second: float,
        max_output_width: int,
        url_metadata: dict[str, str],
        deadline: float,
        probe: VideoProbe,
        http_request: Request | None,
    ) -> bytes:
        width = min(max(320, max_output_width), self._settings.video_thumbnail_max_output_width)
        coarse_seek = max(0.0, second - min(1.5, second * 0.5))
        fine_seek = max(0.0, second - coarse_seek)
        pixels = probe.width * probe.height
        memory = 96 * MIB + pixels * 32 + FRAME_OUTPUT_BYTES
        async with get_scheduler().stage(
            "video_extract", cpu=1, memory=memory, fds=6, deadline=deadline
        ) as lease:
            with Path(source).open("rb") as staged:
                source_fd = staged.fileno()
                process = await self._start_process(
                    "ffmpeg",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "fd,pipe",
                    "-filter_threads",
                    "1",
                    "-ss",
                    f"{coarse_seek:.3f}",
                    "-threads",
                    "1",
                    "-max_pixels",
                    str(pixels),
                    "-fd",
                    str(source_fd),
                    "-i",
                    "fd:",
                    "-ss",
                    f"{fine_seek:.3f}",
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale='min(iw,{width})':-2",
                    "-q:v",
                    str(JPEG_QUALITY),
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "-threads",
                    "1",
                    "pipe:1",
                    source_fd=source_fd,
                )
            stdout, stderr = await self._communicate(process, deadline, FRAME_OUTPUT_BYTES)
            if process.returncode != 0 or not stdout:
                raise CapabilityError(
                    "video_thumbnail_failed", "A video frame could not be extracted.", 502
                )
            if http_request is not None:
                lease.hold_for_response(http_request, memory=len(stdout))

        logger.debug(
            "event=video_thumbnail.frame_extracted host=%s url_hash=%s frame_time_seconds=%.3f "
            "output_width=%d output_bytes=%d stderr_bytes=%d",
            url_metadata["host"],
            url_metadata["url_hash"],
            second,
            width,
            len(stdout),
            len(stderr),
        )
        return stdout

    async def _start_process(
        self, binary: str, *arguments: str, source_fd: int
    ) -> asyncio.subprocess.Process:
        starting = asyncio.create_task(
            asyncio.create_subprocess_exec(
                binary,
                *arguments,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                pass_fds=(source_fd,),
            )
        )
        try:
            return await asyncio.shield(starting)
        except asyncio.CancelledError:
            with CancelScope(shield=True), suppress(OSError):
                await self._terminate_process(await starting)
            raise
        except FileNotFoundError as exc:
            raise CapabilityError(
                "video_processor_unavailable",
                f"Required video processor '{binary}' is unavailable.",
                503,
            ) from exc

    async def _communicate(
        self,
        process: asyncio.subprocess.Process,
        deadline: float,
        stdout_limit: int,
    ) -> tuple[bytes, bytes]:
        remaining_seconds = deadline - monotonic()
        if remaining_seconds <= 0:
            await self._terminate_process(process)
            raise _deadline_error()

        assert process.stdout is not None and process.stderr is not None
        stdout = asyncio.create_task(_read_output(process.stdout, stdout_limit))
        stderr = asyncio.create_task(_read_output(process.stderr, PROBE_OUTPUT_BYTES))
        try:
            with fail_after(remaining_seconds):
                output, diagnostics = await asyncio.gather(stdout, stderr)
                await process.wait()
            return output, diagnostics
        except BaseException:
            with CancelScope(shield=True):
                for reader in (stdout, stderr):
                    reader.cancel()
                await asyncio.gather(stdout, stderr, return_exceptions=True)
                await self._terminate_process(process)
            raise

    @staticmethod
    async def _terminate_process(process: asyncio.subprocess.Process) -> None:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        reaping = asyncio.create_task(process.communicate())
        try:
            await asyncio.wait_for(asyncio.shield(reaping), timeout=REAP_TIMEOUT_SECONDS)
        except TimeoutError:
            logger.warning("event=video_thumbnail.process_reap_delayed")
            await reaping

    def _build_candidates(
        self,
        request: VideoThumbnailRequest,
        duration_seconds: float,
    ) -> list[tuple[float, FrameStrategy]]:
        if request.frame_selection_strategy == "random_cover":
            return self._build_random_cover_candidates(request, duration_seconds)
        return self._build_near_start_candidates(request, duration_seconds)

    def _build_near_start_candidates(
        self,
        request: VideoThumbnailRequest,
        duration_seconds: float,
    ) -> list[tuple[float, FrameStrategy]]:
        candidates: list[tuple[float, FrameStrategy]] = []
        if request.prefer_first_frame:
            candidates.extend([(0.1, "near_start"), (0.3, "near_start"), (0.5, "near_start")])

        early_window = min(
            max(0.6, request.fallback_random_window_seconds),
            self._settings.video_thumbnail_max_random_window_seconds,
            max(0.6, duration_seconds * 0.1),
            duration_seconds,
        )
        if early_window > 0:
            second = self._random.uniform(0.1, early_window)
            candidates.append((second, "random_early_window"))
        return self._normalize_candidates(candidates, duration_seconds)

    def _build_random_cover_candidates(
        self,
        request: VideoThumbnailRequest,
        duration_seconds: float,
    ) -> list[tuple[float, FrameStrategy]]:
        min_second = duration_seconds * request.random_min_ratio
        max_second = duration_seconds * request.random_max_ratio
        if max_second - min_second < 0.2:
            return [(self._safe_second(duration_seconds * 0.5, duration_seconds), "random_cover")]

        segment_size = (max_second - min_second) / request.random_candidate_count
        candidates: list[tuple[float, FrameStrategy]] = []
        for index in range(request.random_candidate_count):
            start = min_second + (segment_size * index)
            end = (
                max_second if index == request.random_candidate_count - 1 else start + segment_size
            )
            candidates.append((self._random.uniform(start, end), "random_cover"))

        candidates.append(((min_second + max_second) * 0.5, "random_cover"))
        candidates.append((min(0.5, duration_seconds * 0.25), "near_start"))
        return self._normalize_candidates(candidates, duration_seconds)

    def _normalize_candidates(
        self,
        candidates: list[tuple[float, FrameStrategy]],
        duration_seconds: float,
    ) -> list[tuple[float, FrameStrategy]]:
        normalized: list[tuple[float, FrameStrategy]] = []
        seen: set[float] = set()
        for second, strategy in candidates:
            safe_second = self._safe_second(second, duration_seconds)
            if safe_second not in seen:
                seen.add(safe_second)
                normalized.append((safe_second, strategy))
        return normalized or [(self._safe_second(0.1, duration_seconds), "near_start")]

    @staticmethod
    def _safe_second(second: float, duration_seconds: float) -> float:
        return round(min(max(0.0, second), max(0.0, duration_seconds - 0.05)), 3)


def _url_metadata(video_url: str) -> dict[str, str]:
    parsed = urlsplit(video_url)
    return {
        "host": parsed.hostname or "unknown",
        "url_hash": hashlib.sha256(video_url.encode("utf-8")).hexdigest()[:12],
    }


def _deadline_error() -> CapabilityError:
    return CapabilityError(
        "video_thumbnail_deadline_exceeded",
        "Video thumbnail request exceeded its total processing deadline.",
        504,
    )


def _download_error() -> CapabilityError:
    return CapabilityError("video_probe_failed", "The video could not be downloaded.", 502)


def _source_too_large() -> CapabilityError:
    return CapabilityError(
        "video_source_too_large", "The video exceeds the source size limit.", 413
    )


async def _read_output(stream: asyncio.StreamReader, maximum: int) -> bytes:
    data = bytearray()
    while chunk := await stream.read(min(64 * 1024, maximum - len(data) + 1)):
        data.extend(chunk)
        if len(data) > maximum:
            raise CapabilityError(
                "video_output_too_large", "The video processor exceeded its output limit.", 502
            )
    return bytes(data)


def validate_runtime() -> None:
    missing = [binary for binary in ("ffmpeg", "ffprobe") if shutil.which(binary) is None]
    if missing:
        raise RuntimeError(f"Video thumbnail capability requires: {', '.join(missing)}")
