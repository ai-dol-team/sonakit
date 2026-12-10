from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from time import monotonic

import structlog
from anyio import CapacityLimiter, Event, WouldBlock, move_on_after, to_thread

from sonakit.core.config import Settings
from sonakit.core.errors import CapabilityError

from .models import AgeDetectionResponse
from .resources import MIB, ResourceMonitor

logger = structlog.get_logger(__name__)
SAMPLE_SECONDS = 0.5
SCALE_UP_SECONDS = 1.0
COOLDOWN_SECONDS = 5.0


def _busy(detail: str) -> CapabilityError:
    return CapabilityError("age_busy", detail, 503)


def _worker_count() -> int:
    counts = (os.environ.get(name, "1") for name in ("GUNICORN_WORKERS", "WEB_CONCURRENCY"))
    return max([1, *(int(value) for value in counts if value.isdecimal())])


@dataclass(slots=True, eq=False)
class _Request:
    encoded_bytes: int
    pixels: int
    extra_decode_memory: bool = False
    parallel: bool = False

    @property
    def decode_bytes(self) -> int:
        # Reserve RGB/RGBA copies, arrays and per-request inference scratch space.
        bytes_per_pixel = 32 if self.extra_decode_memory else 24
        return self.encoded_bytes + 128 * MIB + bytes_per_pixel * self.pixels


class AgeAdmission:
    """Own all age request admission state for one server event loop."""

    def __init__(self, settings: Settings):
        self._fixed = settings.age_concurrency
        self._workers = _worker_count()
        self._auto = self._fixed is None and self._workers == 1
        self._uploads = CapacityLimiter(settings.age_upload_concurrency)
        self._slots = CapacityLimiter(self._fixed or 1)
        # Upload inspection and inference already hold their own admission slots.
        self.worker_threads = CapacityLimiter(math.inf)
        self._max_pending = settings.age_queue_max_requests
        self._max_pending_bytes = settings.age_queue_max_bytes
        self._queue_timeout = settings.age_queue_timeout_seconds
        self._latency_limit = 0.8 * settings.age_processing_timeout_seconds
        self._queue: deque[_Request] = deque()
        self._pending_bytes = 0
        self._active: set[_Request] = set()
        self._changed = Event()
        self._monitor = ResourceMonitor()
        self._memory_available: int | None = None
        self._next_sample = 0.0
        self._headroom_since: float | None = None
        self._cooldown_until = 0.0
        self._serial_latency: dict[tuple[int, int], float] = {}
        self._slow_samples = 0

    @contextmanager
    def upload_slot(self) -> Iterator[None]:
        try:
            self._uploads.acquire_nowait()
        except WouldBlock:
            raise _busy("Age upload capacity is busy. Retry later.") from None
        try:
            yield
        finally:
            self._uploads.release()

    def _signal(self) -> None:
        self._changed.set()
        self._changed = Event()

    def _scale(self, capacity: int, reason: str) -> None:
        if self._slots.total_tokens == capacity:
            return
        self._slots.total_tokens = capacity
        self._signal()
        logger.info("age.concurrency.changed", concurrency=capacity, reason=reason)

    def _memory_fits(self, request: _Request) -> bool:
        return self._memory_available is None or (
            request.decode_bytes + self._reserved_memory() <= self._memory_available
        )

    def _reserved_memory(self) -> int:
        return sum(item.decode_bytes for item in self._active)

    def _sample(self, now: float) -> None:
        if now < self._next_sample:
            return
        self._next_sample = now + SAMPLE_SECONDS
        resources = self._monitor.sample(now)
        if resources is not None:
            self._memory_available = resources.memory_available // self._workers
        if not self._auto:
            return

        pending = self._queue[0] if self._queue else None
        cpu = resources.cpu_utilization if resources else None
        if (
            resources is None
            or resources.cpus < 2
            or (cpu is not None and cpu >= 0.90)
            or resources.memory_available < self._reserved_memory()
        ):
            if self._slots.total_tokens > 1:
                self._cooldown_until = now + COOLDOWN_SECONDS
            self._scale(1, "resource_pressure")
            self._headroom_since = None
            return

        if (
            now < self._cooldown_until
            or pending is None
            or not self._active
            or cpu is None
            or cpu > 0.70
            or not self._memory_fits(pending)
        ):
            self._headroom_since = None
            return
        if self._headroom_since is None:
            self._headroom_since = now
        elif now - self._headroom_since >= SCALE_UP_SECONDS:
            self._scale(2, "queued_with_headroom")

    def _record_latency(
        self, request: _Request, result: AgeDetectionResponse, elapsed: float
    ) -> None:
        if not self._auto:
            return
        estimates = sum(face.estimated_age is not None for face in result.faces)
        bucket = (request.pixels.bit_length(), estimates)
        baseline = self._serial_latency.get(bucket)
        if not request.parallel and elapsed < self._latency_limit:
            self._serial_latency[bucket] = (
                elapsed if baseline is None else 0.8 * baseline + 0.2 * elapsed
            )
        slow = elapsed >= self._latency_limit or (
            request.parallel and baseline is not None and elapsed >= 1.5 * baseline
        )
        self._slow_samples = self._slow_samples + 1 if slow else 0
        if self._slow_samples >= 2:
            self._cooldown_until = monotonic() + COOLDOWN_SECONDS
            self._headroom_since = None
            self._scale(1, "processing_latency")

    def _try_start(self, request: _Request) -> bool:
        if not self._memory_fits(request):
            return False
        try:
            self._slots.acquire_on_behalf_of_nowait(request)
        except WouldBlock:
            return False
        if self._active:
            request.parallel = True
            for active in self._active:
                active.parallel = True
        self._active.add(request)
        return True

    async def _wait(self, request: _Request) -> None:
        self._sample(monotonic())
        if not self._queue and self._try_start(request):
            return
        if (
            len(self._queue) >= self._max_pending
            or self._pending_bytes + request.encoded_bytes > self._max_pending_bytes
        ):
            raise _busy("Age inference queue is full. Retry later.")

        self._queue.append(request)
        self._pending_bytes += request.encoded_bytes
        deadline = monotonic() + self._queue_timeout
        try:
            while (now := monotonic()) < deadline:
                self._sample(now)
                if self._queue[0] is request:
                    if self._try_start(request):
                        return
                    if not self._active and not self._memory_fits(request):
                        raise _busy("Insufficient memory for age inference. Retry later.")
                with move_on_after(max(0, min(deadline, self._next_sample) - now)):
                    await self._changed.wait()
            raise _busy("Age inference capacity is busy. Retry later.")
        finally:
            self._queue.remove(request)
            self._pending_bytes -= request.encoded_bytes
            if not self._queue:
                self._headroom_since = None
            self._signal()

    @asynccontextmanager
    async def _slot(self, request: _Request) -> AsyncIterator[None]:
        await self._wait(request)
        try:
            yield
        finally:
            self._active.remove(request)
            self._slots.release_on_behalf_of(request)
            self._signal()

    async def run(
        self,
        detect: Callable[[bytes], AgeDetectionResponse],
        data: bytes,
        pixels: int,
        *,
        extra_decode_memory: bool = False,
    ) -> AgeDetectionResponse:
        request = _Request(len(data), pixels, extra_decode_memory=extra_decode_memory)
        queued_at = monotonic()
        async with self._slot(request):
            started = monotonic()
            logger.info("age.inference.admitted", queue_ms=round((started - queued_at) * 1000))
            result = await to_thread.run_sync(detect, data, limiter=self.worker_threads)
            self._record_latency(request, result, monotonic() - started)
            return result
