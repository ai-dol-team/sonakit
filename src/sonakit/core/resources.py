"""A shared stage scheduler for one API worker."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from time import monotonic
from typing import TypeVar

import structlog
from anyio import CapacityLimiter, Event, create_task_group, move_on_after, to_thread
from anyio.lowlevel import RunVar
from starlette.requests import Request
from starlette.responses import Response

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.core.resource_probe import MIB, ResourceMonitor

IO_IDLE_SECONDS = 15.0
CONNECT_TIMEOUT_SECONDS = 4.0
REAP_TIMEOUT_SECONDS = 3.0
SAMPLE_SECONDS = 0.5
MAX_BYPASSES = 2
logger = structlog.get_logger(__name__)
T = TypeVar("T")

# Initial execution estimates are in seconds at the requested native parallelism.
_COST = {
    "image_probe": (0.25, 0.01),
    "image_age_detection": (1.0, 0.25),
    "image_age_batch": (1.0, 0.7),
    "nudity_detect": (1.0, 0.15),
    "nudity_censor": (1.0, 0.18),
    "image_watermark": (1.0, 0.1),
    "image_compression": (1.0, 0.1),
    "image_conversion": (1.0, 0.06),
    "qr_generate": (0.5, 0.025),
    "qr_recognize": (0.75, 0.05),
    "image_source": (0.25, 0.02),
    "video_probe": (0.5, 0.1),
    "video_extract": (1.0, 0.2),
}


@dataclass(frozen=True, slots=True)
class Demand:
    memory: int = 0
    cpu: float = 0
    connections: int = 0
    fds: int = 0
    disk: int = 0


@dataclass(slots=True, eq=False)
class Job:
    kind: str
    demand: Demand
    deadline: float
    duration_hint: float
    queue_ms: int = 0
    started: float = 0
    observed: bool = False
    bypasses: int = 0
    overlapped: bool = False
    remaining_duration_hint: float = 0


class Lease:
    def __init__(self, scheduler: Scheduler, job: Job):
        self.scheduler = scheduler
        self.job = job
        self.active = True
        self.detached = False
        self.materialized = 0
        self.sample_after = 0.0

    def reduce(self, **updates: int | float | None) -> None:
        updates = {key: value for key, value in updates.items() if value is not None}
        if any(
            value < 0 or value > getattr(self.job.demand, key) for key, value in updates.items()
        ):
            raise ValueError("A lease can only be reduced.")
        self.job.demand = replace(self.job.demand, **updates)
        self.materialized = min(self.materialized, self.job.demand.memory)
        self.scheduler.signal()

    def account_buffer(self, size: int) -> None:
        self.materialized = min(size, self.job.demand.memory)
        self.sample_after = monotonic()

    def finish_stage(self) -> None:
        self.scheduler.observe(self)

    def hold_for_response(self, request: Request, *, memory: int) -> None:
        retained = request.scope.get("state", {}).get("resource_response_leases")
        if retained is None:
            return
        self.finish_stage()
        self.reduce(memory=memory, connections=0, fds=0, cpu=0, disk=0)
        self.account_buffer(memory)
        self.detached = True
        retained.append(self)

    def release(self) -> None:
        if self.active:
            self.active = False
            self.scheduler.release(self)


def busy_error(reason: str, *, retry: bool = True) -> CapabilityError:
    return CapabilityError(
        "resource_busy",
        "The service cannot schedule this stage within its resource budget.",
        503,
        reason=reason,
        retry_after=1 if retry else None,
    )


class Scheduler:
    def __init__(self, monitor: ResourceMonitor | None = None):
        self.monitor = monitor or ResourceMonitor()
        now = monotonic()
        self.sample = self.monitor.sample(now)
        self.sample_time = now
        self._target_cpu = min(1.0, self.sample.cpus)
        self._changed = Event()
        self._waiting: deque[Job] = deque()
        self._active: set[Lease] = set()
        self._latency_factor: dict[str, float] = {}
        self._recent_slow_until = 0.0
        self._growth_after = now + 1.0
        # The scheduler already owns admission to the pool.
        self.worker_threads = CapacityLimiter(math.inf)

    def signal(self) -> None:
        self._changed.set()
        self._changed = Event()

    def refresh(self, now: float) -> None:
        if now - self.sample_time < SAMPLE_SECONDS:
            return
        self.sample = self.monitor.sample(now)
        self.sample_time = now
        if self.sample.pressure or self.sample.degraded or now < self._recent_slow_until:
            self._target_cpu = max(min(1.0, self.sample.cpus), self._target_cpu / 2)
            self._growth_after = now + 3.0
        elif self._waiting and not self.sample.busy and now >= self._growth_after:
            self._target_cpu += 0.5
            self._growth_after = now + 1.0
        self._target_cpu = min(self.sample.cpus, self._target_cpu)

    @property
    def queue_limit(self) -> int:
        return max(2, min(256, int(self.sample.cpus * 8 + self.sample.memory_limit / (64 * MIB))))

    @property
    def io_bytes(self) -> int:
        return self.sample.memory_limit // 4

    @property
    def io_connections(self) -> int:
        return max(1, min(self.sample.fds // 4, self.io_bytes // (8 * MIB)))

    def _cpu(self, demand: Demand) -> float:
        return min(self.sample.cpus, demand.cpu)

    def estimate(self, job: Job) -> float:
        return job.duration_hint * self._latency_factor.get(job.kind, 1.0)

    def completion_estimate(self, job: Job) -> float:
        return (job.duration_hint + job.remaining_duration_hint) * self._latency_factor.get(
            job.kind, 1.0
        )

    def _pending_memory(self) -> int:
        return sum(
            lease.job.demand.memory
            - (
                lease.materialized
                if not self.sample.degraded and lease.sample_after < self.sample_time
                else 0
            )
            for lease in self._active
        )

    @property
    def available_memory(self) -> int:
        return max(0, self.sample.memory_headroom - self._pending_memory())

    def _fits(self, job: Job) -> bool:
        demand = job.demand
        others = [lease.job.demand for lease in self._active]
        used_cpu = sum(self._cpu(item) for item in others)
        used_connections = sum(item.connections for item in others)
        io_memory = sum(item.memory for item in others if item.connections)
        return (
            demand.memory <= self.available_memory
            and demand.disk + sum(item.disk for item in others) <= self.sample.disk
            and demand.fds + sum(item.fds for item in others) <= self.sample.fds
            and (
                not demand.connections
                or (
                    demand.connections + used_connections <= self.io_connections
                    and demand.memory + io_memory <= self.io_bytes
                )
            )
            and (
                not demand.cpu
                or (
                    used_cpu + self._cpu(demand)
                    <= max(self._target_cpu, self._cpu(demand) if used_cpu == 0 else 0) + 1e-6
                )
            )
        )

    def _next(self) -> Job | None:
        if not self._waiting:
            return None
        first = self._waiting[0]
        if self._fits(first):
            return first
        if first.bypasses >= MAX_BYPASSES:
            return None
        return next((job for job in self._waiting if self._fits(job)), None)

    def _start(self, job: Job, now: float) -> Lease:
        job.started = now
        if job.demand.cpu:
            for other in self._active:
                if other.job.demand.cpu:
                    job.overlapped = other.job.overlapped = True
        lease = Lease(self, job)
        self._active.add(lease)
        return lease

    def release(self, lease: Lease) -> None:
        self._active.remove(lease)
        self.observe(lease)
        self.signal()

    def observe(self, lease: Lease) -> None:
        job = lease.job
        if job.observed:
            return
        job.observed = True
        elapsed = monotonic() - job.started
        if job.duration_hint:
            baseline = self._latency_factor.get(job.kind)
            if not job.overlapped:
                factor = elapsed / job.duration_hint
                self._latency_factor[job.kind] = (
                    factor if baseline is None else baseline * 0.8 + factor * 0.2
                )
            elif baseline is not None and elapsed > self.estimate(job) * 2 + 0.05:
                self._recent_slow_until = monotonic() + 3.0
        logger.info(
            "resource.stage.completed",
            stage=job.kind,
            queue_ms=job.queue_ms,
            duration_ms=round(elapsed * 1000),
            initial_estimate_ms=round(job.duration_hint * 1000),
        )

    def _wait_estimate(self, job: Job, now: float) -> float:
        if not job.demand.cpu:
            return 0.0
        queued = 0.0
        for item in self._waiting:
            if item is job:
                break
            queued += self._cpu(item.demand) * self.estimate(item)
        running = sum(
            self._cpu(item.job.demand)
            * max(0.0, self.estimate(item.job) - (now - item.job.started))
            for item in self._active
        )
        return (queued + running) / max(self._target_cpu, self._cpu(job.demand))

    def _memory_unavailable(self, job: Job) -> bool:
        if job.demand.memory > self.sample.memory_limit:
            return True
        working = any(
            lease.job.demand.cpu or lease.job.demand.connections for lease in self._active
        )
        return not working and job.demand.memory > self.available_memory

    async def _acquire(self, job: Job) -> Lease:
        now = monotonic()
        queued_at = now
        self.refresh(now)
        if now >= job.deadline:
            raise busy_error("queue_timeout")
        if not self._waiting and self._fits(job):
            if now + self.completion_estimate(job) >= job.deadline:
                raise busy_error("deadline_prediction")
            return self._start(job, now)
        if job.demand.disk > self.sample.disk:
            raise busy_error("staging_space", retry=False)
        if self._memory_unavailable(job):
            raise busy_error("decode_memory", retry=False)
        if len(self._waiting) >= self.queue_limit or (
            job.demand.memory + sum(item.demand.memory for item in self._waiting)
            > 2 * self.sample.memory_limit
        ):
            raise busy_error("queue_full")
        if now + self._wait_estimate(job, now) + self.completion_estimate(job) >= job.deadline:
            raise busy_error("deadline_prediction")

        self._waiting.append(job)
        try:
            while (now := monotonic()) < job.deadline:
                self.refresh(now)
                if self._next() is job:
                    if now + self.completion_estimate(job) >= job.deadline:
                        raise busy_error("deadline_prediction")
                    if self._waiting[0] is not job:
                        self._waiting[0].bypasses += 1
                    job.queue_ms = round((now - queued_at) * 1000)
                    return self._start(job, now)
                if (
                    now + self._wait_estimate(job, now) + self.completion_estimate(job)
                    >= job.deadline
                ):
                    raise busy_error("deadline_prediction")
                if self._waiting[0] is job and self._memory_unavailable(job):
                    raise busy_error("decode_memory", retry=False)
                with move_on_after(
                    max(0, min(job.deadline, self.sample_time + SAMPLE_SECONDS) - now)
                ):
                    await self._changed.wait()
            raise busy_error("queue_timeout")
        finally:
            self._waiting.remove(job)
            self.signal()

    @asynccontextmanager
    async def stage(
        self,
        kind: str,
        *,
        memory: int = 0,
        cpu: float = 0,
        connections: int = 0,
        fds: int = 0,
        disk: int = 0,
        deadline: float | None = None,
        duration_hint: float | None = None,
        remaining_duration_hint: float = 0,
    ) -> AsyncIterator[Lease]:
        if duration_hint is None:
            duration_hint = _COST.get(kind, (1.0, 0.0))[1]
        job = Job(
            kind,
            Demand(memory, cpu, connections, fds, disk),
            deadline or math.inf,
            duration_hint,
            remaining_duration_hint=remaining_duration_hint,
        )
        lease = await self._acquire(job)
        try:
            yield lease
        finally:
            if not lease.detached:
                lease.release()


_scheduler: RunVar[Scheduler] = RunVar("resource_scheduler")


def get_scheduler() -> Scheduler:
    scheduler = _scheduler.get(None)
    if scheduler is None:
        scheduler = Scheduler()
        _scheduler.set(scheduler)
    return scheduler


def request_deadline(request: Request) -> float:
    state = request.scope.setdefault("state", {})
    if "resource_deadline" not in state:
        state["resource_deadline"] = monotonic() + get_settings().image_request_timeout_seconds
    return state["resource_deadline"]


async def run_until_disconnect(
    request: Request,
    operation: Callable[[], Awaitable[T]],
    *,
    on_disconnect: Callable[[], None] | None = None,
) -> T | Response:
    result = None
    error = None
    disconnected = False
    async with create_task_group() as tasks:

        async def watch():
            nonlocal disconnected
            while (await request.receive())["type"] != "http.disconnect":
                pass
            disconnected = True
            if on_disconnect is not None:
                on_disconnect()
            tasks.cancel_scope.cancel()

        tasks.start_soon(watch)
        try:
            result = await operation()
        except Exception as exc:
            error = exc
        finally:
            tasks.cancel_scope.cancel()
    if disconnected:
        return Response(status_code=499)
    if error is not None:
        raise error
    return result


async def run_work(
    request: Request,
    work: Callable[[], T],
    *,
    kind: str,
    memory: int,
    deadline: float | None = None,
    retain_output: bool = True,
    retain_memory: Callable[[T], int] | None = None,
    require_on_time: bool = False,
    duration_hint: float | None = None,
    remaining_duration_hint: float = 0,
) -> T:
    scheduler = get_scheduler()
    cpu = _COST[kind][0]
    deadline = deadline if deadline is not None else request_deadline(request)
    async with scheduler.stage(
        kind,
        memory=memory,
        cpu=cpu,
        deadline=deadline,
        duration_hint=duration_hint,
        remaining_duration_hint=remaining_duration_hint,
    ) as lease:
        result = await to_thread.run_sync(work, limiter=scheduler.worker_threads)
        if require_on_time and monotonic() >= deadline:
            raise CapabilityError(
                "image_processing_timeout", "Image processing exceeded the request deadline.", 504
            )
        content = getattr(result, "content", result)
        if retain_output and retain_memory is not None:
            lease.hold_for_response(request, memory=retain_memory(result))
        elif retain_output and isinstance(content, bytes) and len(content) <= memory:
            lease.hold_for_response(request, memory=len(content))
        return result
