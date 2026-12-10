"""Effective resource limits and pressure for the API worker and its children."""

from __future__ import annotations

import os
import re
import resource
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

MIB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ResourceSample:
    cpus: float
    memory_limit: int
    memory_headroom: int
    fds: int
    disk: int
    pressure: bool = False
    busy: bool = False
    degraded: bool = False


def _values(path: Path) -> dict[str, int]:
    return {name: int(value) for name, value, *_ in map(str.split, path.read_text().splitlines())}


def _unescape(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def _groups() -> tuple[Path, ...]:
    location = next(
        PurePosixPath(line[3:])
        for line in Path("/proc/self/cgroup").read_text().splitlines()
        if line.startswith("0::")
    )
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        if right.split()[0] != "cgroup2":
            continue
        fields = left.split()
        root = PurePosixPath(_unescape(fields[3]))
        mount = Path(_unescape(fields[4]))
        if location.is_relative_to(root):
            leaf = mount / location.relative_to(root)
        elif location == PurePosixPath("/"):
            leaf = mount
        else:
            continue
        if (leaf / "cpu.stat").is_file():
            return tuple(group for group in (leaf, *leaf.parents) if group.is_relative_to(mount))
    raise OSError("cgroup v2 is unavailable")


def _cpu_set(text: str) -> set[int]:
    cpus = set()
    for entry in text.strip().split(","):
        start, _, end = entry.partition("-")
        if start:
            cpus.update(range(int(start), int(end or start) + 1))
    return cpus


def _psi(path: Path) -> float:
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.startswith("some "):
                return float(line.split()[1].split("=")[1])
    return 0.0


def _fd_capacity() -> int:
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    return 512 if soft == resource.RLIM_INFINITY else max(0, min(512, soft - 32))


def fallback() -> ResourceSample:
    return ResourceSample(
        1.0, 512 * MIB, 384 * MIB, min(32, _fd_capacity()), 128 * MIB, degraded=True
    )


class ResourceMonitor:
    def __init__(self) -> None:
        self._groups: tuple[Path, ...] = ()
        self._previous: dict[Path, tuple[int, int]] = {}
        self._last_usage: tuple[float, int] | None = None
        self._memory_events: tuple[int, ...] = ()
        self._last: ResourceSample | None = None

    def sample(self, now: float) -> ResourceSample:
        try:
            current = self._sample_linux(now)
        except (
            AttributeError,
            IndexError,
            KeyError,
            OSError,
            StopIteration,
            ValueError,
            ZeroDivisionError,
        ):
            self._groups = ()
            self._previous = {}
            self._last_usage = None
            conservative = fallback()
            if self._last is None:
                return conservative
            last = self._last
            return ResourceSample(
                min(last.cpus, conservative.cpus),
                min(last.memory_limit, conservative.memory_limit),
                min(last.memory_headroom, conservative.memory_headroom),
                min(last.fds, conservative.fds),
                min(last.disk, conservative.disk),
                pressure=True,
                degraded=True,
            )
        self._last = current
        return current

    def _sample_linux(self, now: float) -> ResourceSample:
        if not self._groups:
            self._groups = _groups()
        leaf = self._groups[0]
        affinity = os.sched_getaffinity(0)
        cpuset = leaf / "cpuset.cpus.effective"
        if cpuset.is_file():
            affinity &= _cpu_set(cpuset.read_text())
        cpus = float(len(affinity))
        memory_limit = headroom = None
        pressure = False
        memory_events = []

        for group in self._groups:
            if (group / "cpu.max").is_file():
                quota, period = (group / "cpu.max").read_text().split()
                if quota != "max":
                    cpus = min(cpus, int(quota) / int(period))
            stats = _values(group / "cpu.stat")
            sample = (stats.get("nr_periods", 0), stats.get("nr_throttled", 0))
            if previous := self._previous.get(group):
                periods = sample[0] - previous[0]
                pressure |= periods > 0 and sample[1] - previous[1] > periods / 10
            self._previous[group] = sample
            if not (group / "memory.max").is_file():
                continue
            maximum = (group / "memory.max").read_text().strip()
            high = (group / "memory.high").read_text().strip()
            limits = [int(value) for value in (maximum, high) if value != "max"]
            if limits:
                limit = min(limits)
                used = int((group / "memory.current").read_text())
                # Reclaimable inactive files are discounted conservatively.
                reclaimable = min(
                    _values(group / "memory.stat").get("inactive_file", 0), limit // 8
                )
                available = limit - max(0, used - reclaimable) - min(128 * MIB, limit // 8)
                memory_limit = limit if memory_limit is None else min(memory_limit, limit)
                headroom = available if headroom is None else min(headroom, available)
            events = _values(group / "memory.events")
            memory_events.extend(events.get(key, 0) for key in ("high", "max", "oom", "oom_kill"))

        if cpus <= 0 or memory_limit is None or headroom is None:
            raise ValueError("A finite resource budget could not be determined.")
        pressure |= any(
            new > old for new, old in zip(memory_events, self._memory_events, strict=False)
        )
        self._memory_events = tuple(memory_events)
        pressure |= _psi(leaf / "memory.pressure") > 2.0
        used_cpu = _values(leaf / "cpu.stat")["usage_usec"]
        busy = False
        if self._last_usage is not None and now > self._last_usage[0]:
            elapsed = now - self._last_usage[0]
            busy = used_cpu - self._last_usage[1] > 850_000 * elapsed * cpus
        self._last_usage = (now, used_cpu)
        return ResourceSample(
            cpus,
            memory_limit,
            max(0, headroom),
            _fd_capacity(),
            shutil.disk_usage(tempfile.gettempdir()).free,
            pressure=pressure,
            busy=busy,
        )
