from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MIB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class Resources:
    cpus: float
    cpu_utilization: float | None
    memory_available: int


def _cgroup() -> Path:
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            return Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    raise ValueError("cgroup v2 is unavailable")


def _counters(path: Path) -> dict[str, int]:
    return {
        fields[0].rstrip(":"): int(fields[1])
        for line in path.read_text().splitlines()
        if len(fields := line.split()) >= 2
    }


class ResourceMonitor:
    def __init__(self) -> None:
        self._previous: tuple[float, int, int, int] | None = None

    def sample(self, now: float) -> Resources | None:
        try:
            cgroup = _cgroup()
            cpus = float(len(os.sched_getaffinity(0)))
            available = _counters(Path("/proc/meminfo"))["MemAvailable"] * 1024
            for group in (cgroup, *cgroup.parents):
                if not group.is_relative_to("/sys/fs/cgroup"):
                    break
                cpu_max = group / "cpu.max"
                if cpu_max.exists():
                    quota, period = cpu_max.read_text().split()
                    if quota != "max":
                        cpus = min(cpus, int(quota) / int(period))
                memory_max = group / "memory.max"
                limit = memory_max.read_text().strip() if memory_max.exists() else "max"
                if limit != "max":
                    used = int((group / "memory.current").read_text())
                    inactive = _counters(group / "memory.stat").get("inactive_file", 0)
                    available = min(available, int(limit) - max(0, used - inactive))
            if cpus <= 0:
                return None
            cpu_use = _counters(cgroup / "cpu.stat")["usage_usec"]
            cpu_line = Path("/proc/stat").read_text().splitlines()[0].split()
            ticks = [int(value) for value in cpu_line[1:9]]
            current = (now, cpu_use, sum(ticks), ticks[3] + ticks[4])
        except (AttributeError, IndexError, KeyError, OSError, ValueError, ZeroDivisionError):
            self._previous = None
            return None

        previous = self._previous
        self._previous = current
        utilization = None
        if previous is not None and now > previous[0] and current[2] > previous[2]:
            group_util = (cpu_use - previous[1]) / ((now - previous[0]) * 1_000_000 * cpus)
            host_util = 1 - (current[3] - previous[3]) / (current[2] - previous[2])
            utilization = min(1.0, max(0.0, group_util, host_util))
        return Resources(cpus, utilization, max(0, available - 128 * MIB))
