from dataclasses import replace
from threading import Event
from time import monotonic

import anyio
import pytest
from anyio import wait_all_tasks_blocked
from starlette.requests import Request

from sonakit.core import resources
from sonakit.core.errors import CapabilityError
from sonakit.core.resource_probe import MIB, ResourceSample
from sonakit.core.resources import Scheduler


class Monitor:
    def __init__(self, *, cpus=2.0, memory=768, fds=32):
        self.current = ResourceSample(cpus, memory * MIB, memory * MIB, fds, memory * MIB)

    def sample(self, now):
        return self.current


def test_io_and_cpu_share_memory_without_holding_each_others_cpu():
    async def exercise():
        scheduler = Scheduler(Monitor())
        async with scheduler.stage("upload", memory=8 * MIB, connections=1, fds=1) as ingress:
            async with scheduler.stage("image_minor_screening", memory=128 * MIB, cpu=1):
                assert len(scheduler._active) == 2
            ingress.reduce(connections=0, fds=0, memory=4 * MIB)
        assert not scheduler._active

    anyio.run(exercise)


def test_retained_input_does_not_postpone_impossible_memory_rejection():
    async def exercise():
        scheduler = Scheduler(Monitor(memory=500))
        async with scheduler.stage("upload", memory=MIB) as upstream:
            with pytest.raises(CapabilityError) as exc:
                async with scheduler.stage("image_minor_screening", cpu=1, memory=510 * MIB):
                    pytest.fail("Job exceeded the whole replica memory limit")
            assert exc.value.reason == "decode_memory"
            assert upstream.active
            assert not scheduler._waiting

    anyio.run(exercise)


def test_deadline_prediction_avoids_allocating_resources():
    async def exercise():
        scheduler = Scheduler(Monitor())
        async with scheduler.stage("active", cpu=1):
            with pytest.raises(CapabilityError) as exc:
                async with scheduler.stage(
                    "image_minor_screening", cpu=1, deadline=monotonic() + 0.1
                ):
                    pytest.fail("Job missed the prediction")
            assert exc.value.reason == "deadline_prediction"
        assert not scheduler._active and not scheduler._waiting

    anyio.run(exercise)


def test_idle_stage_rejects_when_predicted_to_miss_deadline():
    async def exercise():
        scheduler = Scheduler(Monitor())
        with pytest.raises(CapabilityError) as exc:
            async with scheduler.stage("image_minor_screening", cpu=1, deadline=monotonic() + 0.1):
                pytest.fail("Job with insufficient remaining time started")
        assert exc.value.reason == "deadline_prediction"
        assert not scheduler._active

    anyio.run(exercise)


def test_expired_native_work_holds_lease_until_it_returns(monkeypatch):
    scheduler = Scheduler(Monitor())
    clock = scheduler.sample_time
    worker_released = Event()
    failure = []
    monkeypatch.setattr(resources, "get_scheduler", lambda: scheduler)
    monkeypatch.setattr(resources, "monotonic", lambda: clock)

    def work():
        assert worker_released.wait(timeout=2)
        return b"result"

    async def process():
        request = Request({"type": "http", "state": {"resource_response_leases": []}})
        with pytest.raises(CapabilityError) as exc:
            await resources.run_work(
                request,
                work,
                kind="qr_generate",
                memory=MIB,
                deadline=clock + 0.5,
                require_on_time=True,
            )
        failure.append(exc.value.status_code)
        assert not request.state.resource_response_leases

    async def exercise():
        nonlocal clock
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(process)
            await wait_all_tasks_blocked()
            clock += 1.0
            assert len(scheduler._active) == 1
            worker_released.set()
        assert failure == [504]
        assert not scheduler._active

    anyio.run(exercise)


def test_small_jobs_backfill_twice_and_large_job_keeps_priority():
    async def exercise():
        scheduler = Scheduler(Monitor(memory=500))
        ran = []

        async def job(name, memory):
            async with scheduler.stage(name, memory=memory * MIB):
                ran.append(name)

        async with anyio.create_task_group() as tasks, scheduler.stage("active", memory=300 * MIB):
            tasks.start_soon(job, "large", 350)
            await wait_all_tasks_blocked()
            for name in ("small-1", "small-2", "small-3"):
                tasks.start_soon(job, name, 50)
                await wait_all_tasks_blocked()
            assert ran == ["small-1", "small-2"]
        assert ran == ["small-1", "small-2", "large", "small-3"]

    anyio.run(exercise)


def test_queue_cancel_and_compute_release():
    async def exercise():
        scheduler = Scheduler(Monitor())
        scope = anyio.CancelScope()

        async def pending():
            with scope:
                async with scheduler.stage("nudity_detect", cpu=1):
                    pytest.fail("Pending job ran after cancellation")

        async with anyio.create_task_group() as tasks:
            async with scheduler.stage("image_minor_screening", cpu=1):
                tasks.start_soon(pending)
                await wait_all_tasks_blocked()
                assert len(scheduler._waiting) == 1
                scope.cancel()
                await wait_all_tasks_blocked()
                assert not scheduler._waiting
            async with scheduler.stage("qr_generate", cpu=0.5):
                assert len(scheduler._active) == 1
        assert not scheduler._active

    anyio.run(exercise)


def test_admission_grows_with_demand_and_contracts_on_resource_pressure():
    async def exercise():
        monitor = Monitor(cpus=4)
        scheduler = Scheduler(monitor)
        scope = anyio.CancelScope()

        async def pending():
            with scope:
                async with scheduler.stage("nudity_detect", cpu=1):
                    await anyio.sleep_forever()

        async with (
            anyio.create_task_group() as tasks,
            scheduler.stage("image_minor_screening", cpu=1),
        ):
            tasks.start_soon(pending)
            await wait_all_tasks_blocked()
            sampled_at = scheduler.sample_time + 2
            scheduler.refresh(sampled_at)
            assert scheduler._target_cpu == 1.5
            monitor.current = replace(monitor.current, cpus=0.5, pressure=True, degraded=True)
            scheduler.refresh(sampled_at + 0.6)
            assert scheduler._target_cpu == 0.5
            assert any(lease.job.kind == "image_minor_screening" for lease in scheduler._active)
            scope.cancel()

    anyio.run(exercise)
