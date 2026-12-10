from contextlib import AsyncExitStack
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
            async with scheduler.stage("image_age_batch", memory=128 * MIB, cpu=1):
                assert len(scheduler._active) == 2
            ingress.reduce(connections=0, fds=0, memory=4 * MIB)
        assert not scheduler._active

    anyio.run(exercise)


def test_retained_input_does_not_postpone_impossible_memory_rejection():
    async def exercise():
        scheduler = Scheduler(Monitor(memory=500))
        async with scheduler.stage("upload", memory=MIB) as upstream:
            with pytest.raises(CapabilityError) as exc:
                async with scheduler.stage("image_age_batch", cpu=1, memory=510 * MIB):
                    pytest.fail("Job exceeded the whole replica memory limit")
            assert exc.value.reason == "decode_memory"
            assert upstream.active
            assert not scheduler._waiting

    anyio.run(exercise)


def test_retained_buffers_reject_a_stage_that_cannot_progress():
    async def exercise():
        monitor = Monitor(memory=384)
        monitor.current = replace(monitor.current, degraded=True)
        scheduler = Scheduler(monitor)
        async with AsyncExitStack() as stack:
            for _ in range(15):
                lease = await stack.enter_async_context(
                    scheduler.stage("retained_input", memory=20 * MIB)
                )
                lease.account_buffer(20 * MIB)
            assert scheduler.available_memory == 84 * MIB
            with anyio.fail_after(0.1), pytest.raises(CapabilityError) as exc:
                async with scheduler.stage(
                    "image_age_batch",
                    cpu=1,
                    memory=128 * MIB,
                    deadline=monotonic() + 45,
                ):
                    pytest.fail("Retained inputs exceed the remaining processing budget")
            assert exc.value.reason == "decode_memory"
            assert not scheduler._waiting
        assert not scheduler._active

    anyio.run(exercise)


def test_sampled_buffers_are_not_reserved_twice():
    async def exercise():
        monitor = Monitor(memory=512)
        scheduler = Scheduler(monitor)
        async with scheduler.stage("retained_input", memory=300 * MIB) as lease:
            lease.account_buffer(300 * MIB)
            monitor.current = replace(monitor.current, memory_headroom=150 * MIB)
            scheduler.refresh(scheduler.sample_time + 0.6)
            assert scheduler.available_memory == 150 * MIB
            async with scheduler.stage("image_age_batch", cpu=1, memory=128 * MIB):
                assert len(scheduler._active) == 2
        assert not scheduler._active

    anyio.run(exercise)


def test_deadline_prediction_avoids_allocating_resources():
    async def exercise():
        scheduler = Scheduler(Monitor())
        async with scheduler.stage("active", cpu=1):
            with pytest.raises(CapabilityError) as exc:
                async with scheduler.stage("image_age_batch", cpu=1, deadline=monotonic() + 0.1):
                    pytest.fail("Job missed the prediction")
            assert exc.value.reason == "deadline_prediction"
        assert not scheduler._active and not scheduler._waiting

    anyio.run(exercise)


def test_idle_stage_rejects_when_predicted_to_miss_deadline():
    async def exercise():
        scheduler = Scheduler(Monitor())
        with pytest.raises(CapabilityError) as exc:
            async with scheduler.stage("image_age_batch", cpu=1, deadline=monotonic() + 0.1):
                pytest.fail("Job with insufficient remaining time started")
        assert exc.value.reason == "deadline_prediction"
        assert not scheduler._active

    anyio.run(exercise)


def test_queued_deadline_is_rechecked_after_execution_cost_changes():
    async def exercise():
        scheduler = Scheduler(Monitor())
        rejected = anyio.Event()

        async def head():
            async with scheduler.stage("slow", cpu=1, duration_hint=1, deadline=monotonic() + 100):
                pytest.fail("The active stage still holds the CPU")

        async def following():
            with pytest.raises(CapabilityError) as exc:
                async with scheduler.stage(
                    "following", cpu=1, duration_hint=1, deadline=monotonic() + 10
                ):
                    pytest.fail("The updated execution cost exceeds the remaining deadline")
            assert exc.value.reason == "deadline_prediction"
            rejected.set()

        async with (
            anyio.create_task_group() as tasks,
            scheduler.stage("active", cpu=1, duration_hint=0),
        ):
            tasks.start_soon(head)
            await wait_all_tasks_blocked()
            tasks.start_soon(following)
            await wait_all_tasks_blocked()
            assert len(scheduler._waiting) == 2
            scheduler._latency_factor["slow"] = 20
            scheduler.signal()
            with anyio.fail_after(0.1):
                await rejected.wait()
            assert len(scheduler._waiting) == 1
            assert scheduler._waiting[0].kind == "slow"
            tasks.cancel_scope.cancel()
        assert not scheduler._waiting and not scheduler._active

    anyio.run(exercise)


def test_wait_estimate_only_includes_preceding_queued_jobs():
    async def exercise():
        scheduler = Scheduler(Monitor())
        now = monotonic()
        first, middle, last = (
            resources.Job(name, resources.Demand(cpu=1), now + 1000, duration)
            for name, duration in (("first", 2), ("middle", 1), ("last", 100))
        )
        scheduler._waiting.extend((first, middle, last))
        first.remaining_duration_hint = 500
        assert scheduler._wait_estimate(first, now) == 0
        assert scheduler._wait_estimate(middle, now) == 2
        incoming = resources.Job("incoming", resources.Demand(cpu=1), now + 1000, 1)
        assert scheduler._wait_estimate(incoming, now) == 103

    anyio.run(exercise)


def test_remaining_work_rejects_a_request_before_its_first_batch(monkeypatch):
    async def exercise():
        scheduler = Scheduler(Monitor())
        monkeypatch.setattr(resources, "get_scheduler", lambda: scheduler)
        request = Request({"type": "http", "state": {}})
        with pytest.raises(CapabilityError) as exc:
            await resources.run_work(
                request,
                lambda: pytest.fail("This batch fits but the entire request cannot finish"),
                kind="image_age_batch",
                memory=MIB,
                duration_hint=1,
                remaining_duration_hint=20,
                deadline=monotonic() + 10,
            )
        assert exc.value.reason == "deadline_prediction"
        assert not scheduler._active and not scheduler._waiting

    anyio.run(exercise)


def test_remaining_work_does_not_inflate_observed_execution_cost(monkeypatch):
    async def exercise():
        scheduler = Scheduler(Monitor())
        clock = scheduler.sample_time
        monkeypatch.setattr(resources, "monotonic", lambda: clock)
        async with scheduler.stage(
            "image_age_batch", cpu=1, duration_hint=2, remaining_duration_hint=200
        ):
            clock += 4
        assert scheduler._latency_factor["image_age_batch"] == 2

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


@pytest.mark.parametrize("retain_output", [True, False])
@pytest.mark.parametrize("response_state", [True, False])
def test_work_can_retain_an_intermediate_buffer(monkeypatch, retain_output, response_state):
    async def exercise():
        scheduler = Scheduler(Monitor())
        monkeypatch.setattr(resources, "get_scheduler", lambda: scheduler)
        retained = []
        state = {"resource_response_leases": retained} if response_state else {}
        request = Request({"type": "http", "state": state})
        result = {"pixels": bytearray(1024)}
        returned = await resources.run_work(
            request,
            lambda: result,
            kind="image_age_detection",
            memory=MIB,
            retain_output=retain_output,
            retain_memory=lambda output: len(output["pixels"]),
        )
        assert returned is result
        if retain_output and response_state:
            assert len(retained) == 1
            lease = retained[0]
            assert lease.active and lease.detached
            assert lease.job.demand.memory == 1024
            assert lease.materialized == 1024
            assert lease.job.demand.cpu == 0
            assert scheduler._active == {lease}
            async with scheduler.stage("image_age_batch", cpu=1, memory=MIB):
                assert len(scheduler._active) == 2
            lease.release()
        else:
            assert not retained
        assert not scheduler._active

    anyio.run(exercise)


def test_small_jobs_backfill_twice_and_large_job_keeps_priority():
    async def exercise():
        scheduler = Scheduler(Monitor(memory=500))
        ran = []

        async def job(name, memory):
            async with scheduler.stage(name, memory=memory * MIB):
                ran.append(name)

        async with (
            anyio.create_task_group() as tasks,
            scheduler.stage("active", memory=300 * MIB, cpu=1),
        ):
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
            async with scheduler.stage("image_age_batch", cpu=1):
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
            scheduler.stage("image_age_batch", cpu=1),
        ):
            tasks.start_soon(pending)
            await wait_all_tasks_blocked()
            sampled_at = scheduler.sample_time + 2
            scheduler.refresh(sampled_at)
            assert scheduler._target_cpu == 1.5
            monitor.current = replace(monitor.current, cpus=0.5, pressure=True, degraded=True)
            scheduler.refresh(sampled_at + 0.6)
            assert scheduler._target_cpu == 0.5
            assert any(lease.job.kind == "image_age_batch" for lease in scheduler._active)
            scope.cancel()

    anyio.run(exercise)
