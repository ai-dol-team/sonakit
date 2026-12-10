import anyio
import pytest
from anyio import wait_all_tasks_blocked

from sonakit.capabilities.image_age import admission
from sonakit.capabilities.image_age.admission import AgeAdmission, _Request
from sonakit.capabilities.image_age.models import AgeDetectionResponse
from sonakit.capabilities.image_age.resources import MIB, ResourceMonitor, Resources
from sonakit.core.config import Settings
from sonakit.core.errors import CapabilityError


def test_autoscaling_reduces_only_new_admission(monkeypatch):
    monkeypatch.setenv("GUNICORN_WORKERS", "1")
    monkeypatch.setenv("WEB_CONCURRENCY", "1")
    monkeypatch.setattr(admission, "SAMPLE_SECONDS", 0.01)
    monkeypatch.setattr(admission, "SCALE_UP_SECONDS", 0.02)
    cpu = 0.25
    monkeypatch.setattr(ResourceMonitor, "sample", lambda self, now: Resources(4, cpu, 1600 * MIB))

    async def exercise():
        nonlocal cpu
        scheduler = AgeAdmission(Settings(age_concurrency=None, age_queue_timeout_seconds=2))
        running = [anyio.Event() for _ in range(3)]
        finished = [anyio.Event() for _ in range(3)]
        result = AgeDetectionResponse(
            width=1,
            height=1,
            status="unknown",
            face_count=0,
            analysis_complete=True,
            reasons=[],
            faces=[],
            model_version="test",
            policy_version="test",
        )

        def detect(data):
            index = data[0]
            anyio.from_thread.run_sync(running[index].set)
            anyio.from_thread.run(finished[index].wait)
            return result

        async with anyio.create_task_group() as tasks:
            try:
                with anyio.fail_after(1):
                    tasks.start_soon(scheduler.run, detect, bytes([0]), 4_000_000)
                    await running[0].wait()
                    assert scheduler._slots.total_tokens == 1
                    tasks.start_soon(scheduler.run, detect, bytes([1]), 4_000_000)
                    await running[1].wait()
                    assert scheduler._slots.total_tokens == 2
                    cpu = 0.95
                    tasks.start_soon(scheduler.run, detect, bytes([2]), 4_000_000)
                    while scheduler._slots.total_tokens == 2:
                        await anyio.sleep(0.01)
                    assert len(scheduler._active) == 2
                    finished[0].set()
                    await wait_all_tasks_blocked()
                    assert not running[2].is_set()
                    finished[1].set()
                    await running[2].wait()
            finally:
                for event in finished:
                    event.set()

    anyio.run(exercise)


@pytest.mark.parametrize(("max_requests", "max_bytes"), [(1, 100), (8, 10)])
def test_queue_bounds_and_cancelled_waiter_releases_budget(monkeypatch, max_requests, max_bytes):
    monkeypatch.setattr(ResourceMonitor, "sample", lambda self, now: None)

    async def exercise():
        scheduler = AgeAdmission(
            Settings(
                age_concurrency=1,
                age_queue_max_requests=max_requests,
                age_queue_max_bytes=max_bytes,
            )
        )
        waiting = anyio.CancelScope()

        async def queued():
            with waiting:
                async with scheduler._slot(_Request(6, 1)):
                    pytest.fail("A queued request started before the only slot was free")

        async with scheduler._slot(_Request(1, 1)), anyio.create_task_group() as tasks:
            tasks.start_soon(queued)
            await wait_all_tasks_blocked()
            with pytest.raises(CapabilityError, match="queue is full"):
                async with scheduler._slot(_Request(5, 1)):
                    pytest.fail("The queue limit was exceeded")
            waiting.cancel()
            await wait_all_tasks_blocked()
            assert scheduler._pending_bytes == 0
            assert not scheduler._queue
        async with scheduler._slot(_Request(6, 1)):
            assert scheduler._slots.borrowed_tokens == 1

    anyio.run(exercise)


def test_large_images_reserve_memory_before_decode(monkeypatch):
    monkeypatch.setattr(ResourceMonitor, "sample", lambda self, now: Resources(4, 0.25, 1200 * MIB))

    async def exercise():
        scheduler = AgeAdmission(Settings(age_concurrency=2, age_queue_timeout_seconds=0.1))
        async with scheduler._slot(_Request(1, 38_000_000)):
            with pytest.raises(CapabilityError, match="capacity is busy"):
                async with scheduler._slot(_Request(1, 38_000_000)):
                    pytest.fail("A second large decode exceeded the available memory")
            async with scheduler._slot(_Request(1, 100_000)):
                assert scheduler._slots.borrowed_tokens == 2

    anyio.run(exercise)


def test_declared_workers_share_available_cgroup_memory(monkeypatch):
    monkeypatch.setenv("GUNICORN_WORKERS", "2")
    monkeypatch.setattr(ResourceMonitor, "sample", lambda self, now: Resources(4, 0.25, 1200 * MIB))

    async def exercise():
        scheduler = AgeAdmission(Settings())
        with pytest.raises(CapabilityError, match="Insufficient memory"):
            async with scheduler._slot(_Request(1, 38_000_000)):
                pytest.fail("A worker borrowed more than its share of the container's memory")
        async with scheduler._slot(_Request(1, 12_000_000)):
            assert scheduler._slots.borrowed_tokens == 1

    anyio.run(exercise)
