import typing
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from cohere import CreateEmbedJobResponse, EmbedJob
from cohere.utils import async_wait, wait


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    async def async_sleep(self, seconds: float) -> None:
        self.sleep(seconds)


def make_job(status: str) -> EmbedJob:
    return EmbedJob.model_construct(job_id="job", status=status)


class FakeEmbedJobs:
    """Reports a job as processing until the fake clock reaches `completes_at`."""

    def __init__(self, clock: FakeClock, completes_at: float) -> None:
        self.clock = clock
        self.completes_at = completes_at
        self.polled_at: typing.List[float] = []

    def get(self, id: str) -> EmbedJob:
        self.polled_at.append(self.clock.now)
        return make_job("complete" if self.clock.now >= self.completes_at else "processing")


class FakeAsyncEmbedJobs(FakeEmbedJobs):
    async def get(self, id: str) -> EmbedJob:  # type: ignore[override]
        return super().get(id)


class TestWaitTimeout(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        patcher = patch("cohere.utils.time", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_does_not_sleep_or_poll_past_deadline(self) -> None:
        jobs = FakeEmbedJobs(self.clock, completes_at=5)

        with self.assertRaises(TimeoutError):
            wait(SimpleNamespace(embed_jobs=jobs), CreateEmbedJobResponse(job_id="job"), timeout=2, interval=10)

        self.assertEqual(self.clock.now, 2)
        self.assertEqual(jobs.polled_at, [0])

    def test_polls_each_interval_until_deadline(self) -> None:
        jobs = FakeEmbedJobs(self.clock, completes_at=100)

        with self.assertRaises(TimeoutError):
            wait(SimpleNamespace(embed_jobs=jobs), CreateEmbedJobResponse(job_id="job"), timeout=5, interval=2)

        self.assertEqual(self.clock.now, 5)
        self.assertEqual(jobs.polled_at, [0, 2, 4])

    def test_returns_job_that_completes_before_deadline(self) -> None:
        jobs = FakeEmbedJobs(self.clock, completes_at=3)

        job = wait(SimpleNamespace(embed_jobs=jobs), CreateEmbedJobResponse(job_id="job"), timeout=5, interval=2)

        self.assertEqual(job.status, "complete")
        self.assertEqual(jobs.polled_at, [0, 2, 4])


class TestAsyncWaitTimeout(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        for patcher in (
            patch("cohere.utils.time", self.clock),
            patch("cohere.utils.asyncio", SimpleNamespace(sleep=self.clock.async_sleep)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def test_does_not_sleep_or_poll_past_deadline(self) -> None:
        jobs = FakeAsyncEmbedJobs(self.clock, completes_at=5)

        with self.assertRaises(TimeoutError):
            await async_wait(
                SimpleNamespace(embed_jobs=jobs), CreateEmbedJobResponse(job_id="job"), timeout=2, interval=10
            )

        self.assertEqual(self.clock.now, 2)
        self.assertEqual(jobs.polled_at, [0])

    async def test_polls_each_interval_until_deadline(self) -> None:
        jobs = FakeAsyncEmbedJobs(self.clock, completes_at=100)

        with self.assertRaises(TimeoutError):
            await async_wait(
                SimpleNamespace(embed_jobs=jobs), CreateEmbedJobResponse(job_id="job"), timeout=5, interval=2
            )

        self.assertEqual(self.clock.now, 5)
        self.assertEqual(jobs.polled_at, [0, 2, 4])
