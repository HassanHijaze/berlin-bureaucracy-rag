import re
import threading
import time

import pytest

from berlin_rag.api.rate_limit import DailyRequestLimiter, utc_today


@pytest.fixture
def calendar():
    return {"today": "2026-11-02"}


@pytest.fixture
def limiter(calendar):
    return DailyRequestLimiter(limit=2, today=lambda: calendar["today"])


def test_utc_today():
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", utc_today())


def test_limiter_blocks_after_the_limit(limiter):
    results = []
    for _ in range(3):
        results.append(limiter.is_exhausted())
        limiter.record()

    assert results == [False, False, True]


def test_limiter_resets_on_a_new_day(limiter, calendar):
    limiter.record()
    limiter.record()
    calendar["today"] = "2026-11-03"

    assert limiter.is_exhausted() is False
    assert limiter.requests_today == 0
    assert limiter.requests_total == 2


def test_try_acquire_counts_until_the_limit(limiter):
    assert [limiter.try_acquire() for _ in range(3)] == [True, True, False]
    assert limiter.requests_today == 2
    assert limiter.requests_total == 2


def test_requests_today_resets_at_midnight_without_a_request(limiter, calendar):
    limiter.try_acquire()
    calendar["today"] = "2026-11-03"

    assert limiter.requests_today == 0


def slow_today():
    # Widens the gap between checking and counting, where requests used to race.
    time.sleep(0.005)
    return "2026-11-02"


def test_concurrent_acquires_never_exceed_the_limit():
    limit, threads = 10, 64
    limiter = DailyRequestLimiter(limit=limit, today=slow_today)
    start = threading.Barrier(threads)
    results = []

    def acquire():
        start.wait()
        results.append(limiter.try_acquire())

    workers = [threading.Thread(target=acquire) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert results.count(True) == limit
    assert limiter.requests_today == limit
