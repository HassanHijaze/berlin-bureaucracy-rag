import re
import threading
import time
from types import SimpleNamespace

import pytest

from berlin_rag.api.rate_limit import (
    CLIENT_LIMIT,
    GLOBAL_LIMIT,
    DailyRequestLimiter,
    client_ip,
    utc_today,
)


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


def test_per_client_limit_blocks_one_client_but_not_others(calendar):
    limiter = DailyRequestLimiter(
        limit=10, today=lambda: calendar["today"], per_client_limit=2
    )

    assert limiter.acquire("1.2.3.4") is None
    assert limiter.acquire("1.2.3.4") is None
    assert limiter.acquire("1.2.3.4") == CLIENT_LIMIT
    assert limiter.acquire("5.6.7.8") is None
    # A refused request is not counted.
    assert limiter.requests_today == 3


def test_global_limit_is_checked_before_the_client_limit(calendar):
    limiter = DailyRequestLimiter(
        limit=2, today=lambda: calendar["today"], per_client_limit=5
    )
    limiter.acquire("a")
    limiter.acquire("b")

    assert limiter.acquire("c") == GLOBAL_LIMIT
    assert limiter.try_acquire("c") is False


def test_per_client_counts_reset_on_a_new_day(calendar):
    limiter = DailyRequestLimiter(
        limit=10, today=lambda: calendar["today"], per_client_limit=1
    )
    limiter.acquire("1.2.3.4")
    assert limiter.acquire("1.2.3.4") == CLIENT_LIMIT

    calendar["today"] = "2026-11-03"

    assert limiter.acquire("1.2.3.4") is None


def test_concurrent_acquires_never_exceed_the_per_client_limit():
    per_client, threads = 3, 64
    limiter = DailyRequestLimiter(
        limit=1000, today=slow_today, per_client_limit=per_client
    )
    start = threading.Barrier(threads)
    results = []

    def acquire():
        start.wait()
        results.append(limiter.acquire("1.2.3.4"))

    workers = [threading.Thread(target=acquire) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert results.count(None) == per_client
    assert results.count(CLIENT_LIMIT) == threads - per_client
    assert limiter.requests_today == per_client


@pytest.mark.parametrize(
    ("headers", "host", "expected"),
    [
        ({"x-forwarded-for": "203.0.113.7, 10.0.0.1"}, "10.0.0.2", "203.0.113.7"),
        ({"x-forwarded-for": " 198.51.100.4 "}, "10.0.0.2", "198.51.100.4"),
        ({}, "192.0.2.9", "192.0.2.9"),
        ({"x-forwarded-for": ""}, "192.0.2.9", "192.0.2.9"),
        ({}, None, "unknown"),
    ],
)
def test_client_ip_prefers_the_first_forwarded_address(headers, host, expected):
    request = SimpleNamespace(
        headers=headers, client=SimpleNamespace(host=host) if host else None
    )

    assert client_ip(request) == expected
