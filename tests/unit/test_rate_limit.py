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


def test_acquire_counts_until_the_limit(limiter):
    assert [limiter.acquire() for _ in range(3)] == [None, None, GLOBAL_LIMIT]
    assert limiter.requests_today == 2
    assert limiter.requests_total == 2


def test_limiter_resets_on_a_new_day(limiter, calendar):
    limiter.acquire()
    limiter.acquire()
    calendar["today"] = "2026-11-03"

    assert limiter.acquire() is None
    assert limiter.requests_today == 1
    assert limiter.requests_total == 3


def test_requests_today_resets_at_midnight_without_a_request(limiter, calendar):
    limiter.acquire()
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
        results.append(limiter.acquire())

    workers = [threading.Thread(target=acquire) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert results.count(None) == limit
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
        # A client-set entry first, then Render's entry, then an internal hop.
        ({"x-forwarded-for": "1.2.3.4, 8.8.8.8, 10.0.0.1"}, "10.0.0.2", "8.8.8.8"),
        ({"x-forwarded-for": " 9.9.9.9 "}, "10.0.0.2", "9.9.9.9"),
        ({"x-forwarded-for": "8.8.8.8, 127.0.0.1, 169.254.1.1"}, "10.0.0.2", "8.8.8.8"),
        (
            {"x-forwarded-for": "2001:4860:4860::8888, fe80::1"},
            "::1",
            "2001:4860:4860::8888",
        ),
        ({"x-forwarded-for": "10.0.0.1, 192.168.1.5"}, "192.0.2.9", "192.0.2.9"),
        ({"x-forwarded-for": "not-an-ip"}, "192.0.2.9", "192.0.2.9"),
        ({}, "192.0.2.9", "192.0.2.9"),
        ({}, None, "unknown"),
    ],
)
def test_client_ip_takes_the_rightmost_public_forwarded_address(
    headers, host, expected
):
    request = SimpleNamespace(
        headers=headers, client=SimpleNamespace(host=host) if host else None
    )

    assert client_ip(request) == expected


def test_release_gives_the_request_back_globally_and_per_client(calendar):
    limiter = DailyRequestLimiter(
        limit=10, today=lambda: calendar["today"], per_client_limit=1
    )
    day = limiter.day
    limiter.acquire("8.8.8.8")
    assert limiter.acquire("8.8.8.8") == CLIENT_LIMIT

    limiter.release("8.8.8.8", day)

    assert limiter.requests_today == 0
    assert limiter.requests_total == 0
    assert limiter.acquire("8.8.8.8") is None


def test_release_after_midnight_gives_nothing_back(calendar):
    limiter = DailyRequestLimiter(limit=10, today=lambda: calendar["today"])
    day = limiter.day
    limiter.acquire("8.8.8.8")
    calendar["today"] = "2026-11-03"
    limiter.acquire("8.8.8.8")

    limiter.release("8.8.8.8", day)

    assert limiter.requests_today == 1
    assert limiter.requests_total == 2
