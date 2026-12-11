"""Per-instance daily request limits that reset at midnight UTC.

Two limits: a global one for all visitors (``DAILY_REQUEST_LIMIT``) and one
per client IP (``PER_IP_DAILY_LIMIT``), checked and counted together.
"""

import ipaddress
import threading
from collections.abc import Callable
from datetime import UTC, datetime

from fastapi import Request

from ..config import DAILY_REQUEST_LIMIT, PER_IP_DAILY_LIMIT

GLOBAL_LIMIT = "global"
CLIENT_LIMIT = "client"
"""Reasons ``acquire`` returns when a request is refused."""


def is_public_ip(value: str) -> bool:
    """Whether a string is a public IP address.

    Private, loopback and link-local addresses do not count.

    Args:
        value: One ``X-Forwarded-For`` entry.

    Returns:
        True for a valid public address; False otherwise (also if not an IP).
    """
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    return not (address.is_private or address.is_loopback or address.is_link_local)


def client_ip(request: Request) -> str:
    """Return the client's IP address for the per-IP limit.

    Behind Render's proxy the connection comes from the proxy, which appends
    the address it saw to ``X-Forwarded-For``. A client can put anything at
    the start of that header, but not after the proxy's entry, so the client
    is the rightmost public address in it; private, loopback and link-local
    entries (internal hops) are skipped. Without a public entry, the
    connection's own address is used.

    Args:
        request: The incoming request.

    Returns:
        The client IP, or "unknown" if neither source has one.
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    for value in reversed([part.strip() for part in forwarded.split(",")]):
        if is_public_ip(value):
            return value
    return request.client.host if request.client else "unknown"


def utc_today() -> str:
    """Return the current UTC date.

    Returns:
        The date as ``YYYY-MM-DD``.
    """
    return datetime.now(UTC).date().isoformat()


class DailyRequestLimiter:
    """Counts accepted requests and blocks new ones once a daily limit is hit.

    The ``/ask`` route runs in a thread pool, so the check and the count are
    one locked step (``acquire``): concurrent requests can
    never push the global count or one client's count past its limit.
    """

    def __init__(
        self,
        limit: int = DAILY_REQUEST_LIMIT,
        today: Callable[[], str] = utc_today,
        per_client_limit: int = PER_IP_DAILY_LIMIT,
    ) -> None:
        """Start with zero requests counted.

        Args:
            limit: Maximum number of requests per day, for all clients.
            today: Returns the current date; replaceable in tests.
            per_client_limit: Maximum number of requests per client per day.
        """
        self._limit = limit
        self._per_client_limit = per_client_limit
        self._per_client: dict[str, int] = {}
        self._today = today
        self._day = today()
        self._requests_today = 0
        self._requests_total = 0
        self._lock = threading.Lock()

    def _roll_over(self) -> None:
        """Reset today's count on a new day. Call with the lock held."""
        today = self._today()
        if today != self._day:
            self._day = today
            self._requests_today = 0
            self._per_client.clear()

    @property
    def requests_today(self) -> int:
        """Requests counted today (UTC), reset at midnight even without a request."""
        with self._lock:
            self._roll_over()
            return self._requests_today

    @property
    def requests_total(self) -> int:
        """Requests counted since the limiter was created."""
        with self._lock:
            return self._requests_total

    @property
    def day(self) -> str:
        """The current day (UTC) of the counts; pass it to ``release``."""
        with self._lock:
            self._roll_over()
            return self._day

    @property
    def per_client_limit(self) -> int:
        """Maximum number of requests per client per day."""
        return self._per_client_limit

    def acquire(self, client: str | None = None) -> str | None:
        """Count one request if both daily limits allow it, as one atomic step.

        Args:
            client: The client's key (its IP), or None to check only the
                global limit.

        Returns:
            None if the request was counted and may go ahead; otherwise why
            it was refused, ``GLOBAL_LIMIT`` or ``CLIENT_LIMIT`` (nothing is
            counted).
        """
        with self._lock:
            self._roll_over()
            if self._requests_today >= self._limit:
                return GLOBAL_LIMIT
            if client is not None:
                if self._per_client.get(client, 0) >= self._per_client_limit:
                    return CLIENT_LIMIT
                self._per_client[client] = self._per_client.get(client, 0) + 1
            self._requests_today += 1
            self._requests_total += 1
            return None

    def release(self, client: str | None, day: str) -> None:
        """Give back one request that ``acquire`` counted but that failed.

        For a request that failed before an answer was returned (model error
        or timeout). Nothing is given back if the day has changed since
        (the counts were reset anyway).

        Args:
            client: The client's key passed to ``acquire``, or None.
            day: The value of ``day`` read before ``acquire``.
        """
        with self._lock:
            self._roll_over()
            if day != self._day:
                return
            self._requests_today = max(0, self._requests_today - 1)
            self._requests_total = max(0, self._requests_total - 1)
            if client is not None and self._per_client.get(client, 0) > 0:
                self._per_client[client] -= 1
