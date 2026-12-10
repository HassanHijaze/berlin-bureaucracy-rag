"""A per-instance daily request limit that resets at midnight UTC."""

import threading
from collections.abc import Callable
from datetime import UTC, datetime

from ..config import DAILY_REQUEST_LIMIT


def utc_today() -> str:
    """Return the current UTC date.

    Returns:
        The date as ``YYYY-MM-DD``.
    """
    return datetime.now(UTC).date().isoformat()


class DailyRequestLimiter:
    """Counts accepted requests and blocks new ones once today's limit is hit.

    The ``/ask`` route runs in a thread pool, so the check and the count are
    one locked step (``try_acquire``): concurrent requests can never push the
    count past the limit.
    """

    def __init__(
        self,
        limit: int = DAILY_REQUEST_LIMIT,
        today: Callable[[], str] = utc_today,
    ) -> None:
        """Start with zero requests counted.

        Args:
            limit: Maximum number of requests per day.
            today: Returns the current date; replaceable in tests.
        """
        self._limit = limit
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

    def try_acquire(self) -> bool:
        """Count one request if today's limit allows it, as one atomic step.

        Returns:
            True if the request was counted and may go ahead; False if
            today's limit is reached (nothing is counted).
        """
        with self._lock:
            self._roll_over()
            if self._requests_today >= self._limit:
                return False
            self._requests_today += 1
            self._requests_total += 1
            return True

    def is_exhausted(self) -> bool:
        """Check whether today's limit is reached, resetting it on a new day.

        Only a snapshot: use ``try_acquire`` to check and count together.

        Returns:
            True if no more requests are allowed today.
        """
        with self._lock:
            self._roll_over()
            return self._requests_today >= self._limit

    def record(self) -> None:
        """Count one request without checking the limit."""
        with self._lock:
            self._roll_over()
            self._requests_today += 1
            self._requests_total += 1
