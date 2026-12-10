"""In-memory cache of answers, so repeated questions skip all model calls."""

import re
import threading
from collections import OrderedDict

from ..config import ANSWER_CACHE_SIZE


def normalize_question(question: str) -> str:
    """Reduce a question to the form used as its cache key.

    Case, repeated whitespace and trailing punctuation are ignored, so
    "How long for Anmeldung?" and "how long for anmeldung" share an entry.
    Other wording differences are not merged.

    Args:
        question: The user's question.

    Returns:
        The normalised question.
    """
    return re.sub(r"\s+", " ", question).strip().rstrip("?!. ").casefold()


class AnswerCache[T]:
    """Least-recently-used store of answers, keyed by normalised question.

    Safe to share between the threads that serve API requests. The cache
    lives in memory only, so a restart or redeploy (e.g. after a corpus or
    prompt change) starts it empty.
    """

    def __init__(self, max_size: int = ANSWER_CACHE_SIZE) -> None:
        """Create an empty cache.

        Args:
            max_size: Maximum number of stored answers; 0 disables caching.
        """
        self._max_size = max_size
        self._entries: OrderedDict[tuple[str, int], T] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        """Number of stored answers."""
        return len(self._entries)

    def get(self, question: str, k: int) -> T | None:
        """Return the stored answer for a question, if there is one.

        Args:
            question: The user's question.
            k: Number of chunks the answer was generated from.

        Returns:
            The stored answer, or None.
        """
        key = (normalize_question(question), k)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def put(self, question: str, k: int, answer: T) -> None:
        """Store an answer, evicting the least recently used one if full.

        Args:
            question: The user's question.
            k: Number of chunks the answer was generated from.
            answer: The answer to store (with its sources).
        """
        if self._max_size <= 0:
            return
        key = (normalize_question(question), k)
        with self._lock:
            self._entries[key] = answer
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)
