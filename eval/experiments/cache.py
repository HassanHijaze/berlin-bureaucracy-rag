"""On-disk caches, so every rerun is free: embeddings, reranker scores, timings.

Everything lives in one SQLite file under eval_results/experiments/cache/.
Keys are hashes of the exact text, so identical chunks in different
chunkings share their embeddings and reranker scores.
"""

import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .common import CACHE_DIR, text_hash


class CacheMiss(RuntimeError):
    """A value is not cached and the cache is in offline (cache-only) mode."""


class Store:
    """SQLite key-value store for vectors, reranker scores and timings."""

    def __init__(self, path: Path = CACHE_DIR / "cache.sqlite") -> None:
        """Open (and create) the store.

        Args:
            path: The SQLite file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS vectors (
                model TEXT, key TEXT, vector BLOB, seconds REAL,
                PRIMARY KEY (model, key));
            CREATE TABLE IF NOT EXISTS rerank (
                model TEXT, query TEXT, chunk TEXT, score REAL,
                PRIMARY KEY (model, query, chunk));
            CREATE TABLE IF NOT EXISTS rerank_time (
                model TEXT, query TEXT, scope TEXT, seconds REAL, pairs INTEGER,
                PRIMARY KEY (model, query, scope));
            """)

    def get_vectors(self, model: str, keys: list[str]) -> dict[str, np.ndarray]:
        """Cached vectors for the given keys.

        Args:
            model: Embedding model name.
            keys: Text hashes.

        Returns:
            Key -> vector for the keys that are cached.
        """
        found = {}
        for start in range(0, len(keys), 500):
            batch = keys[start : start + 500]
            marks = ",".join("?" * len(batch))
            rows = self._db.execute(
                f"SELECT key, vector FROM vectors WHERE model=? AND key IN ({marks})",
                [model, *batch],
            )
            for key, blob in rows:
                found[key] = np.frombuffer(blob, dtype=np.float32)
        return found

    def get_seconds(self, model: str, key: str) -> float | None:
        """Measured seconds stored with a vector (query embeddings only).

        Args:
            model: Embedding model name.
            key: Text hash.

        Returns:
            The seconds, or None if not measured.
        """
        row = self._db.execute(
            "SELECT seconds FROM vectors WHERE model=? AND key=?", (model, key)
        ).fetchone()
        return row[0] if row else None

    def put_vectors(
        self,
        model: str,
        items: list[tuple[str, np.ndarray]],
        seconds: float | None = None,
    ) -> None:
        """Store vectors.

        Args:
            model: Embedding model name.
            items: (text hash, vector) pairs.
            seconds: Measured call time to store with each vector, if any.
        """
        self._db.executemany(
            "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?)",
            [
                (model, key, np.asarray(v, dtype=np.float32).tobytes(), seconds)
                for key, v in items
            ],
        )
        self._db.commit()

    def get_scores(self, model: str, query: str, chunks: list[str]) -> dict:
        """Cached reranker scores of (query, chunk) pairs.

        Args:
            model: Reranker model name.
            query: Hash of the query text.
            chunks: Hashes of the chunk texts.

        Returns:
            Chunk hash -> score for the cached pairs.
        """
        found = {}
        for start in range(0, len(chunks), 500):
            batch = chunks[start : start + 500]
            marks = ",".join("?" * len(batch))
            rows = self._db.execute(
                "SELECT chunk, score FROM rerank WHERE model=? AND query=? "
                f"AND chunk IN ({marks})",
                [model, query, *batch],
            )
            found.update(dict(rows))
        return found

    def put_scores(
        self, model: str, query: str, items: list[tuple[str, float]]
    ) -> None:
        """Store reranker scores.

        Args:
            model: Reranker model name.
            query: Hash of the query text.
            items: (chunk hash, score) pairs.
        """
        self._db.executemany(
            "INSERT OR REPLACE INTO rerank VALUES (?, ?, ?, ?)",
            [(model, query, chunk, float(score)) for chunk, score in items],
        )
        self._db.commit()

    def get_time(self, model: str, query: str, scope: str) -> tuple | None:
        """Measured reranker time for a query in a scope (index id).

        Args:
            model: Reranker model name.
            query: Hash of the query text.
            scope: Usually the index id.

        Returns:
            (seconds, pairs) or None.
        """
        return self._db.execute(
            "SELECT seconds, pairs FROM rerank_time WHERE model=? AND query=? "
            "AND scope=?",
            (model, query, scope),
        ).fetchone()

    def put_time(
        self, model: str, query: str, scope: str, seconds: float, pairs: int
    ) -> None:
        """Store a measured reranker time.

        Args:
            model: Reranker model name.
            query: Hash of the query text.
            scope: Usually the index id.
            seconds: Measured seconds.
            pairs: Number of pairs scored in that time.
        """
        self._db.execute(
            "INSERT OR REPLACE INTO rerank_time VALUES (?, ?, ?, ?, ?)",
            (model, query, scope, seconds, pairs),
        )
        self._db.commit()


def openai_embed(model: str) -> Callable[[list[str]], np.ndarray]:
    """An embedding function that calls the OpenAI API (paid).

    Args:
        model: E.g. ``text-embedding-3-small``.

    Returns:
        A function from texts to a 2-D array of embeddings.
    """

    def embed(texts: list[str]) -> np.ndarray:
        from berlin_rag.openai_client import get_client

        response = get_client().embeddings.create(model=model, input=texts)
        return np.array([item.embedding for item in response.data])

    return embed


def local_embed(model: str) -> Callable[[list[str]], np.ndarray]:
    """An embedding function that runs a sentence-transformers model locally.

    Args:
        model: E.g. ``BAAI/bge-m3`` (downloaded on first use).

    Returns:
        A function from texts to a 2-D array of normalised embeddings.
    """
    loaded = {}

    def embed(texts: list[str]) -> np.ndarray:
        if "model" not in loaded:
            from sentence_transformers import SentenceTransformer

            loaded["model"] = SentenceTransformer(model)
        return loaded["model"].encode(
            texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False
        )

    return embed


def is_local(model: str) -> bool:
    """Whether an embedding model runs locally (free) rather than via the API.

    Args:
        model: Model name.

    Returns:
        True for non-OpenAI models such as ``BAAI/bge-m3``.
    """
    return not model.startswith("text-embedding-")


class Embedder:
    """Cached embeddings for one model; computes only what is missing."""

    def __init__(
        self,
        model: str,
        store: Store,
        offline: bool = False,
        embed: Callable[[list[str]], np.ndarray] | None = None,
        batch_size: int = 100,
    ) -> None:
        """Set up the embedder.

        Args:
            model: Model name.
            store: The cache.
            offline: If True, a cache miss raises ``CacheMiss`` (no calls).
            embed: The raw embedding function; chosen from the model name
                if None (tests pass a fake).
            batch_size: Texts per call for chunk embeddings.
        """
        self.model = model
        self._store = store
        self._offline = offline
        self._embed = embed or (
            local_embed(model) if is_local(model) else openai_embed(model)
        )
        self._batch_size = batch_size

    def missing(self, texts: list[str]) -> list[str]:
        """Texts whose embeddings are not cached yet.

        Args:
            texts: Texts to check.

        Returns:
            The texts without a cached vector (unique, in order).
        """
        keys = {text_hash(t): t for t in texts}
        cached = self._store.get_vectors(self.model, list(keys))
        return [t for k, t in keys.items() if k not in cached]

    def texts(self, texts: list[str]) -> np.ndarray:
        """Embeddings for many texts (chunks), computing the missing ones.

        Args:
            texts: The texts.

        Returns:
            One row per text.

        Raises:
            CacheMiss: In offline mode, if any text is not cached.
        """
        todo = self.missing(texts)
        if todo and self._offline:
            raise CacheMiss(f"{len(todo)} {self.model} embeddings are not cached")
        for start in range(0, len(todo), self._batch_size):
            batch = todo[start : start + self._batch_size]
            vectors = self._embed(batch)
            self._store.put_vectors(
                self.model,
                [(text_hash(t), v) for t, v in zip(batch, vectors, strict=True)],
            )
        cached = self._store.get_vectors(self.model, [text_hash(t) for t in texts])
        return np.vstack([cached[text_hash(t)] for t in texts])

    def query(self, text: str) -> tuple[np.ndarray, float | None]:
        """Embedding of one query, timed when it is computed.

        Args:
            text: The query text.

        Returns:
            The vector and the measured seconds of the call (None if it was
            cached without a time).

        Raises:
            CacheMiss: In offline mode, if the query is not cached.
        """
        key = text_hash(text)
        cached = self._store.get_vectors(self.model, [key])
        if key in cached:
            return cached[key], self._store.get_seconds(self.model, key)
        if self._offline:
            raise CacheMiss(f"query embedding not cached: {text[:60]!r}")
        start = time.perf_counter()
        vector = self._embed([text])[0]
        seconds = time.perf_counter() - start
        self._store.put_vectors(self.model, [(key, vector)], seconds=seconds)
        return np.asarray(vector, dtype=np.float32), seconds


class Reranker:
    """Cached cross-encoder scores; scores only pairs not seen before."""

    def __init__(
        self,
        model: str,
        store: Store,
        offline: bool = False,
        score: Callable[[str, list[str]], list[float]] | None = None,
    ) -> None:
        """Set up the reranker.

        Args:
            model: Cross-encoder name, e.g. ``BAAI/bge-reranker-v2-m3``.
            store: The cache.
            offline: If True, a cache miss raises ``CacheMiss``.
            score: Raw scoring function (tests pass a fake); defaults to the
                live app's cross-encoder scorer for this model.
        """
        self.model = model
        self._store = store
        self._offline = offline
        if score is None:
            from berlin_rag.retrieval.rerank import CrossEncoderScorer

            score = CrossEncoderScorer(model).score
        self._score = score

    def scores(
        self, query: str, texts: list[str], scope: str
    ) -> tuple[list[float], float | None]:
        """Reranker scores for (query, text) pairs, and the reranker time.

        The time is measured when pairs are scored and stored per query and
        scope; for a cached call it is scaled to the number of pairs asked.

        Args:
            query: The query text.
            texts: The candidate texts.
            scope: Where the time is stored, usually the index id.

        Returns:
            One score per text, and the seconds (None if never measured).

        Raises:
            CacheMiss: In offline mode, if any pair is not cached.
        """
        query_key = text_hash(query)
        keys = [text_hash(t) for t in texts]
        cached = self._store.get_scores(self.model, query_key, keys)
        todo = [(k, t) for k, t in zip(keys, texts, strict=True) if k not in cached]
        todo = list(dict(todo).items())
        if todo and self._offline:
            raise CacheMiss(f"{len(todo)} reranker pairs are not cached")
        if todo:
            start = time.perf_counter()
            new = self._score(query, [t for _, t in todo])
            seconds = time.perf_counter() - start
            self._store.put_scores(
                self.model, query_key, list(zip([k for k, _ in todo], new, strict=True))
            )
            self._store.put_time(self.model, query_key, scope, seconds, len(todo))
            cached.update(dict(zip([k for k, _ in todo], new, strict=True)))
        measured = self._store.get_time(self.model, query_key, scope)
        seconds = measured[0] * len(texts) / measured[1] if measured else None
        return [cached[k] for k in keys], seconds


def load_json(path: Path, default: object) -> object:
    """Read a JSON cache file, or return the default if it doesn't exist.

    Args:
        path: The file.
        default: Returned when the file is missing.

    Returns:
        The parsed content or the default.
    """
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path: Path, data: object) -> None:
    """Write a JSON cache file (UTF-8, indented).

    Args:
        path: The file.
        data: JSON-serialisable content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", "utf-8")
