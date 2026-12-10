"""Qdrant as the vector store for the semantic search step.

The collection is built from the cached chunk vectors (no embedding calls)
and searched exactly with cosine distance, so it returns the same scores as
the in-memory numpy search. Fusion normalises the semantic scores over all
chunks, so a search returns a score for every chunk, not only the best few.

Point IDs are uuid5 values derived from each chunk's ``chunk_id``, so a
chunk keeps its ID when other chunks are added, removed or reordered.
"""

import logging
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from ..config import QDRANT_PATH, VECTOR_STORE
from ..corpus.descriptions import chunk_key, search_text
from .embeddings import corpus_fingerprint

logger = logging.getLogger(__name__)

MEMORY = ":memory:"
# Points are uploaded in batches: each point's vector is a Python list
# (~75 KB for 3,072 floats), so all 663 at once would add ~50 MB to the
# startup peak; 64 per batch keeps it at ~5 MB.
UPLOAD_BATCH_SIZE = 64
COLLECTION_PREFIX = "chunks_"
# Part of the collection name, so collections with position IDs are rebuilt.
POINT_ID_SCHEME = "uuid5"
# Fixed namespace: the same chunk_id always gives the same point ID.
POINT_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "berlin-bureaucracy-rag/chunks")


def point_id(chunk: dict) -> str:
    """The Qdrant point ID of a chunk, derived from its ``chunk_id``.

    Args:
        chunk: A corpus chunk.

    Returns:
        A uuid5 string that depends only on the chunk's file, index and text.
    """
    return str(uuid.uuid5(POINT_ID_NAMESPACE, chunk_key(chunk)))


def chunk_payload(chunk: dict) -> dict[str, str]:
    """The payload stored with a chunk's point.

    Args:
        chunk: A corpus chunk: ``[file]``, then ``[heading]``, then the text.

    Returns:
        ``chunk_id``, ``file``, ``language``, ``section``, ``text`` and
        ``description`` (empty if the chunk has none).
    """
    text = chunk["text"]
    lines = text.split("\n")
    section = lines[1].strip("[]") if len(lines) > 1 else ""
    searched = search_text(chunk)
    description = searched[: -len(text) - 1] if searched != text else ""
    return {
        "chunk_id": chunk_key(chunk),
        "file": chunk["source"],
        # Statutes are named *_en_* or *_de_*; VAB files and pages are German.
        "language": "en" if "_en_" in chunk["source"] else "de",
        "section": section,
        "text": text,
        "description": description,
    }


class QdrantStore:
    """A Qdrant collection of the chunk vectors, searched exactly by cosine."""

    def __init__(
        self,
        chunks: list[dict],
        vectors: np.ndarray,
        location: Path | str,
        rebuild: bool = False,
    ) -> None:
        """Open the collection, building it from the vectors if needed.

        The collection name contains the corpus fingerprint and the point ID
        scheme, so changed chunks, descriptions, embedding model or IDs get
        a new collection.

        Args:
            chunks: Corpus chunks, in index order.
            vectors: One embedding per chunk, in the same order.
            location: A local-mode folder, or ``":memory:"``.
            rebuild: If True, delete every chunk collection in the location
                (including old ones) and build this one again.

        Raises:
            ValueError: If two chunks have the same point ID.
        """
        self._size = len(chunks)
        self._collection = (
            f"{COLLECTION_PREFIX}{corpus_fingerprint(chunks)}_{POINT_ID_SCHEME}"
        )
        self._positions = {point_id(chunk): index for index, chunk in enumerate(chunks)}
        if len(self._positions) != self._size:
            raise ValueError("Two chunks have the same point ID")
        if str(location) == MEMORY:
            self._client = QdrantClient(location=MEMORY)
        else:
            self._client = QdrantClient(path=str(location))

        if rebuild:
            self._delete_chunk_collections()
        elif self._is_complete():
            logger.info("Using Qdrant collection %s", self._collection)
            return
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        self._client.create_collection(
            self._collection,
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        # One call per batch: Qdrant's local mode turns all points of a call
        # into one list (it ignores batch_size), so a single call would hold
        # every vector as a Python list at once.
        for start in range(0, self._size, UPLOAD_BATCH_SIZE):
            end = start + UPLOAD_BATCH_SIZE
            self._client.upload_points(
                self._collection,
                [
                    models.PointStruct(
                        id=point_id(chunk),
                        vector=vector.tolist(),
                        payload=chunk_payload(chunk),
                    )
                    for chunk, vector in zip(
                        chunks[start:end], vectors[start:end], strict=True
                    )
                ],
                batch_size=UPLOAD_BATCH_SIZE,
            )
        logger.info(
            "Built Qdrant collection %s (%d points)", self._collection, self._size
        )

    @property
    def collection(self) -> str:
        """The name of the Qdrant collection."""
        return self._collection

    def _delete_chunk_collections(self) -> None:
        """Delete every chunk collection in the location, old ones included."""
        for collection in self._client.get_collections().collections:
            if collection.name.startswith(COLLECTION_PREFIX):
                self._client.delete_collection(collection.name)
                logger.info("Deleted Qdrant collection %s", collection.name)

    def _is_complete(self) -> bool:
        """Whether the collection exists with one point per chunk."""
        if not self._client.collection_exists(self._collection):
            return False
        count = self._client.count(self._collection, exact=True).count
        return count == self._size

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        """Cosine similarity between the query and every chunk.

        Args:
            query_vector: The query embedding.

        Returns:
            One similarity per chunk, in chunk order.
        """
        response = self._client.query_points(
            self._collection,
            query=np.asarray(query_vector, dtype=float).tolist(),
            limit=self._size,
            search_params=models.SearchParams(exact=True),
            with_payload=False,
        )
        scores = np.zeros(self._size)
        for point in response.points:
            scores[self._positions[str(point.id)]] = point.score
        return scores


def build_vector_store(chunks: list[dict], vectors: np.ndarray) -> QdrantStore | None:
    """The configured vector store: Qdrant, or None for the numpy search.

    Args:
        chunks: Corpus chunks, in index order.
        vectors: One embedding per chunk, in the same order.

    Returns:
        A ``QdrantStore`` when ``VECTOR_STORE`` is ``"qdrant"``, otherwise None.

    Raises:
        ValueError: If ``VECTOR_STORE`` is not ``"qdrant"`` or ``"numpy"``.
    """
    if VECTOR_STORE == "numpy":
        return None
    if VECTOR_STORE != "qdrant":
        raise ValueError(f"Unknown VECTOR_STORE: {VECTOR_STORE}")
    return QdrantStore(chunks, vectors, QDRANT_PATH)
