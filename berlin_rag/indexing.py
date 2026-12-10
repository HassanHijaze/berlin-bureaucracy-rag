"""Rebuild the Qdrant collection and record what it was built from.

``rebuild_index()`` builds the collection again from the cached chunk vectors
(no API calls) and writes a manifest: every source file with its SHA-256 and
chunk count, the embedding model, the vector fingerprint and the git commit.
With ``reembed=True`` it first embeds every chunk again through the OpenAI
API, which costs money (``reembed_cost`` estimates how much).
"""

import hashlib
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .config import (
    CACHE_DIR,
    CHARS_PER_TOKEN,
    CHUNK_DESCRIPTIONS,
    CHUNK_DESCRIPTIONS_FILE,
    CORPUS_DIR,
    EMBED_MODEL,
    EMBED_PRICES,
    MANIFEST_FILE,
    QDRANT_PATH,
)
from .corpus.descriptions import search_text
from .corpus.loading import build_corpus, document_paths
from .provenance import code_version
from .retrieval.embeddings import corpus_fingerprint, embed_batch, vector_cache_path
from .retrieval.vector_store import POINT_ID_SCHEME, QdrantStore

logger = logging.getLogger(__name__)

TOKENS_PER_MILLION = 1_000_000


def file_sha256(path: Path) -> str:
    """The SHA-256 hex digest of a file's bytes.

    Args:
        path: The file.

    Returns:
        64 hex characters.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reembed_cost(chunks: list[dict]) -> float:
    """Estimated dollars to embed every chunk again with ``EMBED_MODEL``.

    Args:
        chunks: Corpus chunks; each is embedded by its search text.

    Returns:
        Characters / ``CHARS_PER_TOKEN`` tokens at the model's price, or 0.0
        for a model without a listed price.
    """
    characters = sum(len(search_text(chunk)) for chunk in chunks)
    tokens = characters / CHARS_PER_TOKEN
    return tokens / TOKENS_PER_MILLION * EMBED_PRICES.get(EMBED_MODEL, 0.0)


def build_manifest(
    chunks: list[dict],
    vectors: np.ndarray,
    collection: str,
    corpus_dir: Path = CORPUS_DIR,
    descriptions_file: Path | None = (
        CHUNK_DESCRIPTIONS_FILE if CHUNK_DESCRIPTIONS else None
    ),
) -> dict:
    """Describe what the index was built from.

    Args:
        chunks: Corpus chunks, in index order.
        vectors: One embedding per chunk, in the same order.
        collection: Name of the Qdrant collection.
        corpus_dir: Folder with the corpus source files.
        descriptions_file: The chunk descriptions file, or None if the
            chunks have no descriptions.

    Returns:
        The build time, git commit and dirty flag, embedding model, vector
        fingerprint and file, collection, point ID scheme, chunk count,
        vector dimensions, the descriptions file with its SHA-256, and every
        source file (path relative to the corpus folder) with its SHA-256
        and chunk count.
    """
    chunk_counts = Counter(chunk["source"] for chunk in chunks)
    fingerprint = corpus_fingerprint(chunks)
    descriptions = None
    if descriptions_file is not None:
        descriptions = {
            "path": descriptions_file.name,
            "sha256": file_sha256(descriptions_file),
        }

    return {
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        **code_version(),
        "embedding_model": EMBED_MODEL,
        "vector_fingerprint": fingerprint,
        "vector_file": vector_cache_path(chunks).name,
        "qdrant_collection": collection,
        "point_ids": f"{POINT_ID_SCHEME} of chunk_id",
        "chunk_count": len(chunks),
        "dimensions": int(vectors.shape[1]),
        "descriptions_file": descriptions,
        "files": [
            {
                "path": path.relative_to(corpus_dir).as_posix(),
                "sha256": file_sha256(path),
                "chunks": chunk_counts.get(path.name, 0),
            }
            for path in document_paths(corpus_dir)
        ],
    }


def write_manifest(manifest: dict, path: Path = MANIFEST_FILE) -> None:
    """Save the manifest as indented JSON.

    Args:
        manifest: The output of ``build_manifest``.
        path: Where to write it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def load_cached_vectors(chunks: list[dict], cache_dir: Path = CACHE_DIR) -> np.ndarray:
    """The cached chunk vectors, without ever calling the API.

    Args:
        chunks: Corpus chunks, in index order.
        cache_dir: Folder holding ``vectors_<fingerprint>.npy`` files.

    Returns:
        One embedding per chunk, in chunk order.

    Raises:
        FileNotFoundError: If there is no cache file for these chunks.
        ValueError: If the cache holds a different number of vectors.
    """
    path = vector_cache_path(chunks, cache_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No cached vectors for this corpus: {path}. "
            "Re-embed with: python -m berlin_rag.cli rebuild-index --reembed --yes"
        )
    vectors = np.load(path)
    if len(vectors) != len(chunks):
        raise ValueError(
            f"{path} holds {len(vectors)} vectors for {len(chunks)} chunks"
        )
    return vectors


def rebuild_index(
    reembed: bool = False,
    cache_dir: Path = CACHE_DIR,
    location: Path | str = QDRANT_PATH,
    manifest_path: Path = MANIFEST_FILE,
) -> dict:
    """Build the Qdrant collection again and write the manifest.

    Qdrant's local mode allows one process per folder, so stop the app
    before rebuilding ``data/qdrant/``.

    Args:
        reembed: If True, embed every chunk again through the API (costs
            money) and overwrite the vector cache; otherwise use the cache.
        cache_dir: Folder holding the vector cache.
        location: The Qdrant local-mode folder, or ``":memory:"``.
        manifest_path: Where to write the manifest.

    Returns:
        The manifest that was written.

    Raises:
        FileNotFoundError: If ``reembed`` is False and the cache is missing.
        RuntimeError: If ``reembed`` is True and no API key is configured.
    """
    _, chunks = build_corpus()

    if reembed:
        logger.info("Embedding %d chunks with %s", len(chunks), EMBED_MODEL)
        vectors = embed_batch([search_text(chunk) for chunk in chunks])
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(vector_cache_path(chunks, cache_dir), vectors)
    else:
        vectors = load_cached_vectors(chunks, cache_dir)

    store = QdrantStore(chunks, vectors, location, rebuild=True)
    manifest = build_manifest(chunks, vectors, store.collection)
    write_manifest(manifest, manifest_path)
    logger.info("Wrote %s", manifest_path)
    return manifest
