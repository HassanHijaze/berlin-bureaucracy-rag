"""Write the live app's descriptions and vector cache from the experiments (free).

The live corpus (with the active ``RETRIEVAL_SETUP``) is built. If the setup
uses chunk descriptions and its descriptions file does not exist yet, it is
written first from the descriptions the experiments used (the describe step's
cache and the original v1 file), one per chunk; it stops if any chunk has
none. Then every chunk's vector for ``EMBED_MODEL`` is taken from the
experiment cache and saved as ``data/cache/vectors_<fingerprint>.npy``, the
file ``cached_vectors`` loads. No API calls: if a vector is missing the
script stops, and the app embeds the corpus itself (paid) on its first start.

usage: python -m data.eval.experiments.export_vectors
"""

import json
from datetime import date

import numpy as np

from berlin_rag.config import (
    CACHE_DIR,
    CHUNK_DESCRIPTIONS,
    CHUNK_DESCRIPTIONS_FILE,
    EMBED_MODEL,
    EXPANSION_MODEL,
    RETRIEVAL_SETUP,
)
from berlin_rag.corpus.descriptions import chunk_key, search_text
from berlin_rag.corpus.loading import build_corpus
from berlin_rag.retrieval.embeddings import corpus_fingerprint

from .cache import CacheMiss, Embedder, Store
from .describe import description_key, known_descriptions


def descriptions_file(chunks: list[dict], known: dict[str, str]) -> dict:
    """The live descriptions file for these chunks, from known descriptions.

    Args:
        chunks: The live chunks (without descriptions).
        known: Chunk text hash -> description (``known_descriptions()``).

    Returns:
        The file content: ``meta`` and ``descriptions`` keyed by chunk key.

    Raises:
        SystemExit: If a chunk has no known description.
    """
    missing = [c for c in chunks if description_key(c["text"]) not in known]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(chunks)} chunks have no description; "
            "run the experiments' describe step for this chunking first."
        )
    return {
        "meta": {
            "model": EXPANSION_MODEL,
            "temperature": 0,
            "setup": RETRIEVAL_SETUP,
            "key": "source#index#first 16 hex of sha256(chunk text)",
            "origin": "the descriptions the retrieval experiments used for this "
            "chunking (eval_results/experiments/cache/descriptions.json, and "
            "data/cache/chunk_descriptions.json for chunks identical to v1 "
            "chunks); see data/eval/experiments/describe.py for the prompt",
            "written": date.today().isoformat(),
        },
        "descriptions": {
            chunk_key(c): {
                "source": c["source"],
                "index": c["index"],
                "description": known[description_key(c["text"])],
            }
            for c in chunks
        },
    }


def main() -> None:
    """Export the descriptions and vectors of the live corpus, or stop."""
    if CHUNK_DESCRIPTIONS and not CHUNK_DESCRIPTIONS_FILE.exists():
        _, plain = build_corpus(descriptions_file=None)
        content = descriptions_file(plain, known_descriptions())
        CHUNK_DESCRIPTIONS_FILE.write_text(
            json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(
            f"setup {RETRIEVAL_SETUP}: {len(plain)} descriptions -> "
            f"{CHUNK_DESCRIPTIONS_FILE}"
        )
    _, chunks = build_corpus()
    path = CACHE_DIR / f"vectors_{corpus_fingerprint(chunks)}.npy"
    if path.exists():
        print(f"{path} already exists; nothing to do.")
        return
    embedder = Embedder(EMBED_MODEL, Store(), offline=True)
    try:
        vectors = embedder.texts([search_text(chunk) for chunk in chunks])
    except CacheMiss as error:
        raise SystemExit(f"Not in the experiment cache: {error}") from error
    np.save(path, vectors.astype(np.float64))
    print(
        f"setup {RETRIEVAL_SETUP}: {len(chunks)} chunks, {EMBED_MODEL}, "
        f"shape {vectors.shape} -> {path}"
    )


if __name__ == "__main__":
    main()
