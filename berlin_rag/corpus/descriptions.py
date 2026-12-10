"""Context descriptions of chunks, used to improve retrieval only.

Each chunk can have a short generated description (what law or page it comes
from, what it rules, key German terms). Search uses the description together
with the chunk text; the answer model only ever sees the original chunk text.
"""

import hashlib
import json
import logging
from pathlib import Path

from ..config import CHUNK_DESCRIPTIONS_FILE

logger = logging.getLogger(__name__)

TEXT_HASH_LENGTH = 16


def chunk_key(chunk: dict) -> str:
    """Build the key a chunk's description is stored under.

    The key includes a hash of the chunk text, so a description is never
    applied to a chunk whose text has changed.

    Args:
        chunk: A chunk with ``text``, ``source`` and ``index`` fields.

    Returns:
        ``source#index#hash``, with the first 16 hex characters of the text's
        SHA-256 digest.
    """
    digest = hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()
    return f"{chunk['source']}#{chunk['index']}#{digest[:TEXT_HASH_LENGTH]}"


def load_descriptions(path: Path = CHUNK_DESCRIPTIONS_FILE) -> dict[str, str]:
    """Read the stored chunk descriptions.

    Args:
        path: The JSON file with a ``descriptions`` mapping of chunk keys to
            entries that have a ``description`` field.

    Returns:
        Chunk key -> description. Empty if the file does not exist.
    """
    if not path.exists():
        logger.info("No chunk descriptions found at %s", path)
        return {}

    entries = json.loads(path.read_text(encoding="utf-8"))["descriptions"]
    return {key: entry["description"] for key, entry in entries.items()}


def add_search_text(chunks: list[dict], descriptions: dict[str, str]) -> list[dict]:
    """Attach ``search_text`` (description + chunk text) to described chunks.

    Args:
        chunks: Corpus chunks.
        descriptions: Chunk key -> description, from ``load_descriptions``.

    Returns:
        New chunk dicts; chunks without a description are copied unchanged.
        The input is not modified.
    """
    output = []
    for chunk in chunks:
        chunk = dict(chunk)
        description = descriptions.get(chunk_key(chunk))
        if description:
            chunk["search_text"] = f"{description}\n{chunk['text']}"
        output.append(chunk)
    return output


def search_text(chunk: dict) -> str:
    """Return the text a chunk is searched by.

    Args:
        chunk: A corpus chunk.

    Returns:
        The description plus chunk text if the chunk has a description,
        otherwise the chunk text.
    """
    return chunk.get("search_text", chunk["text"])
